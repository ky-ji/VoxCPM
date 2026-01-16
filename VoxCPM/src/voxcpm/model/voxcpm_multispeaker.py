"""
VoxCPM Multi-Speaker Model: 多说话人语音合成模型

基于 VoxCPM 实现多说话人语音合成，使用 Speaker Embedding Table 方案。
通过嵌入映射表将说话人 ID 转换为嵌入向量，注入到模型输入中实现多说话人切换。

Copyright 2025 OpenBMB
Licensed under the Apache License, Version 2.0
"""

import os
from typing import Tuple, Optional
import torch
import torch.nn as nn
import torchaudio
from einops import rearrange
from pydantic import BaseModel
from tqdm import tqdm
from transformers import LlamaTokenizerFast

from ..modules.audiovae import AudioVAE
from .utils import get_dtype
from .voxcpm import VoxCPMConfig, VoxCPMModel, LoRAConfig


class MultiSpeakerConfig(BaseModel):
    """多说话人配置"""
    num_speakers: int = 100  # 说话人数量
    speaker_embed_dim: int = 256  # 说话人嵌入维度
    speaker_proj_dim: Optional[int] = None  # 投影后维度，默认与 hidden_size 相同
    injection_mode: str = "concat"  # 注入方式: "concat" (拼接) 或 "add" (加法)


class SpeakerEmbeddingModule(nn.Module):
    """
    说话人嵌入模块
    
    将说话人 ID 通过嵌入表转换为嵌入向量，再通过全连接层投影到模型隐藏维度。
    """
    
    def __init__(
        self,
        num_speakers: int,
        embed_dim: int,
        proj_dim: int,
        injection_mode: str = "concat"
    ):
        super().__init__()
        self.num_speakers = num_speakers
        self.embed_dim = embed_dim
        self.proj_dim = proj_dim
        self.injection_mode = injection_mode
        
        # 说话人嵌入表 (Speaker Embedding Table)
        self.speaker_embedding = nn.Embedding(num_speakers, embed_dim)
        
        # 投影层 (MLP)
        self.speaker_proj = nn.Sequential(
            nn.Linear(embed_dim, proj_dim),
            nn.SiLU(),
            nn.Linear(proj_dim, proj_dim)
        )
        
        # 初始化
        nn.init.normal_(self.speaker_embedding.weight, mean=0, std=0.02)
    
    def forward(self, speaker_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            speaker_ids: 说话人 ID [B] 或 [B, 1]
            
        Returns:
            说话人嵌入向量 [B, proj_dim]
        """
        if speaker_ids.dim() > 1:
            speaker_ids = speaker_ids.squeeze(-1)
        
        # 确保说话人 ID 在有效范围内（防御性检查）
        speaker_ids = torch.clamp(speaker_ids, 0, self.num_speakers - 1)
        
        # 获取嵌入 [B, embed_dim]
        speaker_embed = self.speaker_embedding(speaker_ids)
        
        # 投影到模型维度 [B, proj_dim]
        speaker_embed = self.speaker_proj(speaker_embed)
        
        return speaker_embed


class VoxCPMMultiSpeakerModel(VoxCPMModel):
    """
    多说话人 VoxCPM 模型
    
    继承自 VoxCPMModel，添加说话人嵌入模块来支持多说话人语音合成。
    """
    
    def __init__(
        self,
        config: VoxCPMConfig,
        tokenizer: LlamaTokenizerFast,
        audio_vae: AudioVAE,
        multispeaker_config: MultiSpeakerConfig,
        lora_config: LoRAConfig = None,
    ):
        super().__init__(config, tokenizer, audio_vae, lora_config)
        
        self.multispeaker_config = multispeaker_config
        
        # 默认投影维度为 LM 的隐藏维度
        proj_dim = multispeaker_config.speaker_proj_dim or config.lm_config.hidden_size
        
        # 创建说话人嵌入模块
        self.speaker_module = SpeakerEmbeddingModule(
            num_speakers=multispeaker_config.num_speakers,
            embed_dim=multispeaker_config.speaker_embed_dim,
            proj_dim=proj_dim,
            injection_mode=multispeaker_config.injection_mode
        )
        
        # 如果使用拼接方式，需要一个额外的投影层来融合
        if multispeaker_config.injection_mode == "concat":
            self.speaker_fusion = nn.Linear(
                config.lm_config.hidden_size + proj_dim,
                config.lm_config.hidden_size
            )
    
    def forward(
        self,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
        audio_feats: torch.Tensor,
        audio_mask: torch.Tensor,
        loss_mask: torch.Tensor,
        position_ids: torch.Tensor,
        labels: torch.Tensor,
        speaker_ids: torch.Tensor = None,
        *,
        progress: float = 0.0,
        sample_generate: bool = False,
    ):
        """
        前向传播，增加 speaker_ids 参数
        
        Args:
            speaker_ids: 说话人 ID [B]，如果为 None 则使用默认说话人 0
        """
        del position_ids  # not used yet

        text_tokens = text_tokens.to(self.device, dtype=torch.long)
        text_mask = text_mask.to(self.device, dtype=self._dtype())
        audio_feats = audio_feats.to(self.device, dtype=self._dtype())
        audio_mask = audio_mask.to(self.device, dtype=self._dtype())
        loss_mask = loss_mask.to(self.device, dtype=self._dtype())
        labels = labels.to(self.device, dtype=torch.long)

        B, T, P, D = audio_feats.shape
        
        # 处理说话人 ID
        if speaker_ids is None:
            speaker_ids = torch.zeros(B, dtype=torch.long, device=self.device)
        else:
            speaker_ids = speaker_ids.to(self.device, dtype=torch.long)
        
        # 获取说话人嵌入 [B, proj_dim]
        speaker_embed = self.speaker_module(speaker_ids)

        feat_embed = self.feat_encoder(audio_feats)
        feat_embed = self.enc_to_lm_proj(feat_embed)

        scale_emb = getattr(self.config.lm_config, "scale_emb", 1.0)
        if not getattr(self.config.lm_config, "use_mup", False):
            scale_emb = 1.0
        text_embed = self.base_lm.embed_tokens(text_tokens) * scale_emb
        combined_embed = text_mask.unsqueeze(-1) * text_embed + audio_mask.unsqueeze(-1) * feat_embed

        # 注入说话人信息
        combined_embed = self._inject_speaker_embedding(combined_embed, speaker_embed, audio_mask=audio_mask)

        enc_outputs, _ = self.base_lm(inputs_embeds=combined_embed, is_causal=True)
        enc_outputs = enc_outputs.to(self._dtype())
        enc_outputs = self.fsq_layer(enc_outputs) * audio_mask.unsqueeze(-1) + enc_outputs * text_mask.unsqueeze(-1)
        lm_hidden = torch.cat((torch.zeros_like(enc_outputs[:, 0:1, :]), enc_outputs[:, :-1, :]), dim=1)

        residual_inputs = enc_outputs + audio_mask.unsqueeze(-1) * feat_embed
        residual_outputs, _ = self.residual_lm(inputs_embeds=residual_inputs, is_causal=True)
        residual_outputs = residual_outputs.to(self._dtype())
        residual_hidden = torch.cat(
            (torch.zeros_like(residual_outputs[:, 0:1, :]), residual_outputs[:, :-1, :]),
            dim=1,
        )

        dit_hidden = self.lm_to_dit_proj(lm_hidden) + self.res_to_dit_proj(residual_hidden)
        dit_hidden = rearrange(dit_hidden, "b t c -> (b t) c")

        target_dtype = self._dtype()

        feat_gt = rearrange(audio_feats.to(target_dtype), "b t p d -> (b t) p d")
        feat_cond = torch.cat(
            (torch.zeros_like(audio_feats[:, 0:1, ...]), audio_feats[:, :-1, ...]),
            dim=1,
        )
        feat_cond = rearrange(feat_cond.to(target_dtype), "b t p d -> (b t) p d")

        loss_seq_mask = loss_mask.unsqueeze(-1).repeat(1, 1, self.patch_size)
        loss_seq_mask = rearrange(loss_seq_mask, "b t p -> (b t) p 1").to(target_dtype)

        diff_loss = self.feat_decoder.compute_loss(
            feat_gt.transpose(1, 2).contiguous(),
            dit_hidden,
            cond=feat_cond.transpose(1, 2).contiguous(),
            tgt_mask=loss_seq_mask.transpose(1, 2).contiguous(),
            progress=progress,
        )

        stop_logits = self.stop_head(self.stop_actn(self.stop_proj(lm_hidden)))
        stop_losses = self.stop_loss(stop_logits.transpose(1, 2), labels)
        denom = torch.clamp(loss_mask.sum(), min=1.0)
        stop_loss = (stop_losses * loss_mask).sum() / denom

        feat_pred = None
        if sample_generate:
            feat_cond_for_sample = feat_cond.transpose(1, 2).contiguous()
            feat_pred_seq = self.feat_decoder(
                mu=dit_hidden,
                patch_size=self.patch_size,
                cond=feat_cond_for_sample,
                n_timesteps=self.config.dit_config.cfm_config.inference_cfg_rate
                if hasattr(self.config.dit_config.cfm_config, "inference_cfg_rate")
                else 10,
            )
            feat_pred = rearrange(feat_pred_seq.transpose(1, 2), "(b t) d p -> b d (t p)", b=B, p=self.patch_size)

        feat_gt_tensor = rearrange(feat_gt, "(b t) p d -> b d (t p)", b=B, p=self.patch_size)

        return {
            "loss/diff": diff_loss,
            "loss/stop": stop_loss,
            "feat_gt": feat_gt_tensor,
            "feat_pred": feat_pred,
        }
    
    def _inject_speaker_embedding(
        self,
        combined_embed: torch.Tensor,
        speaker_embed: torch.Tensor,
        *,
        audio_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        将说话人嵌入注入到输入序列中
        
        Args:
            combined_embed: 组合嵌入 [B, T, H]
            speaker_embed: 说话人嵌入 [B, proj_dim]
            
        Returns:
            注入后的嵌入 [B, T, H]
        """
        B, T, H = combined_embed.shape
        # 经验：speaker 条件更适合只作用在“音频 token/帧”位置。
        # 若把 speaker embedding 也加到文本 token 上，会整体平移文本 embedding 分布，
        # 常见现象是“声音很干净，但和文本对不上”（模型逐渐忽略/误解文本条件）。
        if audio_mask is not None:
            audio_mask = audio_mask.to(combined_embed.device, dtype=combined_embed.dtype)
            if audio_mask.dim() == 2:
                audio_mask = audio_mask.unsqueeze(-1)  # [B, T, 1]
        
        if self.multispeaker_config.injection_mode == "add":
            # 加法注入：将说话人嵌入加到每个位置
            speaker_embed_expanded = speaker_embed.unsqueeze(1).expand(-1, T, -1)
            if audio_mask is None:
                return combined_embed + speaker_embed_expanded
            return combined_embed + audio_mask * speaker_embed_expanded
            
        elif self.multispeaker_config.injection_mode == "concat":
            # 拼接注入：将说话人嵌入拼接到每个位置，然后投影回原维度
            speaker_embed_expanded = speaker_embed.unsqueeze(1).expand(-1, T, -1)
            concat_embed = torch.cat([combined_embed, speaker_embed_expanded], dim=-1)
            fused = self.speaker_fusion(concat_embed)
            if audio_mask is None:
                return fused
            # 只替换音频位置，文本位置保持原 combined_embed
            return combined_embed + audio_mask * (fused - combined_embed)
        
        else:
            raise ValueError(f"Unknown injection mode: {self.multispeaker_config.injection_mode}")
    
    @torch.inference_mode()
    def generate_multispeaker(
        self,
        target_text: str,
        speaker_id: int,
        prompt_text: str = "",
        prompt_wav_path: str = "",
        min_len: int = 2,
        max_len: int = 2000,
        inference_timesteps: int = 10,
        cfg_value: float = 2.0,
    ) -> torch.Tensor:
        """
        多说话人语音生成
        
        Args:
            target_text: 目标文本
            speaker_id: 说话人 ID
            prompt_text: 提示文本（可选）
            prompt_wav_path: 提示音频路径（可选）
            min_len: 最小生成长度
            max_len: 最大生成长度
            inference_timesteps: 扩散步数
            cfg_value: CFG 值
            
        Returns:
            生成的音频波形
        """
        if len(prompt_wav_path) == 0:
            text = target_text
            text_token = torch.LongTensor(self.text_tokenizer(text))
            text_token = torch.cat(
                [
                    text_token,
                    torch.tensor(
                        [self.audio_start_token],
                        dtype=torch.int32,
                        device=text_token.device,
                    ),
                ],
                dim=-1,
            )
            text_length = text_token.shape[0]

            audio_feat = torch.zeros(
                (text_length, self.patch_size, self.audio_vae.latent_dim),
                dtype=torch.float32,
                device=text_token.device,
            )
            text_mask = torch.ones(text_length).type(torch.int32).to(text_token.device)
            audio_mask = torch.zeros(text_length).type(torch.int32).to(text_token.device)

        else:
            text = prompt_text + target_text
            text_token = torch.LongTensor(self.text_tokenizer(text))
            text_token = torch.cat(
                [
                    text_token,
                    torch.tensor([self.audio_start_token], dtype=torch.int32, device=text_token.device),
                ],
                dim=-1,
            )
            text_length = text_token.shape[0]

            audio, sr = torchaudio.load(prompt_wav_path)
            if audio.size(0) > 1:
                audio = audio.mean(dim=0, keepdim=True)
                
            if sr != self.sample_rate:
                audio = torchaudio.functional.resample(audio, sr, self.sample_rate)

            patch_len = self.patch_size * self.chunk_size

            if audio.size(1) % patch_len != 0:
                audio = torch.nn.functional.pad(audio, (0, patch_len - audio.size(1) % patch_len))

            audio_feat = self.audio_vae.encode(audio.to(self.device), self.sample_rate).cpu()

            audio_feat = audio_feat.view(
                self.audio_vae.latent_dim,
                -1,
                self.patch_size,
            ).permute(1, 2, 0)
            audio_feat = audio_feat[:-1, ...]
            audio_length = audio_feat.size(0)
            text_pad_token = torch.zeros(audio_length, dtype=torch.int32, device=text_token.device)
            text_token = torch.cat([text_token, text_pad_token])
            audio_pad_feat = torch.zeros(
                (text_length, self.patch_size, self.audio_vae.latent_dim),
                dtype=torch.float32,
                device=text_token.device,
            )
            audio_feat = torch.cat([audio_pad_feat, audio_feat], dim=0)
            text_mask = (
                torch.cat([torch.ones(text_length), torch.zeros(audio_length)]).type(torch.int32).to(text_token.device)
            )
            audio_mask = (
                torch.cat([torch.zeros(text_length), torch.ones(audio_length)]).type(torch.int32).to(text_token.device)
            )

        text_token = text_token.unsqueeze(0).to(self.device)
        text_mask = text_mask.unsqueeze(0).to(self.device)
        audio_feat = audio_feat.unsqueeze(0).to(self.device).to(get_dtype(self.config.dtype))
        audio_mask = audio_mask.unsqueeze(0).to(self.device)
        speaker_ids = torch.tensor([speaker_id], dtype=torch.long, device=self.device)

        latent_pred, _ = self._inference_multispeaker(
            text_token,
            text_mask,
            audio_feat,
            audio_mask,
            speaker_ids,
            min_len=min_len,
            max_len=max_len,
            inference_timesteps=inference_timesteps,
            cfg_value=cfg_value,
        )
        
        decode_audio = self.audio_vae.decode(latent_pred.to(torch.float32)).squeeze(1).cpu()
        decode_audio = decode_audio[..., 640:-640]
        return decode_audio
    
    @torch.inference_mode()
    def _inference_multispeaker(
        self,
        text: torch.Tensor,
        text_mask: torch.Tensor,
        feat: torch.Tensor,
        feat_mask: torch.Tensor,
        speaker_ids: torch.Tensor,
        min_len: int = 2,
        max_len: int = 2000,
        inference_timesteps: int = 10,
        cfg_value: float = 2.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """多说话人推理核心方法"""
        B, T, P, D = feat.shape

        feat_embed = self.feat_encoder(feat)
        feat_embed = self.enc_to_lm_proj(feat_embed)
        
        if self.config.lm_config.use_mup:
            scale_emb = self.config.lm_config.scale_emb
        else:
            scale_emb = 1.0
       
        text_embed = self.base_lm.embed_tokens(text) * scale_emb
        combined_embed = text_mask.unsqueeze(-1) * text_embed + feat_mask.unsqueeze(-1) * feat_embed

        # 获取并注入说话人嵌入
        speaker_embed = self.speaker_module(speaker_ids)
        combined_embed = self._inject_speaker_embedding(combined_embed, speaker_embed, audio_mask=feat_mask)

        prefix_feat_cond = feat[:, -1, ...]
        pred_feat_seq = []

        enc_outputs, kv_cache_tuple = self.base_lm(
            inputs_embeds=combined_embed,
            is_causal=True,
        )
        self.base_lm.kv_cache.fill_caches(kv_cache_tuple)
        
        enc_outputs = self.fsq_layer(enc_outputs) * feat_mask.unsqueeze(-1) + enc_outputs * text_mask.unsqueeze(-1)
        lm_hidden = enc_outputs[:, -1, :]
         
        residual_enc_outputs, residual_kv_cache_tuple = self.residual_lm(
            inputs_embeds=enc_outputs + feat_mask.unsqueeze(-1) * feat_embed,
            is_causal=True,
        )
        self.residual_lm.kv_cache.fill_caches(residual_kv_cache_tuple)
        residual_hidden = residual_enc_outputs[:, -1, :]

        for i in tqdm(range(max_len)):
            dit_hidden_1 = self.lm_to_dit_proj(lm_hidden)
            dit_hidden_2 = self.res_to_dit_proj(residual_hidden)
            dit_hidden = dit_hidden_1 + dit_hidden_2

            pred_feat = self.feat_decoder(
                mu=dit_hidden,
                patch_size=self.patch_size,
                cond=prefix_feat_cond.transpose(1, 2).contiguous(),
                n_timesteps=inference_timesteps,
                cfg_value=cfg_value,
            ).transpose(1, 2)
            
            # curr_embed_raw 对应训练阶段的 feat_embed（不含 speaker 信息）
            curr_embed_raw = self.feat_encoder_step(pred_feat.unsqueeze(1))
            curr_embed_raw = self.enc_to_lm_proj(curr_embed_raw)

            # 与训练对齐：
            # - Base LM 的输入 embedding = feat_embed + speaker_embed
            # - Residual LM 的额外条件项使用 raw feat_embed（不额外加 speaker）
            curr_embed_for_base = self._inject_speaker_embedding(curr_embed_raw, speaker_embed)
            
            pred_feat_seq.append(pred_feat.unsqueeze(1))
            prefix_feat_cond = pred_feat
            
            stop_flag = self.stop_head(self.stop_actn(self.stop_proj(lm_hidden))).argmax(dim=-1)[0].cpu().item()
            if i > min_len and stop_flag == 1:
                break
    
            lm_hidden = self.base_lm.forward_step(
                curr_embed_for_base[:, 0, :],
                torch.tensor([self.base_lm.kv_cache.step()], device=curr_embed_for_base.device),
            ).clone()

            lm_hidden = self.fsq_layer(lm_hidden)
            residual_hidden = self.residual_lm.forward_step(
                lm_hidden + curr_embed_raw[:, 0, :],
                torch.tensor([self.residual_lm.kv_cache.step()], device=curr_embed_raw.device),
            ).clone()
                
        pred_feat_seq = torch.cat(pred_feat_seq, dim=1)
        feat_pred = rearrange(pred_feat_seq, "b t p d -> b d (t p)", b=B, p=self.patch_size)
        return feat_pred, pred_feat_seq.squeeze(0).cpu()

    @classmethod
    def from_local(
        cls,
        path: str,
        multispeaker_config: MultiSpeakerConfig,
        optimize: bool = True,
        training: bool = False,
        lora_config: LoRAConfig = None
    ):
        """从本地加载多说话人模型"""
        config = VoxCPMConfig.model_validate_json(open(os.path.join(path, "config.json")).read())
        tokenizer = LlamaTokenizerFast.from_pretrained(path)
        audio_vae = AudioVAE()
        vae_state_dict = torch.load(
            os.path.join(path, "audiovae.pth"),
            map_location="cpu",
            weights_only=True,
        )["state_dict"]
        
        model = cls(config, tokenizer, audio_vae, multispeaker_config, lora_config)
        
        if not training:
            lm_dtype = get_dtype(model.config.dtype)
            model = model.to(lm_dtype)
        else:
            for name, param in model.named_parameters():
                if "audio_vae" in name:
                    param.requires_grad = False
                    continue
                if lora_config is not None:
                    if "lora" not in name and "speaker" not in name:
                        param.requires_grad = False
                        
        model.audio_vae = model.audio_vae.to(torch.float32)
        model_state_dict = torch.load(
            os.path.join(path, "pytorch_model.bin"),
            map_location="cpu",
            weights_only=True,
        )["state_dict"]
        
        for kw, val in vae_state_dict.items():
            model_state_dict[f"audio_vae.{kw}"] = val
        
        model.load_state_dict(model_state_dict, strict=False)
        
        if training:
            return model
        return model.to(model.device).eval().optimize(disable=not optimize)
    
    def save_multispeaker_weights(self, save_path: str):
        """保存多说话人相关权重"""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # 保存说话人模块权重
        speaker_state = {
            name: param.data.clone()
            for name, param in self.named_parameters()
            if "speaker" in name
        }
        torch.save({"state_dict": speaker_state}, os.path.join(save_path, "speaker_module.pth"))
        
        # 保存配置
        import json
        with open(os.path.join(save_path, "multispeaker_config.json"), "w") as f:
            json.dump(self.multispeaker_config.model_dump(), f, indent=2)
    
    def load_multispeaker_weights(self, load_path: str):
        """加载多说话人权重"""
        import os
        ckpt = torch.load(
            os.path.join(load_path, "speaker_module.pth"),
            map_location=self.device,
            weights_only=False
        )
        state_dict = ckpt.get("state_dict", ckpt)
        
        model_params = {name: param for name, param in self.named_parameters()}
        for key, value in state_dict.items():
            if key in model_params:
                model_params[key].data.copy_(value.to(self.device))

