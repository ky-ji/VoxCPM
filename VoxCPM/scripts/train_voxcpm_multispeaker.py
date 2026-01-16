#!/usr/bin/env python3
"""
多说话人 VoxCPM 训练脚本

基于原神角色数据训练多说话人语音合成模型。
使用 Speaker Embedding Table 方案注入说话人信息。
"""


import sys
from pathlib import Path

# 添加 src 目录到 Python 路径
script_dir = Path(__file__).parent
src_dir = script_dir.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import itertools
import json
import os
from typing import Dict, List

import argbind
import torch
from tensorboardX import SummaryWriter
from torch.optim import AdamW
from transformers import get_cosine_schedule_with_warmup

from voxcpm.model.voxcpm_multispeaker import VoxCPMMultiSpeakerModel, MultiSpeakerConfig
from voxcpm.training import (
    Accelerator,
    TrainingTracker,
)


def load_speaker_mapping(manifest_path: str) -> Dict[str, int]:
    """从数据清单中提取说话人映射"""
    speakers = set()
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line.strip())
            if "speaker" in item:
                speakers.add(item["speaker"])
    
    # 按字母顺序排序以保证一致性
    speaker_list = sorted(list(speakers))
    speaker_to_id = {spk: idx for idx, spk in enumerate(speaker_list)}
    
    return speaker_to_id


def load_multispeaker_dataset(
    manifest_path: str,
    speaker_to_id: Dict[str, int],
    sample_rate: int = 16000,
):
    """加载多说话人数据集"""
    from datasets import Dataset, Audio
    
    # 获取 JSONL 文件所在目录，然后向上两级到 VoxCPM 目录
    manifest_dir = Path(manifest_path).parent
    # 假设 JSONL 文件在 datasets/metadatas/ 目录下，向上两级到 VoxCPM 目录
    base_dir = manifest_dir.parent.parent
    
    def resolve_audio_path(audio_path: str) -> str:
        """解析音频文件路径"""
        # 如果是绝对路径，直接返回
        if os.path.isabs(audio_path):
            return audio_path
        
        # 构建相对于 base_dir 的路径
        full_path = base_dir / audio_path
        
        # 如果文件存在，直接返回
        if full_path.exists():
            return str(full_path)
        
        # 尝试处理大小写问题：将 vo_ 转换为 VO_
        # 例如：datasets/VO_LQ/vo_paimon/ -> datasets/VO_LQ/VO_paimon/
        path_parts = audio_path.split('/')
        for i, part in enumerate(path_parts):
            if part.startswith('vo_') and not part.startswith('VO_'):
                # 尝试将 vo_ 转换为 VO_
                corrected_part = 'VO_' + part[3:]
                corrected_path = '/'.join(path_parts[:i] + [corrected_part] + path_parts[i+1:])
                corrected_full_path = base_dir / corrected_path
                if corrected_full_path.exists():
                    return str(corrected_full_path)
        
        # 如果还是找不到，返回原始路径（让 datasets 库处理错误）
        return str(full_path)
    
    data_list = []
    skipped_count = 0
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            try:
                item = json.loads(line.strip())
                speaker = item.get("speaker", "unknown")
                speaker_id = speaker_to_id.get(speaker, 0)
                # 解析音频路径
                audio_path = resolve_audio_path(item["audio"])
                
                # 检查文件是否存在
                if not os.path.exists(audio_path):
                    skipped_count += 1
                    if skipped_count <= 10:  # 只打印前10个缺失文件
                        print(f"Warning: Skipping missing file: {audio_path} (original: {item['audio']})")
                    continue
                
                data_list.append({
                    "audio": audio_path,
                    "text": item["text"],
                    "speaker": speaker,
                    "speaker_id": speaker_id,
                    "dataset_id": item.get("dataset_id", 0),
                })
            except Exception as e:
                skipped_count += 1
                if skipped_count <= 10:
                    print(f"Warning: Error processing line {line_num}: {e}")
                continue
    
    if skipped_count > 10:
        print(f"Warning: Total {skipped_count} samples skipped due to missing files or errors")
    
    print(f"Loaded {len(data_list)} valid samples (skipped {skipped_count} invalid samples)")
    
    dataset = Dataset.from_list(data_list)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=sample_rate))
    
    return dataset


class MultiSpeakerBatchProcessor:
    """多说话人批处理器"""
    
    def __init__(
        self,
        config,
        audio_vae,
        device: torch.device,
    ):
        from voxcpm.training.packers import AudioFeatureProcessingPacker
        
        self.device = device
        self.packer = AudioFeatureProcessingPacker(
            dataset_cnt=1,
            max_len=config.max_length,
            patch_size=config.patch_size,
            feat_dim=config.feat_dim,
            audio_vae=audio_vae,
        )
    
    def __call__(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        audio_tokens = batch["audio_tokens"].to(self.device)
        text_tokens = batch["text_tokens"].to(self.device)
        task_ids = batch["task_ids"].to(self.device)
        dataset_ids = batch["dataset_ids"].to(self.device)
        speaker_ids = batch["speaker_ids"].to(self.device)
        
        packed = self.packer(
            audio_tokens=audio_tokens,
            text_tokens=text_tokens,
            task_ids=task_ids,
            dataset_ids=dataset_ids,
            is_prompts=batch["is_prompts"],
        )
        
        # 添加 speaker_ids 到返回结果
        packed["speaker_ids"] = speaker_ids
        
        return packed


class MultiSpeakerDataset(torch.utils.data.Dataset):
    """多说话人 PyTorch 数据集"""
    
    def __init__(self, dataset):
        self.dataset = dataset
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx: int):
        # 添加错误处理，跳过缺失的音频文件
        max_retries = 10
        for retry in range(max_retries):
            try:
                item = self.dataset[idx]
                audio = item["audio"]
                
                # 检查音频数据是否有效
                if audio is None or "array" not in audio:
                    # 尝试下一个索引
                    idx = (idx + 1) % len(self.dataset)
                    continue
                
                return {
                    "text_ids": item["text_ids"],
                    "audio_array": audio["array"],
                    "audio_sampling_rate": audio["sampling_rate"],
                    "dataset_id": item.get("dataset_id", 0),
                    "speaker_id": item.get("speaker_id", 0),
                    "is_prompt": False,
                }
            except Exception as e:
                if retry < max_retries - 1:
                    # 尝试下一个索引
                    idx = (idx + 1) % len(self.dataset)
                    continue
                else:
                    # 如果所有重试都失败，返回一个空样本
                    print(f"Warning: Failed to load sample at index {idx} after {max_retries} retries: {e}")
                    return {
                        "text_ids": [],
                        "audio_array": torch.zeros(16000, dtype=torch.float32),
                        "audio_sampling_rate": 16000,
                        "dataset_id": 0,
                        "speaker_id": 0,
                        "is_prompt": False,
                    }
    
    @staticmethod
    def pad_sequences(seqs: List[torch.Tensor], pad_value: float):
        if not seqs:
            return torch.empty(0)
        max_len = max(seq.shape[0] for seq in seqs)
        padded = []
        for seq in seqs:
            if seq.shape[0] < max_len:
                pad_width = (0, max_len - seq.shape[0])
                seq = torch.nn.functional.pad(seq, pad_width, value=pad_value)
            padded.append(seq)
        return torch.stack(padded)
    
    @classmethod
    def collate_fn(cls, batch: List[Dict]):
        text_tensors = [torch.tensor(sample["text_ids"], dtype=torch.int32) for sample in batch]
        audio_tensors = [torch.tensor(sample["audio_array"], dtype=torch.float32) for sample in batch]
        dataset_ids = torch.tensor([sample["dataset_id"] for sample in batch], dtype=torch.int32)
        speaker_ids = torch.tensor([sample["speaker_id"] for sample in batch], dtype=torch.long)
        is_prompts = [bool(sample.get("is_prompt", False)) for sample in batch]
        
        text_padded = cls.pad_sequences(text_tensors, pad_value=-100)
        audio_padded = cls.pad_sequences(audio_tensors, pad_value=-100.0)
        task_ids = torch.ones(text_padded.size(0), dtype=torch.int32)
        
        return {
            "text_tokens": text_padded,
            "audio_tokens": audio_padded,
            "task_ids": task_ids,
            "dataset_ids": dataset_ids,
            "speaker_ids": speaker_ids,
            "is_prompts": is_prompts,
        }


def build_multispeaker_dataloader(
    dataset,
    accelerator,
    batch_size: int,
    num_workers: int,
    drop_last: bool = False,
):
    torch_dataset = MultiSpeakerDataset(dataset)
    return accelerator.prepare_dataloader(
        torch_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        collate_fn=MultiSpeakerDataset.collate_fn,
        drop_last=drop_last,
    )


@argbind.bind(without_prefix=True)
def train(
    pretrained_path: str = "ckpts",
    train_manifest: str = "",
    val_manifest: str = "",
    sample_rate: int = 16_000,
    batch_size: int = 1,
    grad_accum_steps: int = 1,
    num_workers: int = 2,
    num_iters: int = 100_000,
    log_interval: int = 100,
    valid_interval: int = 1_000,
    save_interval: int = 10_000,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-2,
    warmup_steps: int = 1_000,
    max_steps: int = 100_000,
    save_path: str = "checkpoints/multispeaker",
    tensorboard: str = "",
    lambdas: Dict[str, float] = {"loss/diff": 1.0, "loss/stop": 1.0},
    # 多说话人配置
    num_speakers: int = 100,
    speaker_embed_dim: int = 256,
    injection_mode: str = "add",  # "add" 或 "concat"
    config_path: str = "",
):
    _ = config_path
    accelerator = Accelerator(amp=True)
    
    save_dir = Path(save_path)
    save_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = Path(tensorboard) if tensorboard else save_dir / "logs"
    tb_dir.mkdir(parents=True, exist_ok=True)
    
    writer = SummaryWriter(log_dir=str(tb_dir)) if accelerator.rank == 0 else None
    tracker = TrainingTracker(writer=writer, log_file=str(save_dir / "train.log"), rank=accelerator.rank)
    
    # 构建说话人映射
    tracker.print("Building speaker mapping...")
    speaker_to_id = load_speaker_mapping(train_manifest)
    actual_num_speakers = len(speaker_to_id)
    tracker.print(f"Found {actual_num_speakers} speakers")
    
    # 保存说话人映射
    if accelerator.rank == 0:
        with open(save_dir / "speaker_mapping.json", "w", encoding="utf-8") as f:
            json.dump(speaker_to_id, f, ensure_ascii=False, indent=2)
    
    # 创建多说话人配置
    multispeaker_config = MultiSpeakerConfig(
        num_speakers=max(num_speakers, actual_num_speakers),
        speaker_embed_dim=speaker_embed_dim,
        injection_mode=injection_mode,
    )
    
    # 加载模型
    tracker.print("Loading model...")
    base_model = VoxCPMMultiSpeakerModel.from_local(
        pretrained_path,
        multispeaker_config=multispeaker_config,
        optimize=False,
        training=True,
    )
    tokenizer = base_model.text_tokenizer
    
    # 加载数据集
    tracker.print("Loading datasets...")
    train_ds = load_multispeaker_dataset(train_manifest, speaker_to_id, sample_rate)
    val_ds = load_multispeaker_dataset(val_manifest, speaker_to_id, sample_rate) if val_manifest else None
    
    # Tokenize 文本
    def tokenize(batch):
        text_list = batch["text"]
        text_ids = [tokenizer(text) for text in text_list]
        return {"text_ids": text_ids}
    
    train_ds = train_ds.map(tokenize, batched=True, remove_columns=["text"])
    if val_ds is not None:
        val_ds = val_ds.map(tokenize, batched=True, remove_columns=["text"])
    
    num_train_samples = len(train_ds)
    tracker.print(f"Training samples: {num_train_samples}")
    
    # 创建数据加载器
    train_loader = build_multispeaker_dataloader(
        train_ds,
        accelerator=accelerator,
        batch_size=batch_size,
        num_workers=num_workers,
        drop_last=True,
    )
    val_loader = (
        build_multispeaker_dataloader(
            val_ds,
            accelerator=accelerator,
            batch_size=batch_size,
            num_workers=num_workers,
            drop_last=False,
        )
        if val_ds is not None
        else None
    )
    
    model = accelerator.prepare_model(base_model)
    unwrapped_model = accelerator.unwrap(model)
    unwrapped_model.train()
    unwrapped_model.device = accelerator.device
    
    batch_processor = MultiSpeakerBatchProcessor(
        config=unwrapped_model.config,
        audio_vae=unwrapped_model.audio_vae,
        device=accelerator.device,
    )
    
    # 打印可训练参数
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    tracker.print(f"Trainable parameters: {trainable_params:,} / {total_params:,}")
    
    optimizer = AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    
    total_training_steps = max_steps if max_steps > 0 else num_iters
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_training_steps,
    )
    
    train_iter = iter(itertools.cycle(train_loader))
    grad_accum_steps = max(int(grad_accum_steps), 1)
    
    with tracker.live():
        for step in range(num_iters):
            tracker.step = step
            optimizer.zero_grad(set_to_none=True)
            
            loss_dict = {}
            for micro_step in range(grad_accum_steps):
                batch = next(train_iter)
                processed = batch_processor(batch)
                
                with accelerator.autocast(dtype=torch.bfloat16):
                    outputs = model(
                        processed["text_tokens"],
                        processed["text_mask"],
                        processed["audio_feats"],
                        processed["audio_mask"],
                        processed["loss_mask"],
                        processed["position_ids"],
                        processed["labels"],
                        speaker_ids=processed["speaker_ids"],
                        progress=step / max(1, num_iters),
                    )
                
                total_loss = 0.0
                for key, value in outputs.items():
                    if key.startswith("loss/"):
                        weight = lambdas.get(key, 1.0)
                        loss_value = value * weight / grad_accum_steps
                        total_loss = total_loss + loss_value
                        loss_dict[key] = value.detach()
                
                accelerator.backward(total_loss)
            
            scaler = getattr(accelerator, "scaler", None)
            if scaler is not None:
                scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(unwrapped_model.parameters(), max_norm=1e9)
            
            accelerator.step(optimizer)
            accelerator.update()
            scheduler.step()
            
            if step % log_interval == 0:
                loss_values = {k: v.item() if isinstance(v, torch.Tensor) else float(v) for k, v in loss_dict.items()}
                loss_values["lr"] = float(optimizer.param_groups[0]["lr"])
                epoch = (step * grad_accum_steps * batch_size) / max(1, num_train_samples)
                loss_values["epoch"] = float(epoch)
                loss_values["grad_norm"] = float(grad_norm)
                tracker.log_metrics(loss_values, split="train")
            
            if val_loader is not None and step % valid_interval == 0 and step != 0:
                validate(model, val_loader, batch_processor, accelerator, tracker, lambdas)
            
            if step % save_interval == 0 and accelerator.rank == 0:
                save_checkpoint(model, optimizer, scheduler, save_dir, step, multispeaker_config)
    
    if accelerator.rank == 0:
        save_checkpoint(model, optimizer, scheduler, save_dir, num_iters, multispeaker_config)
    if writer:
        writer.close()


def validate(model, val_loader, batch_processor, accelerator, tracker, lambdas):
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in itertools.islice(val_loader, 0, 10):
            processed = batch_processor(batch)
            with accelerator.autocast(dtype=torch.bfloat16):
                outputs = model(
                    processed["text_tokens"],
                    processed["text_mask"],
                    processed["audio_feats"],
                    processed["audio_mask"],
                    processed["loss_mask"],
                    processed["position_ids"],
                    processed["labels"],
                    speaker_ids=processed["speaker_ids"],
                    progress=0.0,
                    sample_generate=False,
                )
            total = 0.0
            for key, value in outputs.items():
                if key.startswith("loss/"):
                    total += lambdas.get(key, 1.0) * value
            losses.append(total.detach())
    if losses:
        mean_loss = torch.stack(losses).mean()
        tracker.log_metrics({"loss": mean_loss.item()}, split="val")
    model.train()


def save_checkpoint(model, optimizer, scheduler, save_dir: Path, step: int, multispeaker_config):
    save_dir.mkdir(parents=True, exist_ok=True)
    tag = "latest" if step == 0 else f"step_{step:07d}"
    folder = save_dir / tag
    folder.mkdir(parents=True, exist_ok=True)
    
    unwrapped = model.module if hasattr(model, "module") else model
    full_state = unwrapped.state_dict()
    
    # 保存所有可训练的权重（包括说话人模块）
    state_dict = {k: v for k, v in full_state.items() if "audio_vae" not in k}
    
    torch.save({"state_dict": state_dict}, folder / "generator.pth")
    torch.save(optimizer.state_dict(), folder / "optimizer.pth")
    torch.save(scheduler.state_dict(), folder / "scheduler.pth")
    
    # 保存多说话人配置
    with open(folder / "multispeaker_config.json", "w") as f:
        json.dump(multispeaker_config.model_dump(), f, indent=2)


if __name__ == "__main__":
    from voxcpm.training.config import load_yaml_config
    
    args = argbind.parse_args()
    config_file = args.get("config_path")
    # 如果提供了 YAML 配置文件，则直接用 YAML 的参数调用 train
    if config_file:
        yaml_args = load_yaml_config(config_file)
        train(**yaml_args)
    else:
        # 否则使用命令行参数（argbind 解析）调用 train
        with argbind.scope(args):
            train()

