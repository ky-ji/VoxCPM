#!/usr/bin/env python3
"""
对比全参数微调和Zero-shot克隆在测试集上的效果
从三个角度评估：可懂度（WER）、音色相似度（SIM）、自然度（DNSMOS或其他指标）
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import soundfile as sf
import torch
import numpy as np
from tqdm import tqdm

# 添加VoxCPM路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "VoxCPM" / "src"))

from voxcpm import VoxCPM
from voxcpm.model import VoxCPMModel
from voxcpm.training.config import load_yaml_config


def load_finetuned_model(config_path, ckpt_dir):
    """加载全参数微调后的模型"""
    config_path = Path(config_path)
    cfg = load_yaml_config(str(config_path))
    pretrained_path = cfg["pretrained_path"]
    
    # 如果pretrained_path是相对路径，转换为绝对路径
    # 配置文件在 VoxCPM/conf/voxcpm/ 下，需要向上三级到VoxCPM目录
    # VoxCPM/conf/voxcpm -> VoxCPM/conf -> VoxCPM
    if not os.path.isabs(pretrained_path):
        voxcpm_dir = config_path.parent.parent.parent
        pretrained_path = str(voxcpm_dir / pretrained_path)
    
    print(f"[加载微调模型] 基础模型路径: {pretrained_path}")
    model = VoxCPMModel.from_local(
        pretrained_path,
        optimize=True,
        training=False,
        lora_config=None,
    )
    
    ckpt_path = Path(ckpt_dir) / "generator.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"找不到微调checkpoint: {ckpt_path}")
    
    print(f"[加载微调模型] 加载checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"[加载微调模型] 加载完成: missing={len(missing)}, unexpected={len(unexpected)}")
    
    return model


def load_zeroshot_model(model_path):
    """加载Zero-shot模型（原始预训练模型）"""
    print(f"[加载Zero-shot模型] 模型路径: {model_path}")
    model = VoxCPM.from_pretrained(model_path, load_denoiser=False)
    return model


def get_prompt_audio_from_dataset(dataset_jsonl, index, use_fixed_prompt=False, fixed_prompt_index=0):
    """从数据集中获取参考音频路径和文本
    
    Args:
        dataset_jsonl: 数据集jsonl文件路径
        index: 样本索引
        use_fixed_prompt: 是否使用固定的参考音频（适用于Zero-shot，避免"作弊"）
        fixed_prompt_index: 固定参考音频的索引（当use_fixed_prompt=True时使用）
    
    Returns:
        prompt_wav_path, prompt_text
    """
    dataset_jsonl = Path(dataset_jsonl)
    
    with open(dataset_jsonl, 'r') as f:
        lines = f.readlines()
    
    # 如果使用固定参考，则始终返回固定索引的音频
    target_index = fixed_prompt_index if use_fixed_prompt else index
    
    if target_index < len(lines):
        data = json.loads(lines[target_index])
        # jsonl文件中的audio路径是相对于VoxCPM目录的路径
        voxcpm_dir = dataset_jsonl.parent.parent.parent
        audio_path = voxcpm_dir / data['audio']
        
        # 检查音频文件是否存在
        if audio_path.exists():
            prompt_text = data['text']
            return str(audio_path), prompt_text
        
        # 如果找不到，尝试绝对路径
        if dataset_jsonl.is_absolute():
            parts = dataset_jsonl.parts
            if 'VoxCPM' in parts:
                voxcpm_idx = parts.index('VoxCPM')
                voxcpm_dir_abs = Path('/').joinpath(*parts[:voxcpm_idx+1])
                audio_path_abs = voxcpm_dir_abs / data['audio']
                if audio_path_abs.exists():
                    prompt_text = data['text']
                    return str(audio_path_abs), prompt_text
    
    # 如果找不到，返回第一个可用的音频作为默认参考
    if len(lines) > 0:
        data = json.loads(lines[0])
        voxcpm_dir = dataset_jsonl.parent.parent.parent
        audio_path = voxcpm_dir / data['audio']
        if audio_path.exists():
            prompt_text = data['text']
            return str(audio_path), prompt_text
        
        # 尝试绝对路径
        if dataset_jsonl.is_absolute():
            parts = dataset_jsonl.parts
            if 'VoxCPM' in parts:
                voxcpm_idx = parts.index('VoxCPM')
                voxcpm_dir_abs = Path('/').joinpath(*parts[:voxcpm_idx+1])
                audio_path_abs = voxcpm_dir_abs / data['audio']
                if audio_path_abs.exists():
                    prompt_text = data['text']
                    return str(audio_path_abs), prompt_text
    
    return None, None


def inference_test_set(model, test_txt, dataset_jsonl, output_dir, model_type="zeroshot", 
                      cfg_value=2.0, inference_timesteps=10, use_prompt=True, prompt_jsonl=None):
    """
    对测试集进行推理
    
    Args:
        model: 模型实例（VoxCPM或VoxCPMModel）
        test_txt: 测试集文本文件路径
        dataset_jsonl: 数据集jsonl文件路径（用于评估时的参考）
        output_dir: 输出目录
        model_type: "zeroshot" 或 "finetune"
        cfg_value: CFG scale
        inference_timesteps: 推理步数
        use_prompt: 是否使用参考音频（Zero-shot必须使用，微调可选）
        prompt_jsonl: 用于获取Zero-shot参考音频的jsonl文件（通常是训练集）
                     如果为None，则使用dataset_jsonl
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 读取测试集
    with open(test_txt, 'r') as f:
        test_lines = f.readlines()
    
    print(f"[推理] 开始对 {len(test_lines)} 条测试样本进行推理...")
    
    # 不使用参考音频，两者都直接TTS
    if not use_prompt:
        print(f"[{model_type}] 不使用参考音频，直接TTS模式")
    
    for idx, line in enumerate(tqdm(test_lines, desc=f"推理 ({model_type})")):
        parts = line.strip().split('||')
        if len(parts) != 2:
            continue
        
        wav_id = parts[0].strip()
        text = parts[1].strip()
        
        try:
            # 根据模型类型选择不同的推理方式
            if model_type == "zeroshot":
                # Zero-shot模型不使用参考音频（直接TTS）
                # 传入None而不是空字符串，VoxCPM.generate需要None来表示不使用参考
                audio = model.generate(
                    text=text,
                    prompt_wav_path=None,  # 不使用参考音频（None表示不使用）
                    prompt_text=None,      # 不使用参考文本（None表示不使用）
                    cfg_value=cfg_value,
                    inference_timesteps=inference_timesteps,
                    normalize=True,
                    denoise=False,
                )
                audio_np = audio if isinstance(audio, np.ndarray) else audio.cpu().numpy()
            else:
                # 微调模型使用VoxCPMModel接口，不使用参考音频
                # VoxCPMModel.generate接受空字符串表示不使用参考
                with torch.inference_mode():
                    audio = model.generate(
                        target_text=text,
                        prompt_text="",      # 不使用参考文本
                        prompt_wav_path="", # 不使用参考音频
                        max_len=600,
                        inference_timesteps=inference_timesteps,
                        cfg_value=cfg_value,
                    )
                if isinstance(audio, torch.Tensor):
                    if audio.dim() > 1:
                        audio = audio.squeeze(0)
                    audio_np = audio.cpu().numpy()
                else:
                    audio_np = audio
            
            # 保存音频
            output_path = output_dir / f"{wav_id}.wav"
            sf.write(str(output_path), audio_np, 16000)
            
        except Exception as e:
            print(f"[错误] 处理样本 {wav_id} 时出错: {e}")
            continue
    
    print(f"[推理] 完成！输出目录: {output_dir}")


def calculate_wer(meta_lst, output_dir, dataset_lst, eval_dir):
    """计算WER（可懂度）"""
    print("\n[评估] 计算WER（可懂度）...")
    cal_wer_script = Path(eval_dir) / "cal_wer.sh"
    
    cmd = [
        "bash", str(cal_wer_script),
        str(meta_lst),
        str(output_dir),
        str(dataset_lst)
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=eval_dir)
    
    if result.returncode != 0:
        print(f"[错误] WER计算失败: {result.stderr}")
        return None
    
    # 读取WER结果
    score_file = Path(output_dir) / "wav_res_ref_text.wer"
    if score_file.exists():
        with open(score_file, 'r') as f:
            lines = f.readlines()
        
        # 解析WER结果：最后一行包含总结 "WER: X.XXX%"
        for line in reversed(lines):
            line = line.strip()
            if line.startswith("WER:"):
                # 提取百分比数值
                wer_str = line.split("WER:")[-1].strip().rstrip('%')
                wer_score = float(wer_str)
                print(f"[WER] {wer_score:.3f}%")
                return wer_score
        
        # 如果没找到总结行，尝试从详细数据计算平均值
        wer_values = []
        for line in lines[1:]:  # 跳过表头
            if line.strip() and not line.startswith("WER:"):
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    try:
                        wer_values.append(float(parts[1]))
                    except ValueError:
                        continue
        
        if wer_values:
            wer_score = sum(wer_values) / len(wer_values) * 100  # 转换为百分比
            print(f"[WER] {wer_score:.3f}%")
            return wer_score
        else:
            print("[警告] 无法解析WER结果")
            return None
    else:
        print("[警告] 未找到WER结果文件")
        return None


def calculate_sim(meta_lst, output_dir, dataset_lst, eval_dir):
    """计算SIM（音色相似度）"""
    print("\n[评估] 计算SIM（音色相似度）...")
    cal_sim_script = Path(eval_dir) / "cal_sim.sh"
    
    cmd = [
        "bash", str(cal_sim_script),
        str(meta_lst),
        str(output_dir),
        str(dataset_lst)
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=eval_dir)
    
    if result.returncode != 0:
        print(f"[错误] SIM计算失败: {result.stderr}")
        return None
    
    # 读取SIM结果 - SIM脚本可能输出到不同的文件名
    # 首先尝试 wav_res_ref_text.sim
    score_file = Path(output_dir) / "wav_res_ref_text.sim"
    if not score_file.exists():
        # 如果不存在，尝试 .wer 后缀
        score_file = Path(output_dir) / "wav_res_ref_text.wer"
    
    if score_file.exists():
        with open(score_file, 'r') as f:
            lines = f.readlines()
        
        # 解析SIM结果：最后一行可能包含总结 "SIM: X.XXXX" 或 "Average: X.XXXX"
        for line in reversed(lines):
            line = line.strip()
            if line.startswith("SIM:") or line.startswith("Average:"):
                # 提取数值
                sim_str = line.split(":")[-1].strip()
                sim_score = float(sim_str)
                print(f"[SIM] {sim_score:.4f}")
                return sim_score
        
        # 如果没找到总结行，尝试从详细数据计算平均值
        sim_values = []
        for line in lines[1:]:  # 跳过表头
            if line.strip() and not line.startswith("SIM:") and not line.startswith("Average:"):
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    try:
                        sim_values.append(float(parts[1]))
                    except ValueError:
                        continue
        
        if sim_values:
            sim_score = sum(sim_values) / len(sim_values)
            print(f"[SIM] {sim_score:.4f}")
            return sim_score
        else:
            print("[警告] 无法解析SIM结果")
            return None
    else:
        print("[警告] 未找到SIM结果文件")
        return None


def main():
    parser = argparse.ArgumentParser(description="对比全参数微调和Zero-shot克隆效果")
    parser.add_argument("--test_txt", type=str, required=True,
                        help="测试集文本文件路径")
    parser.add_argument("--dataset_jsonl", type=str, required=True,
                        help="测试集jsonl文件路径（用于评估）")
    parser.add_argument("--prompt_jsonl", type=str, default=None,
                        help="训练集jsonl文件路径（用于Zero-shot参考音频）。"
                             "如果不指定，Zero-shot将使用测试集音频作为参考（不推荐）")
    parser.add_argument("--zeroshot_model_path", type=str, default="VoxCPM/ckpts",
                        help="Zero-shot模型路径")
    parser.add_argument("--finetune_config", type=str, required=True,
                        help="全参数微调配置文件路径")
    parser.add_argument("--finetune_ckpt", type=str, required=True,
                        help="全参数微调checkpoint目录（如 checkpoints/voxcpm_finetune/latest）")
    parser.add_argument("--output_base_dir", type=str, default="solution/task2/outputs",
                        help="输出基础目录")
    parser.add_argument("--eval_dir", type=str, default="eval",
                        help="评估脚本目录")
    parser.add_argument("--cfg_value", type=float, default=2.0,
                        help="CFG scale")
    parser.add_argument("--inference_timesteps", type=int, default=10,
                        help="推理步数")
    parser.add_argument("--skip_inference", action="store_true",
                        help="跳过推理步骤，仅进行评估")
    parser.add_argument("--finetune_no_prompt", action="store_true",
                        help="全参数微调模型不使用参考音频（默认False，即默认使用参考音频以公平对比）")
    
    args = parser.parse_args()
    
    # 设置路径
    base_dir = Path(__file__).parent.parent.parent
    test_txt = base_dir / args.test_txt
    dataset_jsonl = base_dir / args.dataset_jsonl
    prompt_jsonl = base_dir / args.prompt_jsonl if args.prompt_jsonl else None
    zeroshot_model_path = base_dir / args.zeroshot_model_path
    finetune_config = base_dir / args.finetune_config
    finetune_ckpt = base_dir / args.finetune_ckpt
    output_base_dir = base_dir / args.output_base_dir
    eval_dir = base_dir / args.eval_dir
    
    # 创建输出目录
    zeroshot_output_dir = output_base_dir / "zeroshot"
    finetune_output_dir = output_base_dir / "finetune"
    
    results = {}
    
    # 1. Zero-shot推理
    if not args.skip_inference:
        print("=" * 60)
        print("步骤1: Zero-shot克隆推理")
        print("=" * 60)
        
        print("[Zero-shot] 不使用参考音频，直接TTS模式")
        
        zeroshot_model = load_zeroshot_model(str(zeroshot_model_path))
        inference_test_set(
            zeroshot_model,
            str(test_txt),
            str(dataset_jsonl),
            zeroshot_output_dir,
            model_type="zeroshot",
            cfg_value=args.cfg_value,
            inference_timesteps=args.inference_timesteps,
            use_prompt=False,  # 不使用参考音频
            prompt_jsonl=None
        )
    
    # 2. 全参数微调推理
    if not args.skip_inference:
        print("\n" + "=" * 60)
        print("步骤2: 全参数微调模型推理")
        print("=" * 60)
        
        finetune_model = load_finetuned_model(str(finetune_config), str(finetune_ckpt))
        # 不使用参考音频，直接TTS模式
        print("[微调模型] 不使用参考音频（直接TTS模式）")
        
        inference_test_set(
            finetune_model,
            str(test_txt),
            str(dataset_jsonl),
            finetune_output_dir,
            model_type="finetune",
            cfg_value=args.cfg_value,
            inference_timesteps=args.inference_timesteps,
            use_prompt=False,  # 不使用参考音频
            prompt_jsonl=None
        )
    
    # 3. 评估指标
    print("\n" + "=" * 60)
    print("步骤3: 评估指标计算")
    print("=" * 60)
    
    # Zero-shot评估
    print("\n--- Zero-shot模型评估 ---")
    zeroshot_wer = calculate_wer(str(test_txt), str(zeroshot_output_dir), 
                                 str(dataset_jsonl), str(eval_dir))
    zeroshot_sim = calculate_sim(str(test_txt), str(zeroshot_output_dir), 
                                str(dataset_jsonl), str(eval_dir))
    
    results["zeroshot"] = {
        "WER": zeroshot_wer,
        "SIM": zeroshot_sim
    }
    
    # 全参数微调评估
    print("\n--- 全参数微调模型评估 ---")
    finetune_wer = calculate_wer(str(test_txt), str(finetune_output_dir), 
                                 str(dataset_jsonl), str(eval_dir))
    finetune_sim = calculate_sim(str(test_txt), str(finetune_output_dir), 
                                 str(dataset_jsonl), str(eval_dir))
    
    results["finetune"] = {
        "WER": finetune_wer,
        "SIM": finetune_sim
    }
    
    # 4. 输出对比结果
    print("\n" + "=" * 60)
    print("对比结果总结")
    print("=" * 60)
    print(f"\n{'指标':<20} {'Zero-shot':<20} {'全参数微调':<20} {'改进':<20}")
    print("-" * 80)
    
    if zeroshot_wer is not None and finetune_wer is not None:
        wer_improvement = zeroshot_wer - finetune_wer
        print(f"{'WER (可懂度) ↓':<20} {zeroshot_wer:<20.3f} {finetune_wer:<20.3f} {wer_improvement:+.3f}")
    
    if zeroshot_sim is not None and finetune_sim is not None:
        sim_improvement = finetune_sim - zeroshot_sim
        print(f"{'SIM (音色相似度) ↑':<20} {zeroshot_sim:<20.4f} {finetune_sim:<20.4f} {sim_improvement:+.4f}")
    
    print("\n注意：自然度评估需要主观评估或使用DNSMOS等客观指标")
    print("建议：")
    print("1. 人工听取样本，评估自然度（1-5分）")
    print("2. 或使用DNSMOS工具进行客观评估")
    
    # 保存结果到JSON
    results_file = output_base_dir / "comparison_results.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存到: {results_file}")


if __name__ == "__main__":
    main()

