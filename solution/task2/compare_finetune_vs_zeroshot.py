#!/usr/bin/env python3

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

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "VoxCPM" / "src"))

from voxcpm import VoxCPM
from voxcpm.model import VoxCPMModel
from voxcpm.training.config import load_yaml_config


def load_finetuned_model(config_path, ckpt_dir):
    config_path = Path(config_path)
    cfg = load_yaml_config(str(config_path))
    pretrained_path = cfg["pretrained_path"]
    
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
    print(f"[加载Zero-shot模型] 模型路径: {model_path}")
    model = VoxCPM.from_pretrained(model_path, load_denoiser=False)
    return model


def inference_test_set(model, test_txt, output_dir, model_type="zeroshot", cfg_value=2.0, inference_timesteps=10):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(test_txt, 'r') as f:
        test_lines = f.readlines()
    
    print(f"[推理] {model_type} 共 {len(test_lines)} 条")
    
    for line in tqdm(test_lines, desc=f"推理 ({model_type})"):
        parts = line.strip().split('||')
        if len(parts) != 2:
            continue
        
        wav_id = parts[0].strip()
        text = parts[1].strip()
        
        try:
            if model_type == "zeroshot":
                audio = model.generate(
                    text=text,
                    prompt_wav_path=None,
                    prompt_text=None,
                    cfg_value=cfg_value,
                    inference_timesteps=inference_timesteps,
                    normalize=True,
                    denoise=False,
                )
                audio_np = audio if isinstance(audio, np.ndarray) else audio.cpu().numpy()
            else:
                with torch.inference_mode():
                    audio = model.generate(
                        target_text=text,
                        prompt_text="",
                        prompt_wav_path="",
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
            
            output_path = output_dir / f"{wav_id}.wav"
            sf.write(str(output_path), audio_np, 16000)
            
        except Exception as e:
            print(f"处理样本失败: {wav_id} err={e}")
            continue
    
    print(f"[推理] 输出: {output_dir}")


def calculate_wer(meta_lst, output_dir, dataset_lst, eval_dir):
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
        print(f"WER 计算失败: {result.stderr}")
        return None
    
    score_file = Path(output_dir) / "wav_res_ref_text.wer"
    if score_file.exists():
        with open(score_file, 'r') as f:
            lines = f.readlines()
        
        for line in reversed(lines):
            line = line.strip()
            if line.startswith("WER:"):
                wer_str = line.split("WER:")[-1].strip().rstrip('%')
                wer_score = float(wer_str)
                print(f"[WER] {wer_score:.3f}%")
                return wer_score
        
        wer_values = []
        for line in lines[1:]:
            if line.strip() and not line.startswith("WER:"):
                parts = line.strip().split('\t')
                if len(parts) >= 3:
                    try:
                        wer_values.append(float(parts[1]))
                    except ValueError:
                        continue
        
        if wer_values:
            wer_score = sum(wer_values) / len(wer_values) * 100
            print(f"[WER] {wer_score:.3f}%")
            return wer_score
        else:
            print("无法解析 WER 结果")
            return None
    else:
        print("未找到 WER 结果文件")
        return None


def calculate_sim(meta_lst, output_dir, dataset_lst, eval_dir):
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
        print(f"SIM 计算失败: {result.stderr}")
        return None
    
    score_file = Path(output_dir) / "wav_res_ref_text.sim"
    if not score_file.exists():
        score_file = Path(output_dir) / "wav_res_ref_text.wer"
    
    if score_file.exists():
        with open(score_file, 'r') as f:
            lines = f.readlines()
        
        for line in reversed(lines):
            line = line.strip()
            if line.startswith("SIM:") or line.startswith("Average:"):
                sim_str = line.split(":")[-1].strip()
                sim_score = float(sim_str)
                print(f"[SIM] {sim_score:.4f}")
                return sim_score
        
        sim_values = []
        for line in lines[1:]:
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
            print("无法解析 SIM 结果")
            return None
    else:
        print("未找到 SIM 结果文件")
        return None


def main():
    parser = argparse.ArgumentParser(description="对比全参数微调与 Zero-shot 的推理与评估")
    parser.add_argument("--test_txt", type=str, required=True, help="测试集文本文件路径")
    parser.add_argument("--dataset_jsonl", type=str, required=True, help="测试集jsonl文件路径（用于评估）")
    parser.add_argument("--zeroshot_model_path", type=str, default="VoxCPM/ckpts", help="Zero-shot模型路径")
    parser.add_argument("--finetune_config", type=str, required=True, help="全参数微调配置文件路径")
    parser.add_argument("--finetune_ckpt", type=str, required=True, help="全参数微调checkpoint目录")
    parser.add_argument("--output_base_dir", type=str, default="solution/task2/outputs", help="输出基础目录")
    parser.add_argument("--eval_dir", type=str, default="eval", help="评估脚本目录")
    parser.add_argument("--cfg_value", type=float, default=2.0, help="CFG scale")
    parser.add_argument("--inference_timesteps", type=int, default=10, help="推理步数")
    parser.add_argument("--skip_inference", action="store_true", help="跳过推理步骤，仅进行评估")
    
    args = parser.parse_args()
    
    base_dir = Path(__file__).parent.parent.parent
    test_txt = base_dir / args.test_txt
    dataset_jsonl = base_dir / args.dataset_jsonl
    zeroshot_model_path = base_dir / args.zeroshot_model_path
    finetune_config = base_dir / args.finetune_config
    finetune_ckpt = base_dir / args.finetune_ckpt
    output_base_dir = base_dir / args.output_base_dir
    eval_dir = base_dir / args.eval_dir
    
    zeroshot_output_dir = output_base_dir / "zeroshot"
    finetune_output_dir = output_base_dir / "finetune"
    
    results = {}
    
    if not args.skip_inference:
        zeroshot_model = load_zeroshot_model(str(zeroshot_model_path))
        inference_test_set(
            zeroshot_model,
            str(test_txt),
            zeroshot_output_dir,
            model_type="zeroshot",
            cfg_value=args.cfg_value,
            inference_timesteps=args.inference_timesteps,
        )
    
    if not args.skip_inference:
        finetune_model = load_finetuned_model(str(finetune_config), str(finetune_ckpt))
        inference_test_set(
            finetune_model,
            str(test_txt),
            finetune_output_dir,
            model_type="finetune",
            cfg_value=args.cfg_value,
            inference_timesteps=args.inference_timesteps,
        )
    
    print("[评估] Zero-shot")
    zeroshot_wer = calculate_wer(str(test_txt), str(zeroshot_output_dir), 
                                 str(dataset_jsonl), str(eval_dir))
    zeroshot_sim = calculate_sim(str(test_txt), str(zeroshot_output_dir), 
                                str(dataset_jsonl), str(eval_dir))
    
    results["zeroshot"] = {
        "WER": zeroshot_wer,
        "SIM": zeroshot_sim
    }
    
    print("[评估] Finetune")
    finetune_wer = calculate_wer(str(test_txt), str(finetune_output_dir), 
                                 str(dataset_jsonl), str(eval_dir))
    finetune_sim = calculate_sim(str(test_txt), str(finetune_output_dir), 
                                 str(dataset_jsonl), str(eval_dir))
    
    results["finetune"] = {
        "WER": finetune_wer,
        "SIM": finetune_sim
    }
    
    print(f"\n{'指标':<20} {'Zero-shot':<20} {'全参数微调':<20} {'改进':<20}")
    print("-" * 80)
    
    if zeroshot_wer is not None and finetune_wer is not None:
        wer_improvement = zeroshot_wer - finetune_wer
        print(f"{'WER (可懂度) ↓':<20} {zeroshot_wer:<20.3f} {finetune_wer:<20.3f} {wer_improvement:+.3f}")
    
    if zeroshot_sim is not None and finetune_sim is not None:
        sim_improvement = finetune_sim - zeroshot_sim
        print(f"{'SIM (音色相似度) ↑':<20} {zeroshot_sim:<20.4f} {finetune_sim:<20.4f} {sim_improvement:+.4f}")
    
    results_file = output_base_dir / "comparison_results.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[输出] {results_file}")


if __name__ == "__main__":
    main()
