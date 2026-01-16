#!/usr/bin/env python3

import os
import sys
import json
import subprocess
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import yaml

PROJECT_ROOT = Path(__file__).parent.parent.parent
VOXCPM_DIR = PROJECT_ROOT / "VoxCPM"
EVAL_DIR = PROJECT_ROOT / "eval"
SOLUTION_DIR = PROJECT_ROOT / "solution" / "task3"

sys.path.insert(0, str(VOXCPM_DIR))

PYTHON = sys.executable

EXPERIMENT_CONFIG = {
    "module_impact": {
        "name": "模块影响",
        "experiments": [
            {"enable_lm": True, "enable_dit": False, "name": "只LM"},
            {"enable_lm": False, "enable_dit": True, "name": "只DiT"},
            {"enable_lm": True, "enable_dit": True, "name": "LM+DiT"},
        ]
    },
    "rank_alpha": {
        "name": "Rank和Alpha",
        "experiments": [
            {"r": 8, "alpha": 8, "scaling": 1.0, "name": "r8_a8"},
            {"r": 8, "alpha": 16, "scaling": 2.0, "name": "r8_a16"},
            {"r": 16, "alpha": 16, "scaling": 1.0, "name": "r16_a16"},
            {"r": 16, "alpha": 32, "scaling": 2.0, "name": "r16_a32"},
            {"r": 32, "alpha": 32, "scaling": 1.0, "name": "r32_a32"},
            {"r": 32, "alpha": 64, "scaling": 2.0, "name": "r32_a64"},
            {"r": 64, "alpha": 64, "scaling": 1.0, "name": "r64_a64"},
        ]
    },
    "learning_rate": {
        "name": "学习率",
        "experiments": [
            {"learning_rate": 5e-5, "name": "lr5e-5"},
            {"learning_rate": 1e-4, "name": "lr1e-4"},
            {"learning_rate": 2e-4, "name": "lr2e-4"},
            {"learning_rate": 5e-4, "name": "lr5e-4"},
        ]
    }
}

BASE_CONFIG = {
    "pretrained_path": "ckpts",
    "train_manifest": "datasets/metadatas/single_speaker_train_datas.jsonl",
    "val_manifest": None,
    "sample_rate": 16000,
    "batch_size": 8,
    "grad_accum_steps": 1,
    "num_workers": 2,
    "num_iters": 1600,
    "log_interval": 50,
    "valid_interval": 200,
    "save_interval": 200,
    "learning_rate": 1e-4,
    "weight_decay": 0.01,
    "warmup_steps": 10,
    "max_steps": 1600,
    "max_batch_tokens": 8192,
    "save_path": "checkpoints/voxcpm_finetune",
    "tensorboard": "logs/voxcpm_finetune",
    "lambdas": {"loss/diff": 1.0, "loss/stop": 1.0},
    "lora": {
        "enable_lm": True,
        "enable_dit": True,
        "enable_proj": False,
        "r": 32,
        "alpha": 16,
        "dropout": 0.0,
        "target_modules_lm": ["q_proj", "v_proj", "k_proj", "o_proj"],
        "target_modules_dit": ["q_proj", "v_proj", "k_proj", "o_proj"],
        "target_proj_modules": ["enc_to_lm_proj", "lm_to_dit_proj", "res_to_dit_proj"]
    }
}

TEST_CONFIG = {
    "test_txt": "datasets/metadatas/single_speaker_test_datas.txt",
    "test_jsonl": "datasets/metadatas/single_speaker_test_datas.jsonl",
}


def create_config_file(config_dict: Dict, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)


def train_model(config_path: Path, save_path: Path, num_gpus: int = 4):
    print(f"\n[训练] 开始训练，配置文件: {config_path}")
    print(f"[训练] 保存路径: {save_path}")
    
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join([str(i) for i in range(num_gpus)])
    env["TOKENIZERS_PARALLELISM"] = "false"
    
    if num_gpus > 1:
        wrapper_script = SOLUTION_DIR / "train_lora_wrapper.sh"
        cmd = [
            "bash",
            str(wrapper_script),
            str(config_path),
            str(num_gpus),
        ]
    else:
        cmd = [
            PYTHON,
            "scripts/train_voxcpm_finetune.py",
            "--config_path", str(config_path),
        ]
    
    log_dir = VOXCPM_DIR / str(save_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "train.log"
    with open(log_path, "w", encoding="utf-8") as f:
        result = subprocess.run(
            cmd,
            cwd=VOXCPM_DIR,
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
    
    if result.returncode != 0:
        print(f"训练失败，日志: {log_path}")
        try:
            with open(log_path, 'r', encoding='utf-8') as log_f:
                log_lines = log_f.readlines()
                if log_lines:
                    print("最后10行日志:")
                    for line in log_lines[-10:]:
                        print(f"  {line.rstrip()}")
        except:
            pass
        return False
    
    print(f"[训练] 完成！")
    return True


def run_inference_lora(
    lora_ckpt_dir: Path,
    config_path: Path,
    output_dir: Path,
    test_txt: Path
):
    print(f"\n[推理] LoRA checkpoint: {lora_ckpt_dir}")
    print(f"[推理] 配置: {config_path}")
    print(f"[推理] 输出目录: {output_dir}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    cmd = [
        PYTHON,
        "inference_lora.py",
        "--lora_ckpt", str(lora_ckpt_dir),
        "--lora_config_path", str(config_path),
        "--text_file", str(test_txt),
        "--output_dir", str(output_dir),
        "--cfg_value", "2.0",
        "--inference_timesteps", "10",
    ]
    
    log_path = output_dir / "inference.log"
    with open(log_path, "w", encoding="utf-8") as f:
        result = subprocess.run(
            cmd,
            cwd=VOXCPM_DIR,
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
        )
    
    if result.returncode != 0:
        print(f"推理失败，日志: {log_path}")
        return False
    
    print(f"[推理] 完成！")
    return True


def evaluate_wer_sim(output_dir: Path, test_txt: Path, test_jsonl: Path):
    print(f"\n[评估] 输出目录: {output_dir}")
    
    env = os.environ.copy()
    env["PYTHON"] = PYTHON
    
    wer_script = EVAL_DIR / "cal_wer.sh"
    cmd_wer = [
        "bash", str(wer_script),
        str(test_txt),
        str(output_dir),
        str(test_jsonl),
    ]
    
    wer_result = subprocess.run(
        cmd_wer,
        cwd=EVAL_DIR,
        capture_output=True,
        text=True,
        env=env,
    )
    
    wer_value = None
    wer_score_file = output_dir / "wav_res_ref_text.wer"
    if wer_score_file.exists():
        with open(wer_score_file, 'r', encoding='utf-8') as f:
            content = f.read()
            for line in content.split('\n'):
                if line.startswith('WER:'):
                    try:
                        wer_str = line.split('WER:')[-1].strip().rstrip('%')
                        wer_value = float(wer_str)
                        break
                    except:
                        pass
    
    if wer_value is None:
        for line in wer_result.stdout.split('\n'):
            if 'WER:' in line:
                try:
                    wer_str = line.split('WER:')[-1].strip().rstrip('%')
                    wer_value = float(wer_str)
                    break
                except:
                    pass
    
    sim_script = EVAL_DIR / "cal_sim.sh"
    cmd_sim = [
        "bash", str(sim_script),
        str(test_txt),
        str(output_dir),
        str(test_jsonl),
    ]
    
    sim_result = subprocess.run(
        cmd_sim,
        cwd=EVAL_DIR,
        capture_output=True,
        text=True,
        env=env,
    )
    
    sim_value = None
    sim_var = None
    sim_score_file = output_dir / "wav_res_ref_text.wer"
    if sim_score_file.exists():
        with open(sim_score_file, 'r', encoding='utf-8') as f:
            content = f.read()
            for line in content.split('\n'):
                if 'ASV:' in line and 'ASV-var' not in line:
                    try:
                        asv_str = line.split('ASV:')[-1].strip().split()[0]
                        sim_value = float(asv_str)
                    except (ValueError, IndexError):
                        continue
                elif 'ASV-var:' in line:
                    try:
                        var_str = line.split('ASV-var:')[-1].strip().split()[0]
                        sim_var = float(var_str)
                    except (ValueError, IndexError):
                        continue
    
    return {
        "wer": wer_value,
        "sim": sim_value,
        "sim_var": sim_var,
        "wer_output": wer_result.stdout,
        "sim_output": sim_result.stdout,
    }


def run_single_experiment(
    exp_type: str,
    exp_config: Dict,
    exp_name: str,
    base_output_dir: Path,
    num_gpus: int = 4,
    skip_training: bool = False
) -> Dict:
    print(f"\n实验: {exp_type}/{exp_name}")
    
    exp_output_dir = base_output_dir / exp_type / exp_name
    config_dir = exp_output_dir / "configs"
    checkpoint_dir = VOXCPM_DIR / f"checkpoints/lora_exp_{exp_type}_{exp_name}"
    config_path = config_dir / "config.yaml"
    
    config = BASE_CONFIG.copy()
    config["save_path"] = str(checkpoint_dir)
    config["tensorboard"] = str(checkpoint_dir / "logs")
    
    if exp_type == "module_impact":
        config["lora"]["enable_lm"] = exp_config["enable_lm"]
        config["lora"]["enable_dit"] = exp_config["enable_dit"]
    elif exp_type == "rank_alpha":
        config["lora"]["r"] = exp_config["r"]
        config["lora"]["alpha"] = exp_config["alpha"]
    elif exp_type == "learning_rate":
        config["learning_rate"] = exp_config["learning_rate"]
    
    create_config_file(config, config_path)
    
    if not skip_training:
        if not train_model(config_path, checkpoint_dir, num_gpus):
            return {"error": "训练失败"}
    
    checkpoint_steps = sorted([
        int(d.name.replace("step_", ""))
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.startswith("step_")
    ], reverse=True)
    
    if not checkpoint_steps:
        return {"error": "未找到checkpoint"}
    
    latest_step = checkpoint_steps[0]
    latest_ckpt = checkpoint_dir / f"step_{latest_step:08d}"
    
    output_dir = exp_output_dir / "outputs"
    test_txt = VOXCPM_DIR / TEST_CONFIG["test_txt"]
    
    if not run_inference_lora(latest_ckpt, config_path, output_dir, test_txt):
        return {"error": "推理失败"}
    
    test_jsonl = VOXCPM_DIR / TEST_CONFIG["test_jsonl"]
    eval_results = evaluate_wer_sim(output_dir, test_txt, test_jsonl)
    
    result = {
        "exp_type": exp_type,
        "exp_name": exp_name,
        "exp_config": exp_config,
        "checkpoint_step": latest_step,
        "metrics": {
            "wer": eval_results["wer"],
            "sim": eval_results["sim"],
            "sim_var": eval_results["sim_var"],
        },
        "config_path": str(config_path),
        "checkpoint_path": str(latest_ckpt),
        "output_dir": str(output_dir),
    }
    
    result_path = exp_output_dir / "result.json"
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    print(f"\n[结果] WER: {eval_results['wer']:.3f}%")
    print(f"[结果] SIM: {eval_results['sim']:.3f}")
    if eval_results['sim_var']:
        print(f"[结果] SIM-var: {eval_results['sim_var']:.3f}")
    
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_type", type=str, choices=["module_impact", "rank_alpha", "learning_rate", "all"],
                       default="all", help="实验类型")
    parser.add_argument("--exp_name", type=str, default=None, help="特定实验名称（用于单独运行）")
    parser.add_argument("--num_gpus", type=int, default=4, help="GPU数量")
    parser.add_argument("--skip_training", action="store_true", help="跳过训练，只进行推理和评估")
    parser.add_argument("--output_dir", type=str, default=None, help="输出目录")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir) if args.output_dir else SOLUTION_DIR / "lora_experiments"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    
    exp_types = [args.exp_type] if args.exp_type != "all" else list(EXPERIMENT_CONFIG.keys())
    
    for exp_type in exp_types:
        exp_configs = EXPERIMENT_CONFIG[exp_type]
        experiments = exp_configs["experiments"]
        
        if args.exp_name:
            experiments = [e for e in experiments if e["name"] == args.exp_name]
            if not experiments:
                print(f"未找到实验: {args.exp_name}")
                continue
        
        for exp_config in experiments:
            try:
                result = run_single_experiment(
                    exp_type,
                    exp_config,
                    exp_config["name"],
                    output_dir,
                    args.num_gpus,
                    args.skip_training
                )
                if "error" not in result:
                    all_results.append(result)
            except Exception as e:
                print(f"实验失败: {exp_config['name']} err={e}")
                import traceback
                traceback.print_exc()
    
    summary_path = output_dir / "summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print(f"输出: {summary_path}")


if __name__ == "__main__":
    main()
