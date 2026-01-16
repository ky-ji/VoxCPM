#!/usr/bin/env python3
"""
超参数影响分析自动化实验脚本
测试 Learning Rate, Batch Size, 训练数据量, 训练步数 对模型效果的影响
"""

import os
import sys
import json
import subprocess
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import yaml
import random

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent.parent.parent
VOXCPM_DIR = PROJECT_ROOT / "VoxCPM"
EVAL_DIR = PROJECT_ROOT / "eval"
SOLUTION_DIR = PROJECT_ROOT / "solution" / "task2"

sys.path.insert(0, str(VOXCPM_DIR))

# 实验配置
EXPERIMENT_CONFIG = {
    "learning_rate": {
        "values": [1e-5, 5e-5, 1e-4, 5e-4],
        "default": 1e-4,
        "name": "Learning Rate"
    },
    "batch_size": {
        "values": [4, 8, 16],
        "default": 8,
        "name": "Batch Size"
    },
    "data_ratio": {
        "values": [0.25, 0.5, 1.0],
        "default": 1.0,
        "name": "训练数据量"
    },
    "num_iters": {
        "values": [500, 1000, 2000],
        "default": 1000,
        "name": "训练步数"
    }
}

# 基础配置
BASE_CONFIG = {
    "pretrained_path": "ckpts",
    "train_manifest": "datasets/metadatas/single_speaker_train_datas.jsonl",
    "val_manifest": None,
    "sample_rate": 16000,
    # 关键超参数默认值（保证在只扫描单个超参数时，其它项也有值）
    "batch_size": 8,
    "num_iters": 1000,
    "learning_rate": 1e-4,
    "grad_accum_steps": 1,
    "num_workers": 2,
    "log_interval": 50,
    "valid_interval": 100,
    "save_interval": 100,
    "weight_decay": 0.01,
    "warmup_steps": 10,
    "max_batch_tokens": 0,
    "lambdas": {"loss/diff": 1.0, "loss/stop": 1.0}
}

# 测试集配置
TEST_CONFIG = {
    "test_txt": "datasets/metadatas/single_speaker_test_datas.txt",
    "test_jsonl": "datasets/metadatas/single_speaker_test_datas.jsonl",
    "prompt_wav": "datasets/VO_EQ/VO_yaeMiko/vo_EQPM002_5_yaeMiko_06.wav",
    "prompt_text": "我们可以陪着蕈兽尽情玩耍，休息的时候，就来享受须弥的特色美食吧。"
}


def create_subset_manifest(original_manifest: Path, output_manifest: Path, ratio: float, seed: int = 42):
    """创建训练数据的子集（按比例采样）"""
    if ratio >= 1.0:
        shutil.copy(original_manifest, output_manifest)
        return
    
    random.seed(seed)
    lines = []
    with open(original_manifest, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    num_samples = int(len(lines) * ratio)
    selected_lines = random.sample(lines, num_samples)
    
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(output_manifest, 'w', encoding='utf-8') as f:
        f.writelines(selected_lines)
    
    print(f"[数据子集] 从 {len(lines)} 条样本中选择 {num_samples} 条 ({ratio*100:.1f}%)")


def create_config_file(config_dict: Dict, output_path: Path):
    """创建YAML配置文件"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)


def train_model(config_path: Path, save_path: Path, num_gpus: int = 1):
    """训练模型"""
    print(f"\n[训练] 开始训练，配置文件: {config_path}")
    print(f"[训练] 保存路径: {save_path}")
    
    if num_gpus > 1:
        cmd = [
            "torchrun",
            f"--nproc_per_node={num_gpus}",
            "scripts/train_voxcpm_finetune.py",
            "--config_path", str(config_path)
        ]
    else:
        cmd = [
            "python3",
            "scripts/train_voxcpm_finetune.py",
            "--config_path", str(config_path)
        ]
    
    # 避免 capture_output 将大量 stdout/stderr 累积到内存（训练脚本会打印大量参数名）
    log_dir = VOXCPM_DIR / str(save_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "subprocess.log"
    with open(log_path, "w", encoding="utf-8") as f:
        result = subprocess.run(
            cmd,
            cwd=VOXCPM_DIR,
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True,
        )
    
    if result.returncode != 0:
        print(f"[错误] 训练失败，详见日志: {log_path}")
        return False
    
    print(f"[训练] 完成！")
    return True


def prepare_checkpoint_for_inference(checkpoint_dir: Path, output_ckpt_dir: Path):
    """准备用于推理的checkpoint"""
    generator_path = checkpoint_dir / "generator.pth"
    if not generator_path.exists():
        print(f"[警告] Checkpoint不存在: {generator_path}")
        return False

    # VoxCPM.from_pretrained 需要完整的推理目录（包含 audiovae.pth / assets / tokenizer 等）。
    # 这里以 VoxCPM/new_ckpts 作为模板，*只补齐必要文件*（避免重复拷贝 3GB 的基座权重）。
    template_dir = VOXCPM_DIR / "new_ckpts"
    if not template_dir.exists():
        print(f"[错误] 推理模板目录不存在: {template_dir}")
        return False

    output_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1) 补齐必需文件（缺啥补啥，不覆盖已有文件）
    required_files = [
        "audiovae.pth",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ]
    for fname in required_files:
        src = template_dir / fname
        dst = output_ckpt_dir / fname
        if src.exists() and not dst.exists():
            shutil.copy(src, dst)

    # 2) 补齐 assets/（如果不存在）
    assets_src = template_dir / "assets"
    assets_dst = output_ckpt_dir / "assets"
    if assets_src.is_dir() and not assets_dst.exists():
        shutil.copytree(assets_src, assets_dst)

    # 覆盖权重：generator.pth -> pytorch_model.bin
    shutil.copy(generator_path, output_ckpt_dir / "pytorch_model.bin")

    print(f"[Checkpoint] 已准备: {output_ckpt_dir}")
    return True


def run_inference(model_path: Path, output_dir: Path, test_txt: Path, prompt_wav: Optional[Path] = None, prompt_text: Optional[str] = None):
    """运行推理
    
    Args:
        model_path: 模型路径
        output_dir: 输出目录
        test_txt: 测试文本文件
        prompt_wav: 参考音频路径（可选，微调模型不需要）
        prompt_text: 参考文本（可选，微调模型不需要）
    """
    print(f"\n[推理] 开始推理，模型: {model_path}")
    print(f"[推理] 输出目录: {output_dir}")
    
    output_dir.mkdir(parents=True, exist_ok=True)

    # 如果输出已齐全（避免重复推理卡住）
    try:
        expected_ids = []
        with open(test_txt, "r", encoding="utf-8") as f:
            for line in f:
                if "||" not in line:
                    continue
                wav_id = line.strip().split("||", 1)[0].strip()
                if wav_id:
                    expected_ids.append(wav_id)
        if expected_ids:
            existing = {p.stem for p in output_dir.glob("*.wav")}
            missing = [i for i in expected_ids if i not in existing]
            if len(missing) == 0:
                print(f"[推理] 检测到 outputs 已包含全部 {len(expected_ids)} 条 wav，跳过推理。")
                return True
    except Exception:
        # 任何异常都不影响正常推理
        pass
    
    cmd = [
        "python3",
        "inference.py",
        "--model_path", str(model_path),
        "--text_file", str(test_txt),
        "--output_dir", str(output_dir),
        "--cfg_value", "2.0",
        "--inference_timesteps", "10"
    ]
    
    # 微调后的模型不需要prompt（直接TTS模式）
    # 如果提供了prompt参数，则添加（用于zero-shot模式）
    if prompt_wav is not None and prompt_text is not None:
        cmd.extend(["--prompt_wav_path", str(prompt_wav)])
        cmd.extend(["--prompt_text", prompt_text])
    
    result = subprocess.run(
        cmd,
        cwd=VOXCPM_DIR,
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        print(f"[错误] 推理失败: {result.stderr}")
        print(f"[调试] 命令: {' '.join(cmd)}")
        return False
    
    print(f"[推理] 完成！")
    return True


def calculate_wer(test_txt: Path, output_dir: Path, test_jsonl: Path) -> Optional[float]:
    """计算WER"""
    print(f"\n[评估] 计算WER...")
    
    cal_wer_script = EVAL_DIR / "cal_wer.sh"
    
    cmd = [
        "bash", str(cal_wer_script),
        str(test_txt),
        str(output_dir),
        str(test_jsonl)
    ]
    
    result = subprocess.run(
        cmd,
        cwd=EVAL_DIR,
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        print(f"[错误] WER计算失败: {result.stderr}")
        return None
    
    # 读取WER结果
    score_file = output_dir / "wav_res_ref_text.wer"
    if score_file.exists():
        with open(score_file, 'r') as f:
            lines = f.readlines()
        
        # 解析最后一行 "WER: X.XXX%"
        for line in reversed(lines):
            line = line.strip()
            if line.startswith("WER:"):
                wer_str = line.split("WER:")[-1].strip().rstrip('%')
                try:
                    wer_score = float(wer_str)
                    print(f"[WER] {wer_score:.3f}%")
                    return wer_score
                except ValueError:
                    continue
    
    print("[警告] 无法解析WER结果")
    return None


def calculate_sim(test_txt: Path, output_dir: Path, test_jsonl: Path) -> Optional[Tuple[float, float]]:
    """计算SIM（返回ASV和方差）"""
    print(f"\n[评估] 计算SIM...")
    
    cal_sim_script = EVAL_DIR / "cal_sim.sh"
    
    cmd = [
        "bash", str(cal_sim_script),
        str(test_txt),
        str(output_dir),
        str(test_jsonl)
    ]
    
    result = subprocess.run(
        cmd,
        cwd=EVAL_DIR,
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        print(f"[错误] SIM计算失败: {result.stderr}")
        return None
    
    # 读取SIM结果
    score_file = output_dir / "wav_res_ref_text.wer"  # SIM脚本也写入这个文件
    if score_file.exists():
        with open(score_file, 'r') as f:
            content = f.read()
        
        # 解析 "ASV: X.XXX" 和 "ASV-var: X.XXX"
        asv_score = None
        asv_var = None
        
        for line in content.split('\n'):
            if 'ASV:' in line and 'ASV-var' not in line:
                try:
                    asv_str = line.split('ASV:')[-1].strip().split()[0]
                    asv_score = float(asv_str)
                except (ValueError, IndexError):
                    continue
            elif 'ASV-var:' in line:
                try:
                    var_str = line.split('ASV-var:')[-1].strip().split()[0]
                    asv_var = float(var_str)
                except (ValueError, IndexError):
                    continue
        
        if asv_score is not None:
            asv_var_str = f"{asv_var:.4f}" if asv_var is not None else "N/A"
            print(f"[SIM] ASV: {asv_score:.4f}, ASV-var: {asv_var_str}")
            return (asv_score, asv_var)
    
    print("[警告] 无法解析SIM结果")
    return None


def run_single_experiment(
    param_name: str,
    param_value: any,
    experiment_id: str,
    base_output_dir: Path,
    num_gpus: int = 1,
    skip_training: bool = False
) -> Dict:
    """运行单个超参数实验"""
    print(f"\n{'='*60}")
    print(f"实验: {param_name} = {param_value}")
    print(f"实验ID: {experiment_id}")
    print(f"{'='*60}")
    
    # 创建实验目录
    exp_dir = base_output_dir / experiment_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    # 准备配置
    config = BASE_CONFIG.copy()
    
    # 设置超参数（data_ratio通过创建子集manifest处理，不直接设置）
    if param_name != "data_ratio":
        config[param_name] = param_value
    
    # 处理训练数据量
    train_manifest = VOXCPM_DIR / BASE_CONFIG["train_manifest"]
    if param_name == "data_ratio" and param_value < 1.0:
        subset_manifest = exp_dir / "train_subset.jsonl"
        create_subset_manifest(train_manifest, subset_manifest, param_value)
        # 这里用绝对路径（subset_manifest 不在 VoxCPM/ 目录下，relative_to 会失败）
        config["train_manifest"] = str(subset_manifest)
    else:
        config["train_manifest"] = BASE_CONFIG["train_manifest"]
    
    # 对于data_ratio参数，需要从config中移除，因为训练脚本不接受这个参数
    if param_name == "data_ratio":
        # data_ratio已经通过创建子集manifest处理了，不需要在config中
        pass
    
    # 设置保存路径
    config["save_path"] = f"checkpoints/hyperparam_exp/{experiment_id}"
    config["tensorboard"] = f"logs/hyperparam_exp/{experiment_id}"

    # 为了在合理时间内完成“训练数据量”对比：固定更短训练步数（各比例保持一致）
    if param_name == "data_ratio":
        config["num_iters"] = 200

    config["max_steps"] = config["num_iters"]
    
    # 创建配置文件
    config_path = exp_dir / "config.yaml"
    create_config_file(config, config_path)
    
    # 训练模型
    checkpoint_dir = None
    if not skip_training:
        success = train_model(config_path, Path(config["save_path"]), num_gpus)
        if not success:
            return {
                "experiment_id": experiment_id,
                "param_name": param_name,
                "param_value": param_value,
                "status": "training_failed",
                "wer": None,
                "sim": None,
                "sim_var": None
            }
        
        # 找到最新的checkpoint（优先 step_xxxxxxx，其次 latest）
        save_path = VOXCPM_DIR / config["save_path"]
        checkpoint_steps = [d for d in save_path.iterdir() if d.is_dir() and d.name.startswith("step_")]
        checkpoint_steps = sorted(
            checkpoint_steps,
            key=lambda p: int(p.name.split("_")[1]) if p.name.split("_")[1].isdigit() else -1,
        )
        if checkpoint_steps:
            checkpoint_dir = checkpoint_steps[-1]
        elif (save_path / "latest").is_dir():
            checkpoint_dir = save_path / "latest"
        else:
            print("[错误] 未找到checkpoint目录（step_* 或 latest）")
            return {
                "experiment_id": experiment_id,
                "param_name": param_name,
                "param_value": param_value,
                "status": "no_checkpoint",
                "wer": None,
                "sim": None,
                "sim_var": None
            }
    else:
        # 如果跳过训练，尝试使用已有的checkpoint
        save_path = VOXCPM_DIR / config["save_path"]
        # 目录不存在时，直接走补训逻辑
        if not save_path.exists():
            checkpoint_steps = []
        else:
            checkpoint_steps = [d for d in save_path.iterdir() if d.is_dir() and d.name.startswith("step_")]
        checkpoint_steps = sorted(
            checkpoint_steps,
            key=lambda p: int(p.name.split("_")[1]) if p.name.split("_")[1].isdigit() else -1,
        )
        if checkpoint_steps:
            checkpoint_dir = checkpoint_steps[-1]
        elif (save_path / "latest").is_dir():
            checkpoint_dir = save_path / "latest"
        else:
            # 为了让批量评测不中断：若缺 checkpoint，则自动补训该配置
            print("[WARN] skip_training=True 但未找到 checkpoint，开始补训该配置...")
            success = train_model(config_path, Path(config["save_path"]), num_gpus)
            if not success:
                return {
                    "experiment_id": experiment_id,
                    "param_name": param_name,
                    "param_value": param_value,
                    "status": "training_failed",
                    "wer": None,
                    "sim": None,
                    "sim_var": None
                }
            checkpoint_steps = [d for d in save_path.iterdir() if d.is_dir() and d.name.startswith("step_")]
            checkpoint_steps = sorted(
                checkpoint_steps,
                key=lambda p: int(p.name.split("_")[1]) if p.name.split("_")[1].isdigit() else -1,
            )
            if checkpoint_steps:
                checkpoint_dir = checkpoint_steps[-1]
            elif (save_path / "latest").is_dir():
                checkpoint_dir = save_path / "latest"
            else:
                return {
                    "experiment_id": experiment_id,
                    "param_name": param_name,
                    "param_value": param_value,
                    "status": "no_checkpoint",
                    "wer": None,
                    "sim": None,
                    "sim_var": None
                }
    
    # 准备推理checkpoint
    inference_ckpt_dir = exp_dir / "inference_ckpt"
    if not prepare_checkpoint_for_inference(checkpoint_dir, inference_ckpt_dir):
        return {
            "experiment_id": experiment_id,
            "param_name": param_name,
            "param_value": param_value,
            "status": "checkpoint_prep_failed",
            "wer": None,
            "sim": None,
            "sim_var": None
        }
    
    # 运行推理（微调模型不需要prompt，直接TTS模式）
    output_dir = exp_dir / "outputs"
    test_txt = VOXCPM_DIR / TEST_CONFIG["test_txt"]
    
    # 微调后的模型不需要prompt参数（直接TTS）
    if not run_inference(inference_ckpt_dir, output_dir, test_txt, prompt_wav=None, prompt_text=None):
        return {
            "experiment_id": experiment_id,
            "param_name": param_name,
            "param_value": param_value,
            "status": "inference_failed",
            "wer": None,
            "sim": None,
            "sim_var": None
        }
    
    # 评估
    test_jsonl = VOXCPM_DIR / TEST_CONFIG["test_jsonl"]
    wer = calculate_wer(test_txt, output_dir, test_jsonl)
    sim_result = calculate_sim(test_txt, output_dir, test_jsonl)
    
    sim = None
    sim_var = None
    if sim_result:
        sim, sim_var = sim_result
    
    return {
        "experiment_id": experiment_id,
        "param_name": param_name,
        "param_value": param_value,
        "status": "success",
        "wer": wer,
        "sim": sim,
        "sim_var": sim_var
    }


def run_hyperparameter_experiments(
    param_to_test: str,
    base_output_dir: Path,
    num_gpus: int = 1,
    skip_training: bool = False
):
    """运行超参数实验"""
    if param_to_test not in EXPERIMENT_CONFIG:
        print(f"[错误] 未知的超参数: {param_to_test}")
        print(f"可用参数: {list(EXPERIMENT_CONFIG.keys())}")
        return
    
    config = EXPERIMENT_CONFIG[param_to_test]
    param_name = config["name"]
    
    results = []
    
    for value in config["values"]:
        # 生成实验ID
        if param_to_test == "learning_rate":
            exp_id = f"lr_{value:.0e}".replace("e-0", "e-").replace("e+0", "e+")
        elif param_to_test == "batch_size":
            exp_id = f"bs_{value}"
        elif param_to_test == "data_ratio":
            exp_id = f"data_{int(value*100)}pct"
        elif param_to_test == "num_iters":
            exp_id = f"steps_{value}"
        else:
            exp_id = f"{param_to_test}_{value}"
        
        result = run_single_experiment(
            param_to_test,
            value,
            exp_id,
            base_output_dir,
            num_gpus,
            skip_training
        )
        results.append(result)
    
    # 保存结果
    results_file = base_output_dir / f"{param_to_test}_results.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print(f"实验结果汇总: {param_name}")
    print(f"{'='*60}")
    print(f"{'参数值':<20} {'WER (%)':<15} {'SIM (ASV)':<15} {'状态':<15}")
    print("-" * 65)
    
    for r in results:
        param_val = r["param_value"]
        wer_str = f"{r['wer']:.3f}" if r['wer'] is not None else "N/A"
        sim_str = f"{r['sim']:.4f}" if r['sim'] is not None else "N/A"
        print(f"{str(param_val):<20} {wer_str:<15} {sim_str:<15} {r['status']:<15}")
    
    print(f"\n结果已保存到: {results_file}")
    
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="超参数影响分析实验")
    parser.add_argument("--param", type=str, required=True,
                       choices=list(EXPERIMENT_CONFIG.keys()),
                       help="要测试的超参数")
    parser.add_argument("--output_dir", type=str,
                       default=str(SOLUTION_DIR / "hyperparam_experiments"),
                       help="输出目录")
    parser.add_argument("--num_gpus", type=int, default=1,
                       help="使用的GPU数量")
    parser.add_argument("--skip_training", action="store_true",
                       help="跳过训练，只进行推理和评估（使用已有checkpoint）")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    run_hyperparameter_experiments(
        args.param,
        output_dir,
        args.num_gpus,
        args.skip_training
    )


if __name__ == "__main__":
    main()
