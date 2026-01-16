#!/usr/bin/env python3
"""
推理参数敏感性测试脚本
测试CFG Value和Inference Timesteps对生成结果的影响
"""

import soundfile as sf
from voxcpm import VoxCPM
import argparse
import os
import json
from pathlib import Path
import time

# 测试不同的参数组合
PARAMETER_CONFIGS = {
    "cfg_value": [1.0, 1.5, 2.0, 2.5, 3.0],
    "inference_timesteps": [5, 10, 15, 20, 25]
}

# 测试文本
TEST_TEXTS = [
    "你好，很高兴认识你。",
    "今天天气真不错，我们一起去散步吧。",
]

# 测试说话人
TEST_SPEAKERS = [
    ("ganyu", "VO_ganyu"),
    ("diluc", "VO_diluc"),
]


def find_audio_sample(dataset_path, speaker_dir):
    """从数据集中找到第一个可用的音频样本"""
    speaker_path = Path(dataset_path) / "VO_freetalk" / speaker_dir
    if not speaker_path.exists():
        return None, None

    wav_files = list(speaker_path.glob("*.wav"))
    if not wav_files:
        return None, None

    return str(wav_files[0]), None


def main():
    parser = argparse.ArgumentParser(description="测试VoxCPM推理参数的敏感性")
    parser.add_argument("--model_path", type=str, required=True, help="VoxCPM模型路径")
    parser.add_argument("--dataset_path", type=str, required=True, help="数据集路径")
    parser.add_argument("--output_dir", type=str, default="outputs/parameter_test", help="输出目录")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("正在加载VoxCPM模型...")
    model = VoxCPM.from_pretrained(args.model_path, load_denoiser=False)
    print("模型加载完成！\n")

    results = {
        "parameter_configs": PARAMETER_CONFIGS,
        "results": {}
    }

    # 选择一个说话人进行测试
    speaker_name, speaker_dir = TEST_SPEAKERS[0]
    print(f"使用说话人: {speaker_name}")

    prompt_wav_path, prompt_text = find_audio_sample(args.dataset_path, speaker_dir)
    if prompt_wav_path is None:
        print(f"错误: 未找到 {speaker_name} 的音频样本")
        return

    print(f"参考音频: {prompt_wav_path}\n")

    # 测试1: CFG Value的影响 (固定inference_timesteps=10)
    print(f"{'='*60}")
    print("测试1: CFG Value的影响")
    print(f"{'='*60}\n")

    results["results"]["cfg_value_test"] = []
    fixed_timesteps = 10

    for cfg_value in PARAMETER_CONFIGS["cfg_value"]:
        print(f"测试 CFG Value = {cfg_value}")
        cfg_output_dir = os.path.join(args.output_dir, "cfg_test", f"cfg_{cfg_value}")
        os.makedirs(cfg_output_dir, exist_ok=True)

        cfg_results = {
            "cfg_value": cfg_value,
            "inference_timesteps": fixed_timesteps,
            "tests": []
        }

        for text_idx, text in enumerate(TEST_TEXTS):
            print(f"  文本 {text_idx + 1}: {text[:30]}...")
            try:
                start_time = time.time()
                wav = model.generate(
                    text=text,
                    prompt_wav_path=prompt_wav_path,
                    prompt_text=(prompt_text if prompt_text is not None else text),
                    cfg_value=cfg_value,
                    inference_timesteps=fixed_timesteps,
                    normalize=True,
                    denoise=False,
                    retry_badcase=True,
                    retry_badcase_max_times=3,
                    retry_badcase_ratio_threshold=6.0,
                )
                generation_time = time.time() - start_time

                output_path = os.path.join(cfg_output_dir, f"text_{text_idx + 1}.wav")
                sf.write(output_path, wav, 16000)

                cfg_results["tests"].append({
                    "text": text,
                    "output_path": output_path,
                    "generation_time": generation_time,
                    "audio_length": len(wav) / 16000,
                    "success": True
                })
                print(f"    ✓ 成功 (耗时: {generation_time:.2f}s)")

            except Exception as e:
                print(f"    ✗ 失败: {str(e)}")
                cfg_results["tests"].append({
                    "text": text,
                    "success": False,
                    "error": str(e)
                })

        results["results"]["cfg_value_test"].append(cfg_results)

    # 测试2: Inference Timesteps的影响 (固定cfg_value=2.0)
    print(f"\n{'='*60}")
    print("测试2: Inference Timesteps的影响")
    print(f"{'='*60}\n")

    results["results"]["timesteps_test"] = []
    fixed_cfg = 2.0

    for timesteps in PARAMETER_CONFIGS["inference_timesteps"]:
        print(f"测试 Inference Timesteps = {timesteps}")
        timesteps_output_dir = os.path.join(args.output_dir, "timesteps_test", f"timesteps_{timesteps}")
        os.makedirs(timesteps_output_dir, exist_ok=True)

        timesteps_results = {
            "cfg_value": fixed_cfg,
            "inference_timesteps": timesteps,
            "tests": []
        }

        for text_idx, text in enumerate(TEST_TEXTS):
            print(f"  文本 {text_idx + 1}: {text[:30]}...")
            try:
                start_time = time.time()
                wav = model.generate(
                    text=text,
                    prompt_wav_path=prompt_wav_path,
                    prompt_text=(prompt_text if prompt_text is not None else text),
                    cfg_value=fixed_cfg,
                    inference_timesteps=timesteps,
                    normalize=True,
                    denoise=False,
                    retry_badcase=True,
                    retry_badcase_max_times=3,
                    retry_badcase_ratio_threshold=6.0,
                )
                generation_time = time.time() - start_time

                output_path = os.path.join(timesteps_output_dir, f"text_{text_idx + 1}.wav")
                sf.write(output_path, wav, 16000)

                timesteps_results["tests"].append({
                    "text": text,
                    "output_path": output_path,
                    "generation_time": generation_time,
                    "audio_length": len(wav) / 16000,
                    "success": True
                })
                print(f"    ✓ 成功 (耗时: {generation_time:.2f}s)")

            except Exception as e:
                print(f"    ✗ 失败: {str(e)}")
                timesteps_results["tests"].append({
                    "text": text,
                    "success": False,
                    "error": str(e)
                })

        results["results"]["timesteps_test"].append(timesteps_results)

    # 保存结果
    results_path = os.path.join(args.output_dir, "parameter_test_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"测试完成！结果已保存到: {results_path}")
    print(f"{'='*60}")

    # 打印总结
    print("\n测试总结:")
    print("\nCFG Value测试:")
    for cfg_test in results["results"]["cfg_value_test"]:
        success = sum(1 for t in cfg_test["tests"] if t.get("success", False))
        avg_time = sum(t.get("generation_time", 0) for t in cfg_test["tests"] if t.get("success", False)) / max(success, 1)
        print(f"  CFG={cfg_test['cfg_value']}: {success}/{len(cfg_test['tests'])} 成功, 平均耗时: {avg_time:.2f}s")

    print("\nInference Timesteps测试:")
    for ts_test in results["results"]["timesteps_test"]:
        success = sum(1 for t in ts_test["tests"] if t.get("success", False))
        avg_time = sum(t.get("generation_time", 0) for t in ts_test["tests"] if t.get("success", False)) / max(success, 1)
        print(f"  Timesteps={ts_test['inference_timesteps']}: {success}/{len(ts_test['tests'])} 成功, 平均耗时: {avg_time:.2f}s")


if __name__ == "__main__":
    main()
