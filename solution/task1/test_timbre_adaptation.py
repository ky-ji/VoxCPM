#!/usr/bin/env python3
"""
音色类型适应性测试脚本
测试VoxCPM在不同音色类型上的表现
"""

import soundfile as sf
from voxcpm import VoxCPM
import argparse
import os
import json
from pathlib import Path
import time

# 定义不同音色类型的测试样本
TIMBRE_SAMPLES = {
    "男低音": [
        ("zhongli", "VO_zhongli"),
        ("diluc", "VO_diluc"),
        ("alhaitham", "VO_alhaitham"),
    ],
    "女高音": [
        ("ganyu", "VO_ganyu"),
        ("keqing", "VO_keqing"),
        ("ningguang", "VO_ningguang"),
    ],
    "童声": [
        ("qiqi", "VO_qiqi"),
        ("klee", "VO_klee"),
        ("nahida", "VO_nahida"),
    ],
    "少女音": [
        ("barbara", "VO_barbara"),
        ("noelle", "VO_noelle"),
        ("ayaka", "VO_ayaka"),
    ],
    "成熟女声": [
        ("lisa", "VO_lisa"),
        ("beidou", "VO_beidou"),
        ("yaeMiko", "VO_yaeMiko"),
    ],
    "特殊音色": [
        ("paimon", "VO_paimon"),  # 高音
        ("venti", "VO_venti"),    # 少年音
    ],
}

# 测试文本（不同长度和复杂度）
TEST_TEXTS = [
    "你好，很高兴认识你。",
    "今天天气真不错，我们一起去散步吧。",
    "在这个充满挑战的世界里，我们需要勇气和智慧来面对每一个困难。",
]


def find_audio_sample(dataset_path, speaker_dir):
    """从数据集中找到第一个可用的音频样本"""
    speaker_path = Path(dataset_path) / "VO_freetalk" / speaker_dir
    if not speaker_path.exists():
        return None, None

    wav_files = list(speaker_path.glob("*.wav"))
    if not wav_files:
        return None, None

    # 返回第一个音频文件
    return str(wav_files[0]), None  # 暂时不提取文本


def main():
    parser = argparse.ArgumentParser(description="测试VoxCPM在不同音色类型上的表现")
    parser.add_argument("--model_path", type=str, required=True, help="VoxCPM模型路径")
    parser.add_argument("--dataset_path", type=str, required=True, help="数据集路径")
    parser.add_argument("--output_dir", type=str, default="outputs/timbre_test", help="输出目录")
    parser.add_argument("--cfg_value", type=float, default=2.0, help="CFG值")
    parser.add_argument("--inference_timesteps", type=int, default=10, help="推理步数")
    args = parser.parse_args()

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载模型
    print("正在加载VoxCPM模型...")
    model = VoxCPM.from_pretrained(args.model_path, load_denoiser=False)
    print("模型加载完成！\n")

    # 存储测试结果
    results = {
        "config": {
            "cfg_value": args.cfg_value,
            "inference_timesteps": args.inference_timesteps,
        },
        "results": {}
    }

    # 遍历每种音色类型
    for timbre_type, speakers in TIMBRE_SAMPLES.items():
        print(f"\n{'='*60}")
        print(f"测试音色类型: {timbre_type}")
        print(f"{'='*60}")

        results["results"][timbre_type] = {}

        for speaker_name, speaker_dir in speakers:
            print(f"\n测试说话人: {speaker_name}")

            # 查找音频样本
            prompt_wav_path, prompt_text = find_audio_sample(args.dataset_path, speaker_dir)

            if prompt_wav_path is None:
                print(f"  ⚠️  未找到 {speaker_name} 的音频样本，跳过")
                continue

            print(f"  参考音频: {prompt_wav_path}")

            # 为该说话人创建输出目录
            speaker_output_dir = os.path.join(args.output_dir, timbre_type, speaker_name)
            os.makedirs(speaker_output_dir, exist_ok=True)

            results["results"][timbre_type][speaker_name] = {
                "prompt_wav": prompt_wav_path,
                "tests": []
            }

            # 测试不同文本
            for text_idx, text in enumerate(TEST_TEXTS):
                print(f"  测试文本 {text_idx + 1}: {text[:30]}...")

                try:
                    start_time = time.time()
                    # 如果只有参考音频而没有对应文本，将 prompt_text 设为当前目标文本，
                    # 以满足 model.generate 对 (prompt_wav_path, prompt_text) 要么都提供要么都为 None 的要求。
                    wav = model.generate(
                        text=text,
                        prompt_wav_path=prompt_wav_path,
                        prompt_text=(prompt_text if prompt_text is not None else text),
                        cfg_value=args.cfg_value,
                        inference_timesteps=args.inference_timesteps,
                        normalize=True,
                        denoise=False,
                        retry_badcase=True,
                        retry_badcase_max_times=3,
                        retry_badcase_ratio_threshold=6.0,
                    )
                    generation_time = time.time() - start_time

                    # 保存生成的音频
                    output_path = os.path.join(speaker_output_dir, f"test_{text_idx + 1}.wav")
                    sf.write(output_path, wav, 16000)

                    # 记录结果
                    test_result = {
                        "text": text,
                        "output_path": output_path,
                        "generation_time": generation_time,
                        "audio_length": len(wav) / 16000,
                        "success": True
                    }
                    results["results"][timbre_type][speaker_name]["tests"].append(test_result)

                    print(f"    ✓ 生成成功 (耗时: {generation_time:.2f}s, 音频长度: {len(wav)/16000:.2f}s)")

                except Exception as e:
                    print(f"    ✗ 生成失败: {str(e)}")
                    test_result = {
                        "text": text,
                        "success": False,
                        "error": str(e)
                    }
                    results["results"][timbre_type][speaker_name]["tests"].append(test_result)

    # 保存测试结果
    results_path = os.path.join(args.output_dir, "timbre_test_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"测试完成！结果已保存到: {results_path}")
    print(f"{'='*60}")

    # 打印总结
    print("\n测试总结:")
    for timbre_type, speakers in results["results"].items():
        total_tests = sum(len(s["tests"]) for s in speakers.values())
        success_tests = sum(sum(1 for t in s["tests"] if t.get("success", False)) for s in speakers.values())
        print(f"  {timbre_type}: {success_tests}/{total_tests} 成功")


if __name__ == "__main__":
    main()
