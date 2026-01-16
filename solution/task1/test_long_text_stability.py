#!/usr/bin/env python3
"""
长文本生成稳定性测试脚本
测试VoxCPM在生成长文本时的稳定性
"""

import soundfile as sf
from voxcpm import VoxCPM
import argparse
import os
import json
from pathlib import Path
import time

# 不同长度的测试文本
LONG_TEXT_TESTS = {
    "短文本": "你好，很高兴认识你。",
    "中等文本": "今天天气真不错，我们一起去散步吧。在这个充满挑战的世界里，我们需要勇气和智慧来面对每一个困难。",
    "长文本": """
在这个充满挑战的世界里，我们需要勇气和智慧来面对每一个困难。
无论遇到什么样的挫折，我们都不应该放弃希望。
因为只有坚持不懈，才能最终实现我们的梦想。
让我们携手共进，共同创造一个更加美好的未来。
    """.strip(),
    "超长文本": """
在漫长的人生旅途中，我们会遇到各种各样的人和事。
有些经历让我们成长，有些挫折让我们变得更加坚强。
无论面对什么样的困难，我们都应该保持积极乐观的心态。
因为只有这样，我们才能在逆境中找到前进的方向。
生活就像一本书，每一页都记录着我们的故事。
有欢笑，有泪水，有成功，也有失败。
但正是这些经历，塑造了独一无二的我们。
让我们珍惜每一个当下，用心感受生活的美好。
    """.strip(),
}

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


def analyze_audio_issues(wav, text):
    """分析音频可能存在的问题"""
    issues = []
    audio_length = len(wav) / 16000
    text_length = len(text)

    # 检查音频长度与文本长度的比例
    ratio = audio_length / (text_length / 10)  # 假设平均每10个字符1秒

    if ratio > 6.0:
        issues.append("可能存在重复或停顿过长")
    elif ratio < 0.5:
        issues.append("可能存在漏读或语速过快")

    return issues, ratio


def main():
    parser = argparse.ArgumentParser(description="测试VoxCPM长文本生成的稳定性")
    parser.add_argument("--model_path", type=str, required=True, help="VoxCPM模型路径")
    parser.add_argument("--dataset_path", type=str, required=True, help="数据集路径")
    parser.add_argument("--output_dir", type=str, default="outputs/long_text_test", help="输出目录")
    parser.add_argument("--cfg_value", type=float, default=2.0, help="CFG值")
    parser.add_argument("--inference_timesteps", type=int, default=10, help="推理步数")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("正在加载VoxCPM模型...")
    model = VoxCPM.from_pretrained(args.model_path, load_denoiser=False)
    print("模型加载完成！\n")

    results = {
        "config": {
            "cfg_value": args.cfg_value,
            "inference_timesteps": args.inference_timesteps,
        },
        "results": {}
    }

    # 遍历每个说话人
    for speaker_name, speaker_dir in TEST_SPEAKERS:
        print(f"\n{'='*60}")
        print(f"测试说话人: {speaker_name}")
        print(f"{'='*60}")

        prompt_wav_path, prompt_text = find_audio_sample(args.dataset_path, speaker_dir)
        if prompt_wav_path is None:
            print(f"  ⚠️  未找到 {speaker_name} 的音频样本，跳过")
            continue

        print(f"  参考音频: {prompt_wav_path}")
        results["results"][speaker_name] = {
            "prompt_wav": prompt_wav_path,
            "text_tests": {}
        }

        # 遍历不同长度的文本
        for text_type, text in LONG_TEXT_TESTS.items():
            print(f"\n  测试文本类型: {text_type} (长度: {len(text)} 字符)")
            text_output_dir = os.path.join(args.output_dir, speaker_name, text_type)
            os.makedirs(text_output_dir, exist_ok=True)

            try:
                start_time = time.time()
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

                # 分析音频问题
                issues, ratio = analyze_audio_issues(wav, text)

                output_path = os.path.join(text_output_dir, "output.wav")
                sf.write(output_path, wav, 16000)

                test_result = {
                    "text": text,
                    "text_length": len(text),
                    "output_path": output_path,
                    "generation_time": generation_time,
                    "audio_length": len(wav) / 16000,
                    "length_ratio": ratio,
                    "issues": issues,
                    "success": True
                }
                results["results"][speaker_name]["text_tests"][text_type] = test_result

                print(f"    ✓ 成功 (耗时: {generation_time:.2f}s, 音频: {len(wav)/16000:.2f}s)")
                if issues:
                    print(f"    ⚠️  检测到问题: {', '.join(issues)}")
                print(f"    长度比例: {ratio:.2f}")

            except Exception as e:
                print(f"    ✗ 失败: {str(e)}")
                test_result = {
                    "text": text,
                    "text_length": len(text),
                    "success": False,
                    "error": str(e)
                }
                results["results"][speaker_name]["text_tests"][text_type] = test_result

    # 保存结果
    results_path = os.path.join(args.output_dir, "long_text_test_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"测试完成！结果已保存到: {results_path}")
    print(f"{'='*60}")

    # 打印总结
    print("\n测试总结:")
    for speaker, data in results["results"].items():
        print(f"\n{speaker}:")
        for text_type, test in data["text_tests"].items():
            if test.get("success", False):
                status = "✓ 成功"
                if test.get("issues"):
                    status += f" (问题: {', '.join(test['issues'])})"
            else:
                status = "✗ 失败"
            print(f"  {text_type}: {status}")


if __name__ == "__main__":
    main()
