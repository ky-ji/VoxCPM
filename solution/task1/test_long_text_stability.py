#!/usr/bin/env python3

import argparse
import json
import os
import time
from pathlib import Path

import soundfile as sf
from voxcpm import VoxCPM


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

TEST_SPEAKERS = [
    ("ganyu", "VO_ganyu"),
    ("diluc", "VO_diluc"),
]


def find_audio_sample(dataset_path: str, speaker_dir: str):
    speaker_path = Path(dataset_path) / "VO_freetalk" / speaker_dir
    wav_files = list(speaker_path.glob("*.wav")) if speaker_path.exists() else []
    if not wav_files:
        return None, None
    return str(wav_files[0]), None


def analyze_audio(wav, text: str):
    audio_length = float(len(wav) / 16000)
    text_length = max(len(text), 1)
    ratio = audio_length / (text_length / 10)
    issues = []
    if ratio > 6.0:
        issues.append("重复或停顿过长")
    elif ratio < 0.5:
        issues.append("漏读或语速过快")
    return issues, float(ratio), audio_length


def main():
    parser = argparse.ArgumentParser(description="长文本生成稳定性测试")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/long_text_test")
    parser.add_argument("--cfg_value", type=float, default=2.0)
    parser.add_argument("--inference_timesteps", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("加载模型...")
    model = VoxCPM.from_pretrained(args.model_path, load_denoiser=False)

    results = {"config": {"cfg_value": args.cfg_value, "inference_timesteps": args.inference_timesteps}, "results": {}}

    for speaker_name, speaker_dir in TEST_SPEAKERS:
        prompt_wav_path, prompt_text = find_audio_sample(args.dataset_path, speaker_dir)
        if prompt_wav_path is None:
            print(f"[跳过] speaker={speaker_name} 未找到参考音频")
            continue

        results["results"][speaker_name] = {"prompt_wav": prompt_wav_path, "text_tests": {}}

        for text_type, text in LONG_TEXT_TESTS.items():
            out_dir = Path(args.output_dir) / speaker_name / text_type
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / "output.wav"

            try:
                t0 = time.time()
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
                dt = time.time() - t0
                sf.write(str(out_path), wav, 16000)

                issues, ratio, audio_length = analyze_audio(wav, text)
                results["results"][speaker_name]["text_tests"][text_type] = {
                    "text": text,
                    "text_length": len(text),
                    "output_path": str(out_path),
                    "generation_time": dt,
                    "audio_length": audio_length,
                    "length_ratio": ratio,
                    "issues": issues,
                    "success": True,
                }
            except Exception as e:
                results["results"][speaker_name]["text_tests"][text_type] = {
                    "text": text,
                    "text_length": len(text),
                    "success": False,
                    "error": str(e),
                }
                print(f"[失败] speaker={speaker_name} text_type={text_type} err={e}")

    results_path = Path(args.output_dir) / "long_text_test_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"输出: {results_path}")


if __name__ == "__main__":
    main()

