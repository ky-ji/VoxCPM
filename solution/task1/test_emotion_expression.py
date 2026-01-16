#!/usr/bin/env python3
"""
情感表达能力测试脚本
测试VoxCPM在不同情感表达上的合成效果
"""

import soundfile as sf
from voxcpm import VoxCPM
import argparse
import os
import json
from pathlib import Path
import time

# 定义不同情感的测试文本
EMOTION_TESTS = {
    "悲伤": [
        "我真的很难过，失去了最重要的东西。",
        "为什么会这样，我的心好痛。",
        "眼泪止不住地流下来，我感到无比悲伤。",
    ],
    "愤怒": [
        "这太过分了！我绝对不能容忍！",
        "你怎么能这样做！我非常生气！",
        "够了！我受够了这一切！",
    ],
    "喜悦": [
        "太好了！我终于成功了！真是太开心了！",
        "哈哈，这真是个好消息！我高兴极了！",
        "今天是我最快乐的一天！",
    ],
    "平静": [
        "让我们冷静下来，好好想想该怎么办。",
        "一切都会好起来的，不要着急。",
        "保持平和的心态，慢慢来就好。",
    ],
}

# 选择一些适合测试情感的说话人
EMOTION_SPEAKERS = [
    ("hutao", "VO_hutao"),      # 胡桃 - 活泼
    ("ganyu", "VO_ganyu"),      # 甘雨 - 温柔
    ("diluc", "VO_diluc"),      # 迪卢克 - 严肃
    ("barbara", "VO_barbara"),  # 芭芭拉 - 开朗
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
    parser = argparse.ArgumentParser(description="测试VoxCPM在不同情感表达上的表现")
    parser.add_argument("--model_path", type=str, required=True, help="VoxCPM模型路径")
    parser.add_argument("--dataset_path", type=str, required=True, help="数据集路径")
    parser.add_argument("--output_dir", type=str, default="outputs/emotion_test", help="输出目录")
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
    for speaker_name, speaker_dir in EMOTION_SPEAKERS:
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
            "emotions": {}
        }

        # 遍历每种情感
        for emotion, texts in EMOTION_TESTS.items():
            print(f"\n  测试情感: {emotion}")
            emotion_output_dir = os.path.join(args.output_dir, speaker_name, emotion)
            os.makedirs(emotion_output_dir, exist_ok=True)

            results["results"][speaker_name]["emotions"][emotion] = []

            for text_idx, text in enumerate(texts):
                print(f"    文本 {text_idx + 1}: {text[:30]}...")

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

                    output_path = os.path.join(emotion_output_dir, f"text_{text_idx + 1}.wav")
                    sf.write(output_path, wav, 16000)

                    test_result = {
                        "text": text,
                        "output_path": output_path,
                        "generation_time": generation_time,
                        "audio_length": len(wav) / 16000,
                        "success": True
                    }
                    results["results"][speaker_name]["emotions"][emotion].append(test_result)
                    print(f"      ✓ 成功 (耗时: {generation_time:.2f}s)")

                except Exception as e:
                    print(f"      ✗ 失败: {str(e)}")
                    test_result = {
                        "text": text,
                        "success": False,
                        "error": str(e)
                    }
                    results["results"][speaker_name]["emotions"][emotion].append(test_result)

    # 保存结果
    results_path = os.path.join(args.output_dir, "emotion_test_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"测试完成！结果已保存到: {results_path}")
    print(f"{'='*60}")

    # 打印总结
    print("\n测试总结:")
    for speaker, data in results["results"].items():
        for emotion, tests in data["emotions"].items():
            success = sum(1 for t in tests if t.get("success", False))
            print(f"  {speaker} - {emotion}: {success}/{len(tests)} 成功")


if __name__ == "__main__":
    main()
