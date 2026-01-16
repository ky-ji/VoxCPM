#!/usr/bin/env python3

import argparse
import json
import os
import time
from pathlib import Path

import soundfile as sf
from voxcpm import VoxCPM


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

EMOTION_SPEAKERS = [
    ("hutao", "VO_hutao"),
    ("ganyu", "VO_ganyu"),
    ("diluc", "VO_diluc"),
    ("barbara", "VO_barbara"),
]


def find_audio_sample(dataset_path: str, speaker_dir: str):
    speaker_path = Path(dataset_path) / "VO_freetalk" / speaker_dir
    wav_files = list(speaker_path.glob("*.wav")) if speaker_path.exists() else []
    if not wav_files:
        return None, None
    return str(wav_files[0]), None


def main():
    parser = argparse.ArgumentParser(description="情感表达能力测试")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/emotion_test")
    parser.add_argument("--cfg_value", type=float, default=2.0)
    parser.add_argument("--inference_timesteps", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("加载模型...")
    model = VoxCPM.from_pretrained(args.model_path, load_denoiser=False)

    results = {"config": {"cfg_value": args.cfg_value, "inference_timesteps": args.inference_timesteps}, "results": {}}

    for speaker_name, speaker_dir in EMOTION_SPEAKERS:
        prompt_wav_path, prompt_text = find_audio_sample(args.dataset_path, speaker_dir)
        if prompt_wav_path is None:
            print(f"[跳过] speaker={speaker_name} 未找到参考音频")
            continue

        speaker_out = Path(args.output_dir) / speaker_name
        speaker_out.mkdir(parents=True, exist_ok=True)

        results["results"][speaker_name] = {"prompt_wav": prompt_wav_path, "emotions": {}}
        for emotion, texts in EMOTION_TESTS.items():
            emotion_out = speaker_out / emotion
            emotion_out.mkdir(parents=True, exist_ok=True)

            emotion_results = []
            for i, text in enumerate(texts, 1):
                out_path = emotion_out / f"text_{i}.wav"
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
                    emotion_results.append(
                        {
                            "text": text,
                            "output_path": str(out_path),
                            "generation_time": dt,
                            "audio_length": float(len(wav) / 16000),
                            "success": True,
                        }
                    )
                except Exception as e:
                    emotion_results.append({"text": text, "success": False, "error": str(e)})
                    print(f"[失败] speaker={speaker_name} emotion={emotion} idx={i} err={e}")

            results["results"][speaker_name]["emotions"][emotion] = emotion_results

    results_path = Path(args.output_dir) / "emotion_test_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"输出: {results_path}")


if __name__ == "__main__":
    main()

