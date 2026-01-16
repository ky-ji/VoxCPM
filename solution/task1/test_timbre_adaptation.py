#!/usr/bin/env python3

import argparse
import json
import os
import time
from pathlib import Path

import soundfile as sf
from voxcpm import VoxCPM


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
        ("paimon", "VO_paimon"),
        ("venti", "VO_venti"),
    ],
}

TEST_TEXTS = [
    "你好，很高兴认识你。",
    "今天天气真不错，我们一起去散步吧。",
    "在这个充满挑战的世界里，我们需要勇气和智慧来面对每一个困难。",
]


def find_audio_sample(dataset_path: str, speaker_dir: str):
    speaker_path = Path(dataset_path) / "VO_freetalk" / speaker_dir
    wav_files = list(speaker_path.glob("*.wav")) if speaker_path.exists() else []
    if not wav_files:
        return None, None
    return str(wav_files[0]), None


def main():
    parser = argparse.ArgumentParser(description="音色类型适应性测试")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/timbre_test")
    parser.add_argument("--cfg_value", type=float, default=2.0)
    parser.add_argument("--inference_timesteps", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("加载模型...")
    model = VoxCPM.from_pretrained(args.model_path, load_denoiser=False)

    results = {"config": {"cfg_value": args.cfg_value, "inference_timesteps": args.inference_timesteps}, "results": {}}

    for timbre_type, speakers in TIMBRE_SAMPLES.items():
        results["results"][timbre_type] = {}
        for speaker_name, speaker_dir in speakers:
            prompt_wav_path, prompt_text = find_audio_sample(args.dataset_path, speaker_dir)
            if prompt_wav_path is None:
                continue

            speaker_out = Path(args.output_dir) / timbre_type / speaker_name
            speaker_out.mkdir(parents=True, exist_ok=True)

            speaker_results = {"prompt_wav": prompt_wav_path, "tests": []}
            for i, text in enumerate(TEST_TEXTS, 1):
                out_path = speaker_out / f"test_{i}.wav"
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
                    speaker_results["tests"].append(
                        {
                            "text": text,
                            "output_path": str(out_path),
                            "generation_time": dt,
                            "audio_length": float(len(wav) / 16000),
                            "success": True,
                        }
                    )
                except Exception as e:
                    speaker_results["tests"].append({"text": text, "success": False, "error": str(e)})
                    print(f"[失败] timbre={timbre_type} speaker={speaker_name} idx={i} err={e}")

            results["results"][timbre_type][speaker_name] = speaker_results

    results_path = Path(args.output_dir) / "timbre_test_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"输出: {results_path}")


if __name__ == "__main__":
    main()

