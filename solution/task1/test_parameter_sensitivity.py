#!/usr/bin/env python3

import argparse
import json
import os
import time
from pathlib import Path

import soundfile as sf
from voxcpm import VoxCPM


PARAMETER_CONFIGS = {
    "cfg_value": [1.0, 1.5, 2.0, 2.5, 3.0],
    "inference_timesteps": [5, 10, 15, 20, 25],
}

TEST_TEXTS = [
    "你好，很高兴认识你。",
    "今天天气真不错，我们一起去散步吧。",
]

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


def main():
    parser = argparse.ArgumentParser(description="推理参数敏感性测试")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/parameter_test")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("加载模型...")
    model = VoxCPM.from_pretrained(args.model_path, load_denoiser=False)

    results = {"parameter_configs": PARAMETER_CONFIGS, "results": {}}

    speaker_name, speaker_dir = TEST_SPEAKERS[0]
    prompt_wav_path, prompt_text = find_audio_sample(args.dataset_path, speaker_dir)
    if prompt_wav_path is None:
        raise FileNotFoundError(f"未找到参考音频: {speaker_dir}")

    results["results"]["cfg_value_test"] = []
    fixed_timesteps = 10
    for cfg_value in PARAMETER_CONFIGS["cfg_value"]:
        cfg_out = Path(args.output_dir) / "cfg_test" / f"cfg_{cfg_value}"
        cfg_out.mkdir(parents=True, exist_ok=True)

        cfg_item = {"cfg_value": cfg_value, "inference_timesteps": fixed_timesteps, "tests": []}
        for i, text in enumerate(TEST_TEXTS, 1):
            out_path = cfg_out / f"text_{i}.wav"
            try:
                t0 = time.time()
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
                dt = time.time() - t0
                sf.write(str(out_path), wav, 16000)
                cfg_item["tests"].append(
                    {
                        "text": text,
                        "output_path": str(out_path),
                        "generation_time": dt,
                        "audio_length": float(len(wav) / 16000),
                        "success": True,
                    }
                )
            except Exception as e:
                cfg_item["tests"].append({"text": text, "success": False, "error": str(e)})
                print(f"[失败] cfg={cfg_value} idx={i} err={e}")
        results["results"]["cfg_value_test"].append(cfg_item)

    results["results"]["timesteps_test"] = []
    fixed_cfg = 2.0
    for timesteps in PARAMETER_CONFIGS["inference_timesteps"]:
        ts_out = Path(args.output_dir) / "timesteps_test" / f"timesteps_{timesteps}"
        ts_out.mkdir(parents=True, exist_ok=True)

        ts_item = {"cfg_value": fixed_cfg, "inference_timesteps": timesteps, "tests": []}
        for i, text in enumerate(TEST_TEXTS, 1):
            out_path = ts_out / f"text_{i}.wav"
            try:
                t0 = time.time()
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
                dt = time.time() - t0
                sf.write(str(out_path), wav, 16000)
                ts_item["tests"].append(
                    {
                        "text": text,
                        "output_path": str(out_path),
                        "generation_time": dt,
                        "audio_length": float(len(wav) / 16000),
                        "success": True,
                    }
                )
            except Exception as e:
                ts_item["tests"].append({"text": text, "success": False, "error": str(e)})
                print(f"[失败] timesteps={timesteps} idx={i} err={e}")
        results["results"]["timesteps_test"].append(ts_item)

    results_path = Path(args.output_dir) / "parameter_test_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"输出: {results_path}")


if __name__ == "__main__":
    main()

