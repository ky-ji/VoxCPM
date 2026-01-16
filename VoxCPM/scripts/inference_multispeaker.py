#!/usr/bin/env python3

import sys
from pathlib import Path

script_dir = Path(__file__).parent
src_dir = script_dir.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import argparse
import json
import os

import torch
import torchaudio

from voxcpm.model.voxcpm_multispeaker import VoxCPMMultiSpeakerModel, MultiSpeakerConfig


def load_speaker_mapping(mapping_path: str):
    with open(mapping_path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Multi-Speaker VoxCPM Inference")
    parser.add_argument("--pretrained_path", type=str, required=True, help="预训练模型路径")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="多说话人 checkpoint 路径")
    parser.add_argument("--text", type=str, required=True, help="要合成的文本")
    parser.add_argument("--speaker", type=str, required=True, help="说话人名称或ID")
    parser.add_argument("--output", type=str, default="output.wav", help="输出音频路径")
    parser.add_argument("--prompt_wav", type=str, default="", help="可选的提示音频路径")
    parser.add_argument("--prompt_text", type=str, default="", help="可选的提示文本")
    parser.add_argument("--cfg_value", type=float, default=2.0, help="CFG 值")
    parser.add_argument("--inference_timesteps", type=int, default=10, help="扩散步数")
    
    args = parser.parse_args()
    
    mapping_path = os.path.join(os.path.dirname(args.checkpoint_path), "speaker_mapping.json")
    if not os.path.exists(mapping_path):
        mapping_path = os.path.join(args.checkpoint_path, "..", "speaker_mapping.json")
    
    speaker_to_id = {}
    max_speaker_id = -1
    if os.path.exists(mapping_path):
        speaker_to_id = load_speaker_mapping(mapping_path)
        max_speaker_id = max(speaker_to_id.values()) if speaker_to_id else -1
        required_num_speakers = max_speaker_id + 1
        print(f"Loaded {len(speaker_to_id)} speakers from mapping, max ID: {max_speaker_id}, required num_speakers: {required_num_speakers}")
    
    config_path = os.path.join(args.checkpoint_path, "multispeaker_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            ms_config_dict = json.load(f)
        multispeaker_config = MultiSpeakerConfig(**ms_config_dict)
    else:
        multispeaker_config = MultiSpeakerConfig()
    
    if max_speaker_id >= 0:
        if multispeaker_config.num_speakers < required_num_speakers:
            print(f"Warning: Model config num_speakers ({multispeaker_config.num_speakers}) < required ({required_num_speakers}), updating to {required_num_speakers}")
            multispeaker_config.num_speakers = required_num_speakers
        elif multispeaker_config.num_speakers > required_num_speakers:
            print(f"Info: Model config num_speakers ({multispeaker_config.num_speakers}) > required ({required_num_speakers}), using config value")
    
    if not speaker_to_id:
        print("Error: No speaker mapping found! Please ensure speaker_mapping.json exists.")
        sys.exit(1)
    
    if args.speaker in speaker_to_id:
        speaker_id = speaker_to_id[args.speaker]
    elif args.speaker.isdigit():
        found = False
        for name, sid in speaker_to_id.items():
            if sid == int(args.speaker):
                print(f"Info: Found speaker ID {args.speaker} corresponds to '{name}'")
                speaker_id = sid
                found = True
                break
        if not found:
            print(f"Error: Speaker ID '{args.speaker}' not found in mapping!")
            print(f"Available speaker IDs: {sorted(set(speaker_to_id.values()))[:20]}...")
            sys.exit(1)
    else:
        print(f"Error: Speaker '{args.speaker}' not found in mapping!")
        print(f"Available speakers: {list(speaker_to_id.keys())[:20]}...")
        sys.exit(1)
    
    print(f"Using speaker ID: {speaker_id}")
    
    ckpt_file = os.path.join(args.checkpoint_path, "generator.pth")
    if os.path.exists(ckpt_file):
        print(f"Checking checkpoint embedding size from {ckpt_file}")
        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("state_dict", ckpt)
        speaker_embed_key = "speaker_module.speaker_embedding.weight"
        if speaker_embed_key in state_dict:
            actual_num_speakers = state_dict[speaker_embed_key].shape[0]
            print(f"Found speaker embedding table in checkpoint with size: {actual_num_speakers}")
            if actual_num_speakers != multispeaker_config.num_speakers:
                print(f"Info: Checkpoint embedding size ({actual_num_speakers}) != config num_speakers ({multispeaker_config.num_speakers})")
                print(f"Updating config num_speakers to match checkpoint: {actual_num_speakers}")
                multispeaker_config.num_speakers = actual_num_speakers
    
    print("Loading model...")
    model = VoxCPMMultiSpeakerModel.from_local(
        args.pretrained_path,
        multispeaker_config=multispeaker_config,
        optimize=False,
        training=False,
    )
    
    if os.path.exists(ckpt_file):
        print(f"Loading checkpoint from {ckpt_file}")
        ret = model.load_state_dict(state_dict, strict=False)
        if len(ret.missing_keys) > 0 or len(ret.unexpected_keys) > 0:
            print(f"Warning: load_state_dict had missing={len(ret.missing_keys)} unexpected={len(ret.unexpected_keys)}")
            print("  sample missing:", ret.missing_keys[:20])
            print("  sample unexpected:", ret.unexpected_keys[:20])
    
    model = model.to(model.device).eval().optimize(disable=False)
    
    num_speakers = model.multispeaker_config.num_speakers
    if speaker_id >= num_speakers:
        print(f"Warning: Speaker ID {speaker_id} exceeds model's num_speakers ({num_speakers}), clamping to {num_speakers - 1}")
        speaker_id = num_speakers - 1
    elif speaker_id < 0:
        print(f"Warning: Speaker ID {speaker_id} is negative, using 0")
        speaker_id = 0
    
    print(f"Generating speech for: {args.text}")
    audio = model.generate_multispeaker(
        target_text=args.text,
        speaker_id=speaker_id,
        prompt_text=args.prompt_text,
        prompt_wav_path=args.prompt_wav,
        cfg_value=args.cfg_value,
        inference_timesteps=args.inference_timesteps,
    )
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(output_path), audio, 16000)
    print(f"Audio saved to: {output_path}")


def batch_inference():
    parser = argparse.ArgumentParser(description="Batch Multi-Speaker VoxCPM Inference")
    parser.add_argument("--pretrained_path", type=str, required=True)
    parser.add_argument("--checkpoint_path", type=str, required=True)
    parser.add_argument("--test_manifest", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="outputs/multispeaker")
    
    args = parser.parse_args()
    
    mapping_path = os.path.join(os.path.dirname(args.checkpoint_path), "speaker_mapping.json")
    speaker_to_id = {}
    max_speaker_id = -1
    if os.path.exists(mapping_path):
        speaker_to_id = load_speaker_mapping(mapping_path)
        max_speaker_id = max(speaker_to_id.values()) if speaker_to_id else -1
        required_num_speakers = max_speaker_id + 1
        print(f"Loaded {len(speaker_to_id)} speakers from mapping, max ID: {max_speaker_id}, required num_speakers: {required_num_speakers}")
    
    config_path = os.path.join(args.checkpoint_path, "multispeaker_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            ms_config_dict = json.load(f)
        multispeaker_config = MultiSpeakerConfig(**ms_config_dict)
    else:
        multispeaker_config = MultiSpeakerConfig()
    
    if max_speaker_id >= 0:
        if multispeaker_config.num_speakers < required_num_speakers:
            print(f"Warning: Model config num_speakers ({multispeaker_config.num_speakers}) < required ({required_num_speakers}), updating to {required_num_speakers}")
            multispeaker_config.num_speakers = required_num_speakers
        elif multispeaker_config.num_speakers > required_num_speakers:
            print(f"Info: Model config num_speakers ({multispeaker_config.num_speakers}) > required ({required_num_speakers}), using config value")
    
    ckpt_file = os.path.join(args.checkpoint_path, "generator.pth")
    state_dict = None
    if os.path.exists(ckpt_file):
        print(f"Checking checkpoint embedding size from {ckpt_file}")
        ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
        state_dict = ckpt.get("state_dict", ckpt)
        speaker_embed_key = "speaker_module.speaker_embedding.weight"
        if speaker_embed_key in state_dict:
            actual_num_speakers = state_dict[speaker_embed_key].shape[0]
            print(f"Found speaker embedding table in checkpoint with size: {actual_num_speakers}")
            if actual_num_speakers != multispeaker_config.num_speakers:
                print(f"Info: Checkpoint embedding size ({actual_num_speakers}) != config num_speakers ({multispeaker_config.num_speakers})")
                print(f"Updating config num_speakers to match checkpoint: {actual_num_speakers}")
                multispeaker_config.num_speakers = actual_num_speakers
    
    print("Loading model...")
    model = VoxCPMMultiSpeakerModel.from_local(
        args.pretrained_path,
        multispeaker_config=multispeaker_config,
        optimize=True,
        training=False,
    )
    
    if state_dict is not None:
        print(f"Loading checkpoint from {ckpt_file}")
        model.load_state_dict(state_dict, strict=False)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(args.test_manifest, "r", encoding="utf-8") as f:
        test_data = [json.loads(line.strip()) for line in f]
    
    results = []
    num_speakers = model.multispeaker_config.num_speakers
    
    for i, item in enumerate(test_data):
        text = item["text"]
        speaker = item.get("speaker", "unknown")
        
        if not speaker_to_id:
            print(f"Error: No speaker mapping found for item {i+1}!")
            results.append({
                "index": i,
                "text": text,
                "speaker": speaker,
                "status": "failed",
                "error": "No speaker mapping found",
            })
            continue
        
        if speaker in speaker_to_id:
            speaker_id = speaker_to_id[speaker]
        elif isinstance(speaker, str) and speaker.isdigit():
            speaker_id_int = int(speaker)
            found = False
            for name, sid in speaker_to_id.items():
                if sid == speaker_id_int:
                    speaker_id = sid
                    found = True
                    break
            if not found:
                print(f"Warning: Speaker ID '{speaker}' not found in mapping for item {i+1}, skipping")
                results.append({
                    "index": i,
                    "text": text,
                    "speaker": speaker,
                    "status": "failed",
                    "error": f"Speaker ID '{speaker}' not found in mapping",
                })
                continue
        else:
            print(f"Warning: Speaker '{speaker}' not found in mapping for item {i+1}, skipping")
            results.append({
                "index": i,
                "text": text,
                "speaker": speaker,
                "status": "failed",
                "error": f"Speaker '{speaker}' not found in mapping",
            })
            continue
        
        if speaker_id >= num_speakers:
            print(f"Warning: Speaker ID {speaker_id} exceeds model's num_speakers ({num_speakers}), clamping to {num_speakers - 1}")
            speaker_id = num_speakers - 1
        elif speaker_id < 0:
            print(f"Warning: Speaker ID {speaker_id} is negative, using 0")
            speaker_id = 0
        
        print(f"[{i+1}/{len(test_data)}] Generating for speaker: {speaker} (ID: {speaker_id})")
        
        try:
            audio = model.generate_multispeaker(
                target_text=text,
                speaker_id=speaker_id,
            )
            
            output_path = output_dir / f"{i}_{speaker}.wav"
            torchaudio.save(str(output_path), audio, 16000)
            
            results.append({
                "index": i,
                "text": text,
                "speaker": speaker,
                "speaker_id": speaker_id,
                "output": str(output_path),
                "status": "success",
            })
        except Exception as e:
            results.append({
                "index": i,
                "text": text,
                "speaker": speaker,
                "status": "failed",
                "error": str(e),
            })
    
    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"Batch inference complete. Results saved to {output_dir}")


if __name__ == "__main__":
    import sys
    if "--test_manifest" in sys.argv:
        batch_inference()
    else:
        main()
