#!/usr/bin/env python3
"""
多说话人模型推理测试脚本

测试训练好的多说话人模型能否根据不同的 Speaker ID 合成对应角色的语音。
"""

import sys
from pathlib import Path

# 添加 src 目录到 Python 路径
script_dir = Path(__file__).parent
src_dir = script_dir.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

import json
import os

import torch
import torchaudio


def test_multispeaker_inference(
    pretrained_path: str = "ckpts",
    checkpoint_path: str = "checkpoints/voxcpm_multispeaker/latest",
    output_dir: str = "outputs/multispeaker_test",
):
    """测试多说话人推理"""
    from voxcpm.model.voxcpm_multispeaker import VoxCPMMultiSpeakerModel, MultiSpeakerConfig
    
    # 加载多说话人配置
    config_path = os.path.join(checkpoint_path, "multispeaker_config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            ms_config_dict = json.load(f)
        multispeaker_config = MultiSpeakerConfig(**ms_config_dict)
        print(f"Loaded config: {ms_config_dict}")
    else:
        multispeaker_config = MultiSpeakerConfig(num_speakers=600)
        print("Using default config")
    
    # 加载说话人映射
    mapping_path = os.path.join(os.path.dirname(checkpoint_path), "speaker_mapping.json")
    speaker_to_id = {}
    if os.path.exists(mapping_path):
        with open(mapping_path, "r", encoding="utf-8") as f:
            speaker_to_id = json.load(f)
        print(f"Loaded {len(speaker_to_id)} speakers")
    
    # 加载模型
    print("Loading model...")
    model = VoxCPMMultiSpeakerModel.from_local(
        pretrained_path,
        multispeaker_config=multispeaker_config,
        optimize=True,
        training=False,
    )
    
    # 加载多说话人权重
    ckpt_file = os.path.join(checkpoint_path, "generator.pth")
    if os.path.exists(ckpt_file):
        print(f"Loading checkpoint from {ckpt_file}")
        ckpt = torch.load(ckpt_file, map_location=model.device, weights_only=False)
        state_dict = ckpt.get("state_dict", ckpt)
        
        # 过滤掉 audio_vae 的权重
        state_dict = {k: v for k, v in state_dict.items() if "audio_vae" not in k}
        model.load_state_dict(state_dict, strict=False)
        print("Checkpoint loaded successfully")
    
    # 创建输出目录
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 测试用例：选择几个不同的角色
    test_cases = [
        {"speaker": "派蒙", "text": "旅行者，我们快去探索新的区域吧！"},
        {"speaker": "钟离", "text": "我对此颇有研究，且听我慢慢道来。"},
        {"speaker": "可莉", "text": "嘿嘿，炸鱼好好玩！"},
        {"speaker": "雷电将军", "text": "永恒，是我毕生追求的目标。"},
        {"speaker": "温迪", "text": "风神巴巴托斯，在此为您服务！"},
    ]
    
    # 过滤存在的说话人
    available_cases = []
    for case in test_cases:
        if case["speaker"] in speaker_to_id:
            case["speaker_id"] = speaker_to_id[case["speaker"]]
            available_cases.append(case)
        else:
            print(f"Warning: Speaker '{case['speaker']}' not in mapping, skipping...")
    
    if not available_cases:
        # 使用映射中的前5个说话人
        print("Using first 5 speakers from mapping...")
        speakers = list(speaker_to_id.keys())[:5]
        available_cases = [
            {"speaker": spk, "speaker_id": speaker_to_id[spk], "text": f"这是{spk}的测试语音。"}
            for spk in speakers
        ]
    
    # 生成测试语音
    results = []
    for i, case in enumerate(available_cases):
        speaker = case["speaker"]
        speaker_id = case["speaker_id"]
        text = case["text"]
        
        print(f"\n[{i+1}/{len(available_cases)}] Generating for {speaker} (ID: {speaker_id})")
        print(f"  Text: {text}")
        
        try:
            audio = model.generate_multispeaker(
                target_text=text,
                speaker_id=speaker_id,
                cfg_value=2.0,
                inference_timesteps=10,
            )
            
            output_path = output_dir / f"{i}_{speaker}.wav"
            torchaudio.save(str(output_path), audio, 16000)
            print(f"  Saved to: {output_path}")
            
            results.append({
                "index": i,
                "speaker": speaker,
                "speaker_id": speaker_id,
                "text": text,
                "output": str(output_path),
                "status": "success",
            })
        except Exception as e:
            print(f"  Error: {e}")
            results.append({
                "index": i,
                "speaker": speaker,
                "speaker_id": speaker_id,
                "text": text,
                "status": "failed",
                "error": str(e),
            })
    
    # 保存结果
    with open(output_dir / "test_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*50}")
    print(f"Test complete. Results saved to {output_dir}")
    print(f"Total: {len(results)}, Success: {sum(1 for r in results if r['status']=='success')}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrained_path", type=str, default="ckpts")
    parser.add_argument("--checkpoint_path", type=str, default="checkpoints/voxcpm_multispeaker/latest")
    parser.add_argument("--output_dir", type=str, default="outputs/multispeaker_test")
    
    args = parser.parse_args()
    
    test_multispeaker_inference(
        pretrained_path=args.pretrained_path,
        checkpoint_path=args.checkpoint_path,
        output_dir=args.output_dir,
    )

