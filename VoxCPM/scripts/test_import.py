#!/usr/bin/env python3
"""测试多说话人模块导入"""

import sys
from pathlib import Path

# 添加 src 目录到 Python 路径
script_dir = Path(__file__).parent
src_dir = script_dir.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

try:
    from voxcpm.model.voxcpm_multispeaker import VoxCPMMultiSpeakerModel, MultiSpeakerConfig, SpeakerEmbeddingModule
    print("✓ Successfully imported VoxCPMMultiSpeakerModel")
    print("✓ Successfully imported MultiSpeakerConfig")
    print("✓ Successfully imported SpeakerEmbeddingModule")
    
    # 测试配置创建
    config = MultiSpeakerConfig(num_speakers=100, speaker_embed_dim=256)
    print(f"✓ Successfully created MultiSpeakerConfig: {config}")
    
    print("\n所有导入测试通过！")
except ImportError as e:
    print(f"✗ Import error: {e}")
    sys.exit(1)
except Exception as e:
    print(f"✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)






