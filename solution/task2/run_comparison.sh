#!/bin/bash
# 快速运行对比测试脚本

cd "$(dirname "$0")/../.."

# 设置路径
TEST_TXT="VoxCPM/datasets/metadatas/single_speaker_test_datas.txt"
DATASET_JSONL="VoxCPM/datasets/metadatas/single_speaker_test_datas.jsonl"
ZEROSHOT_MODEL="VoxCPM/ckpts"
FINETUNE_CONFIG="VoxCPM/conf/voxcpm/voxcpm_finetune_example.yaml"
FINETUNE_CKPT="VoxCPM/checkpoints/voxcpm_finetune/latest"
OUTPUT_DIR="solution/task2/outputs"
EVAL_DIR="eval"

# 检查checkpoint是否存在
if [ ! -d "$FINETUNE_CKPT" ]; then
    echo "错误: 找不到微调checkpoint: $FINETUNE_CKPT"
    echo "请先完成全参数微调训练，或指定正确的checkpoint路径"
    exit 1
fi

# 运行对比测试
python solution/task2/compare_finetune_vs_zeroshot.py \
    --test_txt "$TEST_TXT" \
    --dataset_jsonl "$DATASET_JSONL" \
    --zeroshot_model_path "$ZEROSHOT_MODEL" \
    --finetune_config "$FINETUNE_CONFIG" \
    --finetune_ckpt "$FINETUNE_CKPT" \
    --output_base_dir "$OUTPUT_DIR" \
    --eval_dir "$EVAL_DIR" \
    --cfg_value 2.0 \
    --inference_timesteps 10 \
    "$@"  # 允许传递额外参数，如 --finetune_use_prompt

echo ""
echo "测试完成！结果保存在: $OUTPUT_DIR/comparison_results.json"


