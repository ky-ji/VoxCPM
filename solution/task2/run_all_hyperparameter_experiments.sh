#!/bin/bash
# 批量运行所有超参数实验

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

cd "$PROJECT_ROOT"

# 配置
OUTPUT_DIR="$SCRIPT_DIR/hyperparam_experiments"
NUM_GPUS=${NUM_GPUS:-1}  # 默认使用1个GPU，可通过环境变量设置

echo "=========================================="
echo "超参数影响分析实验 - 批量运行"
echo "=========================================="
echo "输出目录: $OUTPUT_DIR"
echo "GPU数量: $NUM_GPUS"
echo ""

# 创建输出目录
mkdir -p "$OUTPUT_DIR"

# 运行各个超参数实验
echo "1. 测试 Learning Rate..."
python3 "$SCRIPT_DIR/hyperparameter_experiment.py" \
    --param learning_rate \
    --output_dir "$OUTPUT_DIR" \
    --num_gpus "$NUM_GPUS"

echo ""
echo "2. 测试 Batch Size..."
python3 "$SCRIPT_DIR/hyperparameter_experiment.py" \
    --param batch_size \
    --output_dir "$OUTPUT_DIR" \
    --num_gpus "$NUM_GPUS"

echo ""
echo "3. 测试训练数据量..."
python3 "$SCRIPT_DIR/hyperparameter_experiment.py" \
    --param data_ratio \
    --output_dir "$OUTPUT_DIR" \
    --num_gpus "$NUM_GPUS"

echo ""
echo "4. 测试训练步数..."
python3 "$SCRIPT_DIR/hyperparameter_experiment.py" \
    --param num_iters \
    --output_dir "$OUTPUT_DIR" \
    --num_gpus "$NUM_GPUS"

echo ""
echo "=========================================="
echo "所有实验完成！"
echo "=========================================="
echo ""
echo "汇总结果..."
python3 "$SCRIPT_DIR/summarize_hyperparameter_results.py" \
    --results_dir "$OUTPUT_DIR" \
    --update_report

echo ""
echo "完成！结果已保存到: $OUTPUT_DIR"
echo "实验报告已更新"
