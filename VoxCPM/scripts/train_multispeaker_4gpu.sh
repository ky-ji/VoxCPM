#!/bin/bash
# 4卡 A40 48GB 多说话人训练启动脚本

# 设置GPU
export CUDA_VISIBLE_DEVICES=0,1,2,3

# 设置环境变量（避免tokenizer警告）
export TOKENIZERS_PARALLELISM=false

# 启动分布式训练
torchrun --nproc_per_node 4 \
    scripts/train_voxcpm_multispeaker.py \
    --config_path conf/voxcpm/voxcpm_multispeaker.yaml






