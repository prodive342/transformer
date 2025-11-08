#!/bin/bash

# 设置环境
export PYTHONPATH=.

# 设置随机种子
export PYTHONHASHSEED=42

# 运行训练
echo "Starting training..."
python train.py

echo "Training completed!"

# 运行测试
echo "Starting testing..."
python test.py

echo "All done!"