NISQA_REPO_PATH="/root/jazzic/NISQA"
INPUT_VOCALS_DIR="/root/jazzic/generated_audio/vocal_audio_30s"
OUTPUT_DIR="/root/jazzic/evaluate/results"

echo "====================================================="
echo "Starting NISQA evaluation"
echo "Input vocal audios path: $INPUT_VOCALS_DIR"
echo "Output path: $OUTPUT_DIR"
echo "====================================================="

# 进入 NISQA 仓库目录 (因为 run_predict.py 强依赖相对路径的 weights)
cd "$NISQA_REPO_PATH" || { echo "$NISQA_REPO_PATH not found."; exit 1; }

# 指定模型权重路径
WEIGHTS_PATH="weights/nisqa.tar"

if [ ! -f "$WEIGHTS_PATH" ]; then
    echo "$WEIGHTS_PATH not found."
    exit 1
fi

# 运行 Python 预测脚本
# --num_workers 0 : 避免多进程数据加载在某些环境下导致显存/内存爆满
# --bs 1          : Batch Size 设为 1，确保最稳定的逐条评测
uv run python run_predict.py \
    --mode predict_dir \
    --pretrained_model "$WEIGHTS_PATH" \
    --data_dir "$INPUT_VOCALS_DIR" \
    --num_workers 0 \
    --bs 1 \
    --output_dir "$OUTPUT_DIR"

echo "====================================================="
echo "NISQA evaluation finished."
echo "Check $OUTPUT_DIR"
echo "====================================================="