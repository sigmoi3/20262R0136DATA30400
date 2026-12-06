#!/bin/bash
set -e

export DATA_DIR=${DATA_DIR:-./data}
export OUT_DIR=${OUT_DIR:-./outputs}
export HF_HOME=${HF_HOME:-./hf_cache}

pip install -q -r requirements.txt

if [ "$SKIP_TRAIN" != "1" ]; then
    python src/train_biencoder.py
    python src/train_reranker.py
fi
python src/predict.py

echo "Done. Final submission: $OUT_DIR/2022250311_final.csv"
