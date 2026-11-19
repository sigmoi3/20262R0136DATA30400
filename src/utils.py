import json
import random
import numpy as np
import torch


# 1) 시드 고정: 과제에서 요구한 코드 그대로
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# 2) 데이터 로딩
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# 3) 평가 함수: Recall@10
#    preds: {query_id: [item_id 10개]}, gold: {query_id: 정답 item_id}
def recall_at_k(preds, gold, k=10):
    hit = sum(1 for qid, ans in gold.items() if ans in preds.get(qid, [])[:k])
    return hit / len(gold)
