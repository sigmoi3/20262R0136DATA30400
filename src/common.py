import os
import re
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

DATA_DIR = os.environ.get('DATA_DIR', 'data')
OUT_DIR = os.environ.get('OUT_DIR', 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

CFG = {
    'seed': 42,
    'student_id': '2022250311',

    'bi_base': 'facebook/contriever-msmarco',
    'bi_max_len': 320,
    'bi_batch': 512,
    'bi_mini_batch': 32,
    'bi_epochs': 6,
    'bi_lr': 5e-5,
    'bi_warmup': 0.06,
    'hn_from': 3,
    'hn_to': 30,
    'ance_epochs': 3,
    'ance_lr': 2e-5,
    'ance_from': 3,
    'ance_to': 50,
    'revpair_epochs': 2,
    'min_rev': 2,

    'q_max_len': 512,
    'q_perms': 8,
    'q_seed': 0,

    'blend': 0.5,
    'hub_alpha': 0.5,
    'hub_k': 10,
    'stage1_k': 100,

    'ce_base': 'cross-encoder/ms-marco-MiniLM-L-6-v2',
    'ce_max_len': 384,
    'ce_n_neg': 7,
    'ce_neg_pool': 30,
    'q_rev': 3,
    'doc_rev': 2,
    'rev_chars': 300,
    'pos_rev_p': 0.5,
    'ce_batch_q': 16,
    'ce_lr': 3e-5,
    'ce_epochs': 3,

    'cand': 100,
    'rrf_c': 60,
    'rrf_w': (0.25, 1.0),
}


def set_seed(seed=CFG['seed']):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_json(name):
    with open(os.path.join(DATA_DIR, name), encoding='utf-8') as f:
        return json.load(f)


def load_all():
    return load_json('catalog.json'), load_json('train_gold.json'), load_json('test_queries.json')


def tidy(s):
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', ' ', s)).strip()


def item_passage(c):
    parts = [c['title'], c['store'], c['features']]
    if c['description'].strip():
        parts.append(c['description'])
    return tidy(' | '.join(p for p in parts if p.strip()))


def build_passages(catalog):
    items = {c['item_id']: c for c in catalog}
    item_ids = sorted(items)
    return item_ids, {i: item_passage(items[i]) for i in item_ids}


def query_text(q):
    return tidy(' '.join(r['text'] for r in q['reviews']))


def encode_items(model, item_ids, passage):
    return model.encode([passage[i] for i in item_ids], batch_size=256, convert_to_tensor=True,
                        normalize_embeddings=True, show_progress_bar=True)


def encode_queries(model, queries, tta=False):
    if not tta:
        return model.encode([query_text(q) for q in queries], batch_size=256, convert_to_tensor=True,
                            normalize_embeddings=True, show_progress_bar=True)
    old_len = model.max_seq_length
    model.max_seq_length = CFG['q_max_len']
    rng = random.Random(CFG['q_seed'])
    acc = None
    for p in range(CFG['q_perms']):
        texts = []
        for q in queries:
            revs = [r['text'] for r in q['reviews']]
            if p > 0:
                rng.shuffle(revs)
            texts.append(tidy(' '.join(revs)))
        E = model.encode(texts, batch_size=128, convert_to_tensor=True,
                         normalize_embeddings=True, show_progress_bar=True)
        acc = E if acc is None else acc + E
    model.max_seq_length = old_len
    return F.normalize(acc, dim=-1)


def topk_indices(Q, P, k, bias=None):
    out = []
    for s in range(0, len(Q), 1024):
        sc = Q[s:s + 1024] @ P.T
        if bias is not None:
            sc = sc - bias
        out.append(sc.topk(k, dim=1).indices.cpu())
    return torch.cat(out).numpy()


def hub_bias(P, Qref, k=CFG['hub_k']):
    h = torch.empty(P.shape[0], device=P.device)
    for s in range(0, P.shape[0], 4096):
        h[s:s + 4096] = (P[s:s + 4096] @ Qref.T).topk(k, dim=1).values.mean(1)
    return h


def rrf(lists, weights, c=CFG['rrf_c']):
    score = {}
    for lst, w in zip(lists, weights):
        for r, it in enumerate(lst):
            score[it] = score.get(it, 0.0) + w / (c + r + 1)
    return sorted(score, key=score.get, reverse=True)


def write_submission(rank, name):
    cols = ['query_id'] + [f'item_id_{i}' for i in range(1, 11)]
    df = pd.DataFrame([[qid] + lst[:10] for qid, lst in rank.items()], columns=cols)
    path = os.path.join(OUT_DIR, f'{name}.csv')
    df.to_csv(path, index=False)
    print('saved', path, df.shape)
