import json

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from common import (CFG, OUT_DIR, set_seed, load_all, build_passages, query_text,
                    encode_items, encode_queries, topk_indices, hub_bias, rrf, write_submission)
from train_reranker import doc_text


def stage1(catalog, train, test):
    item_ids, passage = build_passages(catalog)
    bi = SentenceTransformer(f'{OUT_DIR}/biencoder', device='cuda')
    bi.max_seq_length = CFG['bi_max_len']
    P = encode_items(bi, item_ids, passage)
    Qt = encode_queries(bi, test, tta=True)
    Rt = encode_queries(bi, train, tta=True)

    row = {iid: k for k, iid in enumerate(item_ids)}
    idx = torch.tensor([row[q['item_id']] for q in train], device=P.device)
    P_blend = P.clone()
    P_blend[idx] = F.normalize(P[idx] + CFG['blend'] * Rt, dim=-1)

    bias = CFG['hub_alpha'] * hub_bias(P_blend, Qt)
    top = topk_indices(Qt, P_blend, CFG['stage1_k'], bias=bias)
    del bi, P, Qt, Rt, P_blend
    torch.cuda.empty_cache()
    return {q['query_id']: [item_ids[j] for j in r] for q, r in zip(test, top)}, passage


@torch.no_grad()
def stage2(test, first, passage, bank, qchunk=8):
    tok = AutoTokenizer.from_pretrained(f'{OUT_DIR}/reranker')
    ce = AutoModelForSequenceClassification.from_pretrained(f'{OUT_DIR}/reranker').cuda().eval()
    out = {}
    for s in tqdm(range(0, len(test), qchunk), desc='rerank'):
        chunk = test[s:s + qchunk]
        qs, ds = [], []
        for q in chunk:
            qt = query_text(q)
            for iid in first[q['query_id']][:CFG['cand']]:
                qs.append(qt)
                ds.append(doc_text(iid, passage, bank))
        enc = tok(qs, ds, truncation='longest_first', max_length=CFG['ce_max_len'],
                  padding=True, return_tensors='pt').to('cuda')
        with torch.autocast('cuda', dtype=torch.float16):
            sc = ce(**enc).logits.float().view(len(chunk), -1).cpu().numpy()
        for q, scores in zip(chunk, sc):
            c = first[q['query_id']]
            out[q['query_id']] = [c[j] for j in np.argsort(-scores)] + c[CFG['cand']:]
    return out


def main():
    set_seed()
    catalog, train, test = load_all()
    bank = {q['item_id']: [r['text'] for r in q['reviews']] for q in train}

    first, passage = stage1(catalog, train, test)
    write_submission(first, 'stage1_biencoder_blend')

    reranked = stage2(test, first, passage, bank)
    write_submission(reranked, 'stage2_reranker_only')

    with open(f'{OUT_DIR}/stage_rankings.json', 'w') as f:
        json.dump({'stage1': first, 'stage2': {k: v[:100] for k, v in reranked.items()}}, f)

    final = {qid: rrf([reranked[qid], first[qid]], CFG['rrf_w']) for qid in first}
    write_submission(final, f"{CFG['student_id']}_final")
    with open(f'{OUT_DIR}/final_top100.json', 'w') as f:
        json.dump({k: v[:100] for k, v in final.items()}, f)


if __name__ == '__main__':
    main()
