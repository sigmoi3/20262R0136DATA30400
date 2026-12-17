import math
import random

import bm25s
import torch
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses

from common import (CFG, OUT_DIR, set_seed, load_all, build_passages, tidy, query_text,
                    encode_items, encode_queries, topk_indices)


def mine_bm25_negatives(train, item_ids, passage):
    bm = bm25s.BM25()
    bm.index(bm25s.tokenize([passage[i] for i in item_ids], stopwords='en'))
    res, _ = bm.retrieve(bm25s.tokenize([query_text(q) for q in train], stopwords='en'), k=CFG['hn_to'])
    hard = {}
    for q, row in zip(train, res):
        negs = [item_ids[j] for j in row[CFG['hn_from']:] if item_ids[j] != q['item_id']]
        hard[q['query_id']] = negs or [i for i in random.sample(item_ids, 5) if i != q['item_id']]
    return hard


def mine_model_negatives(model, train, item_ids, passage):
    P = encode_items(model, item_ids, passage)
    Q = encode_queries(model, train)
    top = topk_indices(Q, P, CFG['ance_to'])
    hard = {q['query_id']: [item_ids[j] for j in r[CFG['ance_from']:] if item_ids[j] != q['item_id']]
            for q, r in zip(train, top)}
    del P, Q
    torch.cuda.empty_cache()
    return hard


def make_example(q, passage, hard):
    revs = [tidy(r['text']) for r in q['reviews'] if r['text'].strip()]
    k = random.randint(min(CFG['min_rev'], len(revs)), len(revs)) if revs else 0
    anchor = ' '.join(random.sample(revs, k)) if k else ''
    neg = random.choice(hard[q['query_id']])
    return InputExample(texts=[anchor, passage[q['item_id']], passage[neg]])


def make_review_pair(q, rev_of, hard, train_items):
    revs = rev_of[q['item_id']][:]
    random.shuffle(revs)
    cands = [i for i in hard[q['query_id']] if i in rev_of] or train_items
    nrev = rev_of[random.choice(cands)][:]
    random.shuffle(nrev)
    return InputExample(texts=[' '.join(revs[:3]), ' '.join(revs[3:]), ' '.join(nrev[:2])])


def fit(model, examples, lr):
    loader = DataLoader(examples, batch_size=CFG['bi_batch'], shuffle=True, drop_last=True)
    loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=CFG['bi_mini_batch'])
    model.fit(train_objectives=[(loader, loss)], epochs=1,
              warmup_steps=math.ceil(len(loader) * CFG['bi_warmup']),
              optimizer_params={'lr': lr}, use_amp=True, show_progress_bar=True)


def main():
    set_seed()
    catalog, train, _ = load_all()
    item_ids, passage = build_passages(catalog)

    model = SentenceTransformer(CFG['bi_base'], device='cuda')
    model.max_seq_length = CFG['bi_max_len']

    hard = mine_bm25_negatives(train, item_ids, passage)
    fit(model, [make_example(q, passage, hard) for _ in range(CFG['bi_epochs']) for q in train], CFG['bi_lr'])

    hard2 = mine_model_negatives(model, train, item_ids, passage)
    rev_of = {q['item_id']: [tidy(r['text']) for r in q['reviews'] if r['text'].strip()] for q in train}
    train_items = list(rev_of)
    rq = [q for q in train if len(rev_of[q['item_id']]) >= 4]
    set_seed()
    examples = ([make_example(q, passage, hard2) for _ in range(CFG['ance_epochs']) for q in train]
                + [make_review_pair(q, rev_of, hard2, train_items) for _ in range(CFG['revpair_epochs']) for q in rq])
    fit(model, examples, CFG['ance_lr'])

    model.save(f'{OUT_DIR}/biencoder')
    print('saved', f'{OUT_DIR}/biencoder')


if __name__ == '__main__':
    main()
