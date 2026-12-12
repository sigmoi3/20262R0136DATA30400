import math
import random

import bm25s
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses

from common import CFG, OUT_DIR, set_seed, load_all, build_passages, tidy, query_text


def mine_bm25_negatives(train, item_ids, passage):
    bm = bm25s.BM25()
    bm.index(bm25s.tokenize([passage[i] for i in item_ids], stopwords='en'))
    res, _ = bm.retrieve(bm25s.tokenize([query_text(q) for q in train], stopwords='en'), k=CFG['hn_to'])
    hard = {}
    for q, row in zip(train, res):
        negs = [item_ids[j] for j in row[CFG['hn_from']:] if item_ids[j] != q['item_id']]
        hard[q['query_id']] = negs or [i for i in random.sample(item_ids, 5) if i != q['item_id']]
    return hard


def make_example(q, passage, hard):
    revs = [tidy(r['text']) for r in q['reviews'] if r['text'].strip()]
    k = random.randint(min(CFG['min_rev'], len(revs)), len(revs)) if revs else 0
    anchor = ' '.join(random.sample(revs, k)) if k else ''
    neg = random.choice(hard[q['query_id']])
    return InputExample(texts=[anchor, passage[q['item_id']], passage[neg]])


def main():
    set_seed()
    catalog, train, _ = load_all()
    item_ids, passage = build_passages(catalog)

    hard = mine_bm25_negatives(train, item_ids, passage)
    examples = [make_example(q, passage, hard) for _ in range(CFG['bi_epochs']) for q in train]

    model = SentenceTransformer(CFG['bi_base'], device='cuda')
    model.max_seq_length = CFG['bi_max_len']
    loader = DataLoader(examples, batch_size=CFG['bi_batch'], shuffle=True, drop_last=True)
    loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=CFG['bi_mini_batch'])

    model.fit(train_objectives=[(loader, loss)], epochs=1,
              warmup_steps=math.ceil(len(loader) * CFG['bi_warmup']),
              optimizer_params={'lr': CFG['bi_lr']}, use_amp=True, show_progress_bar=True)
    model.save(f'{OUT_DIR}/biencoder')
    print('saved', f'{OUT_DIR}/biencoder')


if __name__ == '__main__':
    main()
