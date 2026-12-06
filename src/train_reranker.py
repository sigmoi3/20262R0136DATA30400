import math
import random

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from common import (CFG, OUT_DIR, set_seed, load_all, build_passages, tidy,
                    encode_items, encode_queries, topk_indices)


def rev_snip(texts):
    return ' / '.join(tidy(t)[:CFG['rev_chars']] for t in texts[:CFG['doc_rev']])


def doc_text(iid, passage, bank):
    r = bank.get(iid)
    return passage[iid] + (' || reviews: ' + rev_snip(r) if r else '')


def make_group(q, passage, bank, negs_of):
    revs = [r['text'] for r in q['reviews'] if r['text'].strip()]
    random.shuffle(revs)
    qr, dr = revs[:CFG['q_rev']], revs[CFG['q_rev']:]
    pos = passage[q['item_id']]
    if dr and random.random() < CFG['pos_rev_p']:
        pos += ' || reviews: ' + rev_snip(dr)
    negs = random.sample(negs_of[q['query_id']], CFG['ce_n_neg'])
    return tidy(' '.join(qr)), [pos] + [doc_text(n, passage, bank) for n in negs]


def main():
    set_seed()
    catalog, train, _ = load_all()
    item_ids, passage = build_passages(catalog)
    bank = {q['item_id']: [r['text'] for r in q['reviews']] for q in train}

    bi = SentenceTransformer(f'{OUT_DIR}/biencoder', device='cuda')
    bi.max_seq_length = CFG['bi_max_len']
    P = encode_items(bi, item_ids, passage)
    Qtr = encode_queries(bi, train)
    top = topk_indices(Qtr, P, CFG['ce_neg_pool'])
    negs_of = {q['query_id']: [item_ids[j] for j in row if item_ids[j] != q['item_id']]
               for q, row in zip(train, top)}
    del bi, P, Qtr
    torch.cuda.empty_cache()

    tok = AutoTokenizer.from_pretrained(CFG['ce_base'])
    ce = AutoModelForSequenceClassification.from_pretrained(CFG['ce_base']).cuda()

    G = 1 + CFG['ce_n_neg']
    steps = math.ceil(len(train) / CFG['ce_batch_q']) * CFG['ce_epochs']
    opt = torch.optim.AdamW(ce.parameters(), lr=CFG['ce_lr'])
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler('cuda')

    for ep in range(CFG['ce_epochs']):
        ce.train()
        order = train[:]
        random.shuffle(order)
        bar = tqdm(range(0, len(order), CFG['ce_batch_q']), desc=f'reranker epoch {ep + 1}')
        for s in bar:
            groups = [make_group(q, passage, bank, negs_of) for q in order[s:s + CFG['ce_batch_q']]]
            qs = [g[0] for g in groups for _ in range(G)]
            ds = [d for g in groups for d in g[1]]
            enc = tok(qs, ds, truncation='longest_first', max_length=CFG['ce_max_len'],
                      padding=True, return_tensors='pt').to('cuda')
            with torch.autocast('cuda', dtype=torch.float16):
                logits = ce(**enc).logits.view(-1, G)
            loss = F.cross_entropy(logits.float(), torch.zeros(len(groups), dtype=torch.long, device='cuda'))
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            bar.set_postfix(loss=round(loss.item(), 4))

    ce.save_pretrained(f'{OUT_DIR}/reranker')
    tok.save_pretrained(f'{OUT_DIR}/reranker')
    print('saved', f'{OUT_DIR}/reranker')


if __name__ == '__main__':
    main()
