# DATA304 Final Project: Review-to-Product Matching

Given five reviews of the same product, the pipeline returns the 10 most likely product IDs from a 50,000-item catalog (metric: Recall@10).

## Pipeline

1. **Stage 1 – Bi-encoder retrieval**
   - `facebook/contriever-msmarco`, fine-tuned on (reviews, product) pairs from `train_gold.json` with CachedMultipleNegativesRankingLoss (GradCache), effective batch 512 (mini-batch 32), 6 epochs, lr 5e-5.
   - Query = a random subset (2–5) of the five reviews, re-sampled for every epoch copy.
   - Round 1: one BM25 hard negative per pair (BM25 ranks 4–30 on product metadata).
   - Round 2: the round-1 model mines its own hard negatives (ranks 4–50), and training continues (lr 2e-5) on 3 epochs of (reviews, product) triples plus 2 epochs of review-to-review triples: 3 reviews of a training product → its other 2 reviews, with 2 reviews of a confusable training product as the negative. This teaches the model that different people's reviews of the same product belong together, which helps when the answer is a training product whose reviews are blended into its vector.
   - Test-time query encoding: the five reviews are concatenated with max length 512 in 8 different orders (the original order plus 7 shuffles), and the 8 embeddings are averaged. This keeps later reviews from being truncated away. Product passages use max length 320.
   - Products that appear in the training set are represented by `normalize(product_vec + 0.5 × mean(train review vecs))`.
   - Hubness correction: each product's score is reduced by 0.5 × (mean of its 10 highest similarities to all test queries), so products that are close to every query no longer crowd out the right answer.
   - Top 100 candidates per test query.
2. **Stage 2 – Cross-encoder re-ranking (learning to rank)**
   - `cross-encoder/ms-marco-MiniLM-L-6-v2`, fine-tuned with a listwise softmax loss (1 positive + 7 negatives mined from the stage-1 model).
   - Product documents carry up to two training reviews. During training, each query's five reviews are split into 3 (query side) and 2 (document side), and the document-side reviews are attached to the positive with probability 0.5.
   - Re-ranks the top 100 candidates.
3. **Fusion** – Reciprocal Rank Fusion (k = 60, weights stage-2 : stage-1 = 0.25 : 1) of the two rankings.

## Environment

- AWS SageMaker notebook `ml.g6.2xlarge` (1× NVIDIA L4 24 GB, 32 GB RAM), kernel `conda_pytorch` (Python 3.10)
- Packages: `requirements.txt`

## Data

Put the competition files in `data/`:

```
data/catalog.json
data/train_gold.json
data/test_queries.json
```

## How to reproduce

```bash
bash run.sh
```

This installs the packages, trains both models, and writes `outputs/2022250311_final.csv` (the submitted file).
Total runtime on one L4: about 4.5–5 hours (bi-encoder ~2 hours, reranker ~25 min, prediction ~2 hours).

To skip training and use the trained models instead:

1. Download `final_models.zip` (~500 MB): https://drive.google.com/file/d/1rkkIyCQSWMwDEQzn0g5wmw8eAjpSItwh/view?usp=sharing
   (or `pip install gdown && gdown 1rkkIyCQSWMwDEQzn0g5wmw8eAjpSItwh`)
2. Unzip it into `outputs/` so that you have `outputs/biencoder/` and `outputs/reranker/`:
   ```bash
   mkdir -p outputs && unzip final_models.zip -d outputs
   ```
3. Run `SKIP_TRAIN=1 bash run.sh` (prediction only, ~2 hours)

All random seeds are fixed to 42. GPU kernels are not fully deterministic, so a re-run may differ from the leaderboard score in the third decimal place.

## Files

| Path | Purpose |
|---|---|
| `src/common.py` | Configuration, data loading, shared helpers |
| `src/train_biencoder.py` | Stage-1 fine-tuning |
| `src/train_reranker.py` | Stage-2 listwise fine-tuning |
| `src/predict.py` | Inference, fusion, submission file |
| `01_eda_bm25.ipynb` | Data exploration and BM25 baselines |
| `02_dense.ipynb` | Pretrained dense retrieval (contriever) and BM25 hybrid |
| `03_finetune.ipynb` | First bi-encoder fine-tuning and cross-encoder re-ranking experiments |
| `04_run.ipynb` | Runs `run.sh` on SageMaker; two-model ensemble and post-hoc sensitivity checks (hubness `k`, `alpha`, RRF `c` and weight) |
| `05_improve.ipynb` | Review-aware product vectors and hubness correction (held-out A/B conditions) |
| `06_pseudo.ipynb` | Transductive pseudo-labelling and batch-size experiments (256 / 512 / 1024) |
| `07_ce.ipynb` | Cross-encoder variants, ANCE rounds, category signal, query length and order averaging, review-to-review objective |
| `08_case_study.ipynb` | Selects success and failure cases from the 1,000 held-out instances (outputs cleared) |

Notebooks are experiment logs. The final submission is produced only by `run.sh`; notebooks 05–08 expect the same `data/` layout and import helpers from `src/`.

## Pretrained models

Both base models are trained on MS MARCO and were used in the course assignments (P4b, P4c). Neither is fine-tuned on Amazon product data. Training starts from the original Hugging Face checkpoints, not from any model trained in the course assignments.

## LLM usage

No external LLM API is called in the pipeline.
