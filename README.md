## Hybrid Book Recommender (DSCI 641 – Assignment 4)

This repository implements and evaluates a hybrid book recommendation system using LensKit and PyTorch. The core model combines collaborative filtering with content-based signals from book metadata (authors, genres, subjects). It also includes baselines for popularity and implicit matrix factorization to compare effectiveness.

### Project Structure

- `hybook.py`: PyTorch hybrid matrix factorization scorer integrating tag-based metadata.
- `Models.py`: Convenience functions to train/evaluate hybrid and baseline recommenders.
- `A4_Solution.ipynb` / `A4_Solution.html`: End-to-end workflow, analysis, and results.
- `a4-train-data/` and `a3-train-data/`: Parquet datasets and `schema.json` for LensKit `Dataset.load()`.
- `a4-eval-actions.parquet`: Evaluation set of user actions for Top-N recommendation.
- `a3-tune-actions.parquet`: Tuning/validation actions (optional).
- `requirements.txt`: Python dependencies.

### Data Description

LensKit expects a directory with Parquet tables and a `schema.json` describing entities and relationships.

- Entities: users and items (books) with attributes such as `genres` and `subjects`.
- Relationships:
  - `shelve`: user–item interactions suitable for implicit feedback training.
  - `authorship`: item–author mapping.

The hybrid model consumes:

- User–item interactions from `shelve`.
- Item–author relationships from `authorship`.
- Item attributes: `genres`, `subjects` (from `item.parquet`).

### Core Model (Hybrid MF)

`hybook.py` defines a tag-aware hybrid MF implemented in PyTorch and wrapped for LensKit training/scoring:

- Learns user and item embeddings.
- Aggregates content embeddings via `EmbeddingBag` for authors, genres, and subjects.
- Supports pairwise training with BPR or logistic loss.

Key classes and functions:

- `BookTagMFScorer`: LensKit-compatible component with training loop, optimizer, and loss.
- `HybridBookModel`: PyTorch module combining collaborative and content signals.
- `BookTagMFConfig`: Configurable hyperparameters (embedding size, loss, negatives, etc.).

### Baselines

- Popularity (`PopScorer`).
- Implicit Matrix Factorization (`ImplicitMFScorer`).

### Setup

1. Create a virtual environment (recommended) and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Verify the dataset directory structure. For example, `a4-train-data/` should contain:

- `author.parquet`, `authorship.parquet`, `item.parquet`, `user.parquet`, `shelve.parquet`, `schema.json`.

### Quick Start (Python API)

You can run the provided helpers in `Models.py` from a Python shell or script.

```python
from Models import (
    recommend_using_hybrid,
    recommend_using_pop,
    recommend_using_IMF,
)

train_dir = "a4-train-data"                 # directory with parquet files + schema.json
test_actions = "a4-eval-actions.parquet"    # parquet with user_id (and any needed item columns)

# 1) Hybrid recommender (authors + genres + subjects)
hybrid_summary = recommend_using_hybrid(
    train_data=train_dir,
    test_data=test_actions,
    components="all",          # or ["authors", "genres", "subjects"]
    loss="bpr",                # "bpr" or "logistic"
    embedding_size=50,
)
print(hybrid_summary)

# 2) Popularity baseline
pop_summary = recommend_using_pop(train_dir, test_actions)
print(pop_summary)

# 3) Implicit MF baseline
imf_summary = recommend_using_IMF(train_dir, test_actions, N=50)
print(imf_summary)
```

Outputs are computed with LensKit metrics (e.g., `NDCG@K`) and returned via `RunAnalysis.list_summary()`.

### Results and Metrics

The primary evaluation metric in this project is NDCG@K (Normalized Discounted Cumulative Gain), which measures ranking quality by rewarding hits at higher positions. Below is an example comparison (illustrative from a sample run) at K=50:

| Model                                         | NDCG@50 |
| --------------------------------------------- | ------- |
| Hybrid (authors+genres+subjects, BPR, 50-dim) | 0.13    |
| Implicit MF (50-dim)                          | 0.10    |
| Popularity                                    | 0.04    |

Reproduce metrics from code:

```python
from lenskit.metrics import RunAnalysis, NDCG
from Models import recommend_using_hybrid, recommend_using_pop, recommend_using_IMF

train_dir = "a4-train-data"
test_actions = "a4-eval-actions.parquet"

# Each helper returns RunAnalysis.list_summary() with NDCG@K
hybrid = recommend_using_hybrid(train_dir, test_actions, components="all", loss="bpr", embedding_size=50)
pop = recommend_using_pop(train_dir, test_actions)
imf = recommend_using_IMF(train_dir, test_actions, N=50)

print("Hybrid NDCG@50:\n", hybrid)
print("Popularity NDCG@50:\n", pop)
print("IMF NDCG@50:\n", imf)
```

To compute additional metrics (optional), you can extend the analysis in `Models.py` by adding metrics such as `Hit(k=50)`, `RecipRank(k=50)`, or `RBP(p=0.8)`, and recomputing via `RunAnalysis`.

### Why the Hybrid Model Outperforms Simpler Recommenders

- **Cold-start resilience**: Uses authors/genres/subjects to recommend plausible items for users or books with sparse interaction history, where popularity and plain MF degrade.
- **Better ranking signals**: Pairwise training with **BPR/logistic** directly optimizes relative order, improving NDCG over RMSE-oriented approaches.
- **Content-regularized item factors**: `EmbeddingBag` aggregates tag embeddings, enriching item representations beyond co-consumption signals so long-tail items rank better.
- **Component control**: You can enable only `authors`, only `genres`, etc., to align with domain priors or data quality, improving robustness.
- **Consistency across users**: Popularity ignores personalization; hybrid personalizes while leveraging global content structure.

### Jupyter Notebook

Open the end-to-end notebook for a guided workflow:

- `A4_Solution.ipynb` (or view `A4_Solution.html`).

The notebook demonstrates dataset loading, model training, batch recommendation, and evaluation.

### Configuration Notes

- Hybrid components: pass `components="all"` or a list like `["authors", "genres", "subjects"]`.
- Loss: `"bpr"` (pairwise) or `"logistic"` (pairwise logistic); change via `loss` argument.
- Embedding size: set with `embedding_size` (default shown above).
- Negative sampling: defaults are set internally; see `BookTagMFConfig` for options.
- Device: training will use GPU if available via LensKit device configuration; otherwise CPU.

### Reproducibility Tips

- Use a fixed random seed where applicable.
- Ensure consistent train/eval splits; this repo uses provided Parquet splits.

### Troubleshooting

- If `Dataset.load()` fails, confirm the directory path and that `schema.json` matches file names.
- If metrics are empty, confirm that `a4-eval-actions.parquet` contains `user_id` values present in the train set.
- For CUDA issues, fall back to CPU by ensuring no GPU is selected in your environment.

### Acknowledgments

- Built with LensKit and PyTorch for DSCI 641 coursework.
