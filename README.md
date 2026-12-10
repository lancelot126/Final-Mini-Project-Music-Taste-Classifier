# Spotify Genre Classification (ML Mini Project 2026)

Existing dataset + our own implementations (NumPy) of the learning algorithms.

## Data
Kaggle "Spotify Tracks Dataset" (maharshipandya), ~114k tracks, ~125 genres.
Download the CSV and save it as `data/dataset.csv`. (Check license/terms on the Kaggle page and cite it in the report.)

## Setup
    pip install -r requirements.txt

## Run
    python -m tests.test_gradients            # verify our gradient implementation
    python run_baselines.py --csv data/dataset.csv

## Layout
- `src/data.py`: loading, cleaning (dedup, multi-genre removal), random vs artist-grouped splits, standardizer
- `src/softmax_regression.py`: softmax regression from scratch (batch / mini-batch / SGD, L2)
- `src/metrics.py`: accuracy, confusion matrix, per-class P/R/F1, macro-F1
- `run_baselines.py`: majority baseline vs. our softmax vs. sklearn reference
- `AI_prompts.md`: log of generative-AI use (required)

## TODO
- [ ] EDA figures (class balance, feature distributions, correlations)
- [ ] Decision tree / k-NN from scratch
- [ ] k-means from scratch + cluster-vs-genre analysis
- [ ] Ablations: feature groups, regularization, learning rate, batch size
- [ ] Error analysis: confusable genre pairs, per-genre F1, random vs grouped gap
