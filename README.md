Predicting Music Genre from Spotify Audio Features

CS 4375 Machine Learning Mini Project 2026. Team: Lance Do, Doanh Trinh

Question. How well can Spotify's 14 audio features predict a track's genre (12 genres), and how much of a model's 
skill is recognizing artists rather than genres? We compare a random train/test split with an artist-grouped split in 
which test artists never appear in training.

Choices:
 - Data: an existing dataset (Kaggle). 
 - Implementation: we wrote the learning algorithms ourselves in NumPy: softmax regression, a CART decision tree,
   bagging, a random forest and AdaBoost. scikit-learn is used only to check our code for correctness (src/run_baselines.py and the optional comparison inside src/test_tree.py); it produces none of the reported results for our models.

1. Getting the data (not included)
The dataset is the Kaggle "Spotify Tracks Dataset" by M. Pandya (114,000 tracks, 125 genres, 1,000 tracks per genre). 

To run the program:
Open https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset (a free Kaggle login is needed) and 
download the archive.
Unzip it and save the CSV as data/dataset.csv (create the data/ folder in the project root). The file is called 
dataset.csv in the download.

Columns our code uses: track_id, artists, track_name, explicit, duration_ms, danceability, energy, key, loudness, 
mode, speechiness, acousticness, instrumentalness, liveness, valence, tempo, time_signature, track_genre.

Cleaning is done automatically by src/data.py (load_and_clean): it keeps 12 genres (12,000 rows), drops one track 
whose audio analysis failed (tempo and time signature of 0), removes the 921 tracks listed under more than one of our 
genres, and removes duplicates, leaving 7,833 tracks from 2,106 artists.

2. Setup

Python 3.9 or newer.

pip install -r requirements.txt        # numpy, pandas, matplotlib, scikit-learn

Run every command below from the project root (the folder that contains src/ and data/). 
Results (figures and CSV tables) are written to results/.

3. Quick start (reproduce the headline results)
python3 -m src.test_gradients                                 # a few seconds: gradient check passes
python3 -m src.test_tree                                      # a few seconds: tree/AdaBoost sanity checks
python3 -m src.run_final --csv data/dataset.csv --seeds 10    # about 25-30 minutes: main comparison

run_final writes results/final_results.csv (Table 4 of the report), results/final_paired.csv (Table 5), 
results/final_gap.csv and the figures final_model_comparison.png and final_gap.png. It saves after every seed, 
so an interrupted run can continue with --resume (use the same options). Add --n-trees 50 for a faster, 
slightly different run.

4. All experiments, in the order we ran them

| # | Command | What it does | Report items |
| --- | --- | --- | --- |
| 1 | `python3 -m src.eda --csv data/dataset.csv` | Data figures and tables | Section 2: Tables 1, 2; Figures 1-3 |
| 2 | `python3 -m src.run_baselines --csv data/dataset.csv --seeds 3` | Majority class, our softmax, scikit-learn reference (correctness check) | Section 3 |
| 3 | `python3 -m src.run_final --csv data/dataset.csv --seeds 10` | All models, both splits, paired comparisons | Section 4: Tables 4, 5; Figures 4, 5 |
| 4 | `python3 -m src.run_tree --csv data/dataset.csv --seeds 5 --ensembles` | Depth sweep, feature importance, tree vs. ensembles | Section 4: Figure 6 |
| 5 | `python3 -m src.run_bagging --csv data/dataset.csv --seeds 3 --max-trees 100` | Ensemble size curve, out-of-bag score | Section 4: Figure 7 |
| 6 | `python3 -m src.run_boosting --csv data/dataset.csv --seeds 3 --rounds 150` | AdaBoost rounds and weak-learner depth | Section 4: Figure 8 |
| 7 | `python3 -m src.analyze_models --csv data/dataset.csv --seeds 3` | Confusion matrices, per-genre F1, metal-family check | Sections 5.1, 5.2: Tables 6, 7; Figures 9, 10 |
| 8 | `python3 -m src.analyze_softmax --csv data/dataset.csv --seeds 5` | Softmax confusion matrices and per-genre scores | Section 5.1 |
| 9 | `python3 -m src.run_merge --csv data/dataset.csv --seeds 3` | Merge metal / heavy-metal / hard-rock into one class | Section 5.2: Table 8 |
| 10 | `python3 -m src.run_softmax_experiments --csv data/dataset.csv --seeds 5` | Learning rate, L2, batch size, feature ablation, preprocessing | Section 5.3: Table 9; Figures 11, 12 |

Note that the earlier scripts used 3 to 5 seeds and slightly smaller ensembles (for example 50 trees), so their numbers differ 
a little from the 10-seed final run.

5. Code layout
src/
  data.py                 loading, cleaning, random and artist-grouped splits, standardizer
  softmax_regression.py   softmax regression (full-batch / mini-batch / SGD, L2), written by us
  decision_tree.py        CART tree, bagging, random forest, AdaBoost (SAMME), written by us
  metrics.py              accuracy, confusion matrix, precision / recall / F1
  models_zoo.py           one place defining how each model is trained (used by analysis scripts)
  eda.py, run_*.py, analyze_*.py    experiment and analysis scripts (Section 4)
  test_gradients.py       finite-difference gradient check for softmax
  test_tree.py            checks of our tree, bagging and AdaBoost, including against scikit-learn
data/                     put dataset.csv here (not included)
results/                  generated figures and tables
AI_prompts.md             generative-AI use log