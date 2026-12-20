# Movie-recommender-random-subspace-kdtree

# Bipartite Graph-Based Movie Recommendation Using Random Subspace KD-Trees

## About the project

Recommender systems that search a fixed embedding space return the same movies each time a user asks, unless the user's history changes. This study tests whether searching only a random part of the embedding dimensions can make recommendations more diverse without losing too much accuracy.

1. A bipartite user–movie graph is built from the MovieLens 1M ratings of 4 and 5 stars.
2. Three embedding models are trained on the graph: node2vec, genre-augmented node2vec and LightGCN.
3. KD-trees are built on random subsets of the 64 embedding dimensions and searched for the nearest movies.
4. Three retrieval modes (Rerank, Fusion and Per-request) are compared with exact ranking, Item-KNN, PureSVD, popularity and a Random-top-N control.

## Main findings

- Genre diversity increased in all nine model and mode combinations, by 0.4 % to 3.2 % compared with exact ranking.
- Ranking accuracy (NDCG@10) fell by 2.1 % to 12.9 %.
- Per-request retrieval changed 28 % to 43 % of a user's list between two requests.
- For the node2vec models, simple randomisation gave similar or greater genre diversity.

## Files

| File or folder | Content |
|---|---|
| `Final_Full_notebook.ipynb` | Complete code, from data cleaning to the statistical tests |
| `RESULTS_V5_ml-1m (1).zip` | All result tables as CSV files (`tables` folder) and the figures produced by the notebook (`figures` folder). `tables/00_list_of_tables.csv` and `tables/00_list_of_figures.csv` describe them |
| `experiment_metadata.json` | Settings, seeds and package versions of the final run |

## Data

The study uses the [MovieLens 1M dataset](https://grouplens.org/datasets/movielens/1m/) from GroupLens Research. The data are not included here, because the licence does not allow redistribution without permission. The notebook downloads them automatically.

## How to run

1. Open `Final_Full_notebook.ipynb` in Google Colab.
2. Select a GPU: `Runtime > Change runtime type > T4 GPU`.
3. In the first code cell, set `REQUIRE_V4 = False`. This trains the embeddings from the beginning instead of loading the author's saved files.
4. Select `Runtime > Run all` and allow access to Google Drive, where the results are saved.

For a short trial, set `RUN_PROFILE` to `"smoke"` in the same cell. Trial results are not the results of the study.

## Software

Python 3.13, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, gensim 4.4.0, PyTorch 2.14.1, Numba 0.64.0 and Matplotlib 3.10.0.

The global seed is 42. LightGCN results may differ slightly between runs, because GPU arithmetic is not repeatable bit for bit.

## Reference for the data

Harper, F.M. & Konstan, J.A. 2015. The MovieLens datasets: History and context. *ACM Transactions on Interactive Intelligent Systems*, 5(4), Article 19. https://doi.org/10.1145/2827872


## Software

Python 3.13, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, scikit-learn 1.6.1, gensim 4.4.0, PyTorch 2.14.1, Numba 0.64.0 and Matplotlib 3.10.0.

The global seed is 42. LightGCN results may differ slightly between runs, because GPU arithmetic is not repeatable bit for bit.
