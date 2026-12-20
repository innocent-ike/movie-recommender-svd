# Movie Recommender Predictive Model (SVD & Collaborative Filtering)

A collaborative filtering recommendation engine built in Python to predict user movie ratings on a large, sparse dataset using matrix factorization (`TruncatedSVD`) and bias correction.

## Project Highlights
* **Dataset Scale:** 162,541 users | 48,213 movies | 10,000,038 ratings (`0.9987` matrix sparsity)
* **Final Result:** **0.980 RMSE** Kaggle leaderboard score
* **Tools Used:** Python, `pandas`, `NumPy`, `SciPy` (`coo_matrix`), `scikit-learn` (`TruncatedSVD`)

## Methodology & Iterative Improvement
1. **Baseline Model (Global Mean):** Predicted the global average rating (`3.53`) across test pairs to establish a starting benchmark and validate the submission pipeline.
2. **Sparse Matrix Construction:** Mapped user and movie IDs into a SciPy `coo_matrix` to handle 10M+ ratings efficiently in memory.
3. **Matrix Factorization & Bias Correction:** Applied `TruncatedSVD` and iteratively tuned anchoring and user/item bias terms to handle sparsity and improve accuracy.

| Model Iteration | Validation RMSE |
| :--- | :--- |
| Rescaled SVD | 1.323 |
| Anchored SVD | 1.119 |
| Anchored + Bias | 1.071 |
| Anchored + Bias SVD | 0.980 |
| **Kaggle Leaderboard Submission** | **0.980** |

## Repository Contents
* `*.ipynb`: Full Kaggle/Jupyter notebook containing preprocessing, modeling, evaluation, and submission formatting.
