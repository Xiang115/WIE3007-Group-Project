# WIE3007-Group-Project

## Combined notebook

[notebooks/WIE3007_Group_Project.ipynb](notebooks/WIE3007_Group_Project.ipynb) runs the whole project in one notebook: dataset simulation, EDA, Qwen3.5 feature engineering, the six models, cross-model evaluation and interpretation. It keeps the saved outputs of notebooks 01–06 and lists the owner of each part.

Open it from the `notebooks/` folder. Part 3 needs `llama-cpp-python` and the Qwen3.5 checkpoint; skip it if you don't have them, because Parts 4–6 read the committed `data/train.csv` and `data/test.csv`. Compared with the separate notebooks, Part 1 saves its files to `data/`, and the logistic regression and random forest sections also export the two tables that notebook 06 reads: `results/logistic_regression_coefficients.csv` and `results/random_forest_feature_importance.csv`. Part 1 also writes `data/hidden_ground_truth.csv`, which is not committed.

## Environment and run order

Use one Python environment for every notebook, and select it as the Jupyter kernel. The versions in `requirements.txt` apply to all notebooks; in particular, scikit-learn must be `>=1.6,<1.8`.

Notebooks 04d and 05 were last run with Python 3.13.3, scikit-learn 1.7.2, pandas 3.1.2, NumPy 2.5.5 and Matplotlib 3.11.2 in the project `.venv`. An earlier run of 04d with scikit-learn 1.5.1 gave the same displayed results. Exported CSV values can differ in the last floating-point digit between pandas versions.

`llama-cpp-python` is used only by notebook 03. To re-run notebooks 04a-06 from the committed `data/train.csv` and `data/test.csv`, you can install the other packages in `requirements.txt` and skip `llama-cpp-python`.

Run the notebooks in this order:

| Step | Notebook | Reads | Writes |
|---|---|---|---|
| 1 | [01_data_generation.ipynb](notebooks/01_data_generation.ipynb) | none | Synthetic loan dataset (the committed copy is `data/financial_loan_dataset_v2.csv`) |
| 2 | [02_eda.ipynb](notebooks/02_eda.ipynb) | `data/financial_loan_dataset_v2.csv` | `results/eda_*` |
| 3 | [03_feature_engineering.ipynb](notebooks/03_feature_engineering.ipynb) | `data/financial_loan_dataset_v2.csv` | `data/loan_features.csv`, `data/train.csv`, `data/test.csv` |
| 4 | 04a-04f model notebooks, in any order | `data/train.csv`, `data/test.csv` | One `results/*_metrics.csv` per model family |
| 5 | [05_evaluation.ipynb](notebooks/05_evaluation.ipynb) | The six `results/*_metrics.csv` files, `data/test.csv` | `results/evaluation_*` |
| 6 | [06_interpretation.ipynb](notebooks/06_interpretation.ipynb) | Metrics, feature-importance and coefficient CSVs from the 04 notebooks | Nothing; results are shown in the notebook |

## Run feature engineering and logistic regression

Install the notebook dependencies in the same Python environment you select as the Jupyter kernel. Use `python -m pip install -r requirements.txt`. On Windows, you can request the prebuilt CPU wheel with:

```powershell
python -m pip install --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu -r requirements.txt
```

1. Run [03_feature_engineering.ipynb](notebooks/03_feature_engineering.ipynb) to build `data/loan_features.csv`, `data/train.csv`, and `data/test.csv` from `data/financial_loan_dataset_v2.csv`. The first run downloads the 812 MB [Qwen3.5-0.8B text checkpoint](https://ollama.com/library/qwen3.5:0.8b) into `.cache/`. Inference runs locally through llama.cpp on CPU or a supported GPU. Thinking mode generates up to 32 reasoning tokens per remark and prompt, so the first run can take substantially longer. Later runs reuse scores for each mode when the remarks and prompt settings match.
2. Run [04b_model_logistic_regression.ipynb](notebooks/04b_model_logistic_regression.ipynb) to compare a tabular-only baseline with Qwen3.5 non-thinking and thinking features on the same test split and write `results/logistic_regression_metrics.csv`.

Use the same `train.csv` and `test.csv` for each group model. The target is `loan_default` (1 means default). The feature tables retain `customer_id` for joining results and `customer_remark` for reference. Exclude both from the predictor matrix. Fit model-specific preprocessing on training data.

The exported `slm_` columns and `customer_segment` come from Qwen3.5. The numeric feature lists in notebook 03 use the non-thinking sentiment and strain scores by default.
