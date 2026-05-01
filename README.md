[![UNIE Universidad](https://www.fsie.es/documentos/imagenes/Ventajas_afiliados/2024/UNIE/Brand_Unie_Vertical_Positive.png)](https://www.universidadunie.com/programas/master-formacion-permanente-virtual-inteligencia-artificial-deep-learning)

# Máster en Inteligencia Artificial y Deep Learning

## Practical Lab 2: Bayesian vs Classical Linear Regression

Asignatura Machine Learning del Máster en IA y Deep Learning de UNIE. Practical Lab 2: Comparison of Classical (OLS) and Bayesian Ridge Regression applied to a Manufacturing Quality dataset.

---

## Summary

An end-to-end notebook comparing two linear regression paradigms — Ordinary Least Squares (OLS) and Bayesian Ridge Regression — applied to simulated manufacturing process data to predict a continuous quality rating.

### Lab — Bayesian vs Classical Regression (`introduction_bayesian_vs_classical.ipynb`)

- **Data ingestion & structural analysis** — load manufacturing CSV, inspect shape and descriptive statistics
- **Exploratory Data Analysis** — bivariate scatter plots, correlation matrix
- **Preprocessing** — feature selection, train/test split (80/20), `StandardScaler` (fit on train only)
- **OLS (Classical)** — `LinearRegression` from scikit-learn; point estimates per coefficient, no regularisation
- **Bayesian Ridge** — `BayesianRidge` from scikit-learn; full posterior distribution over coefficients, automatic regularisation via evidence maximisation
- **Evaluation** — R² and RMSE on held-out test set for both models
- **Coefficient comparison** — grouped bar chart with Bayesian posterior standard deviations as error bars
- **Fitted vs Actual** — visual quality check for both models
- **Interpretation** — when and why Bayesian Ridge adds value over OLS

---

## Dataset

| Field | Detail |
|-------|--------|
| Name | Manufacturing Quality |
| Source | [Kaggle — Manufacturing Data for Polynomial Regression](https://www.kaggle.com/datasets/rukenmissonnier/manufacturing-data-for-polynomial-regression) |
| Locally under | `../datasets/manufacturing.csv` |
| License | MIT License |
| Rows | 3,957 |
| Features | `temperature`, `pressure`, `temp_x_pressure`, `fusion_metric`, `transformation_metric` |
| Target | `quality` (continuous, range 1–100) |

> The dataset contains simulated manufacturing process measurements. It is synthetic — no privacy concerns apply.

---

## Theoretical Background

| Aspect | Classical (OLS) | Bayesian Ridge |
|--------|----------------|----------------|
| Coefficients | Point estimates | Distributions (mean + uncertainty) |
| Regularisation | None | Automatic (Gaussian prior on coefficients) |
| Overfitting control | Manual (Ridge/Lasso) | Built-in via prior |
| Inference | p-values, confidence intervals | Posterior distribution |

**OLS** minimises the residual sum of squares: $\hat{\beta} = (X^TX)^{-1}X^Ty$.

**Bayesian Ridge** places a Gaussian prior on coefficients ($\beta \sim \mathcal{N}(0, \lambda^{-1}I)$) and estimates precision hyperparameters $\alpha$ (noise) and $\lambda$ (coefficients) from the data via evidence maximisation — no manual tuning required.

---

## Project Structure

```
datasets/
└── manufacturing.csv       # Manufacturing Quality dataset — download from Kaggle
src/
└── introduction_bayesian_vs_classical.ipynb
```

## Quick Start

```bash
# Create and activate environment
python3 -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Download dataset from Kaggle and place it at:
# datasets/manufacturing.csv

# Run notebook
jupyter notebook src/
```

---

## Disclaimer

Provided as is, for academic use only. All analyses are associational and observational — no causal claims are made.

## Copyright and License

- Notebooks: [MIT License](LICENSE)
- Manufacturing dataset: [MIT License](https://www.kaggle.com/datasets/rukenmissonnier/manufacturing-data-for-polynomial-regression) — Rukenmissonnier, Kaggle

Developed and tested on Python ≥ 3.10. Dependencies: see `requirements.txt`.
