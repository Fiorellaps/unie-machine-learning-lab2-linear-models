"""
Ejemplo simple: Regresión Lineal Clásica vs Bayesiana
Dataset: manufacturing.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, BayesianRidge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

# ── 1. Cargar datos ──────────────────────────────────────────────────────────
df = pd.read_csv("datasets/manufacturing.csv")
df.columns = ["temperature", "pressure", "temp_x_pressure",
              "fusion_metric", "transformation_metric", "quality"]

X = df[["temperature", "pressure", "fusion_metric"]].values
y = df["quality"].values

# ── 2. Split y escalado ──────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# ── 3. Modelos ───────────────────────────────────────────────────────────────
ols   = LinearRegression()
bayes = BayesianRidge()

ols.fit(X_train_s, y_train)
bayes.fit(X_train_s, y_train)

# ── 4. Métricas ──────────────────────────────────────────────────────────────
for name, model in [("OLS (Clásico)", ols), ("Bayesian Ridge", bayes)]:
    preds = model.predict(X_test_s)
    r2    = r2_score(y_test, preds)
    rmse  = np.sqrt(mean_squared_error(y_test, preds))
    print(f"{name:20s} | R²: {r2:.4f} | RMSE: {rmse:.4f}")

# ── 5. Comparación de coeficientes ───────────────────────────────────────────
features = ["temperature", "pressure", "fusion_metric"]
ols_coefs   = ols.coef_
bayes_coefs = bayes.coef_

x_pos = np.arange(len(features))
width = 0.35

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(x_pos - width/2, ols_coefs,   width, label="OLS (Clásico)",  color="#1D4E89", alpha=0.85)
ax.bar(x_pos + width/2, bayes_coefs, width, label="Bayesian Ridge", color="#0F766E", alpha=0.85)
ax.set_xticks(x_pos)
ax.set_xticklabels(features)
ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")
ax.set_title("Comparación de Coeficientes: OLS vs Bayesian Ridge")
ax.set_ylabel("Coeficiente (features estandarizadas)")
ax.legend()
plt.tight_layout()
plt.savefig("src/coef_comparison.png", dpi=150)
plt.show()
print("Gráfico guardado en src/coef_comparison.png")
