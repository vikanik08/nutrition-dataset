import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

TEAL   = "#0E4B4C"
MILK   = "#F6F7E5"
LEAF   = "#ABC756"
SUN    = "#FBCE4D"
ORANGE = "#E06720"

plt.rcParams.update({
    "figure.facecolor": LEAF,
    "axes.facecolor": LEAF,
    "axes.edgecolor": TEAL,
    "axes.labelcolor": TEAL,
    "xtick.color": TEAL,
    "ytick.color": TEAL,
    "text.color": TEAL,
    "font.family": "serif",
    "font.size": 14
})

df = pd.read_csv("openfoodfacts_nutrition_final_2025-12-10.csv", low_memory=False)

def pick_col(cols, variants):
    low = {c.lower(): c for c in cols}
    for v in variants:
        if v.lower() in low:
            return low[v.lower()]
    return None

CARBS_COL = pick_col(df.columns, ["carbohydrates_100g", "carbs_100g"])
SUGAR_COL = pick_col(df.columns, ["sugars_100g", "sugar_100g"])

if CARBS_COL is None or SUGAR_COL is None:
    raise KeyError("Не найдены столбцы carbohydrates_100g и/или sugars_100g")

data = df[[CARBS_COL, SUGAR_COL]].copy()
data[CARBS_COL] = pd.to_numeric(data[CARBS_COL], errors="coerce")
data[SUGAR_COL] = pd.to_numeric(data[SUGAR_COL], errors="coerce")
data = data.dropna()

data = data[(data[CARBS_COL] >= 0) & (data[SUGAR_COL] >= 0)]
data = data[(data[CARBS_COL] <= 120) & (data[SUGAR_COL] <= 120)]
data = data[data[SUGAR_COL] <= data[CARBS_COL] + 1e-9]

x = data[CARBS_COL].to_numpy()
y = data[SUGAR_COL].to_numpy()

x_hi = np.quantile(x, 0.99)
y_hi = np.quantile(y, 0.99)

mask = (x <= x_hi) & (y <= y_hi)
data = data.loc[mask].copy()

x = data[CARBS_COL].to_numpy()
y = data[SUGAR_COL].to_numpy()

x_max = max(5.0, float(np.quantile(x, 0.995)))
y_max = max(5.0, float(np.quantile(y, 0.995)))
lim = max(x_max, y_max)

fig, ax = plt.subplots(figsize=(12.5, 7.5))

ax.scatter(
    x, y,
    s=12,
    color=ORANGE,
    alpha=0.35,
    edgecolors=TEAL,
    linewidths=0.25
)

ax.plot([0, lim], [0, lim], color=TEAL, linewidth=2.0, alpha=0.7)

ax.set_title(
    "Сахар и углеводы в продуктах\n(на 100 г)",
    fontsize=22,
    fontweight="bold",
    pad=18
)
ax.set_xlabel("Углеводы, г / 100 г")
ax.set_ylabel("Сахар, г / 100 г")

ax.set_xlim(0, lim)
ax.set_ylim(0, lim)

ax.grid(True, linestyle="--", color=TEAL, alpha=0.25)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.show()
