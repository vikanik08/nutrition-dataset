import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

TEAL = "#0E4B4C"
MILK = "#F6F7E5"
LEAF = "#ABC756"
SUN = "#FBCE4D"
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

def pick_col(cols, candidates):
    cols_low = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in cols_low:
            return cols_low[cand.lower()]
    return None

CAL_COL = pick_col(df.columns, [
    "energy-kcal_100g",
    "energy_kcal_100g",
    "energy-kcal",
    "energy_kcal",
    "energy_100g",
    "energy-kcal_100g_value",
])

if CAL_COL is None:
    print("Колонки в датасете:")
    print(list(df.columns))
    raise KeyError("Не найден столбец с калорийностью. Проверь названия колонок выше.")

calories = pd.to_numeric(df[CAL_COL], errors="coerce").dropna()
calories = calories[(calories >= 0) & (calories <= 1200)]

mean_val = float(calories.mean())
median_val = float(calories.median())

bins = np.arange(0, 1200 + 50, 50)

fig, ax = plt.subplots(figsize=(14, 7))

ax.hist(calories, bins=bins, color=SUN, edgecolor=TEAL, linewidth=0.8, alpha=0.95)

ax.axvline(mean_val, color=ORANGE, linewidth=3)
ax.axvline(median_val, color=TEAL, linewidth=3)

ax.text(mean_val + 15, ax.get_ylim()[1] * 0.92, f"среднее: {mean_val:.0f} ккал", color=ORANGE, fontsize=14, va="top")
ax.text(median_val + 15, ax.get_ylim()[1] * 0.84, f"медиана: {median_val:.0f} ккал", color=TEAL, fontsize=14, va="top")

ax.set_title("Распределение калорийности продуктов\n(ккал на 100 г)", fontsize=24, fontweight="bold", pad=18)
ax.set_xlabel("Калорийность, ккал / 100 г")
ax.set_ylabel("Количество продуктов")

ax.set_xlim(0, 1200)

ax.grid(axis="y", linestyle="--", color=TEAL, alpha=0.35)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.show()
