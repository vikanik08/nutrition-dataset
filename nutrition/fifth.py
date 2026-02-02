import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

TEAL = "#0E4B4C"
CREAM = "#F6F7E5"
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

def pick_col(cols, candidates):
    cols_low = {c.lower(): c for c in cols}
    for name in candidates:
        if name.lower() in cols_low:
            return cols_low[name.lower()]
    for c in cols:
        cl = c.lower()
        for name in candidates:
            nl = name.lower()
            if nl in cl:
                return c
    return None

df = pd.read_csv("openfoodfacts_nutrition_final_2025-12-10.csv")

kcal_col = pick_col(
    df.columns,
    [
        "energy-kcal_100g", "energy_kcal_100g", "energy_kcal",
        "energy-kcal", "kcal_100g", "kcal"
    ],
)
sugar_col = pick_col(
    df.columns,
    ["sugars_100g", "sugar_100g", "sugars", "sugar"],
)
fat_col = pick_col(
    df.columns,
    ["fat_100g", "fats_100g", "fat", "fats"],
)

missing = [name for name, col in [("калорийность", kcal_col), ("сахар", sugar_col), ("жиры", fat_col)] if col is None]
if missing:
    raise ValueError("Не найдены столбцы: " + ", ".join(missing))

d = df[[kcal_col, sugar_col, fat_col]].copy()
d[kcal_col] = pd.to_numeric(d[kcal_col], errors="coerce")
d[sugar_col] = pd.to_numeric(d[sugar_col], errors="coerce")
d[fat_col] = pd.to_numeric(d[fat_col], errors="coerce")
d = d.dropna(subset=[kcal_col, sugar_col, fat_col])

d = d[(d[sugar_col] >= 0) & (d[sugar_col] <= 70)]
d = d[(d[kcal_col] >= 0) & (d[kcal_col] <= 1200)]
d = d[(d[fat_col] >= 0) & (d[fat_col] <= 100)]

bin_step = 5
edges = np.arange(0, 70 + bin_step, bin_step)
labels = edges[:-1] + bin_step / 2

d["sugar_bin"] = pd.cut(d[sugar_col], bins=edges, include_lowest=True, right=False, labels=labels)

g = (
    d.groupby("sugar_bin", observed=True)
     .agg(
        n=("sugar_bin", "size"),
        kcal_mean=(kcal_col, "mean"),
        fat_mean=(fat_col, "mean"),
     )
     .reset_index()
)

g["sugar_bin"] = g["sugar_bin"].astype(float)
g = g.sort_values("sugar_bin")

min_n = 30
g = g[g["n"] >= min_n].copy()

win = 3
g["kcal_smooth"] = g["kcal_mean"].rolling(win, center=True, min_periods=1).mean()
g["fat_smooth"] = g["fat_mean"].rolling(win, center=True, min_periods=1).mean()

fig, ax1 = plt.subplots(figsize=(14, 7))

ax1.plot(g["sugar_bin"], g["kcal_mean"], color=SUN, linewidth=2, alpha=0.55)
ax1.plot(g["sugar_bin"], g["kcal_smooth"], color=SUN, linewidth=3.2, marker="o", markersize=5, markerfacecolor=CREAM, markeredgecolor=TEAL, label="Калорийность (средняя)")

ax1.set_title("Средняя калорийность и жиры\nв зависимости от сахара (на 100 г)", fontsize=22, fontweight="bold", pad=18)
ax1.set_xlabel("Сахар, г / 100 г (интервалы по 5 г)")
ax1.set_ylabel("Калорийность, ккал / 100 г")

ax1.grid(axis="y", linestyle="--", color=TEAL, alpha=0.28)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

ax2 = ax1.twinx()
ax2.plot(g["sugar_bin"], g["fat_mean"], color=ORANGE, linewidth=2, alpha=0.55)
ax2.plot(g["sugar_bin"], g["fat_smooth"], color=ORANGE, linewidth=3.2, marker="o", markersize=5, markerfacecolor=CREAM, markeredgecolor=TEAL, label="Жиры (средние)")
ax2.set_ylabel("Жиры, г / 100 г", color=TEAL)
ax2.tick_params(axis="y", colors=TEAL)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_color(TEAL)

x_ticks = np.arange(0, 71, 10)
ax1.set_xticks(x_ticks)
ax1.set_xlim(0, 70)

handles1, labels1 = ax1.get_legend_handles_labels()
handles2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(handles1 + handles2, labels1 + labels2, frameon=False, loc="upper left", labelcolor=TEAL)

plt.tight_layout()
plt.show()
