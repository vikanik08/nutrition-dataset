import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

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
    low = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    return None

targets = {
    "Ккал": ["energy-kcal_100g", "energy_kcal_100g", "energy-kcal_value_100g", "energy_kcal_value_100g"],
    "Белки (г)": ["proteins_100g", "protein_100g"],
    "Жиры (г)": ["fat_100g", "fats_100g", "total_fat_100g"],
    "Углеводы (г)": ["carbohydrates_100g", "carbs_100g", "carbohydrate_100g"],
    "Сахар (г)": ["sugars_100g", "sugar_100g"],
    "Клетчатка (г)": ["fiber_100g", "fibre_100g"],
    "Соль (г)": ["salt_100g"],
    "Натрий (г)": ["sodium_100g"]
}

picked = {}
for label, cands in targets.items():
    col = pick_col(df.columns, cands)
    if col is not None:
        picked[label] = col

need = ["Ккал", "Белки (г)", "Жиры (г)", "Углеводы (г)", "Сахар (г)", "Клетчатка (г)"]
if any(k not in picked for k in need) or len(picked) < 4:
    print("Не хватает колонок для корреляций. Найдено:", picked)
    raise KeyError("Недостаточно нужных столбцов")

work = df[list(picked.values())].copy()
for c in work.columns:
    work[c] = pd.to_numeric(work[c], errors="coerce")

work = work.dropna(how="all")

caps = {}
for label in picked:
    if label == "Ккал":
        caps[label] = 1200
    elif label in ("Соль (г)", "Натрий (г)"):
        caps[label] = 10
    else:
        caps[label] = 100

rename_map = {picked[label]: label for label in picked}
work = work.rename(columns=rename_map)

for label in work.columns:
    work[label] = work[label].clip(lower=0, upper=caps.get(label, 100))

corr = work.corr(method="pearson")

cmap = LinearSegmentedColormap.from_list(
    "palette_only",
    [TEAL, MILK, SUN, ORANGE],
    N=256
)

fig, ax = plt.subplots(figsize=(10.8, 8.2))
im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap=cmap, interpolation="nearest")

ax.set_title("Связь нутриентов в продуктах (корреляции на 100 г)", fontsize=22, fontweight="bold", pad=18)

ax.set_xticks(np.arange(corr.shape[1]))
ax.set_yticks(np.arange(corr.shape[0]))
ax.set_xticklabels(corr.columns, rotation=35, ha="right")
ax.set_yticklabels(corr.index)

for i in range(corr.shape[0]):
    for j in range(corr.shape[1]):
        v = float(corr.values[i, j])
        txt_color = MILK if abs(v) >= 0.65 else TEAL
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_color, fontsize=11)

cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Коэффициент корреляции", color=TEAL)
cbar.ax.yaxis.set_tick_params(color=TEAL)
plt.setp(cbar.ax.get_yticklabels(), color=TEAL)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.show()
