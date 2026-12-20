"""Reproduce every figure and table used in the reports."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import core

FIG, TAB = Path("outputs/figures"), Path("outputs/tables")
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.figsize": (9, 4.8), "axes.spines.top": False, "axes.spines.right": False, "font.size": 11})

def save(name, title):
    plt.title(title, loc="left")
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=160)
    plt.close()

d = core.load()

fig, (a, b) = plt.subplots(1, 2)
a.hist(d["raw_lead"], bins=60)
a.set_title("Raw: Ship Date - Order Date (days)")
b.hist(d["lead_days"], bins=range(0, 13))
b.set_title("Corrected lead time (days)")
plt.tight_layout()
plt.savefig(FIG / "01_lead_time_fix.png", dpi=160)
plt.close()

order = ["Same Day", "First Class", "Second Class", "Standard Class"]
plt.boxplot([d.loc[d["Ship Mode"] == m, "lead_days"] for m in order], tick_labels=order)
plt.ylabel("Lead time (days)")
save("02_ship_mode", "Lead time depends on ship mode")

d.groupby("Product Name")["Gross Profit"].sum().sort_values().plot.barh()
plt.xlabel("Gross profit ($)")
plt.ylabel("")
save("03_profit_by_product", "Five Wonka bars earn most of the profit")

d.groupby("Factory")["distance_km"].mean().sort_values().plot.barh()
plt.xlabel("Average straight-line distance to customer (km)")
plt.ylabel("")
save("04_distance_by_factory", "Customer distance differs by factory")

models, scores = core.train(d)
scores.round(3).to_csv(TAB / "model_scores.csv")
core.cluster_routes(d).round(3).to_csv(TAB / "route_clusters.csv", index=False)
core.slow_routes(d).round(2).to_csv(TAB / "consistently_slow_routes.csv", index=False)
core.congested(d).round(2).to_csv(TAB / "congested_region_products.csv", index=False)
pd.concat([core.simulate(d, p).assign(product=p) for p in core.FACTORY_OF]).round(2).to_csv(
    TAB / "all_scenarios.csv", index=False)
rec = core.recommend(d)
rec.round(2).to_csv(TAB / "recommendations.csv", index=False)

top = rec[rec["orders"] >= 30].iloc[::-1]
plt.barh(top["product"], top["time_saved_%"])
plt.xlabel("Estimated lead-time reduction (%)")
save("05_recommendations", "Estimated gain from recommended moves")

# sensitivity to the two assumptions
rows = []
for kmd in [400, 800, 1200]:
    for fr in [0.02, 0.05, 0.10]:
        r = core.recommend(d, km_per_day=kmd, freight=fr)
        r = r[r["orders"] >= 30]
        rows.append({"km_per_day": kmd, "freight": fr, "moves": len(r),
                     "to": ", ".join(sorted(r["to"].unique())),
                     "mean_time_saved_%": r["time_saved_%"].mean(), "mean_profit_change_%": r["profit_change_%"].mean()})
pd.DataFrame(rows).round(2).to_csv(TAB / "sensitivity.csv", index=False)

print("Orders:", len(d), "| extreme outliers excluded from training:", int(core.outlier_mask(d).sum()))
print("Coverage: %d of %d products" % (len(rec), d["Product Name"].nunique()))
for f in sorted(TAB.glob("*.csv")):
    t = pd.read_csv(f)
    if f.stem != "all_scenarios":
        print(f"\n== {f.stem} ({len(t)} rows)\n{t.head(15).to_string(index=False)}")
