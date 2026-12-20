from pathlib import Path

import numpy as np, pandas as pd
from .geo import STATES
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FACTORIES = {"Lot's O' Nuts": (32.881893, -111.768036), "Wicked Choccy's": (32.076176, -81.088371),
             "Sugar Shack": (48.11914, -96.18115), "Secret Factory": (41.446333, -90.565487),
             "The Other Factory": (35.1175, -89.971107)}
PRODUCTS = {
    "Lot's O' Nuts": ["Wonka Bar - Nutty Crunch Surprise", "Wonka Bar - Fudge Mallows", "Wonka Bar -Scrumdiddlyumptious"],
    "Wicked Choccy's": ["Wonka Bar - Milk Chocolate", "Wonka Bar - Triple Dazzle Caramel"],
    "Sugar Shack": ["Laffy Taffy", "SweeTARTS", "Nerds", "Fun Dip", "Fizzy Lifting Drinks"],
    "Secret Factory": ["Everlasting Gobstopper", "Lickable Wallpaper", "Wonka Gum"],
    "The Other Factory": ["Hair Toffee", "Kazookles"]}
FACTORY_OF = {p: f for f, ps in PRODUCTS.items() for p in ps}
CAT = ["Product Name", "Factory", "Region", "Ship Mode"]
NUM = ["distance_km", "Units"]

def km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

DATA = Path(__file__).resolve().parent.parent / "data" / "Nassau_Candy_Distributor.csv"
LATE_DAYS = 5  # an order taking longer than this counts as late

def load(path=DATA):
    d = pd.read_csv(path)
    for c in ["Order Date", "Ship Date"]:
        d[c] = pd.to_datetime(d[c], format="%d-%m-%Y")
    d["raw_lead"] = (d["Ship Date"] - d["Order Date"]).dt.days
    # ASSUMPTION: ship dates are shifted by whole years (904, 1269, 1634 day blocks)
    d["lead_days"] = (d["raw_lead"] - 904) % 365
    d["Factory"] = d["Product Name"].map(FACTORY_OF)
    d["lat"] = d["State/Province"].map(lambda s: STATES.get(s, (None, None))[0])
    d["lon"] = d["State/Province"].map(lambda s: STATES.get(s, (None, None))[1])
    d = d.dropna(subset=["lat", "lon", "Factory"]).copy()
    flat, flon = zip(*d["Factory"].map(FACTORIES))
    d["distance_km"] = km(d["lat"], d["lon"], np.array(flat), np.array(flon))
    return d

def outlier_mask(d, k=3.0):
    """True for extreme orders: Units or Cost above Q3 + k * IQR."""
    bad = pd.Series(False, index=d.index)
    for col in ["Units", "Cost"]:
        q1, q3 = d[col].quantile([0.25, 0.75])
        bad |= d[col] > q3 + k * (q3 - q1)
    return bad

def train(d):
    """Train the three models on orders without extreme outliers."""
    d = d[~outlier_mask(d)]
    Xtr, Xte, ytr, yte = train_test_split(d[CAT+NUM], d["lead_days"], test_size=0.2, random_state=42)
    rows, models = [], {}
    for name, est in [("Linear Regression", LinearRegression()),
                      ("Random Forest", RandomForestRegressor(n_estimators=200, min_samples_leaf=20, random_state=42)),
                      ("Gradient Boosting", GradientBoostingRegressor(max_depth=2, random_state=42))]:
        pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT), ("n", StandardScaler(), NUM)])
        models[name] = make_pipeline(pre, est).fit(Xtr, ytr)
        p = models[name].predict(Xte)
        rows.append([name, mean_squared_error(yte, p)**0.5, mean_absolute_error(yte, p), r2_score(yte, p)])
    return models, pd.DataFrame(rows, columns=["model", "RMSE", "MAE", "R2"]).set_index("model")

def route_table(d, min_orders=10):
    d = d.assign(late=d["lead_days"] > LATE_DAYS)
    r = d.groupby(["Factory", "State/Province"]).agg(orders=("Row ID", "size"), days=("lead_days", "mean"),
        late_share=("late", "mean"), dist=("distance_km", "mean")).reset_index()
    return r[r["orders"] >= min_orders].reset_index(drop=True)

def cluster_routes(d, k=4):
    r = route_table(d)
    if len(r) < k:
        return r.assign(cluster=0)
    X = StandardScaler().fit_transform(r[["orders", "days", "late_share", "dist"]])
    r["cluster"] = KMeans(k, n_init=10, random_state=42).fit_predict(X)
    return r

def slow_routes(d, min_orders=10):
    """Routes in the slowest quarter in every year of data."""
    y = d.assign(year=d["Order Date"].dt.year).groupby(["Factory", "State/Province", "year"])["lead_days"] \
         .agg(["size", "mean"]).reset_index()
    y = y[y["size"] >= min_orders]
    y["slow"] = y["mean"] >= y.groupby("year")["mean"].transform(lambda s: s.quantile(0.75))
    g = y.groupby(["Factory", "State/Province"]).agg(years=("year", "nunique"), slow=("slow", "sum"),
        days=("mean", "mean")).reset_index()
    return g[(g["years"] == y["year"].nunique()) & (g["slow"] == g["years"])].sort_values("days", ascending=False)

def congested(d, min_orders=100):
    """High-volume region-product pairs that are slower than average."""
    g = d.groupby(["Region", "Product Name"]).agg(orders=("Row ID", "size"), days=("lead_days", "mean")).reset_index()
    return g[(g["orders"] >= min_orders) & (g["days"] > d["lead_days"].mean())].sort_values("days", ascending=False)

def simulate(d, product, km_per_day=800, freight=0.05, cost_index=None):
    """Compare every factory for one product. km_per_day and freight are ASSUMPTIONS."""
    s = d[d["Product Name"] == product]
    if s.empty:
        return pd.DataFrame()
    cur, idx, out = FACTORY_OF[product], cost_index or {}, []
    base_days, base_late = s["lead_days"].mean(), (s["lead_days"] > LATE_DAYS).mean()
    profit, cost = s["Gross Profit"].sum(), s["Cost"].sum()
    for f, (la, lo) in FACTORIES.items():
        dist = km(s["lat"], s["lon"], la, lo)
        days = (s["lead_days"] + (dist - s["distance_km"]) / km_per_day).clip(lower=0)
        extra_freight = ((dist - s["distance_km"]) / 1000 * freight * s["Units"]).sum()
        extra_cost = cost * (idx.get(f, 1) / idx.get(cur, 1) - 1)
        out.append({"factory": f, "current": f == cur, "orders": len(s), "avg_km": dist.mean(),
                    "avg_days": days.mean(),
                    "time_saved_%": 100 * (base_days - days.mean()) / max(base_days, 1),
                    "late_risk_change_pts": 100 * ((days.round() > LATE_DAYS).mean() - base_late),
                    "profit_change_%": -100 * (extra_freight + extra_cost) / profit,
                    "breakeven_cost_rise_%": 100 * max(-extra_freight, 0) / cost,
                    "orders_closer_%": 100 * (dist < s["distance_km"]).mean()})
    return pd.DataFrame(out)

def recommend(d, speed_weight=0.5, min_orders=30, top_n=None, **kw):
    """Best alternative factory per product.
    score = speed_weight * mean(time saved, late-risk reduction) + (1 - speed_weight) * profit change"""
    out = []
    for p in d["Product Name"].unique():
        t = simulate(d, p, **kw)
        t = t[~t["current"]].copy()
        speed = (t["time_saved_%"] - t["late_risk_change_pts"]) / 2
        t["score"] = speed_weight * speed + (1 - speed_weight) * t["profit_change_%"]
        b = t.loc[t["score"].idxmax()]
        if b["score"] <= 0 or b["time_saved_%"] <= 0:
            continue
        conf = min(1, b["orders"] / 200) * b["orders_closer_%"]
        risk = ("Low data" if b["orders"] < min_orders else "Profit drop" if b["profit_change_%"] < 0
                else "Thin margin of safety" if b["breakeven_cost_rise_%"] < 5 else "OK")
        out.append({"product": p, "from": FACTORY_OF[p], "to": b["factory"], "orders": int(b["orders"]),
                    "time_saved_%": b["time_saved_%"], "late_risk_change_pts": b["late_risk_change_pts"],
                    "profit_change_%": b["profit_change_%"], "breakeven_cost_rise_%": b["breakeven_cost_rise_%"],
                    "confidence_0_100": conf, "risk": risk, "score": b["score"]})
    if not out:
        return pd.DataFrame()
    r = pd.DataFrame(out)
    r["reliable"] = r["orders"] >= min_orders
    r = r.sort_values(["reliable", "score"], ascending=False).drop(columns="reliable").reset_index(drop=True)
    return r.head(top_n) if top_n else r
