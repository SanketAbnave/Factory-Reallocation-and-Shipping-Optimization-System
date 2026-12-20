import pandas as pd
import streamlit as st

from src import core

st.set_page_config(page_title="Nassau Candy Optimizer", layout="wide")

@st.cache_data
def data():
    return core.load()

@st.cache_data
def scores(d):
    return core.train(d)[1]

d = data()
st.title("Factory Reallocation and Shipping Optimizer")
st.caption("Lead-time changes and freight cost are distance-based assumptions, not measured values.")

sb = st.sidebar
product = sb.selectbox("Product", sorted(d["Product Name"].unique()))
region = sb.selectbox("Region", ["All"] + sorted(d["Region"].unique()))
mode = sb.selectbox("Ship mode", ["All"] + sorted(d["Ship Mode"].unique()))
speed = sb.slider("Priority: profit (0) to speed (1)", 0.0, 1.0, 0.5)
top_n = sb.slider("Top-N recommendations", 1, 15, 10)
kmd = sb.slider("Assumed km per transit day", 300, 1500, 800)
freight = sb.slider("Assumed freight $ per unit per 1,000 km", 0.0, 0.3, 0.05)
with sb.expander("Assumed production cost index"):
    idx = {f: st.slider(f, 0.8, 1.2, 1.0, 0.01) for f in core.FACTORIES}

f = d
if region != "All":
    f = f[f["Region"] == region]
if mode != "All":
    f = f[f["Ship Mode"] == mode]
if f.empty:
    st.info("No orders for this selection.")
    st.stop()

kw = dict(km_per_day=kmd, freight=freight, cost_index=idx)
sim = core.simulate(f, product, **kw)
rec = core.recommend(f, speed_weight=speed, **kw)

t1, t2, t3, t4, t5 = st.tabs(["Simulator", "What-if", "Recommendations", "Risk and impact", "Routes"])

with t1:
    if sim.empty:
        st.info("This product has no orders for the selected region and ship mode.")
    else:
        st.dataframe(sim.round(2), hide_index=True)
        st.subheader("Predicted average lead time (days)")
        st.bar_chart(sim.set_index("factory")["avg_days"])

with t2:
    if not sim.empty:
        cur = sim[sim["current"]].iloc[0]
        others = sim[~sim["current"]]
        best = rec.loc[rec["product"] == product, "to"] if not rec.empty else pd.Series(dtype=str)
        options = list(others["factory"])
        new = st.selectbox("Move to", options, index=options.index(best.iloc[0]) if len(best) else 0)
        row = others[others["factory"] == new].iloc[0]
        st.write(f"Current factory: **{cur['factory']}**")
        a, b, c, e = st.columns(4)
        a.metric("Average days", f"{row['avg_days']:.2f}", f"{row['avg_days'] - cur['avg_days']:+.2f}", delta_color="inverse")
        b.metric("Average distance (km)", f"{row['avg_km']:.0f}", f"{row['avg_km'] - cur['avg_km']:+.0f}", delta_color="inverse")
        c.metric("Late orders, change (points)", f"{row['late_risk_change_pts']:+.1f}")
        e.metric("Gross profit change", f"{row['profit_change_%']:+.1f}%")
        st.bar_chart(pd.DataFrame({"days": [cur["avg_days"], row["avg_days"]]}, index=["Current", "Proposed"]))

with t3:
    if rec.empty:
        st.info("No beneficial moves found.")
    else:
        shown = rec.head(top_n)
        st.metric("Recommendation coverage", f"{100 * len(rec) / f['Product Name'].nunique():.0f}%")
        st.dataframe(shown.round(2), hide_index=True)
        st.bar_chart(shown.set_index("product")["time_saved_%"], horizontal=True)
        st.download_button("Download CSV", shown.to_csv(index=False), "recommendations.csv")

with t4:
    if not sim.empty:
        for _, r in sim[~sim["current"] & (sim["profit_change_%"] < 0)].iterrows():
            st.error(f"Profit alert: moving {product} to {r['factory']} changes gross profit by {r['profit_change_%']:.1f}%")
    bad = rec[rec["risk"] != "OK"] if not rec.empty else rec
    if bad.empty:
        st.success("No high-risk recommendations in this selection.")
    else:
        st.warning(f"{len(bad)} recommendations need review before any move")
        st.dataframe(bad.round(2), hide_index=True)
    st.subheader("Model accuracy (all orders, extreme outliers excluded)")
    st.dataframe(scores(d).round(3))

with t5:
    st.subheader("Route clusters")
    routes = core.cluster_routes(f)
    if routes.empty:
        st.info("No route has 10 or more orders in this selection.")
    else:
        st.scatter_chart(routes.assign(cluster=routes["cluster"].astype(str)), x="dist", y="days", color="cluster", size="orders")
        st.dataframe(routes.round(2), hide_index=True)
    st.subheader("Consistently slow routes")
    st.dataframe(core.slow_routes(f).round(2), hide_index=True)
    st.subheader("Congested region and product pairs")
    st.dataframe(core.congested(f).round(2), hide_index=True)
    st.subheader("Factories")
    st.map(pd.DataFrame(core.FACTORIES, index=["lat", "lon"]).T, size=60000)
