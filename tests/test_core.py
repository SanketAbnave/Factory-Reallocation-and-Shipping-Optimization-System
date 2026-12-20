from src import core

d = core.load()

def test_all_orders_loaded():
    assert len(d) == 10194 and d["Factory"].notna().all()

def test_lead_time_range():
    assert d["lead_days"].between(0, 11).all()

def test_current_factory_has_no_change():
    t = core.simulate(d, "Wonka Gum")
    cur = t[t["current"]].iloc[0]
    assert abs(cur["time_saved_%"]) < 1e-6 and abs(cur["profit_change_%"]) < 1e-6

def test_recommendations_save_time():
    r = core.recommend(d)
    assert (r["time_saved_%"] > 0).all() and (r["from"] != r["to"]).all()

def test_small_selection_does_not_crash():
    s = d[(d["Product Name"] == "Nerds")]
    core.recommend(s)
    core.cluster_routes(s)
    core.slow_routes(s)
