"""NIA Libertad del Sur - Equipment Maintenance & Utilization Decision Support Dashboard."""
from itertools import combinations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, silhouette_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler

from data_utils import REQUIRED_COLUMNS, clean_data, generate_sample_data

st.set_page_config(page_title="NIA Equipment Maintenance Dashboard", layout="wide")
st.title("Equipment Maintenance Patterns and Utilization")
st.caption("National Irrigation Administration (NIA), Libertad del Sur | Data Mining Decision Support Dashboard")


@st.cache_data
def load_sample():
    return generate_sample_data()


# ---------------- Sidebar: data + filters ----------------
st.sidebar.header("Data")
source = st.sidebar.radio("Data source", ["Sample (synthetic demo)", "Upload CSV"])
if source == "Upload CSV":
    up = st.sidebar.file_uploader("CSV with the required columns", type="csv")
    st.sidebar.caption("Required: " + ", ".join(REQUIRED_COLUMNS))
    if up is None:
        st.info("Upload a CSV or switch to the sample data.")
        st.stop()
    raw = pd.read_csv(up)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        st.stop()
else:
    raw = load_sample()
    st.sidebar.warning("Showing SYNTHETIC data for demonstration only.")

df = clean_data(raw[REQUIRED_COLUMNS])
if df.empty:
    st.error("No valid records found after cleaning.")
    st.stop()

st.sidebar.header("Filters")
dmin, dmax = df["date"].min().date(), df["date"].max().date()
dr = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
all_types, all_sites = sorted(df.equipment_type.unique()), sorted(df.site.unique())
types = st.sidebar.multiselect("Equipment type", all_types, default=all_types)
sites = st.sidebar.multiselect("Site", all_sites, default=all_sites)
k_req = st.sidebar.slider("Utilization clusters (k)", 2, 5, 3)

if isinstance(dr, (tuple, list)) and len(dr) == 2:
    df = df[(df.date.dt.date >= dr[0]) & (df.date.dt.date <= dr[1])]
df = df[df.equipment_type.isin(types) & df.site.isin(sites)]
if len(df) < 30:
    st.warning("Too few records after filtering (need at least 30). Widen the filters.")
    st.stop()
df = df.assign(major_repair=(df.downtime_days >= 7).astype(int)).reset_index(drop=True)
if df.major_repair.nunique() < 2:
    st.warning("The selected data has only one outcome class (all or no major repairs). Widen the filters.")
    st.stop()
if df.equipment_id.nunique() < 3:
    st.warning("Need at least 3 equipment units for clustering. Widen the filters.")
    st.stop()


# ---------------- Mining functions ----------------
@st.cache_data
def equipment_clusters(d, k):
    months = max(1, d.date.dt.to_period("M").nunique())
    g = d.groupby(["equipment_id", "equipment_type"]).agg(
        events=("date", "count"), total_hours=("operating_hours", "sum"),
        total_downtime=("downtime_days", "sum"), total_cost=("cost_php", "sum"),
        age=("age_years", "max")).reset_index()
    g["avg_monthly_hours"] = g.total_hours / months
    k = int(min(k, len(g) - 1))
    X = StandardScaler().fit_transform(g[["avg_monthly_hours", "events", "total_downtime", "total_cost"]])
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    g["cluster"] = km.labels_
    order = g.groupby("cluster").avg_monthly_hours.mean().sort_values().index.tolist()
    labels = {2: ["Under-used", "High-use"], 3: ["Under-used", "Moderate", "High-use"],
              4: ["Under-used", "Low-moderate", "High-moderate", "High-use"],
              5: ["Very low use", "Under-used", "Moderate", "High-use", "Very high use"]}[k] if k in (2, 3, 4, 5) else None
    rank = {c: i for i, c in enumerate(order)}
    g["usage_rank"] = g.cluster.map(rank)
    g["utilization_profile"] = g.usage_rank.map(lambda i: labels[i] if labels and i < len(labels) else f"Cluster {i + 1}")
    g["n_clusters"] = len(order)
    sil = silhouette_score(X, km.labels_) if len(set(km.labels_)) > 1 else float("nan")
    return g, sil


@st.cache_data
def breakdown_model(d):
    feats = ["equipment_type", "component", "site", "age_years", "operating_hours", "fuel_liters", "days_since_last_service"]
    X = pd.get_dummies(d[feats], columns=["equipment_type", "component", "site"]).astype(float)
    y = d.major_repair
    minority = int(y.value_counts().min())
    strat = y if minority >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=strat)
    res, cms = [], {}
    rf_final = None
    for name in ["Random Forest", "Logistic Regression"]:
        if name == "Random Forest":
            m = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
            m.fit(Xtr, ytr)
            p = m.predict(Xte)
            rf_final = m
        else:
            sc = StandardScaler().fit(Xtr)
            m = LogisticRegression(max_iter=3000, class_weight="balanced")
            m.fit(sc.transform(Xtr), ytr)
            p = m.predict(sc.transform(Xte))
        res.append({"Model": name, "Accuracy": accuracy_score(yte, p), "Precision": precision_score(yte, p, zero_division=0),
                    "Recall": recall_score(yte, p, zero_division=0), "F1": f1_score(yte, p, zero_division=0)})
        cms[name] = confusion_matrix(yte, p, labels=[0, 1])
    imp = pd.Series(rf_final.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
    imp = imp.rename_axis("feature").reset_index(name="importance")
    # Out-of-fold probabilities so the risk score is not inflated by training data
    folds = min(5, minority)
    if folds >= 2:
        prob = cross_val_predict(RandomForestClassifier(n_estimators=150, random_state=42, class_weight="balanced"),
                                 X, y, cv=folds, method="predict_proba")[:, 1]
    else:
        prob = rf_final.predict_proba(X)[:, 1]
    return pd.DataFrame(res), cms["Random Forest"], imp, prob


@st.cache_data
def rules_table(d, min_support, min_conf, max_len=3):
    """Level-wise Apriori implemented with pandas/numpy (no extra dependency)."""
    items = pd.concat([
        pd.get_dummies("type=" + d.equipment_type.astype(str)),
        pd.get_dummies("component=" + d.component.astype(str)),
        pd.get_dummies("maint=" + d.maintenance_type.astype(str)),
        pd.get_dummies("age=" + pd.cut(d.age_years, [-1, 5, 10, 200], labels=["0-5y", "6-10y", ">10y"]).astype(str)),
        pd.get_dummies("use=" + pd.qcut(d.operating_hours, 3, labels=["low", "mid", "high"], duplicates="drop").astype(str)),
    ], axis=1).astype(bool)
    names, X = list(items.columns), items.values
    freq = {}
    for i in range(len(names)):
        s = X[:, i].mean()
        if s >= min_support:
            freq[frozenset([i])] = s
    current, k = list(freq), 2
    while current and k <= max_len:
        cands = {a | b for a in current for b in current if len(a | b) == k}
        new = {}
        for c in cands:
            s = X[:, list(c)].all(axis=1).mean()
            if s >= min_support:
                new[c] = s
        freq.update(new)
        current, k = list(new), k + 1
    rows = []
    for itemset, s in freq.items():
        if len(itemset) < 2:
            continue
        for r in range(1, len(itemset)):
            for ant in combinations(sorted(itemset), r):
                ant = frozenset(ant)
                cons = itemset - ant
                conf = s / freq[ant]
                lift = conf / freq[cons]
                if conf >= min_conf and lift > 1:
                    rows.append({"antecedents": ", ".join(names[i] for i in sorted(ant)),
                                 "consequents": ", ".join(names[i] for i in sorted(cons)),
                                 "support": round(s, 3), "confidence": round(conf, 3), "lift": round(lift, 3)})
    if not rows:
        return pd.DataFrame(columns=["antecedents", "consequents", "support", "confidence", "lift"])
    return pd.DataFrame(rows).sort_values("lift", ascending=False).reset_index(drop=True)


# ---------------- Shared results ----------------
eq, sil = equipment_clusters(df, k_req)
k = int(eq.n_clusters.iloc[0])
metrics, cm, imp, prob = breakdown_model(df)
df = df.assign(risk_prob=prob)
eq = eq.merge(df.groupby("equipment_id").risk_prob.mean().rename("risk_score").reset_index(), on="equipment_id")
q50, q80 = eq.risk_score.quantile([0.5, 0.8])
eq["risk_level"] = np.where(eq.risk_score >= q80, "High", np.where(eq.risk_score >= q50, "Medium", "Low"))


def action(r):
    high_use, under_used = r.usage_rank == k - 1, r.usage_rank == 0
    if r.risk_level == "High" and high_use:
        return "Inspect now; rotate load to under-used units"
    if r.risk_level == "High":
        return "Schedule preventive inspection within 2 weeks"
    if r.risk_level == "Low" and under_used:
        return "Reassign to active projects"
    if r.risk_level == "Medium":
        return "Shorten service interval; monitor"
    return "Continue routine preventive maintenance"


eq["recommended_action"] = eq.apply(action, axis=1)

# ---------------- Tabs (6 required modules) ----------------
tabs = st.tabs(["1 Data Exploration", "2 Data Mining Analysis", "3 Interactive Visualization",
                "4 Interpretation & Insights", "5 Decision Support", "6 Reporting"])

with tabs[0]:
    st.subheader("Dataset overview")
    c = st.columns(5)
    c[0].metric("Records", f"{len(df):,}")
    c[1].metric("Equipment units", df.equipment_id.nunique())
    c[2].metric("Avg downtime (days)", f"{df.downtime_days.mean():.1f}")
    c[3].metric("Total repair cost (PHP)", f"{df.cost_php.sum():,.0f}")
    c[4].metric("High-risk units", int((eq.risk_level == "High").sum()))
    st.dataframe(df.drop(columns=["risk_prob"]).head(50))
    st.write("**Summary statistics**")
    st.dataframe(df.drop(columns=["risk_prob"]).describe().T)
    st.write("**Missing values (raw data, before cleaning)**")
    st.dataframe(raw[REQUIRED_COLUMNS].isna().sum().rename("missing").to_frame().T)
    col = st.selectbox("Distribution of", ["operating_hours", "downtime_days", "cost_php", "age_years"])
    st.plotly_chart(px.histogram(df, x=col, nbins=30))

with tabs[1]:
    st.subheader("A. Association rules (maintenance patterns, Apriori)")
    a, b = st.columns(2)
    ms = a.slider("Min support", 0.02, 0.5, 0.08, 0.01)
    mc = b.slider("Min confidence", 0.3, 0.95, 0.6, 0.05)
    rules = rules_table(df, ms, mc)
    if len(rules):
        st.dataframe(rules)
    else:
        st.info("No rules found. Lower the thresholds.")
    st.subheader("B. K-means clustering (utilization profiles)")
    st.write(f"Clusters used: **{k}** | Silhouette score: **{sil:.3f}** (closer to 1 = better separated)")
    st.dataframe(eq[["equipment_id", "equipment_type", "utilization_profile", "avg_monthly_hours", "events", "total_downtime", "total_cost"]].round(1))
    st.subheader("C. Breakdown risk classification")
    st.caption("Target: major repair = downtime of 7 days or more. 80/20 train-test split.")
    st.dataframe(metrics.round(3))
    st.write("Random Forest confusion matrix (rows = actual, columns = predicted)")
    st.dataframe(pd.DataFrame(cm, index=["Actual: normal", "Actual: major"], columns=["Pred: normal", "Pred: major"]))
    st.plotly_chart(px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h",
                           title="Top factors associated with major repairs"))

with tabs[2]:
    st.subheader("Explore and compare")
    m = df.assign(month=df.date.dt.to_period("M").dt.to_timestamp()).groupby("month").agg(
        events=("date", "count"), downtime=("downtime_days", "sum")).reset_index()
    a, b = st.columns(2)
    a.plotly_chart(px.line(m, x="month", y="events", title="Maintenance events per month"))
    b.plotly_chart(px.bar(df.groupby(["equipment_type", "component"]).size().reset_index(name="count"),
                          x="equipment_type", y="count", color="component", title="Repair components by equipment type"))
    a, b = st.columns(2)
    a.plotly_chart(px.scatter(eq, x="avg_monthly_hours", y="total_downtime", color="utilization_profile",
                              size="total_cost", hover_name="equipment_id", title="Utilization clusters"))
    b.plotly_chart(px.pie(eq, names="risk_level", title="Risk level distribution", hole=0.4))
    st.write("**Drill-down: single equipment**")
    sel = st.selectbox("Equipment", sorted(eq.equipment_id))
    one = df[df.equipment_id == sel].sort_values("date")
    st.dataframe(one.drop(columns=["risk_prob"]))
    st.plotly_chart(px.bar(one, x="date", y="downtime_days", color="maintenance_type", title=f"{sel} downtime history"))

top_comp = df.groupby("component").downtime_days.sum().idxmax()
top_type = df.groupby("equipment_type").cost_php.sum().idxmax()
emerg = (df.maintenance_type == "Emergency").mean() * 100

with tabs[3]:
    st.subheader("What the analysis shows")
    prof = eq.groupby("utilization_profile").agg(units=("equipment_id", "count"), avg_hours=("avg_monthly_hours", "mean"),
                                                 avg_risk=("risk_score", "mean")).round(2)
    st.markdown(f"""
- **{top_comp}** repairs account for the most downtime days in the selected data.
- **{top_type}** units have the highest total repair cost.
- **{emerg:.1f}%** of maintenance events are emergency repairs, which suggests how much work is reactive.
- Strongest factors linked to major repairs: **{", ".join(imp.feature[:3])}**.
""")
    st.write("**Cluster profiles**")
    st.dataframe(prof)
    st.caption("These are patterns in historical records. They show association, not proof of cause.")

pr = eq.sort_values("risk_score", ascending=False)[["equipment_id", "equipment_type", "utilization_profile", "risk_score", "risk_level", "recommended_action"]].copy()
pr["risk_score"] = pr.risk_score.round(3)

with tabs[4]:
    st.subheader("Priority equipment and recommended actions")
    st.dataframe(pr)
    st.caption("Risk level is a relative ranking: top 20% = High, next 30% = Medium. Final decisions rest with NIA management.")

with tabs[5]:
    st.subheader("Downloadable reports")
    st.download_button("Priority equipment list (CSV)", pr.to_csv(index=False), "priority_equipment.csv", "text/csv")
    if len(rules):
        st.download_button("Association rules (CSV)", rules.to_csv(index=False), "association_rules.csv", "text/csv")
    summary = f"""# NIA Equipment Maintenance Summary
Records: {len(df)} | Units: {df.equipment_id.nunique()} | High-risk units: {(eq.risk_level == 'High').sum()}
Top downtime component: {top_comp}
Highest-cost equipment type: {top_type}
Silhouette (k={k}): {sil:.3f}
Best model F1: {metrics.F1.max():.3f}
"""
    st.download_button("Summary report (Markdown)", summary, "summary.md", "text/markdown")
    st.code(summary)
