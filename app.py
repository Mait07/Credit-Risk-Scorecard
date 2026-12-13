"""
Credit Risk Scorecard: Streamlit app
Run locally:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from scorecard import LABELS, SEED, TARGET, Scorecard, WoEBinner, ks_stat, load_and_clean

st.set_page_config(page_title="Credit Risk Scorecard", page_icon="🏦", layout="wide")
FEATURES = ["utilization", "late_90", "late_30_59", "late_60_89", "age",
            "monthly_income", "real_estate_loans", "debt_ratio", "dependents"]
GRADES = [(610, "A", "Lowest risk"), (600, "B", "Low risk"), (590, "C", "Moderate-low"),
          (570, "D", "Moderate"), (550, "E", "Elevated"), (520, "F", "High"), (-np.inf, "G", "Very high")]


@st.cache_resource
def build():
    df = load_and_clean()
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    binner = WoEBinner().fit(X_tr, y_tr)
    sc = Scorecard(600, 50, 20).fit(binner, X_tr, y_tr, FEATURES)
    test = pd.DataFrame({"score": sc.score(X_te).values, "pd": sc.predict_proba(X_te), "default": y_te.values})
    return sc, test


def grade_of(score):
    for cut, g, desc in GRADES:
        if score >= cut:
            return g, desc


sc, test = build()
max_pts = sc.table.groupby("feature")["points"].max()

st.title("🏦 Credit Risk Scorecard")
st.caption("WoE logistic regression scorecard trained on 105,000 borrowers · base 600 = odds 50:1 · +20 points doubles the odds")

st.sidebar.header("⚙️ Lending policy")
cutoff = st.sidebar.slider("Approval cut-off score", 500, 620, 550, 5)
app_rate = (test["score"] >= cutoff).mean()
st.sidebar.metric("Approval rate at this cut-off", f"{app_rate:.0%}")

tab_score, tab_policy, tab_card = st.tabs(["🧮 Score an applicant", "📈 Cut-off & performance", "📋 Scorecard"])

# ---------------- score an applicant ----------------
with tab_score:
    l, m, r = st.columns(3)
    with l:
        age = st.number_input("Age", 18, 100, 35)
        income_known = st.checkbox("Monthly income known", True)
        income = st.number_input("Monthly income ($)", 0, 100000, 5000, step=250, disabled=not income_known)
        dependents = st.number_input("Dependents", 0, 15, 1)
    with m:
        utilization = st.slider("Revolving credit utilisation", 0.0, 1.5, 0.30, 0.01,
                                help="Credit card balances ÷ credit limits")
        debt_ratio = st.slider("Debt ratio (monthly debt payments ÷ income)", 0.0, 2.0, 0.35, 0.01)
        real_estate = st.number_input("Real-estate loans / lines", 0, 20, 1)
    with r:
        late_30 = st.number_input("Times 30–59 days late (last 2 yrs)", 0, 20, 0)
        late_60 = st.number_input("Times 60–89 days late", 0, 20, 0)
        late_90 = st.number_input("Times 90+ days late", 0, 20, 0)

    applicant = pd.DataFrame([{
        "utilization": utilization, "age": age, "late_30_59": late_30, "debt_ratio": debt_ratio,
        "monthly_income": income if income_known else np.nan, "open_credit_lines": 0,
        "late_90": late_90, "real_estate_loans": real_estate, "late_60_89": late_60, "dependents": dependents}])
    pts = sc.points(applicant).iloc[0]
    score = int(pts.sum())
    pd_ = float(sc.score_to_pd(score))
    grade, desc = grade_of(score)
    approved = score >= cutoff

    st.markdown("---")
    c1, c2 = st.columns([1, 1.5])
    with c1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=score, title={"text": f"Grade {grade} · {desc}"},
            gauge={"axis": {"range": [400, 640]}, "bar": {"color": "#222"},
                   "steps": [{"range": [400, 550], "color": "#f4b6a6"}, {"range": [550, 590], "color": "#fde3a7"},
                             {"range": [590, 640], "color": "#b7e4c7"}],
                   "threshold": {"line": {"color": "#4a6fa5", "width": 4}, "value": cutoff}}))
        gauge.update_layout(height=280, margin=dict(t=60, b=10))
        st.plotly_chart(gauge, width="stretch")
        a, b = st.columns(2)
        a.metric("Probability of default", f"{pd_:.1%}")
        b.metric("Decision", "✅ Approve" if approved else "❌ Decline")
        st.caption(f"Blue line = cut-off {cutoff}. Portfolio average default rate: {test['default'].mean():.1%}")
    with c2:
        lost = (max_pts - pts).loc[FEATURES]
        brk = pd.DataFrame({"feature": [LABELS[f] for f in FEATURES], "points": pts.loc[FEATURES].values,
                            "lost": lost.values}).sort_values("lost")
        fig = go.Figure()
        fig.add_bar(y=brk["feature"], x=brk["points"], orientation="h", name="Points earned", marker_color="#4a6fa5")
        fig.add_bar(y=brk["feature"], x=brk["lost"], orientation="h", name="Points lost vs best bin",
                    marker_color="#e4572e")
        fig.update_layout(barmode="stack", height=380, title="Points breakdown: where the score comes from",
                          margin=dict(t=50, b=10), legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, width="stretch")
        worst = brk.sort_values("lost", ascending=False).query("lost > 0").head(3)
        if len(worst):
            st.info("**Main reasons for a lower score:** " +
                    "; ".join(f"{f} (−{int(v)} pts)" for f, v in zip(worst["feature"], worst["lost"])))

# ---------------- policy & performance ----------------
with tab_policy:
    appr = test[test["score"] >= cutoff]
    caught = 1 - appr["default"].sum() / test["default"].sum()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Approval rate", f"{len(appr) / len(test):.1%}")
    k2.metric("Bad rate among approved", f"{appr['default'].mean():.2%}",
              f"{appr['default'].mean() - test['default'].mean():+.2%} vs no scorecard", delta_color="inverse")
    k3.metric("Defaulters rejected", f"{caught:.0%}")
    k4.metric("Good customers rejected", f"{((test['score'] < cutoff) & (test['default'] == 0)).sum() / (test['default'] == 0).sum():.0%}")

    auc = roc_auc_score(test["default"], test["pd"])
    a, b = st.columns(2)
    fpr, tpr, _ = roc_curve(test["default"], test["pd"])
    roc = go.Figure(go.Scatter(x=fpr, y=tpr, name="Scorecard"))
    roc.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash", color="grey"))
    roc.update_layout(title=f"ROC: AUC {auc:.3f} · Gini {2 * auc - 1:.3f} · KS {ks_stat(test['default'], test['pd']):.3f}",
                      xaxis_title="False positive rate", yaxis_title="True positive rate", height=380)
    a.plotly_chart(roc, width="stretch")
    dist = px.histogram(test.assign(outcome=test["default"].map({0: "Repaid", 1: "Defaulted"})), x="score",
                        color="outcome", histnorm="probability density", barmode="overlay", nbins=45,
                        color_discrete_map={"Repaid": "#29b36b", "Defaulted": "#e4572e"},
                        title="Score distribution by outcome (test set)")
    dist.add_vline(x=cutoff, line_dash="dash", annotation_text="cut-off")
    dist.update_layout(height=380)
    b.plotly_chart(dist, width="stretch")

    test["grade"] = test["score"].apply(lambda s: grade_of(s)[0])
    g = test.groupby("grade").agg(borrowers=("default", "size"), actual=("default", "mean"), predicted=("pd", "mean")).reset_index()
    cal = go.Figure([go.Bar(x=g["grade"], y=g["actual"], name="Actual default rate", marker_color="#e4572e"),
                     go.Bar(x=g["grade"], y=g["predicted"], name="Predicted PD", marker_color="#4a6fa5")])
    cal.update_layout(title="Calibration by risk grade", yaxis_tickformat=".0%", height=360)
    st.plotly_chart(cal, width="stretch")

# ---------------- scorecard table ----------------
with tab_card:
    card = sc.table.drop(columns="bin").copy()
    card["feature"] = card["feature"].map(LABELS)
    card = card.rename(columns={"range": "bin", "share": "% of borrowers", "bad_rate": "default rate"})
    pick = st.multiselect("Filter features", card["feature"].unique(), default=list(card["feature"].unique()))
    st.dataframe(card[card["feature"].isin(pick)][["feature", "bin", "% of borrowers", "default rate", "woe", "points"]]
                 .style.format({"% of borrowers": "{:.1%}", "default rate": "{:.1%}", "woe": "{:.3f}"}),
                 width="stretch", hide_index=True, height=520)
    st.download_button("⬇️ Download scorecard (CSV)", card.to_csv(index=False), "scorecard.csv", "text/csv")

st.caption("Portfolio project · Data: Kaggle 'Give Me Some Credit' · Not a real credit decision tool")
