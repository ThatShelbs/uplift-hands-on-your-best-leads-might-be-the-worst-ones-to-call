# Two models by hand (the T-learner), from "Your Best Leads Might Be the Worst Ones to Call"

"""Two gradient boosting models, one per group, and uplift = the difference."""
from pathlib import Path

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

if not Path("data/leads.csv").exists():
    raise SystemExit("No data yet. Run: python code/01_generate_leads.py")

leads = pd.read_csv("data/leads.csv")

# Only columns known BEFORE anyone dials
features = ["lead_source", "seniority", "industry", "region", "net_worth_m"]
X = pd.get_dummies(leads[features], drop_first=True).astype(float)
T = leads["called"].values
Y = leads["subscribed"].values

X_tr, X_te, T_tr, T_te, Y_tr, Y_te, tau_tr, tau_te = train_test_split(
    X, T, Y, leads["true_uplift"].values, test_size=0.3, random_state=42)

gb = dict(n_estimators=100, max_depth=3, min_samples_leaf=50, random_state=42)
m_called = GradientBoostingClassifier(**gb).fit(X_tr[T_tr == 1], Y_tr[T_tr == 1])
m_not = GradientBoostingClassifier(**gb).fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])

uplift_by_hand = m_called.predict_proba(X_te)[:, 1] - m_not.predict_proba(X_te)[:, 1]
print(f"Estimated avg uplift: {uplift_by_hand.mean():.3f} | True: {tau_te.mean():.3f}")

# Segment view: how many called leads each guess is built on
test_leads = leads.loc[X_te.index].copy()
test_leads["by_hand_uplift"] = uplift_by_hand
train_called = leads.loc[X_tr.index].groupby(["lead_source", "seniority"])["called"].sum()

segments = test_leads.groupby(["lead_source", "seniority"])[["true_uplift", "by_hand_uplift"]].mean() * 100
segments["called_in_training"] = train_called
print(segments.round(1).sort_values("true_uplift", ascending=False))
