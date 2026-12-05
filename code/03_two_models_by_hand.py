# Two models by hand (T-learner), from "Your Best Leads Might Be the Worst Ones to Call"

"""Fit one model on called leads and one on uncalled leads. Uplift = the difference.

Run from the repo root:  python code/03_two_models_by_hand.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

if not Path("data/leads.csv").exists():
    raise SystemExit("No data yet. Run: python code/01_generate_leads.py")

leads = pd.read_csv("data/leads.csv")

# Only features we know BEFORE anyone dials
features = ["lead_source", "seniority", "industry", "region", "net_worth_m"]
X = pd.get_dummies(leads[features], drop_first=True).astype(float)
T = leads["called"].values
Y = leads["subscribed"].values

X_tr, X_te, T_tr, T_te, Y_tr, Y_te, tau_tr, tau_te = train_test_split(
    X, T, Y, leads["true_uplift"].values, test_size=0.3, random_state=42)

m_called = GradientBoostingClassifier(max_depth=3, random_state=42).fit(X_tr[T_tr == 1], Y_tr[T_tr == 1])
m_not = GradientBoostingClassifier(max_depth=3, random_state=42).fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])

uplift_by_hand = m_called.predict_proba(X_te)[:, 1] - m_not.predict_proba(X_te)[:, 1]
rmse = np.sqrt(np.mean((uplift_by_hand - tau_te) ** 2))
print(f"Estimated avg uplift: {uplift_by_hand.mean():.3f} | True: {tau_te.mean():.3f} | RMSE: {rmse:.3f}")

# Who lands at the top of the list?
test_segments = leads.loc[X_te.index, ["lead_source", "seniority"]].copy()
test_segments["estimated"] = uplift_by_hand
test_segments["true"] = tau_te
by_segment = (test_segments.groupby(["lead_source", "seniority"])[["estimated", "true"]]
              .mean().round(3).sort_values("estimated", ascending=False))
print()
print(by_segment)
