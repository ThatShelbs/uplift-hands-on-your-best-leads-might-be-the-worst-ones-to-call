# Uplift model vs. a plain response model, from "Your Best Leads Might Be the Worst Ones to Call"

"""Rank leads three ways (response model, two models by hand, DR learner by hand)
and compare incremental subscribers captured using the synthetic answer key.

Run from the repo root:  python code/04_uplift_vs_response.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split

if not Path("data/leads.csv").exists():
    raise SystemExit("No data yet. Run: python code/01_generate_leads.py")

leads = pd.read_csv("data/leads.csv")

features = ["lead_source", "seniority", "industry", "region", "net_worth_m"]
X = pd.get_dummies(leads[features], drop_first=True).astype(float)
T = leads["called"].values
Y = leads["subscribed"].values

X_tr, X_te, T_tr, T_te, Y_tr, Y_te, tau_tr, tau_te = train_test_split(
    X, T, Y, leads["true_uplift"].values, test_size=0.3, random_state=42)

# Two models by hand
m_called = GradientBoostingClassifier(max_depth=3, random_state=42).fit(X_tr[T_tr == 1], Y_tr[T_tr == 1])
m_not = GradientBoostingClassifier(max_depth=3, random_state=42).fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])
uplift_by_hand = m_called.predict_proba(X_te)[:, 1] - m_not.predict_proba(X_te)[:, 1]

# Doubly robust learner by hand (no cross-fitting, to keep it short)
propensity = GradientBoostingClassifier(max_depth=3, min_samples_leaf=50, random_state=42).fit(X_tr, T_tr)
p_call = np.clip(propensity.predict_proba(X_tr)[:, 1], 0.05, 0.95)
mu_called = m_called.predict_proba(X_tr)[:, 1]
mu_not = m_not.predict_proba(X_tr)[:, 1]
dr_score = (mu_called - mu_not
            + T_tr * (Y_tr - mu_called) / p_call
            - (1 - T_tr) * (Y_tr - mu_not) / (1 - p_call))
final_model = GradientBoostingRegressor(max_depth=3, min_samples_leaf=50, random_state=42).fit(X_tr, dr_score)
dr_te = final_model.predict(X_te)

# Response model: just P(subscribe), no idea the call exists
response = GradientBoostingClassifier(max_depth=3, random_state=42).fit(X_tr, Y_tr)
resp_score = response.predict_proba(X_te)[:, 1]

# Walk down each ranked list and add up the true incremental subscribers
for cutoff in [0.1, 0.3, 0.5, 0.7]:
    n_top = int(cutoff * len(X_te))
    print(f"Top {cutoff:.0%} of the list:")
    for name, score in [("Response model", resp_score),
                        ("Two models by hand", uplift_by_hand),
                        ("DR learner by hand", dr_te)]:
        order = np.argsort(-score)
        captured = tau_te[order[:n_top]].sum()
        print(f"   {name:20s} {captured:6.1f} incremental subscribers")
    print(f"   {'Random calling':20s} {tau_te.sum() * cutoff:6.1f} incremental subscribers")
