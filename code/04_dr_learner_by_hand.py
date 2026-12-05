# DR learner by hand vs. a response model, from "Your Best Leads Might Be the Worst Ones to Call"

"""DRLearner's recipe in plain scikit-learn, graded on the answer key,
then the fair fight against a plain response model at a 30% call budget."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import KFold, train_test_split

if not Path("data/leads.csv").exists():
    raise SystemExit("No data yet. Run: python code/01_generate_leads.py")

leads = pd.read_csv("data/leads.csv")
features = ["lead_source", "seniority", "industry", "region", "net_worth_m"]
X = pd.get_dummies(leads[features], drop_first=True).astype(float)
T = leads["called"].values
Y = leads["subscribed"].values

X_tr, X_te, T_tr, T_te, Y_tr, Y_te, tau_tr, tau_te = train_test_split(
    X, T, Y, leads["true_uplift"].values, test_size=0.3, random_state=42)

gb = dict(n_estimators=100, max_depth=3, min_samples_leaf=50, random_state=42)

# --- Two models by hand, for comparison ---
m_called = GradientBoostingClassifier(**gb).fit(X_tr[T_tr == 1], Y_tr[T_tr == 1])
m_not = GradientBoostingClassifier(**gb).fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])
uplift_by_hand = m_called.predict_proba(X_te)[:, 1] - m_not.predict_proba(X_te)[:, 1]

# --- DR learner by hand ---
# Step 1: cross-fit the helper models
propensity = np.zeros(len(X_tr))
pred_if_called = np.zeros(len(X_tr))
pred_if_not = np.zeros(len(X_tr))

for fit_idx, score_idx in KFold(n_splits=5, shuffle=True, random_state=42).split(X_tr):
    X_fit, T_fit, Y_fit = X_tr.iloc[fit_idx], T_tr[fit_idx], Y_tr[fit_idx]
    X_score = X_tr.iloc[score_idx]

    call_model = GradientBoostingClassifier(**gb).fit(X_fit, T_fit)
    propensity[score_idx] = call_model.predict_proba(X_score)[:, 1]

    called_model = GradientBoostingRegressor(**gb).fit(X_fit[T_fit == 1], Y_fit[T_fit == 1])
    not_called_model = GradientBoostingRegressor(**gb).fit(X_fit[T_fit == 0], Y_fit[T_fit == 0])
    pred_if_called[score_idx] = called_model.predict(X_score)
    pred_if_not[score_idx] = not_called_model.predict(X_score)

# Step 2: doubly robust score (rarely called leads get weighted up)
propensity = np.clip(propensity, 0.01, 0.99)
dr_score = (pred_if_called - pred_if_not
            + T_tr * (Y_tr - pred_if_called) / propensity
            - (1 - T_tr) * (Y_tr - pred_if_not) / (1 - propensity))

# Step 3: final model on the score
dr_te = GradientBoostingRegressor(**gb).fit(X_tr, dr_score).predict(X_te)

print("Scoreboard vs. the answer key")
for name, estimate in [("By hand", uplift_by_hand), ("DR by hand", dr_te)]:
    rmse = np.sqrt(np.mean((estimate - tau_te) ** 2))
    print(f"  {name:10s} avg uplift {estimate.mean():.3f}  RMSE vs truth {rmse:.3f}")

# --- The fair fight: response model vs. uplift at a 30% call budget ---
resp_score = GradientBoostingClassifier(**gb).fit(X_tr, Y_tr).predict_proba(X_te)[:, 1]

top = int(0.3 * len(X_te))
best_possible = np.sort(tau_te)[::-1][:top].sum()

print("\nIncremental subscribers captured by calling the top 30%")
for name, score in [("Response", resp_score), ("By hand", uplift_by_hand), ("DR by hand", dr_te)]:
    gained = tau_te[np.argsort(-score)[:top]].sum()
    print(f"  {name:10s} {gained:.1f} ({gained / best_possible:.0%} of perfect)")
