# Stress test on messier leads, from "Your Best Leads Might Be the Worst Ones to Call"

"""Rerun the contenders on messier leads: 10 seeds x 3 settings of the link knob.
Heads up: this fits a lot of boosted models. Expect roughly 10 minutes on a laptop.
Change range(10) to range(3) below for a quick look."""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, train_test_split

gb = dict(n_estimators=100, max_depth=3, min_samples_leaf=50, random_state=42)


def make_leads(seed, link=1.0, n=20_000):
    """Messier leads. link=1: likely buyers are also persuadable.
    link=-1: likely buyers are sure things who barely need a call."""
    rng = np.random.default_rng(seed)
    src = rng.choice(["ebook_form", "contacted_us", "vendor"], n, p=[0.45, 0.20, 0.35])
    sen = rng.choice(["individual", "manager", "director", "c_suite"], n, p=[0.35, 0.30, 0.22, 0.13])
    worth = np.round(rng.lognormal(mean=4, sigma=1.2, size=n), 1)

    size = (np.log1p(worth) - 4) / 1.2                    # rough company-size score
    intent = np.select([src == "contacted_us", src == "vendor"], [1.0, -1.0], 0.0) + 0.3 * size
    base_p = 1 / (1 + np.exp(3.0 - 0.8 * intent))         # chance to subscribe with no call

    # smooth, uneven uplift instead of five flat steps
    uplift = (0.04 + 0.03 * link * intent + 0.02 * np.sin(2 * size)
              - 0.06 * ((src == "vendor") & (sen == "c_suite")))
    uplift = np.clip(uplift, -base_p, 1 - base_p)         # keep probabilities legal

    # agents chase intent AND big logos; nobody is a 0% or 100% call (positivity)
    p_call = np.clip(1 / (1 + np.exp(0.8 - 1.2 * intent - 0.5 * size)), 0.05, 0.95)
    called = rng.binomial(1, p_call)

    u = rng.random(n)
    subscribed = np.where(called == 1, u < base_p + uplift, u < base_p).astype(int)
    X = pd.get_dummies(pd.DataFrame({"lead_source": src, "seniority": sen, "net_worth_m": worth}),
                       drop_first=True).astype(float)
    return X, called, subscribed, uplift


rows = []
for link in [1.0, 0.0, -1.0]:
    for seed in range(10):
        X_s, T_s, Y_s, tau_s = make_leads(seed, link)
        Xa, Xb, Ta, Tb, Ya, Yb, ta, tb = train_test_split(
            X_s, T_s, Y_s, tau_s, test_size=0.3, random_state=seed)

        # Contender 1: response model, no idea the call exists
        resp = GradientBoostingClassifier(**gb).fit(Xa, Ya).predict_proba(Xb)[:, 1]

        # Contender 2: two plain logistic regressions
        logit_called = LogisticRegression(max_iter=1000).fit(Xa[Ta == 1], Ya[Ta == 1])
        logit_not = LogisticRegression(max_iter=1000).fit(Xa[Ta == 0], Ya[Ta == 0])
        two_logits = logit_called.predict_proba(Xb)[:, 1] - logit_not.predict_proba(Xb)[:, 1]

        # Contender 3: DR learner by hand (3 folds to keep the runtime sane)
        propensity = np.zeros(len(Xa))
        pred_if_called = np.zeros(len(Xa))
        pred_if_not = np.zeros(len(Xa))
        for fit_idx, score_idx in KFold(n_splits=3, shuffle=True, random_state=seed).split(Xa):
            X_fit, T_fit, Y_fit = Xa.iloc[fit_idx], Ta[fit_idx], Ya[fit_idx]
            X_score = Xa.iloc[score_idx]
            propensity[score_idx] = GradientBoostingClassifier(**gb).fit(X_fit, T_fit).predict_proba(X_score)[:, 1]
            pred_if_called[score_idx] = GradientBoostingRegressor(**gb).fit(
                X_fit[T_fit == 1], Y_fit[T_fit == 1]).predict(X_score)
            pred_if_not[score_idx] = GradientBoostingRegressor(**gb).fit(
                X_fit[T_fit == 0], Y_fit[T_fit == 0]).predict(X_score)

        propensity = np.clip(propensity, 0.01, 0.99)
        dr_score = (pred_if_called - pred_if_not
                    + Ta * (Ya - pred_if_called) / propensity
                    - (1 - Ta) * (Ya - pred_if_not) / (1 - propensity))
        dr = GradientBoostingRegressor(**gb).fit(Xa, dr_score).predict(Xb)

        # Share of the best possible incremental subs captured by calling the top 30%
        k = int(0.3 * len(tb))
        best = np.sort(tb)[::-1][:k].sum()
        for name, score in [("Response", resp), ("Two logits", two_logits), ("DR by hand", dr)]:
            rows.append({"link": link, "model": name, "capture": tb[np.argsort(-score)[:k]].sum() / best})

        print(f"link={link:+.0f} seed={seed} done")

# Read std before mean: within one std of each other is a tie, not a winner
results = pd.DataFrame(rows)
print(results.groupby(["link", "model"])["capture"].agg(["mean", "std"]).round(3))
