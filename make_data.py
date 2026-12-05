"""Make the kit's data files. Run it from the repository root: python make_data.py"""

from pathlib import Path

Path("data").mkdir(exist_ok=True)


# data/leads.csv: One row per synthetic B2B lead for Ask Leaf, made by the post's generator (seed 42), including the true_uplift answer key and the post-call columns that must stay out of X.
from pathlib import Path

import numpy as np
import pandas as pd

# Same generator as the post, same seed, so your numbers match mine
rng = np.random.default_rng(42)
n = 20_000

df = pd.DataFrame({
    "lead_source": rng.choice(["ebook_form", "contacted_us", "vendor"], n, p=[0.45, 0.20, 0.35]),
    "seniority": rng.choice(["individual", "manager", "director", "c_suite"], n, p=[0.35, 0.30, 0.22, 0.13]),
    "industry": rng.choice(["retail", "finance", "healthcare", "manufacturing", "tech"], n),
    "region": rng.choice(["NA", "EMEA", "APAC", "LATAM"], n, p=[0.45, 0.30, 0.15, 0.10]),
    "net_worth_m": np.round(rng.lognormal(mean=4, sigma=1.2, size=n), 1),
})

src, sen = df["lead_source"], df["seniority"]
mid_level = sen.isin(["manager", "director"])

# baseline chance of subscribing if we never call
base_p = (0.02
          + src.map({"contacted_us": 0.08, "ebook_form": 0.01, "vendor": 0.0})
          + sen.map({"c_suite": 0.03, "director": 0.015, "manager": 0.005, "individual": 0.0}))

# the TRUE uplift from a call (the answer key we pretend not to have)
true_uplift = np.select(
    [(src == "contacted_us") & mid_level,     # persuadables
     (src == "contacted_us") & ~mid_level,
     (src == "ebook_form") & mid_level,
     (src == "vendor") & (sen == "c_suite")], # sleeping dogs
    [0.18, 0.05, 0.02, -0.03],
    default=0.005,                            # lost causes
)

# agents are not random: inbound leads get called way more often
p_call = src.map({"contacted_us": 0.70, "ebook_form": 0.30, "vendor": 0.20})
df["called"] = rng.binomial(1, p_call)

# potential outcomes share one random draw, then we only observe one of them
u = rng.random(n)
sub_if_not_called = (u < base_p).astype(int)
sub_if_called = (u < base_p + true_uplift).astype(int)
df["subscribed"] = np.where(df["called"] == 1, sub_if_called, sub_if_not_called)
df["true_uplift"] = true_uplift

# bigger companies buy more seats
seats = 1 + rng.poisson(1 + np.log1p(df["net_worth_m"]))
df["licenses"] = df["subscribed"] * seats

# POST-treatment columns: they only exist after the call. Keep them out of X!
df["answered"] = df["called"] * rng.binomial(1, 0.45, n)
df["attended_meeting"] = df["answered"] * rng.binomial(1, np.where(df["subscribed"] == 1, 0.8, 0.3))
df["meeting_minutes"] = df["attended_meeting"] * np.round(rng.gamma(2, np.where(df["subscribed"] == 1, 20, 8)))

Path("data").mkdir(exist_ok=True)
df.to_csv("data/leads.csv", index=False)
