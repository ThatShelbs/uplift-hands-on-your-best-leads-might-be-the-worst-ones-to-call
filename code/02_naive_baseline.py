# The naive called-vs-uncalled gap, from "Your Best Leads Might Be the Worst Ones to Call"

"""Compare the naive called-vs-uncalled gap with the true effect baked into the data.

Run from the repo root:  python code/02_naive_baseline.py
"""
from pathlib import Path

import pandas as pd

if not Path("data/leads.csv").exists():
    raise SystemExit("No data yet. Run: python code/01_generate_leads.py")

leads = pd.read_csv("data/leads.csv")

rates = leads.groupby("called")["subscribed"].mean()
naive_gap = rates[1] - rates[0]
true_effect = leads["true_uplift"].mean()

print(f"Called leads subscribe at:   {rates[1]:.1%}")
print(f"Uncalled leads subscribe at: {rates[0]:.1%}")
print(f"Naive gap:   {naive_gap * 100:.1f} points")
print(f"True effect: {true_effect * 100:.1f} points")
print(f"Head start the call got credit for: {(naive_gap - true_effect) * 100:.1f} points")

# The confounder: lead source drives both who gets called and who subscribes
print()
print(leads.groupby("lead_source")[["called", "subscribed"]].mean().round(3))
