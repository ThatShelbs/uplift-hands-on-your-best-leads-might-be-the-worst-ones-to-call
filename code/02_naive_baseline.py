# Naive gap vs. ATT, ATE and selection bias, from "Your Best Leads Might Be the Worst Ones to Call"

"""The hallway number, then the honest split of it using the answer key."""
from pathlib import Path

import pandas as pd

if not Path("data/leads.csv").exists():
    raise SystemExit("No data yet. Run: python code/01_generate_leads.py")

leads = pd.read_csv("data/leads.csv")

# The number your sales leader asks for in the hallway
rates = leads.groupby("called")["subscribed"].mean()
naive_gap = rates[1] - rates[0]
print(f"Called: {rates[1]:.1%} | Not called: {rates[0]:.1%} | Naive gap: {naive_gap * 100:.1f} pts")

# ATT: the call's effect on the leads agents actually called
att = leads.loc[leads["called"] == 1, "true_uplift"].mean()

# ATE: the call's effect if we had called everyone
ate = leads["true_uplift"].mean()

# The rest of the gap is agents dialing people who were buying anyway
selection_bias = naive_gap - att

print(f"ATT:            {att * 100:.1f} pts")
print(f"Selection bias: {selection_bias * 100:.1f} pts")
print(f"ATE:            {ate * 100:.1f} pts")

# The culprit: lead source drives both who gets called and who subscribes
print(leads.groupby("lead_source")[["called", "subscribed"]].mean().round(3))
