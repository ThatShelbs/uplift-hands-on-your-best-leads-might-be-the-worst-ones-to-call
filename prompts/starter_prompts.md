# Starter prompts

Prompts from *Your Best Leads Might Be the Worst Ones to Call*, ready to adapt. Replace the [BRACKETED] parts with your own details.

## Map my columns to Y, T, X and W

_Use it when you open a fresh notebook on your own data and aren't sure which column goes where._

```text
I'm building an uplift model in Python. My treatment is [THE ACTION, e.g. an outbound sales call] and my outcome is [THE OUTCOME, e.g. subscribed yes/no]. Here are my columns and when each one gets recorded: [PASTE COLUMN NAMES + A SHORT NOTE ON WHEN EACH IS KNOWN]. Sort every column into Y (outcome), T (treatment), X (features I want the effect to vary by), W (confounders I only want to control for), or DROP. Flag anything recorded after the treatment as post-treatment leakage and explain in one sentence why it has to stay out.
```

## Leakage check before I celebrate

_Use it when your model's AUC suddenly looks too good to be true._

```text
My [MODEL TYPE] predicting [OUTCOME] just jumped to an AUC of [NUMBER]. My features are: [FEATURE LIST]. The model will score [WHAT GETS SCORED, e.g. Monday's new lead list] at [WHEN, e.g. before anyone is contacted]. Go through each feature and tell me whether it would actually be available at scoring time. Rank the most likely leaks first and suggest one quick test that would confirm each one.
```

## Explain uplift results to sales leaders

_Use it when you need to turn an uplift ranking into a short call/don't-call story for a non-technical room._

```text
Write a five-sentence summary for [AUDIENCE, e.g. regional sales managers] explaining the results of an uplift model on [YOUR LEAD LIST]. The naive called-vs-uncalled gap was [NAIVE GAP] points. The model estimates the call's true effect at about [ESTIMATE] points. The biggest persuadable segment is [SEGMENT], and calling [SLEEPING DOG SEGMENT] appears to lower conversion. Use plain language, no jargon like CATE or propensity, and end with one concrete action for next week.
```

## Design a holdout to check the model

_Use it when you have an uplift model on observational data and want a small experiment to prove it out._

```text
I built an uplift model on observational data where [WHO DECIDES, e.g. agents] chose who got [TREATMENT]. I want a small randomized holdout to check it without hurting [BUSINESS METRIC] too much. My weekly volume is [NUMBER] leads, and the baseline conversion rate is about [RATE]. Propose a holdout design (what share to hold out, for how long, and which segments to stratify by), the metric to compare, and a rough sample-size check. List the assumptions I should confirm with [STAKEHOLDER] first.
```
