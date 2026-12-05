# Your Best Leads Might Be the Worst Ones to Call

*A hands-on guide to uplift modeling in Python: predicting who you can persuade, not just who will convert.*

![Abstract data art: at a glance a reader sees two bands concentrated around the same seam and understands that both patterns share a source.](assets/hero-81f8d00b.png)
*Image by Shelby Temple*

So you read an uplift modeling intro and nodded along at the sure things, the persuadables, the lost causes and the sleeping dogs. Then you opened a fresh Jupyter notebook. Which column is T? What on earth is W? And why does every tutorial assume you ran an A/B test?

"Wait, so I needed an A/B test this whole time?" Ideally, yes. A randomized test is still the best data you can feed an uplift model. No need to worry if you don't have one, though. Plenty of us start from whatever the CRM logged, and this post shows you exactly what that costs.

By the end of this article, you will have a working uplift model on a realistic B2B lead dataset, a hand-built version to check it against, and a clear idea of where it breaks. It is also the follow-up to *Uplift Modeling: A Quick Introduction* (if your sure things and sleeping dogs are rusty, [this California Management Review piece](https://cmr.berkeley.edu/2025/11/to-treat-or-not-to-treat-five-lessons-learned-from-using-uplift-modeling-to-optimize-marketing-campaigns/) lays out all four segments nicely), so if you remember "Applied Uplift Modeling Example with Python (coming soon)" sitting on that list for a suspiciously long time… yes, this is it.

Here is the plan:

- Build a synthetic lead dataset (on purpose, I promise)
- Get fooled by a naive baseline
- Build two models by hand
- Rebuild it in EconML with T, X, and DR learners
- Make it fight a plain propensity model
- Confess what tripped me up

You need Python 3.10+, `pip install econml` (v0.17.1 at the time of writing), pandas, and scikit-learn. Everything runs top to bottom in one notebook.

So clear your Monday call list, mute Slack, and let's get into it!

> **Follow along:** the notebook, data and code for this post are in [the companion repo](https://github.com/ThatShelbs/uplift-hands-on-your-best-leads-might-be-the-worst-ones-to-call). [Open it in Colab](https://colab.research.google.com/github/ThatShelbs/uplift-hands-on-your-best-leads-might-be-the-worst-ones-to-call/blob/main/notebook.ipynb) to run every example yourself.

## The Scenario: Sales Agents, Leads, and One Outbound Call

We work at Nimbleleaf, a made-up company that sells Ask Leaf, an AI analytics SaaS product. You type a question about your data in plain English and it hands you back a chart. (Yes, an analytics tool getting analyzed. Very meta.) Sales agents work a lead list, the treatment (T) is an outbound call, and the outcome (Y) is whether the prospect subscribes to Ask Leaf. We also track how many licenses they buy, because a 40-seat deal and a 2-seat deal are not the same phone call.

After the call, one of three things happens. The prospect ghosts us, picks up, or picks up and then sits through a virtual meeting (we log how many minutes it ran). Before anyone picks up the phone, we know company net worth, industry, seniority, region, and lead source (ebook form, contacted us directly, or bought from a third-party vendor).

**The Data in 60 Seconds:**

- 20,000 synthetic leads, one row per lead
- Features (X): lead source, seniority, industry, region, and company net worth in $M (all known before anyone dials)
- Treatment (T): `called`, 1 or 0
- Outcomes: `subscribed` (Y1) and `licenses` (Y2)
- KPIs: subscription rate and licenses per lead

Why those two KPIs? Subscription rate is the clean yes/no signal for whether the call persuaded anyone. Licenses is deal size, which is the number sales leaders actually get paid on.

And why synthetic? I wrote the generator, so I know exactly what the call did to every single lead. In other words, I get to grade the models with the answer key. Real data never hands you the answer key.

I baked a story in. Most leads are lost causes. Inbound "contacted us" leads at manager and director level are the persuadables. Cold C-suite leads from vendors are the sleeping dogs, where a call *lowers* their chance of subscribing (turns out executives do not love surprise phone calls).

I baked in confounding too, because agents are not random. They call 70% of contacted-us leads, 30% of ebook leads and only 20% of vendor leads. That is how lead lists work in real life.

Now the dumb mistake. Answered, attended meeting, and meeting duration all happen *after* the call, so they stay out of X. The first time I built something like this, meeting minutes was sitting in my feature list at 4:45 on a Thursday. The AUC jumped into the mid .90s and I was halfway through typing a celebratory Slack message before it clicked. That feature will make your model look like a genius and be completely useless on Monday's lead list, because nobody has had the meeting yet.

![A sales lead row has four layers, and only the purple base contains the information you can use to score a fresh lead before calling.](assets/img2-ce182ba3.png)
*Meeting minutes look great on Thursday. Nobody’s had the meeting on Monday’s lead list yet. Author: Shelby Temple; Made with GPT-6.2 Sol*

Here is the generator:

```python
import numpy as np
import pandas as pd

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

df.head()
```

Run it and the top of the table looks like this:

![A five-row sample of the generated lead data highlights two subscribers, one called and one uncalled, whose simulated call effects are +18 and −3 percentage points.](assets/img3-0e1b8a4f.png)
*A notebook mock-up with two example leads that both subscribed. Author: Shelby Temple; Made with Claude Opus 5.5*

## The Naive Baseline (Put the Confetti Cannon Down)

First, the number your sales leader will ask for in the hallway before you even sit down:

```python
df.groupby("called")["subscribed"].mean()
```

Called leads subscribe at roughly 11.8% and uncalled leads at roughly 4.1%. That is what the generator works out to on paper, and a 20,000-row sample lands close to it. A 7.7 point gap! The call nearly tripled conversions! Somebody book the steakhouse.

Put the confetti cannon down.

The gap splits cleanly once you ask the right question. The naive number compares called leads to uncalled leads, so the effect hiding inside it is the effect on *the leads agents actually called* (the ATT), not the effect on everyone (the ATE). Grinding it out from the generator:

- ATT, the call's effect on the leads that got called: about 5.3 points
- Selection bias, how much more those called leads would have subscribed with no call at all: about 2.4 points
- 5.3 + 2.4 = 7.7, the naive gap

The ATE across all 20,000 leads is only about 2.9 points. ATT beats ATE here because agents mostly dialed inbound leads, which is where the persuadables live. And the 2.4 points of bias? That's agents dialing people who had already emailed us asking for a demo. Of course those people subscribed. They were halfway to the checkout page before the phone rang.

![The leads agents called were already expected to subscribe at about 6.5% without a call, versus 4.1% for uncalled leads, so the call accounts for 5.3 of the 7.7 percentage points.](assets/img4-f6c1beab.png)
*Same 7.7 points, split in two: 2.4 come from who the agents chose to dial, and only 5.3 come from the call itself. The middle card is the counterfactual, which only the generator can see. Author: Shelby Temple; Made with Claude Opus 5.5*

In other words:

- Lead source drives both who gets called and who subscribes
- The naive gap credits the call for sure things and persuadables alike

Most docs and articles strongly encourage building uplift models on A/B or RCT data, and they are right to. Flip a coin for who gets called and agent habits can't leak into the comparison. The called and uncalled groups match on the columns you logged *and* the ones you never thought to log, and a plain difference in means becomes an honest answer. If you can randomize even a slice of the call list, do it.

Without randomization, handling confounding is your job, not the experiment's. Everything below only works if four assumptions hold. In plain English:

- **Conditional exchangeability:** once you know the X columns, who got called is as good as random. No hidden reason left over.
- **Positivity:** every kind of lead has a real chance of being called *and* of not being called. A segment agents call 100% of the time has nobody to compare against.
- **Consistency:** "a call" means one well-defined thing, so a lead's observed outcome really is their outcome under the treatment they got. A 30-second voicemail and a 40-minute demo are not the same treatment.
- **Noninterference:** calling one lead doesn't change another lead's outcome. Three directors at the same company comparing notes over lunch would break this.

My generator satisfies all four on purpose. Your CRM does not hand them to you for free.

## Two Models by Hand: My Workhorse

Before we touch a fancy package, let's build the thing I actually reach for at work. Two models, by hand. (You'll also see it called the T-learner, the "T" is short for "two," per [the Künzel et al. paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC6410831) that formalized the T-, S- and X-learners.) If this is the workhorse, EconML is the show pony. Very neat, does tricks the workhorse can't, and needs a lot of grooming before it goes in the ring.

In plain words:

1. Model 1 learns P(subscribe | X) on called leads only
2. Model 2 learns P(subscribe | X) on uncalled leads only
3. Uplift for every lead = Model 1 minus Model 2

![Called and uncalled leads train separate models, and each new lead gets an uplift score equal to its predicted subscription chance with a call minus its chance without one.](assets/img5-203d96d4.png)
*Two models, by hand: each one learns from its own group, then both score the same lead, and called minus not called is the uplift; Author: Shelby Temple; Made with Claude Opus 5.5*

With about ten lines of code:

```python
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier

features = ["lead_source", "seniority", "industry", "region", "net_worth_m"]
X = pd.get_dummies(df[features], drop_first=True).astype(float)
T = df["called"].values
Y = df["subscribed"].values

X_tr, X_te, T_tr, T_te, Y_tr, Y_te, tau_tr, tau_te = train_test_split(
    X, T, Y, df["true_uplift"].values, test_size=0.3, random_state=42)

gb = dict(n_estimators=100, max_depth=3, min_samples_leaf=50, random_state=42)
m_called = GradientBoostingClassifier(**gb).fit(X_tr[T_tr == 1], Y_tr[T_tr == 1])
m_not = GradientBoostingClassifier(**gb).fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])

uplift_by_hand = m_called.predict_proba(X_te)[:, 1] - m_not.predict_proba(X_te)[:, 1]
print(f"Estimated avg uplift: {uplift_by_hand.mean():.3f} | True: {tau_te.mean():.3f}")
```

Every model in this post uses those same boosting settings (100 trees, depth 3, at least 50 leads per leaf), so nobody wins on tuning luck.

On my run it landed a little above the true ~3 points and put inbound managers and directors at the top of the list. Not bad for ten lines. It doesn't know it's doing causal inference, but it pulls the cart every Monday.

However, each model only sees its own group. Because agents mostly called inbound leads, the training split holds only around 130 called vendor C-suite leads, so every guess the "called" model makes about the sleeping dogs comes from a pretty thin slice of data.

## Same Problem, Now in EconML

[EconML](https://github.com/py-why/econml) is a py-why package (it started in Microsoft Research's ALICE project, MIT license) built around one question: "what is the causal effect of an intervention on an outcome of interest for a sample with a particular set of features?" One vocabulary note before you search the docs: the repo says CATE (conditional average treatment effect), not "uplift." CATE is the *average* effect for leads that share the same features. That is not the same as one lead's individual effect, which you never get to see, because nobody can be called and not called on the same Tuesday. Even in my generator, a single lead's effect is 1, 0 or -1, and `true_uplift` is the average for leads like them. So the four segments are hidden labels. A model can say "inbound directors gain about 18 points on average," not "Dana in Denver is a persuadable."

Every estimator shares one API: construct it, `.fit(Y, T, X=X, W=W)`, then `.effect(X_test)`. X is what you want the effect to vary by. W holds confounders you only want to control for, like agent ID. Here everything goes in X, because we want to target on all of it.

The T-learner first, same idea as the by-hand version:

```python
from econml.metalearners import TLearner, XLearner
from econml.dr import DRLearner
from sklearn.ensemble import GradientBoostingRegressor

reg = lambda: GradientBoostingRegressor(n_estimators=100, max_depth=3, min_samples_leaf=50, random_state=42)
clf = lambda: GradientBoostingClassifier(n_estimators=100, max_depth=3, min_samples_leaf=50, random_state=42)

t_learner = TLearner(models=reg())
t_learner.fit(Y_tr, T_tr, X=X_tr)
t_te = t_learner.effect(X_te)
print(f"TLearner avg uplift: {t_te.mean():.3f}")
```

It lands near the by-hand number, which is a nice sanity check. Now the two learners that use a propensity model:

```python
x_learner = XLearner(models=reg(), propensity_model=clf())
x_learner.fit(Y_tr, T_tr, X=X_tr)
x_te = x_learner.effect(X_te)

dr_learner = DRLearner(model_regression=reg(), model_propensity=clf(),
                       model_final=reg(), cv=5)
dr_learner.fit(Y_tr, T_tr, X=X_tr)
dr_te = dr_learner.effect(X_te)

for name, est in [("By hand", uplift_by_hand), ("TLearner", t_te),
                  ("XLearner", x_te), ("DRLearner", dr_te)]:
    rmse = np.sqrt(np.mean((est - tau_te) ** 2))
    print(f"{name:10s} avg uplift {est.mean():.3f}  RMSE vs truth {rmse:.3f}")
```

Here's why DRLearner is my favorite of the bunch for this problem. Its propensity model learns the agents' habits (70% of contacted-us leads called, 20% of vendor leads), and DRLearner reweights so the handful of called vendor leads count for more instead of getting drowned out. It also blends in the outcome models, so if either the propensity model or the outcome model is specified well, the estimate holds up even when the other one is off. That's the "doubly robust" part.

Be clear about what that insurance covers, though. It protects you from getting one of those helper (nuisance) models wrong. It does nothing about confounders you never logged. If agents picked leads on a hunch that isn't in X, both models are blind to it, and two blind models do not add up to one that can see.

On my run, DRLearner came closest to the truth with the lowest per-lead RMSE, while the T-learners overshot on vendor leads. That's the thin-data problem from the last section showing up in the scoreboard. Here is the answer key they all get graded against, straight from the generator, with how many called leads each segment gets in the training split:

![DRLearner came closest to the simulator’s true call effects, but the inset leaves the other three estimators’ performance unclear.](assets/img6-a6fad381.png)
*The generator’s answer key | Vendor C-suite is the only segment that moves backward when you call, and it has just 127 called leads in training. DRLearner came closest to the truth on this run. Author: Shelby Temple; Made with GPT-6.2 Sol*

Now for the show pony's best trick. `CausalForestDML` gives you a confidence interval for the estimated uplift at every lead's feature profile:

```python
from econml.dml import CausalForestDML

cf = CausalForestDML(model_y=reg(), model_t=clf(), discrete_treatment=True,
                     cv=3, n_estimators=500, random_state=42)
cf.fit(Y_tr, T_tr, X=X_tr)
lb, ub = cf.effect_interval(X_te, alpha=0.05)
```

My two sklearn models will never hand you that. Just be careful how you read it. The interval says how sure we are about the *average* uplift for leads with this profile. It does not say how sure we are that this one person is persuadable. So when a VP asks about a single lead, the honest answer is about leads like them, which still beats a shrug.

## Did It Actually Beat a Propensity Model?

Time for the fair fight. A standard propensity (response) model ranks leads by P(subscribe) and has no idea the call exists, while the uplift model ranks by estimated uplift.

To score them, use an uplift curve (sometimes called a Qini-style curve, which [scikit-uplift's docs](https://www.uplift-modeling.com/en/latest/api/metrics/qini_auc_score.html) trace back to Nicholas Radcliffe in 2007): sort leads by score, walk down the list, and add up the incremental subscribers captured. The diagonal is random calling. Because this data is synthetic, my small helper cheats and uses the true effects. On real data you don't have the answer key, so reach for `DRTester` in `econml.validate` instead, which does calibration, QINI and TOC-style evaluation using doubly robust scores on a validation set. Those scores lean on the same no-hidden-confounders assumption as the model, so on observational data it grades the model on its own terms. On a randomized holdout, it grades it for real.

```python
def uplift_curve(score, true_uplift):
    """Sort by score (best first), then add up the incremental subscribers captured."""
    order = np.argsort(-score)
    gains = np.cumsum(true_uplift[order])
    pct_called = np.arange(1, len(score) + 1) / len(score)
    return pct_called, gains

# response model: just P(subscribe), no idea the call exists
response = clf().fit(X_tr, Y_tr)  # same boosting settings as the uplift models
resp_score = response.predict_proba(X_te)[:, 1]

top = int(0.3 * len(X_te))
for name, s in [("Response", resp_score), ("DRLearner", dr_te)]:
    pct, gains = uplift_curve(s, tau_te)
    print(f"{name:10s} incremental subs in top 30%: {gains[top - 1]:.1f}")
```

I drew the chart below from the generator's exact probabilities rather than one noisy run, so these are the answer-key curves: a perfect uplift ranking (what DRLearner is chasing), a ranking by chance to subscribe (what the response model learns), and random calling. Units are incremental subscribers per 1,000 leads:

![At the 30% call cutoff, ranking by chance to subscribe captures 96% of the extra subscribers a perfect uplift ranking would, and both beat random calling.](assets/img7-58db8331.png)
*At 30% called, the response ranking is neck and neck with perfect uplift. Data from the synthetic lead generator. Author: Shelby Temple; Made with GPT-6.2 Sol*

Plot twist. On my run, the plain response model hung right with DRLearner for the whole top 30% of the list. Neck and neck. That shouldn't shock anyone once you do the math on the generator: a perfect response ranking captures about 96% of the incremental subscribers that a perfect uplift ranking does at that cutoff. Contacted-us leads have the highest base rate *and* the biggest uplift, so both models put them first. That 96% is a property of this generator, where the likeliest buyers are also the most persuadable. Break that link and the response model has a much worse day, which is what the stress test below checks.

That lines up with what I've seen at work. In some scenarios a standard propensity model (response model) is like 95% effective if you have a ton of lost causes, because avoiding lost causes is most of the win. So be sure to explore the tradeoffs versus a more naive baseline.

> "Essentially, all models are wrong, but some are useful." — [George E. P. Box (with Norman Draper, 1987)](https://blogs.sas.com/content/iml/2025/04/02/all-models-are-wrong.html)

So where does uplift earn its keep? The sleeping dogs. Keep walking past roughly the 36% mark and the response model starts dialing vendor C-suite leads, since their 5% base rate beats an ebook manager's 3.5%. Its curve bends down. The uplift model leaves those executives alone and keeps climbing.

![Calling helps every other segment shown, but costs 1.4 subscribers per 1,000 leads when the response model reaches vendor executives.](assets/img8-03f44c5b.png)
*Iteration 2. The response model calls vendor executives early, and the call costs subscribers. Author: Shelby Temple; Made with GPT-6.2 Sol*

Quick extension: refit DRLearner with licenses as the outcome to get uplift in deal size, not just yes/no.

```python
L_tr = df.loc[X_tr.index, "licenses"].values

dr_licenses = DRLearner(model_regression=reg(), model_propensity=clf(),
                        model_final=reg(), cv=5)
dr_licenses.fit(L_tr, T_tr, X=X_tr)
license_uplift = dr_licenses.effect(X_te)
```

The ranking tilts toward high net worth companies, which is the exact conversation your sales leaders want to have.

## Stress Test: Make the Data Messier

My generator is a little too polite. Uplift comes in five flat steps, agents only care about lead source, and the best converters happen to be the most persuadable. One run on one tidy dataset is a story, not a verdict.

So here's a messier version. Agents also chase big logos, uplift drifts smoothly with company size, and a `link` knob sets how chance to subscribe and uplift move together. At 1, likely buyers are also persuadable. At 0, they're unrelated. At -1, likely buyers are sure things who barely need a call.

```python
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
```

Then rerun the contenders on 10 fresh datasets per setting, same boosting settings for everyone, plus an even simpler baseline: two plain logistic regressions.

```python
from sklearn.linear_model import LogisticRegression

def top30_capture(score, tau):
    """Share of the best possible incremental subs captured by calling the top 30%."""
    k = int(0.3 * len(tau))
    return tau[np.argsort(-score)[:k]].sum() / np.sort(tau)[::-1][:k].sum()

rows = []
for link in [1.0, 0.0, -1.0]:
    for seed in range(10):
        X_s, T_s, Y_s, tau_s = make_leads(seed, link)
        Xa, Xb, Ta, Tb, Ya, Yb, ta, tb = train_test_split(
            X_s, T_s, Y_s, tau_s, test_size=0.3, random_state=seed)

        logit = lambda: LogisticRegression(max_iter=1000)
        two_logits = (logit().fit(Xa[Ta == 1], Ya[Ta == 1]).predict_proba(Xb)[:, 1]
                      - logit().fit(Xa[Ta == 0], Ya[Ta == 0]).predict_proba(Xb)[:, 1])
        resp = clf().fit(Xa, Ya).predict_proba(Xb)[:, 1]
        dr = DRLearner(model_regression=reg(), model_propensity=clf(), model_final=reg(), cv=5)
        dr.fit(Ya, Ta, X=Xa)

        for name, s in [("Response", resp), ("Two logits", two_logits), ("DRLearner", dr.effect(Xb))]:
            rows.append({"link": link, "model": name, "capture": top30_capture(s, tb)})

pd.DataFrame(rows).groupby(["link", "model"])["capture"].agg(["mean", "std"]).round(3)
```

Read the `std` column before the `mean` column. If two models sit within a std of each other, that's a tie, not a winner.

Then watch the `link` knob. At 1, the response model should stay close to the uplift models, same as the main run. At -1, it ranks the sure things first, and its capture should drop hard, because the leads most likely to buy are the ones the call barely moves. That is the scenario where uplift modeling earns its paycheck. And if two logistic regressions keep up with DRLearner? Take the win and ship the simpler model.

## What Tripped Me Up

**Neat, not a workhorse:** On paper, I love these models. Day to day? Not so much a workhorse. Cross-fitting, tuning four nuisance models, and explaining W vs. X to a room full of sales managers all eat time. The show pony needs brushing, braiding, and new ribbons before every event.

**Randomize if you possibly can:** The documentation and articles push A/B or RCT data for good reason. Randomization takes care of exchangeability and positivity by design, which is the hardest part of this whole post. Observational data is where most of us start, and those estimates only hold if there are no unobserved confounders. If agents pick leads off a gut feel you never logged ("this guy sounded nice on the webinar"), no estimator will save you, so talk to your sales leaders and subject matter experts about how the call list actually gets built.

## Final Thoughts

Is EconML worth it? I think so, as a challenger and a validator. DRLearner especially, because it handles agent-picked data better than two models by hand. It is still only as good as the columns you logged, so sanity check the no-unobserved-confounders assumption with whoever builds the call list first.

But start with two models by hand and a plain propensity baseline, and make the fancy model earn its stall. If 80% of your lead list is lost causes, a response model probably gets you most of the way there for a fraction of the effort. Want a second opinion? Run the same leads through [CausalML](https://github.com/uber/causalml), Uber's uplift package. Just know what agreement buys you. Two packages agreeing tells you the code probably isn't the problem. It does not tell you the estimate is causal, because both read the same columns and miss the same confounders. The real check is prospective: randomly hold out a slice of next month's top-ranked leads, don't call them, and see if the uplift the model promised actually shows up.

When you're ready for more, check out `econml.policy` for turning uplift into a call/don't-call rule, `shap_values` for explaining it, and `DRTester` for grading it on real data.

And "Applied Uplift Modeling Example with Python" is officially no longer coming soon. I rest my case, and I appreciate the read! Leaving you with one last meme to enjoy:

## Go deeper

- [econml.validate.DRTester](https://www.pywhy.org/EconML/_autosummary/econml.validate.DRTester.html) — the docs for grading uplift scores on real data, where no answer key bails you out (BLP, calibration, and QINI all in one class)

![Distracted boyfriend (the distracted boyfriend format) meme. A city street: the middle character turns to stare, starry-eyed, at a passer-by in sunglasses (left) while its partner glares (right). Text: 7.7-point raw gap / Me with a confetti cannon / 2.9-point true call effect.](assets/meme-74eaf0f1.png)
*It's already loaded. Image by Shelby Temple*
