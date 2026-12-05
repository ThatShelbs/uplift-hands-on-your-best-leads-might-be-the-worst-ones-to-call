# Your Best Leads Might Be the Worst Ones to Call

*A hands-on guide to uplift modeling in Python: predicting who you can persuade, not just who will convert.*

![Abstract data art: at a glance a reader sees two bands concentrated around the same seam and understands that both patterns share a source.](assets/hero-81f8d00b.png)
*Image by Shelby Temple*

So you read an uplift modeling intro and nodded along at the sure things, the persuadables, the lost causes and the sleeping dogs. Then you opened a fresh Jupyter notebook. Which column is T? What on earth is W? And why does every tutorial assume you ran an A/B test?

"Wait, so I needed an A/B test this whole time?" No need to worry. Almost nobody runs one before building these.

By the end of this article, you will have a working uplift model on a realistic B2B lead dataset, a hand-built version to check it against, and a clear idea of where it breaks. It is also the follow-up to *Uplift Modeling: A Quick Introduction*, so if you remember "Applied Uplift Modeling Example with Python (coming soon)" sitting on that list for a suspiciously long time… yes, this is it.

Here is the plan:

- Build a synthetic lead dataset (on purpose, I promise)
- Get fooled by a naive baseline
- Build two models by hand
- Rebuild it in EconML with T, X, and DR learners
- Make it fight a plain propensity model
- Confess what tripped me up

You need Python 3.10+, `pip install econml` (v0.17.1 at the time of writing), pandas, and scikit-learn. Everything runs top to bottom in one notebook.

So grab a cup of coffee and let's get started!

## The Scenario: Sales Agents, Leads, and One Outbound Call

We sell an analytics SaaS product. Sales agents work a lead list, the treatment (T) is an outbound call, and the outcome (Y) is whether the prospect subscribes. We also track how many licenses they buy, because a 40-seat deal and a 2-seat deal are not the same phone call.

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

The true average effect I baked in is about 3 points (2.9 if you grind it out by hand). The other ~5 points came from agents dialing people who had already emailed us asking for a demo. Of course those people subscribed. They were halfway to the checkout page before the phone rang.

![A sales report walks back a 7.7-point claim and gives the call about 3 points of credit because agents favored leads who had already reached out.](assets/img4-d60cba93.png)
*The naive 7.7-point gap, itemized: about 4.7 points came from who the agents chose to call, and the call itself earned about 3; Author: Shelby Temple; Made with Claude Opus 5.5*

In other words:

- Lead source drives both who gets called and who subscribes
- The naive gap credits the call for sure things and persuadables alike

Most docs and articles strongly encourage building uplift models on A/B or RCT data. In practice almost everyone uses them on observational data like this, which means handling confounding is your job, not the experiment's.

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

m_called = GradientBoostingClassifier(max_depth=3, random_state=42).fit(X_tr[T_tr == 1], Y_tr[T_tr == 1])
m_not = GradientBoostingClassifier(max_depth=3, random_state=42).fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])

uplift_by_hand = m_called.predict_proba(X_te)[:, 1] - m_not.predict_proba(X_te)[:, 1]
print(f"Estimated avg uplift: {uplift_by_hand.mean():.3f} | True: {tau_te.mean():.3f}")
```

On my run it landed a little above the true ~3 points and put inbound managers and directors at the top of the list. Not bad for ten lines. It doesn't know it's doing causal inference, but it pulls the cart every Monday.

However, each model only sees its own group. Because agents mostly called inbound leads, the training split holds only around 130 called vendor C-suite leads, so every guess the "called" model makes about the sleeping dogs comes from a pretty thin slice of data.

## Same Problem, Now in EconML

[EconML](https://github.com/py-why/econml) is a py-why package (it started in Microsoft Research's ALICE project, MIT license) built around one question: "what is the causal effect of an intervention on an outcome of interest for a sample with a particular set of features?" One vocabulary note before you search the docs: the repo says CATE (conditional average treatment effect), not "uplift." At the lead or segment level, CATE *is* uplift.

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

Here's why DRLearner is my favorite of the bunch for this problem. Its propensity model learns the agents' habits (70% of contacted-us leads called, 20% of vendor leads), and DRLearner reweights so the handful of called vendor leads count for more instead of getting drowned out. It also blends in the outcome models, so if either the propensity side or the outcome side is right, the estimate holds up. That's the "doubly robust" part, and it is exactly the insurance you want when a human picked who got the call.

On my run, DRLearner came closest to the truth with the lowest per-lead RMSE, while the T-learners overshot on vendor leads. That's the thin-data problem from the last section showing up in the scoreboard.

![A good-looking average can hide individual misses, and DRLearner has the lowest per-lead error of the four estimators shown.](assets/img6-370bbf09.png)
*The scoreboard's average can look dead on while one lead is too high and another too low. Per-lead RMSE counts both misses, and on that measure DRLearner finishes first. (Dot positions show the order from my run, not exact values.); Author: Shelby Temple; Made with Claude Opus 5.5*

Now for the show pony's best trick. `CausalForestDML` gives you a confidence interval for every lead:

```python
from econml.dml import CausalForestDML

cf = CausalForestDML(model_y=reg(), model_t=clf(), discrete_treatment=True,
                     cv=3, n_estimators=500, random_state=42)
cf.fit(Y_tr, T_tr, X=X_tr)
lb, ub = cf.effect_interval(X_te, alpha=0.05)
```

My two sklearn models will never hand you that. When a VP asks "how sure are you this lead is persuadable?", an interval is a much better answer than a shrug.

## Did It Actually Beat a Propensity Model?

Time for the fair fight. A standard propensity (response) model ranks leads by P(subscribe) and has no idea the call exists, while the uplift model ranks by estimated uplift.

To score them, use an uplift curve (sometimes called a Qini-style curve, which [scikit-uplift's docs](https://www.uplift-modeling.com/en/latest/api/metrics/qini_auc_score.html) trace back to Nicholas Radcliffe in 2007): sort leads by score, walk down the list, and add up the incremental subscribers captured. The diagonal is random calling. Because this data is synthetic, my small helper cheats and uses the true effects. On real data you don't have the answer key, so reach for `DRTester` in `econml.validate` instead, which does calibration, QINI and TOC-style evaluation using doubly robust scores on a validation set.

```python
def uplift_curve(score, true_uplift):
    """Sort by score (best first), then add up the incremental subscribers captured."""
    order = np.argsort(-score)
    gains = np.cumsum(true_uplift[order])
    pct_called = np.arange(1, len(score) + 1) / len(score)
    return pct_called, gains

# response model: just P(subscribe), no idea the call exists
response = GradientBoostingClassifier(max_depth=3, random_state=42).fit(X_tr, Y_tr)
resp_score = response.predict_proba(X_te)[:, 1]

top = int(0.3 * len(X_te))
for name, s in [("Response", resp_score), ("DRLearner", dr_te)]:
    pct, gains = uplift_curve(s, tau_te)
    print(f"{name:10s} incremental subs in top 30%: {gains[top - 1]:.1f}")
```

![Uplift and propensity beat random calling early, then propensity dips while uplift keeps climbing, and all three meet at 100%.](assets/img7-991e48b3.png)
*Uplift curves for three call orders: DRLearner, the plain response model and random calling. They stay neck and neck through the top 30%, split once the sleeping dogs show up, and end at the same total. Illustrative values. Author: Shelby Temple; Made with Claude Opus 5.5*

Plot twist. On my run, the plain response model hung right with DRLearner for the whole top 30% of the list. Neck and neck. That shouldn't shock anyone once you do the math on the generator: a perfect response ranking captures about 96% of the incremental subscribers that a perfect uplift ranking does at that cutoff. Contacted-us leads have the highest base rate *and* the biggest uplift, so both models put them first.

That lines up with what I've seen at work. In some scenarios a standard propensity model (response model) is like 95% effective if you have a ton of lost causes, because avoiding lost causes is most of the win. So be sure to explore the tradeoffs versus a more naive baseline.

> "Essentially, all models are wrong, but some are useful." — [George E. P. Box (with Norman Draper, 1987)](https://blogs.sas.com/content/iml/2025/04/02/all-models-are-wrong.html)

So where does uplift earn its keep? The sleeping dogs. Keep walking past roughly the 36% mark and the response model starts dialing vendor C-suite leads, since their 5% base rate beats an ebook manager's 3.5%. Its curve bends down. The uplift model leaves those executives alone and keeps climbing.

![In this illustrative top-30% call list, sleeping dogs make up 3% of the leads DRLearner selects and 12% of the leads the response model selects.](assets/img8-d38a3e8e.png)
*Iteration 2.; So where does uplift earn its keep?; The sleeping dogs. (illustrative data); Author: Shelby Temple; Made with GPT-6.2 Sol*

Quick extension: refit DRLearner with licenses as the outcome to get uplift in deal size, not just yes/no.

```python
L_tr = df.loc[X_tr.index, "licenses"].values

dr_licenses = DRLearner(model_regression=reg(), model_propensity=clf(),
                        model_final=reg(), cv=5)
dr_licenses.fit(L_tr, T_tr, X=X_tr)
license_uplift = dr_licenses.effect(X_te)
```

The ranking tilts toward high net worth companies, which is the exact conversation your sales leaders want to have.

## What Tripped Me Up

**Neat, not a workhorse:** On paper, I love these models. Day to day? Not so much a workhorse. Cross-fitting, tuning four nuisance models, and explaining W vs. X to a room full of sales managers all eat time. The show pony needs brushing, braiding, and new ribbons before every event.

**RCT docs, observational reality:** The documentation and articles really encourage building on A/B or RCT data, while practically everyone is using observational data. These estimates only hold if there are no unobserved confounders. If agents pick leads off a gut feel you never logged ("this guy sounded nice on the webinar"), no estimator will save you, so talk to your sales leaders and subject matter experts about how the call list actually gets built.

## Final Thoughts

Is EconML worth it? I think so, as a challenger and a validator. DRLearner especially, because it was built for agent-picked, observational data like this. Just sanity check the no-unobserved-confounders assumption with whoever builds the call list first.

But start with two models by hand and a plain propensity baseline, and make the fancy model earn its stall. If 80% of your lead list is lost causes, a response model probably gets you most of the way there for a fraction of the effort. Want a second opinion? Run the same leads through [CausalML](https://github.com/uber/causalml), Uber's uplift package. Two packages agreeing beats one package acting confident.

When you're ready for more, check out `econml.policy` for turning uplift into a call/don't-call rule, `shap_values` for explaining it, and `DRTester` for grading it on real data.

And "Applied Uplift Modeling Example with Python" is officially no longer coming soon. I rest my case, and I appreciate the read! Leaving you with one last meme to enjoy:

## Go deeper

- [econml.validate.DRTester](https://www.pywhy.org/EconML/_autosummary/econml.validate.DRTester.html) — the docs for grading uplift scores on real data, where no answer key bails you out (BLP, calibration, and QINI all in one class)

![Distracted boyfriend (the distracted boyfriend format) meme. A city street: the middle character turns to stare, starry-eyed, at a passer-by in sunglasses (left) while its partner glares (right). Text: 7.7-point raw gap / Me with a confetti cannon / 2.9-point true call effect.](assets/meme-74eaf0f1.png)
*It's already loaded. Image by Shelby Temple*
