# Starter prompts

Prompts from *Your Best Leads Might Be the Worst Ones to Call*, ready to adapt. Replace the [BRACKETED] parts with your own details.

## Leakage audit for my feature list

_Before you train anything, to catch post-treatment columns like meeting minutes sneaking into X._

```text
I am building an uplift model. The treatment is [TREATMENT, e.g. an outbound sales call] and the outcome is [OUTCOME, e.g. subscribed within 30 days]. The treatment decision is made at [WHEN THE DECISION HAPPENS]. Here are my columns with a one-line description of each:

[PASTE COLUMN LIST]

For every column, tell me whether it is known before the treatment decision, only after it, or unclear. Flag anything that could leak the outcome or the treatment, explain why in one sentence, and list the questions I should ask the data owner about the unclear ones.
```

## Check the causal assumptions with my stakeholders

_When you only have observational data and need to find out how the treatment list really gets built._

```text
I am estimating the effect of [TREATMENT] on [OUTCOME] using historical data from [SYSTEM, e.g. our CRM], not a randomized test. Treatment was assigned by [WHO DECIDES, e.g. sales agents picking from a lead list]. Write 8-10 plain-English questions I can ask [STAKEHOLDERS, e.g. sales managers] in a 30-minute meeting to check four assumptions: conditional exchangeability, positivity, consistency and noninterference. Map each question to the assumption it tests, avoid jargon in the questions themselves, and tell me what answer would be a red flag.
```

## Design a randomized holdout for next month

_When you want to check prospectively whether the uplift your model promised actually shows up._

```text
My uplift model ranks [NUMBER] [UNITS, e.g. leads] per month and we act on the top [PERCENT]%. The baseline conversion rate is about [BASE RATE]% and the model predicts an average uplift of about [PREDICTED UPLIFT] percentage points in the top group. Help me design a randomized holdout: how many top-ranked [UNITS] to leave untreated, how long to run it, how to randomize so [TEAM] cannot cherry-pick, and how to compare the result to the model's prediction. Show the sample-size math and keep the business cost of the holdout in view.
```

## Explain uplift segments to a VP

_When you need to turn a segment table into a call/don't-call plan without overselling one lead's score._

```text
Here is a table of estimated average uplift by segment, with 95% intervals and the number of treated [UNITS] behind each estimate:

[PASTE TABLE]

Write a short plain-English summary for [AUDIENCE, e.g. our VP of Sales]: which segments to prioritize, which to leave alone because treatment may hurt, and which are too thin to trust yet. Make it clear these are averages for leads like these, not guarantees about one person, and suggest one next step to validate the plan.
```
