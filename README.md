# Your Best Leads Might Be the Worst Ones to Call

*A hands-on guide to uplift modeling in Python: predicting who you can persuade, not just who will convert.*

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ThatShelbs/uplift-hands-on-your-best-leads-might-be-the-worst-ones-to-call/blob/main/notebook.ipynb)

The hands-on companion to the article by Shelby Temple: the whole post as a Jupyter notebook, with the code, data and images to run it and rebuild every chart yourself.

## What you'll learn

- Split a naive called-vs-uncalled gap into the call's real effect (ATT) and selection bias
- Spot post-treatment leakage before it fools you with a too-good AUC
- Build a two-model uplift model and a doubly robust learner with plain scikit-learn
- Grade uplift scores against an answer key and compare them to a response model at a fixed call budget
- Stress-test when a plain response model is good enough and when uplift earns its keep

## Run it

**In your browser:** [open `notebook.ipynb` in Google Colab](https://colab.research.google.com/github/ThatShelbs/uplift-hands-on-your-best-leads-might-be-the-worst-ones-to-call/blob/main/notebook.ipynb) and run the cells top to bottom.

**On your machine** (Python 3.10+):

```bash
git clone https://github.com/ThatShelbs/uplift-hands-on-your-best-leads-might-be-the-worst-ones-to-call.git
cd uplift-hands-on-your-best-leads-might-be-the-worst-ones-to-call
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyterlab
jupyter lab notebook.ipynb
```

`python make_data.py` rebuilds the data files on their own.

## What's inside

| Path | What it is |
| --- | --- |
| `notebook.ipynb` | the full article with runnable cells |
| `article.md` | the article as plain Markdown |
| `data/` | the CSV files behind the charts |
| `make_data.py` | makes the rest of the data |
| `code/` | the main examples as standalone scripts |
| `prompts/starter_prompts.md` | prompts from the post, ready to adapt |
| `assets/` | every image in the article |
| `requirements.txt` | the Python packages the code uses |

## License

MIT: see `LICENSE`. Images are credited in `assets/credits.md`.
