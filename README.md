# 2-Stage Loan Approval & Valuation System

A two-stage machine learning system that mirrors how a real bank evaluates loan
applications: first decide **whether** to approve, then — only for approved
applicants — decide **how much** to lend.

```
Applicant data
      │
      ▼
┌─────────────────┐
│  Stage 1         │   Logistic Regression
│  Approve/Reject  │   trained on ALL applicants
└────────┬─────────┘
         │ approved?
    ┌────┴────┐
    │ yes     │ no
    ▼         ▼
┌─────────────────┐   ┌──────────┐
│  Stage 2         │   │ Rejected │
│  Loan Amount      │   │ (stop)   │
│  Linear Regression│   └──────────┘
│  trained ONLY on │
│  approved subset │
└─────────────────┘
```

## Why two stages instead of one

A single model predicting "loan amount, or 0 if rejected" conflates two different
questions with two different answers spaces (binary decision vs. continuous dollar
amount) and forces one algorithm to be good at both. Splitting them lets each stage
use the model best suited to its problem, and — more importantly — makes a real
modeling issue **explicit instead of hidden**: see below.

## The core decision: selection bias in Stage 2

`approved_amount` only exists for applicants who were actually approved — there is
no ground truth for "what would this rejected applicant have received." Training
Stage 2 on the approved subset means:

- Its R² / MAE describe accuracy **conditional on passing Stage 1**, not for the
  general applicant population.
- This is the practical version of the textbook "Heckman selection" problem in
  econometrics — handled here by being explicit about the subset rather than
  trying to correct for it statistically (a reasonable simplification for a
  portfolio project; a production system at a real bank would likely go further).

This is the one thing about this project worth being able to explain unprompted.

## Models

| Stage | Problem | Model | Why |
|-------|---------|-------|-----|
| 1 | Approve / Reject | Logistic Regression | Coefficients map directly to log-odds — defensible feature importance, not a black box |
| 2 | Loan Amount | Linear Regression | Coefficients are dollars-per-std-dev once features are scaled — directly interpretable |

Both stages deliberately favor interpretability over raw accuracy. A gradient-boosted
model would likely score higher on both stages' metrics, but the tradeoff was chosen
on purpose: every prediction this system makes can be explained in plain English by
pointing at a coefficient, which matters more for a lending decision than a few
points of accuracy.

## Results (on synthetic test set, see Data section)

**Stage 1 (Logistic Regression):**
- Accuracy: 0.757 · ROC AUC: 0.831 · F1: 0.743
- Top driver: `credit_score` (positive), `has_existing_default` and
  `debt_to_income` (negative) — matches domain intuition.

**Stage 2 (Linear Regression, approved subset only):**
- R²: 0.94 · MAE: ~$713 · RMSE: ~$958
- Top driver: `requested_amount` (mechanically caps the ceiling), then `income`.

## Data

Real loan datasets (e.g. LendingClub) require Kaggle access and are large/messy.
Instead, `data/generate_dataset.py` generates a **synthetic dataset with
deliberately realistic feature relationships** baked in (credit score, income, and
debt-to-income ratio drive approval probability via a logistic function; approved
amount scales with applicant strength and is capped by requested amount). This is a
standard technique for portfolio projects, and it has a real advantage: you can
explain *exactly* how the ground-truth relationships were constructed, not just
the model fit on top of them.

```bash
python data/generate_dataset.py   # regenerates data/loan_applications.csv
```

## Project structure

```
loan-approval-system/
├── config/config.yaml          # all settings — paths, features, model params
├── data/
│   ├── generate_dataset.py     # synthetic data generator
│   └── loan_applications.csv   # generated dataset
├── notebooks/
│   └── 01_eda_and_experimentation.ipynb
├── src/
│   ├── config_loader.py        # YAML -> dict
│   ├── data_loader.py          # CSV loading + train/test split
│   ├── preprocessing.py        # scaling + one-hot encoding pipeline
│   ├── train_stage1.py         # approval classifier
│   ├── train_stage2.py         # amount regressor (approved subset only)
│   └── predict.py              # chains both stages for inference
├── models/                      # trained .pkl files (gitignored, regenerate locally)
├── app.py                       # Streamlit UI
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt

# 1. Generate the dataset
python data/generate_dataset.py

# 2. Train both stages (prints metrics + top coefficients)
python -m src.train_stage1
python -m src.train_stage2

# 3. Launch the app
streamlit run app.py
```

## Honest limitations

- Synthetic data, not real loan records — the relationships are realistic by
  construction, but a real dataset would have messier, noisier, less linear
  patterns than what's baked in here.
- Linear models were chosen for interpretability over maximum accuracy — a
  gradient-boosted model would likely outperform both stages on raw metrics.
- Stage 2's selection bias is acknowledged, not statistically corrected (no
  Heckman two-step correction or inverse-probability weighting applied).
