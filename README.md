# 🏦 2-Stage Loan Approval & Valuation System
 
## 📘 Building a Two-Stage ML Pipeline That Mirrors Real Bank Decisions
 
I built this to explore a question that's more subtle than it looks: how does a
bank actually decide *both* whether to approve a loan *and* how much to lend?
Most tutorial projects treat this as one prediction. I wanted to model it as
two separate decisions - because that's what it actually is, and because doing
it wrong (training one model on the wrong population) is a realistic mistake
worth understanding deeply rather than avoiding by accident.
 
The result is a system where Stage 1 decides approve/reject on the full
applicant population, and Stage 2 - running only for approved applicants -
predicts the loan amount. The interesting part isn't the code, it's the
decision underneath it: Stage 2 can *only* be trained on people who were
approved, since there's no ground-truth amount for someone who was rejected.
That's a selection bias problem, and handling it explicitly (rather than
ignoring it) was the actual goal of this project.
 
---
 
## 🧠 Skills I Developed
 
### **Two-Stage Model Architecture**
- Designing a pipeline where Stage 2 is conditionally gated on Stage 1's output,
  both at training time and at inference time
- Understanding *why* a single combined model (predict amount, or 0 if rejected)
  is the wrong framing for this problem
- Recognizing selection bias as a real, common issue - not a bug, a property of
  the data - and choosing to make it explicit in the code rather than hide it
  behind a silent NaN
### **Interpretable Modeling Tradeoffs**
- Choosing Logistic Regression and Linear Regression over higher-accuracy
  black-box alternatives (Random Forest, Gradient Boosting) specifically because
  every prediction needs to be explainable by pointing at a coefficient
- Reading log-odds coefficients from Stage 1 and translating them into plain-English
  statements about what drives approval
- Understanding what's lost in that tradeoff: a tree-based model would likely
  score higher on raw accuracy, but at the cost of explainability
### **sklearn Pipeline Design**
- Building a shared `ColumnTransformer` preprocessing pipeline (scaling +
  one-hot encoding) reused identically across both stages
- Structuring the project so models are trained offline and the Streamlit app
  only loads frozen `.pkl` files - never retrains inside a web request
- Writing an EDA notebook *before* the modeling code, so every architectural
  decision (class weighting, the hard ceiling on loan amount) is backed by a
  chart, not a guess
### **Streamlit App Development**
- Building a form-based UI with grouped inputs and conditional result rendering
- Surfacing model internals (approval probability, why Stage 2 didn't run for
  rejected applicants) directly in the UI instead of hiding them
- Clipping model output to real-world constraints (a bank never lends more than
  requested or a negative amount) post-prediction
---
 
## ⚡ What I Built
 
- Synthetic loan applicant dataset with deliberately realistic, explainable
  feature relationships (no black-box data - every correlation is documented)
- Stage 1: Logistic Regression approval classifier, trained on the full population
- Stage 2: Linear Regression amount predictor, trained only on the approved subset
- Shared preprocessing pipeline (scaling + encoding) used identically by both stages
- EDA notebook documenting the analysis that drove every modeling decision
- Streamlit app chaining both stages end-to-end with model-internals explanation
- YAML-driven config - no hardcoded paths or parameters in the modeling code
---
 
## 🛠️ Tech Stack
 
| Layer | Technology |
|---|---|
| Modeling | scikit-learn (Logistic Regression, Linear Regression) |
| Preprocessing | ColumnTransformer (StandardScaler + OneHotEncoder) |
| Config | PyYAML |
| Frontend | Streamlit |
| Analysis | Jupyter, pandas, matplotlib, seaborn |
 
---
 
## 🚀 Run It
 
```bash
git clone https://github.com/lucckkyyy/Loan_Approval_System.git
cd Loan_Approval_System
pip install -r requirements.txt
 
# Generate the dataset
python data/generate_dataset.py
 
# Train both stages (prints metrics + coefficients)
python -m src.train_stage1
python -m src.train_stage2
 
# Launch the app
streamlit run app.py
```
 
---
 
## 🚀 The Learning Outcome
 
The real lesson from this project wasn't a library or a framework - it was
realizing that Stage 2's accuracy claims only hold *conditional on already
being approved*. That's an easy thing to get wrong silently (just train on
whatever rows have a non-null target and never think about it again), and an
easy thing to explain well once you've actually sat with why it's true. Linear
models were a deliberate choice too: trading a few points of accuracy for the
ability to point at a real coefficient and say exactly what it means turned
out to matter more here than squeezing out marginal performance gains.
 
---
 
*Author: Aryan Rajguru*
