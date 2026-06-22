"""
Streamlit app — the deployable interface for the loan approval system.

This is mostly UI plumbing (boilerplate), but note what it does NOT do: it never
calls .fit() — it only loads the already-trained models via predict.py. This
separation (train offline, serve a frozen model) is the actual production pattern;
retraining inside a web request is a common beginner mistake this avoids.
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.config_loader import load_config
from src.predict import predict_application

config = load_config()

st.set_page_config(
    page_title=config["streamlit"]["page_title"],
    page_icon=config["streamlit"]["page_icon"],
    layout="centered",
)

st.title("🏦 2-Stage Loan Approval & Valuation System")
st.caption(
    "Stage 1 (Logistic Regression) decides approve/reject. "
    "Stage 2 (Linear Regression) — run only if approved — predicts the loan amount."
)

with st.form("application_form"):
    st.subheader("Applicant Information")

    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=80, value=35)
        income = st.number_input("Annual Income ($)", min_value=0, value=60000, step=1000)
        credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=680)
        employment_length = st.number_input("Employment Length (years)", min_value=0, max_value=50, value=5)

    with col2:
        debt_to_income = st.slider("Debt-to-Income Ratio", min_value=0.0, max_value=0.6, value=0.2, step=0.01)
        requested_amount = st.number_input("Requested Amount ($)", min_value=500, value=15000, step=500)
        loan_purpose = st.selectbox(
            "Loan Purpose",
            ["debt_consolidation", "home_improvement", "major_purchase", "medical", "small_business"],
        )
        has_existing_default = st.checkbox("Has existing default on record?")

    submitted = st.form_submit_button("Evaluate Application", use_container_width=True)

if submitted:
    applicant = {
        "age": age,
        "income": income,
        "credit_score": credit_score,
        "employment_length": employment_length,
        "debt_to_income": debt_to_income,
        "loan_purpose": loan_purpose,
        "requested_amount": requested_amount,
        "has_existing_default": int(has_existing_default),
    }

    result = predict_application(applicant)

    st.divider()
    st.subheader("Result")

    if result["approved"]:
        st.success(f"✅ **Approved** — confidence: {result['approval_probability']:.1%}")
        st.metric(
            label="Predicted Loan Amount",
            value=f"${result['predicted_amount']:,.2f}",
            delta=f"{result['predicted_amount'] / requested_amount:.0%} of requested ${requested_amount:,.0f}",
        )
        st.caption(
            "This amount comes from Stage 2, which was trained only on historically "
            "approved applicants — see README for why that's a deliberate modeling choice."
        )
    else:
        st.error(f"❌ **Rejected** — approval probability: {result['approval_probability']:.1%}")
        st.caption("Stage 2 does not run for rejected applicants — there's no amount to predict.")

st.divider()
with st.expander("How this works (model internals)"):
    st.markdown("""
    **Stage 1 — Approval (Logistic Regression):**
    Trained on the full applicant population. Outputs a probability of approval;
    applicants above 50% are approved.

    **Stage 2 — Amount (Linear Regression):**
    Trained *only* on historically approved applicants. This is a deliberate
    handling of selection bias: there's no ground-truth loan amount for rejected
    applicants, so the model's accuracy claims only apply to the population that
    would pass Stage 1.

    **Prediction clipping:** Stage 2's raw output is clipped to `[0, requested_amount]`
    since a real bank never lends more than requested or a negative amount.
    """)
