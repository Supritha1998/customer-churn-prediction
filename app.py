"""Streamlit demo: enter customer details -> churn probability, risk level, action.
The form is built from the columns the model was trained on.
Run:  streamlit run app.py
"""
import joblib
import pandas as pd
import streamlit as st

from ecom_utils import RETENTION_ACTIONS, risk_segment

st.set_page_config(page_title="Customer Churn Prediction", page_icon="🛒", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("models/churn_model.joblib")


bundle = load_model()
pipe, threshold = bundle["pipeline"], bundle["threshold"]
high_threshold = bundle["high_threshold"]
raw_features, num_stats, cat_options = (
    bundle["raw_features"], bundle["num_stats"], bundle["cat_options"])

# Maximum value shown in the form for specific inputs (overrides the dataset maximum).
MAX_LIMITS = {"Tenure": 48, "CashbackAmount": 300}
# Minimum value allowed for specific inputs (overrides the dataset minimum).
MIN_LIMITS = {"CashbackAmount": 1}
# Inputs shown as a plain textbox where the value is typed in (no +/- buttons).
TEXT_INPUTS = {"CashbackAmount"}
# Step size for specific number inputs.
STEP_OVERRIDES = {"WarehouseToHome": 1.0, "CashbackAmount": 1.0}

LABELS = {
    "Tenure": "Tenure (months)", "CityTier": "City tier",
    "WarehouseToHome": "Warehouse to home distance", "HourSpendOnApp": "Hours spent on app",
    "SatisfactionScore": "Satisfaction score",
    "Complain": "Complaint last month",
    "OrderAmountHikeFromlastYear": "Order amount hike from last year (%)",
    "CouponUsed": "Coupons used last month", "OrderCount": "Orders last month",
    "DaySinceLastOrder": "Days since last order", "CashbackAmount": "Average cashback",
    "PreferredLoginDevice": "Preferred login device", "PreferredPaymentMode": "Preferred payment mode",
    "Gender": "Gender",
}

# One-click example customers (so the demo is not always "Low")
PRESETS = {
    # long-time, happy, recent buyer with good cashback
    "Loyal customer": dict(Tenure=24, WarehouseToHome=10.0, SatisfactionScore=5, Complain="No",
                           DaySinceLastOrder=2, CashbackAmount="200"),
    # new customer, so-so satisfaction, raised a complaint
    "Needs attention": dict(Tenure=2, WarehouseToHome=15.0, SatisfactionScore=3, Complain="Yes",
                            DaySinceLastOrder=4, CashbackAmount="100"),
    # brand-new, unhappy, complained, far from warehouse, inactive for a week, low cashback
    "Likely to leave": dict(Tenure=1, WarehouseToHome=20.0, SatisfactionScore=1, Complain="Yes",
                            DaySinceLastOrder=8, CashbackAmount="80"),
}


def apply_preset(name):
    for feat, val in PRESETS[name].items():
        if feat in raw_features:
            st.session_state[f"in_{feat}"] = val

st.title("🛒 Customer Churn Prediction")
st.caption(f"Model: {bundle['model_name']} | Low < {threshold:.0%} <= Medium < {high_threshold:.0%} <= High "
           f"(cut-offs tuned on past customers)")

st.write("**Quick fill with a sample profile:**")
pc = st.columns([1, 1, 1, 3])
for col, pname in zip(pc, PRESETS):
    col.button(pname, on_click=apply_preset, args=(pname,))

cols = st.columns(3)
values, binary, errors = {}, set(), []
for i, name in enumerate(raw_features):
    box, label = cols[i % 3], LABELS.get(name, name)
    if name in cat_options:
        values[name] = box.selectbox(label, cat_options[name], key=f"in_{name}")
    else:
        lo, hi, med = num_stats[name]
        lo = MIN_LIMITS.get(name, lo)
        hi = MAX_LIMITS.get(name, hi)
        med = min(med, hi)
        if name in TEXT_INPUTS:
            typed = box.text_input(label, value=f"{med:g}", key=f"in_{name}", help=f"Enter a value from {lo:g} to {hi:g}")
            try:
                num = float(typed.strip())
                if not lo <= num <= hi:
                    raise ValueError
                values[name] = num
            except ValueError:
                values[name] = med
                errors.append(f"{label}: please enter a number between {lo:g} and {hi:g}.")
        elif lo == 0 and hi == 1:                      # yes/no flag such as Complain
            binary.add(name)
            values[name] = box.selectbox(label, ["No", "Yes"], key=f"in_{name}")
        elif float(lo).is_integer() and float(hi).is_integer() and float(med).is_integer() \
                and hi - lo <= 100:
            values[name] = box.slider(label, int(lo), int(hi), int(med), key=f"in_{name}")
        else:
            values[name] = box.number_input(label, float(lo), float(hi), float(med),
                                            step=STEP_OVERRIDES.get(name, max((hi - lo) / 100, 0.01)),
                                            key=f"in_{name}")

if st.button("Predict churn risk", type="primary"):
    if errors:
        for msg in errors:
            st.error(msg)
        st.stop()
    row = {k: (int(v == "Yes") if k in binary else v) for k, v in values.items()}
    row = pd.DataFrame([row])[raw_features]

    prob = float(pipe.predict_proba(row)[0, 1])
    segment = risk_segment(prob, threshold, high_threshold)
    colour = {"Low": "green", "Medium": "orange", "High": "red"}[segment]

    m1, m2, m3 = st.columns(3)
    m1.metric("Churn probability", f"{prob:.1%}")
    m2.markdown(f"### Risk level: :{colour}[{segment}]")
    m3.metric("Model decision", "Likely to churn" if segment != "Low" else "Likely to stay")
    st.progress(min(prob, 1.0))
    st.caption(f"Average churn rate in this data is about 17%. Scores below {threshold:.0%} are "
               f"treated as Low risk, {threshold:.0%} to {high_threshold:.0%} as Medium, "
               f"and {high_threshold:.0%} or more as High.")
    st.info(f"**Suggested retention action:** {RETENTION_ACTIONS[segment]}")
