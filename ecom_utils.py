"""Shared helpers: loading, cleaning, feature engineering, risk segments (e-commerce churn).

The code adapts to the columns actually present in your file: the Kaggle dataset
exists in a full version (~20 columns) and reduced versions (fewer columns).
"""
import pandas as pd

# every column the project knows how to use; only those present in your file are used
NUMERIC_RAW = ["Tenure", "CityTier", "WarehouseToHome", "HourSpendOnApp",
               "SatisfactionScore",
               "Complain", "OrderAmountHikeFromlastYear", "CouponUsed", "OrderCount",
               "DaySinceLastOrder", "CashbackAmount"]

CATEGORICAL_COLS = ["PreferredLoginDevice", "PreferredPaymentMode", "Gender"]

# The Kaggle file uses different labels for the same category
LABEL_FIXES = {
    "PreferredLoginDevice": {"Phone": "Mobile Phone"},
    "PreferredPaymentMode": {"COD": "Cash on Delivery", "CC": "Credit Card"},
    "PreferedOrderCat": {"Mobile": "Mobile Phone"},
}


def engineered_names(columns) -> list:
    """Names of engineered features that can be built from the available columns."""
    c = set(columns)
    out = []
    if {"HourSpendOnApp", "OrderCount"} <= c:
        out.append("EngagementScore")
    if {"CouponUsed", "OrderCount"} <= c:
        out.append("CouponDependence")
    if {"CashbackAmount", "OrderCount"} <= c:
        out.append("CashbackPerOrder")
    if {"Complain", "SatisfactionScore"} <= c:
        out.append("ComplainLowSat")
    if "Tenure" in c:
        out.append("NewCustomer")
    if {"DaySinceLastOrder", "Tenure"} <= c:
        out.append("RecencyRatio")
    return out


def get_schema(columns) -> dict:
    c = set(columns)
    num_raw = [x for x in NUMERIC_RAW if x in c]
    cat = [x for x in CATEGORICAL_COLS if x in c]
    return {"num_raw": num_raw, "cat": cat, "eng": engineered_names(c),
            "raw": num_raw + cat}


def load_data(path: str) -> pd.DataFrame:
    """Read the CSV or Excel file. For Excel, pick the sheet that contains 'Churn'."""
    if str(path).lower().endswith((".xlsx", ".xls")):
        sheets = pd.read_excel(path, sheet_name=None)
        for df in sheets.values():
            if "Churn" in [str(c).strip() for c in df.columns]:
                return df
        raise ValueError("No sheet with a 'Churn' column found in the Excel file.")
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning that does not need statistics from the data.
    Missing values are imputed later inside the Pipeline (no leakage)."""
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    if "Churn" not in df.columns:
        raise ValueError(f"No 'Churn' column found. Columns present: {list(df.columns)}")
    if "CustomerID" in df.columns:
        df = df.drop(columns="CustomerID")
    for col in CATEGORICAL_COLS:
        if col in df.columns:
            s = df[col].astype("object")
            s = s.where(s.isna(), s.astype(str).str.strip())
            df[col] = s.replace(LABEL_FIXES.get(col, {}))
    if df["Churn"].dtype == object:
        df["Churn"] = df["Churn"].astype(str).str.strip().str.lower().map(
            {"yes": 1, "no": 0, "1": 1, "0": 0, "true": 1, "false": 0})
    df = df.dropna(subset=["Churn"])
    df["Churn"] = df["Churn"].astype(int)
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Runs inside the sklearn Pipeline (after imputation), so the saved
    model accepts raw customer rows directly. Builds only what the columns allow."""
    df = df.copy()
    c = set(df.columns)
    if "OrderCount" in c:
        orders = df["OrderCount"].clip(lower=1)
    if {"HourSpendOnApp", "OrderCount"} <= c:
        df["EngagementScore"] = df["HourSpendOnApp"] * df["OrderCount"]
    if {"CouponUsed", "OrderCount"} <= c:
        df["CouponDependence"] = df["CouponUsed"] / orders
    if {"CashbackAmount", "OrderCount"} <= c:
        df["CashbackPerOrder"] = df["CashbackAmount"] / orders
    if {"Complain", "SatisfactionScore"} <= c:
        df["ComplainLowSat"] = ((df["Complain"] == 1) & (df["SatisfactionScore"] <= 2)).astype(int)
    if "Tenure" in c:
        df["NewCustomer"] = (df["Tenure"] <= 3).astype(int)
    if {"DaySinceLastOrder", "Tenure"} <= c:
        df["RecencyRatio"] = df["DaySinceLastOrder"] / (df["Tenure"] + 1)
    return df


def risk_segment(p: float, low: float, high: float) -> str:
    """Bands come from the trained model (see train.py), not fixed numbers:
    Low    : below the cost-optimal decision threshold
    Medium : at/above the threshold but below the high-risk cut-off
    High   : at/above the cut-off where >=70% of flagged customers really churn"""
    if p < low:
        return "Low"
    if p < high:
        return "Medium"
    return "High"


RETENTION_ACTIONS = {
    "Low": "Normal marketing. Keep sending relevant recommendations.",
    "Medium": "Send personalised recommendations and a small coupon or cashback offer.",
    "High": "Win-back offer: free delivery or a larger coupon; if they complained, "
            "have customer care follow up personally.",
}
