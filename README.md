# Customer Churn Prediction

Predict which online-shopping customers are about to stop buying, find the main
drivers, and give the marketing team a risk segment and suggested action per customer.

## Project structure
```
ecommerce_churn_project/
├── data/             # put the dataset file here
├── models/           # trained model is saved here
├── outputs/          # plots, tables, metrics
├── ecom_utils.py     # loading, cleaning, feature engineering, risk segments
├── train.py          # full training / evaluation pipeline
├── app.py            # Streamlit demo
└── requirements.txt
```

## Setup
1. `python -m venv venv` and activate it (Windows: `venv\Scripts\activate`; Mac/Linux: `source venv/bin/activate`)
2. `pip install -r requirements.txt`
3. Download **E-Commerce Customer Churn** (Kaggle, ~5,600 customers) and save it in `data/`
   (default name: `data/E Commerce Dataset.xlsx`; a CSV export also works).

## Run
The trained model is not included: run `train.py` once first (it creates `models/churn_model.joblib`), then start the app.

```
python train.py                                   # default file name
python train.py --data "data/E Commerce Dataset.csv"   # if you have the CSV version
python train.py --data "data/your_file.xlsx"      # if your file has another name
python train.py --shap                            # optional SHAP plot (needs: pip install shap)
streamlit run app.py
```

## Approach
| Step | What is done |
|---|---|
| Loading | Reads .xlsx (picks the sheet containing `Churn`) or .csv |
| Cleaning | Drop CustomerID and duplicates; merge duplicate labels (Phone/Mobile Phone, COD/Cash on Delivery, CC/Credit Card, Mobile/Mobile Phone) |
| Missing values | 7 numeric columns have gaps; median-imputed **inside the pipeline** so no information leaks from the test set |
| EDA | Churn by complaint, order category, payment mode; tenure and recency plots; correlation heatmap; missing-value report |
| Feature engineering | EngagementScore, CouponDependence, CashbackPerOrder, ComplainLowSat, NewCustomer |
| Imbalance | ~17% churn; handled with class weights |
| Models | Logistic Regression, Random Forest, Gradient Boosting; 5-fold CV grid search on ROC-AUC |
| Threshold | Tuned on out-of-fold training predictions; assumed cost: lost customer = 5x a wasted offer. Models are trained without class_weight so probabilities stay close to real churn rates |
| Explainability | Permutation importance (optional SHAP) |
| Business output | Low / Medium / High risk (cut-offs learned in training: Low < 14%, Medium 14-40%, High >= 40%; High = the zone where ~70%+ of flagged customers really churn), lift figure (share of churners caught in the top 20% highest-risk customers), suggested action per segment |

## Outputs (in `outputs/`)
`eda_overview.png`, `correlation_heatmap.png`, `missing_values.csv`, `model_comparison.csv`,
`roc_curves.png`, `confusion_matrix.png`, `feature_importance.png/.csv`, `risk_segments.csv`,
`scored_customers.csv`, `final_metrics.json`

## Limitations
- "Churn" in this dataset is a flag with no stated time window; document how you interpret it.
- ~5,600 rows, so metrics vary between runs.
- The 5:1 cost ratio is an assumption; use real margins if available.
- Whether retention offers actually work needs a real A/B test.
