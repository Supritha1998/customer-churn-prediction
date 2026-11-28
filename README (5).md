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
3. Download **E-Commerce Customer Churn** (Kaggle, ~3,900 customers in this version) and save it in `data/`
   (the project uses `data/E Commerce Dataset.csv`; an .xlsx file also works).

## Run
The trained model is not included: run `train.py` once first (it creates `models/churn_model.joblib`), then start the app.

```
python train.py                                   # uses data/E Commerce Dataset.csv
python train.py --data "data/your_file.csv"      # if your file has another name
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

## Outputs (in [`outputs/`](outputs/))

| File | What it shows |
|---|---|
| [eda_overview.png](outputs/eda_overview.png) | Churn distribution and churn rate by key columns |
| [correlation_heatmap.png](outputs/correlation_heatmap.png) | Correlation between numeric features and churn |
| [missing_values.csv](outputs/missing_values.csv) | Missing-value report |
| [model_comparison.csv](outputs/model_comparison.csv) | Logistic Regression vs Random Forest vs Gradient Boosting |
| [roc_curves.png](outputs/roc_curves.png) | ROC curves of the three models |
| [confusion_matrix.png](outputs/confusion_matrix.png) | Final model at the tuned threshold |
| [feature_importance.png](outputs/feature_importance.png) / [.csv](outputs/feature_importance.csv) | Top churn drivers |
| [risk_segments.csv](outputs/risk_segments.csv) | Customers and actual churn rate per risk level |
| [scored_customers.csv](outputs/scored_customers.csv) | Test customers with churn probability and risk level |
| [final_metrics.json](outputs/final_metrics.json) | Final accuracy, precision, recall, F1, ROC-AUC, thresholds |

### Preview
![Churn drivers](outputs/feature_importance.png)
![Confusion matrix](outputs/confusion_matrix.png)

## Limitations
- "Churn" in this dataset is a flag with no stated time window; document how you interpret it.
- ~3,900 rows, so metrics vary between runs.
- The 5:1 cost ratio is an assumption; use real margins if available.
- Whether retention offers actually work needs a real A/B test.
