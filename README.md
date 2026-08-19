# Customer Churn Predictor

Week 4 project — supervised classification. Predicts whether a telecom customer is likely to churn, based on demographic and account data.

## 🔗 Links
- **Live Demo:** _add your Streamlit Cloud URL here after deploying_
- **GitHub Repo:** _add your repo URL here after pushing_

## 📊 Overview
- **Dataset:** Telco Customer Churn — 7,043 customers, 21 columns (`telco_churn.csv`)
- **Models trained:** Logistic Regression, Decision Tree Classifier
- **Deployed model:** Logistic Regression (see comparison below)
- **Class balancing:** `class_weight='balanced'` used on both models since only ~27% of customers churn

## 📈 Model Comparison

| Model | Accuracy | F1 (Churn class) |
|---|---|---|
| Logistic Regression | ~0.73 | ~0.61 |
| Decision Tree (depth=5) | ~0.73 | ~0.60 |

Logistic Regression was selected for deployment — comparable performance to the tree, plus well-calibrated probabilities that work cleanly with a threshold slider.

### Confusion Matrix & Precision/Recall Curve
![Confusion Matrix and PR Curve](confusion_matrix_pr_curve.png)

**Trade-off note:** Lowering the decision threshold catches more actual churners (higher recall) at the cost of more false alarms (lower precision). For a retention use case, missing a churner is usually costlier than a wasted outreach — so recall is prioritized over raw accuracy here.

## 📁 Project Structure (flat — everything in one folder)
```
customer-churn-predictor/
├── churn_model.ipynb           # EDA, preprocessing, training, evaluation
├── telco_churn.csv             # raw dataset
├── churn_model.pkl             # trained Logistic Regression model
├── scaler.pkl                  # StandardScaler fit on training data
├── encoders.pkl                # LabelEncoders for each categorical column
├── feature_cols.pkl            # exact feature column order expected by the model
├── app.py                      # Streamlit UI
├── requirements.txt
├── confusion_matrix_pr_curve.png
└── README.md
```

## ⚙️ Setup & Run Locally

1. Clone/download the repo and enter the folder:
   ```bash
   cd customer-churn-predictor
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. **IMPORTANT — always regenerate the model files before running the app.**
   The included `.pkl` files were trained with a specific scikit-learn version. If your installed version differs even slightly, `app.py` can throw errors like `AttributeError: 'LogisticRegression' object has no attribute ...` when loading them. To avoid this, open `churn_model.ipynb` and run **Kernel → Restart & Run All**. This retrains the models using *your* installed packages and overwrites the `.pkl` files to match — guaranteed compatible every time.

4. Run the app:
   ```bash
   streamlit run app.py
   ```
   Open the local URL Streamlit prints (usually `http://localhost:8501`).

## 🚀 Deployment (Streamlit Community Cloud)
1. Push this repo (including the freshly-regenerated `.pkl` files) to a public GitHub repo.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repo, branch, and set the main file path to `app.py`.
4. Deploy — Streamlit installs `requirements.txt` automatically (this also means the `.pkl` files get regenerated against a *different* environment than yours, so if you hit the same AttributeError on Streamlit Cloud, add exact version pins to `requirements.txt` matching what `pip show scikit-learn` reports locally after step 3 above).
5. Paste the live URL into the **Live Demo** link at the top of this README.

## 🧠 Learning Outcomes
- Built and compared two classification architectures (Logistic Regression, Decision Tree)
- Practiced evaluating imbalanced classification problems using confusion matrices and precision/recall curves rather than accuracy alone
- Understood the precision/recall trade-off in a business context (cost of false negatives vs. false positives)
