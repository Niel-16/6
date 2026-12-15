# LUXE HOTEL · Reservation Intelligence Studio

Executive hospitality revenue & cancellation intelligence platform built with **Streamlit**, **Plotly**, and a tuned **Random Forest** classification pipeline (`ROC-AUC 0.955` · `Accuracy 90.2%` · `F1-Score 0.848`).

## Repository Structure

```text
├── app.py                        # Main Streamlit application (5 interactive workspaces)
├── requirements.txt              # Pinned Python dependencies for Streamlit Cloud
├── .streamlit/
│   └── config.toml               # Obsidian & Brushed Champagne dark theme configuration
├── assets/
│   └── hotel_lobby_bg.webp       # Architectural ambient backdrop
├── hotel_clean.csv               # Cleaned hotel reservation dataset (36,238 rows × 24 cols)
├── model.joblib                  # Tuned scikit-learn Random Forest pipeline (21 features)
├── results.json                  # Cross-model evaluation benchmarks (LogReg, RF, XGBoost)
├── .gitignore                    # Python & Streamlit ignore rules
└── README.md                     # Project & deployment documentation
```

## Key Capabilities

1. **Executive Overview** — ADR, cancellation rate, revenue at risk, realized room revenue, and dynamic segment/period filters.
2. **Guest Behavior Insights** — Lead-time risk curves, monthly seasonality, market segment breakdown, special requests impact, and repeat-guest retention analysis.
3. **Model Performance Lab** — Benchmark comparison across Logistic Regression, Random Forest, and XGBoost (`ROC-AUC`, `Accuracy`, `Precision`, `Recall`, `F1-Score`).
4. **Risk Prediction Studio** — Single-booking interactive simulator with instant cancellation probability scoring and tailored retention recommendations.
5. **Data Explorer & Audit** — Interactive dataset filter & export plus batch CSV prediction scoring (`model.joblib`).

## Deploy on Streamlit Community Cloud

1. Create a new repository on **GitHub** and upload all files from this archive directly to the repository root (`app.py` must be at the top level).
2. Open [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Select your repository, branch (`main`), and set **Main file path** to `app.py`.
5. Click **Deploy** — Streamlit Cloud will automatically install `requirements.txt` and launch the dashboard.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
