# Retail AI Intelligence Platform

An end-to-end **Retail Analytics, Customer Segmentation, Market Basket Analysis, Deep-Learning Sales Forecasting, and Dataset-Scoped AI Assistant** web application built with **FastAPI**, **PostgreSQL**, **PyTorch**, **Scikit-Learn**, **Mlxtend**, and a zero-build **HTML5 / CSS3 / Vanilla JS** frontend.

---

## Project Structure

```text
AI_Retail_Intelligence/
├── data/
│   ├── raw/                        # Sample raw dataset (Online Retail.xlsx)
│   └── processed/                  # Pre-processed analytics & RFM CSVs
│
├── models/                         # Saved ML & PyTorch model weights
│   ├── kmeans_rfm.joblib           # RFM customer clustering model
│   ├── scaler_rfm.joblib           # RFM feature scaler
│   ├── sales_forecast_lstm.pt      # PyTorch LSTM forecasting checkpoint
│   └── sales_forecast_ann.pt       # PyTorch ANN forecasting checkpoint
│
├── utils/                          # Modular analytics & ML backend engine
│   ├── __init__.py
│   ├── schema_adapter.py           # Universal CSV/TSV/XLSX/XLS reader & column mapper
│   ├── data_loader.py              # Dataset loading & schema summary helpers
│   ├── eda_analytics.py            # KPI & exploratory aggregations
│   ├── segmentation.py             # RFM scoring & adaptive KMeans segmentation
│   ├── market_basket.py            # FP-Growth / Apriori association rule mining
│   ├── sales_prediction.py         # PyTorch LSTM & ANN daily revenue forecasters
│   └── rag_assistant.py            # Strict active-dataset plain-English Q&A engine
│
├── web_frontend/                   # Zero-build SPA frontend (Pure Black UI)
│   ├── index.html                  # App shell, tabs, upload & profile modals
│   ├── style.css                   # Responsive dark theme styling
│   └── app.js                      # Auth, Chart.js dashboards, API client & chat UI
│
├── notebooks/                      # 10 exploratory & modeling Jupyter notebooks
├── reports/                        # Exported summary CSVs & presentation guide
├── vector_db/                      # Pre-built semantic index metadata
│
├── database.py                     # PostgreSQL connection, auth, sessions & per-user datasets
├── server.py                       # FastAPI backend server & static SPA mount
├── run_pipeline.py                 # Offline batch pipeline for model & report generation
├── requirements.txt                # Python dependencies
├── render.yaml                     # Render Blueprint (Web Service + Managed PostgreSQL)
├── Procfile                        # Process entrypoint for production hosts
├── runtime.txt                     # Python 3.11.11 version pin
└── README.md
```

---

## Key Capabilities

- **Per-User Isolated Workspaces & Auth:** Email/password registration, Google OAuth 2.0 Sign-In, editable user profiles, password updates, and strict per-user dataset isolation (`first-login` users start with a clean empty dashboard).
- **Universal Dataset Ingestion (`utils/schema_adapter.py`):** Accepts `.csv`, `.tsv`, `.txt`, `.xlsx`, and `.xls` exports across multiple encodings/delimiters and automatically detects date, item, customer, order, location, price, quantity, and revenue columns.
- **Executive Dashboard & Sales Analytics:** Real-time KPIs, monthly/daily/weekday/hourly revenue trends, top products/customers, and 4 RFM customer personas (**VIP**, **Loyal**, **Regular**, **At-Risk**).
- **Deep-Learning Sales Forecasting (`utils/sales_prediction.py`):** Interactive 1–60 day revenue forecasting powered by PyTorch **LSTM** and **ANN** neural networks with MAE, RMSE, and $R^2$ evaluation metrics.
- **Strict Dataset-Scoped AI Assistant (`utils/rag_assistant.py`):** Answers questions in plain human-readable English directly from the active dataset (KPIs, top/bottom items, pricing extremes, customer profiles, regional shares, custom columns, neural forecasts, and basket pairings) while declining unrelated or out-of-dataset queries.
- **Render Container Persistence:** Uploaded files (up to 15 MB) are stored in PostgreSQL (`dataset_artifacts.raw_blob`) and rehydrated automatically if container storage resets.

---

## Local Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure PostgreSQL**
   Set `DATABASE_URL` (or `PG_HOST`, `PG_PORT`, `PG_USER`, `PG_PASSWORD`, `PG_DBNAME`) and optionally `GOOGLE_CLIENT_ID`:
   ```bash
   export DATABASE_URL="postgresql://user:password@localhost:5432/retail_intelligence"
   ```

3. **Run the web application**
   ```bash
   uvicorn server:app --host 127.0.0.1 --port 8000
   ```
   Open [http://localhost:8000](http://localhost:8000).

4. *(Optional)* Run the offline batch training pipeline:
   ```bash
   python run_pipeline.py
   ```

---

## Deploy on Render

1. Push to GitHub and open [https://dashboard.render.com](https://dashboard.render.com).
2. Click **New +** → **Blueprint** and connect this repository (`main` branch).
3. Render automatically provisions the **PostgreSQL database (`retail-ai-db`)** and **Web Service (`retail-intelligence-platform`)** defined in `render.yaml`.
4. Once live, add your `https://<your-app>.onrender.com` URL to **Authorized JavaScript origins** and **Authorized redirect URIs** in Google Cloud Console if using Google Sign-In.
