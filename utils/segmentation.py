import os
import pandas as pd
import numpy as np

MODEL_DIR = "models"
KMEANS_PATH = os.path.join(MODEL_DIR, "kmeans_rfm.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler_rfm.joblib")
RFM_DATA_PATH = os.path.join("data", "processed", "rfm_data.csv")


def calculate_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate Recency, Frequency, and Monetary metrics for each customer."""
    if df is None or df.empty or 'CustomerID' not in df.columns:
        return pd.DataFrame(columns=['CustomerID', 'Recency', 'Frequency', 'Monetary'])

    req_cols = [c for c in ['CustomerID', 'InvoiceDate', 'InvoiceNo', 'TotalPrice'] if c in df.columns]
    df_clean = df[req_cols].dropna(subset=['CustomerID']).copy()
    if df_clean.empty:
        return pd.DataFrame(columns=['CustomerID', 'Recency', 'Frequency', 'Monetary'])

    # Ensure InvoiceDate is datetime
    df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'], errors='coerce')
    df_clean = df_clean.dropna(subset=['InvoiceDate'])
    if df_clean.empty:
        return pd.DataFrame(columns=['CustomerID', 'Recency', 'Frequency', 'Monetary'])

    # Snapshot date for recency calculation (1 day after max date)
    snapshot_date = df_clean['InvoiceDate'].max() + pd.Timedelta(days=1)

    rfm = df_clean.groupby('CustomerID', as_index=False).agg(
        LastDate=('InvoiceDate', 'max'),
        Frequency=('InvoiceNo', 'nunique'),
        Monetary=('TotalPrice', 'sum'),
    )
    rfm['Recency'] = (snapshot_date - rfm['LastDate']).dt.days
    rfm = rfm[['CustomerID', 'Recency', 'Frequency', 'Monetary']]

    # Clean any non-positive monetary values if positive ones exist
    pos_rfm = rfm[rfm['Monetary'] > 0].reset_index(drop=True)
    return pos_rfm if not pos_rfm.empty else rfm.reset_index(drop=True)


def _numpy_kmeans_fit_predict(X: np.ndarray, n_clusters: int, random_state: int = 42, n_init: int = 10, max_iter: int = 100) -> np.ndarray:
    """Lightweight vectorized K-Means++ clustering (avoids +76MB sklearn/scipy/loky RSS)."""
    X = np.asarray(X, dtype=np.float64)
    n_samples = len(X)
    if n_samples <= n_clusters:
        return np.arange(n_samples, dtype=int)

    rng = np.random.default_rng(random_state)
    best_labels = None
    best_inertia = np.inf

    for _ in range(max(1, n_init)):
        # K-Means++ seeding
        first_idx = int(rng.integers(0, n_samples))
        centers = [X[first_idx].copy()]
        dist_sq = np.sum((X - centers[0]) ** 2, axis=1)
        for _c in range(1, n_clusters):
            total = float(dist_sq.sum())
            if total <= 0.0:
                idx = int(rng.integers(0, n_samples))
            else:
                probs = dist_sq / total
                idx = int(rng.choice(n_samples, p=probs))
            centers.append(X[idx].copy())
            new_dist_sq = np.sum((X - centers[-1]) ** 2, axis=1)
            dist_sq = np.minimum(dist_sq, new_dist_sq)
        centroids = np.vstack(centers)

        labels = np.zeros(n_samples, dtype=int)
        for _it in range(max_iter):
            dists = np.sum((X[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for k in range(n_clusters):
                mask = labels == k
                if np.any(mask):
                    centroids[k] = X[mask].mean(axis=0)
                else:
                    centroids[k] = X[int(rng.integers(0, n_samples))]

        inertia = float(np.sum((X - centroids[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels

    return best_labels if best_labels is not None else np.zeros(n_samples, dtype=int)


def train_customer_segmentation(df: pd.DataFrame, n_clusters: int = 4, save_artifacts: bool = True) -> pd.DataFrame:
    """
    Train KMeans model on normalized RFM values.
    Map clusters automatically to customer segments:
    VIP Customers, Loyal Customers, Regular Customers, At Risk Customers.
    Handles small or sparse datasets gracefully.
    """
    rfm = calculate_rfm(df)
    if rfm.empty:
        return pd.DataFrame(columns=['CustomerID', 'Recency', 'Frequency', 'Monetary', 'Cluster', 'Segment'])

    rfm_features = rfm[['Recency', 'Frequency', 'Monetary']].astype(float).clip(lower=0.0)
    rfm_log = np.log1p(rfm_features)
    n_unique_pts = len(rfm_log.drop_duplicates())
    effective_clusters = min(n_clusters, len(rfm), max(1, n_unique_pts))

    segment_names = ["VIP Customers", "Loyal Customers", "Regular Customers", "At Risk Customers"]

    if effective_clusters <= 1:
        rfm['Cluster'] = 0
        rfm['Segment'] = "VIP Customers"
    else:
        try:
            arr = rfm_log.to_numpy(dtype=np.float64)
            mean = arr.mean(axis=0)
            std = arr.std(axis=0)
            std = np.where(std < 1e-8, 1.0, std)
            rfm_scaled = (arr - mean) / std
            rfm['Cluster'] = _numpy_kmeans_fit_predict(rfm_scaled, n_clusters=effective_clusters, random_state=42, n_init=10)

            cluster_means = rfm.groupby('Cluster').agg({
                'Recency': 'mean',
                'Frequency': 'mean',
                'Monetary': 'mean'
            })

            mon_max = max(float(cluster_means['Monetary'].max()), 1e-6)
            freq_max = max(float(cluster_means['Frequency'].max()), 1e-6)
            rec_max = max(float(cluster_means['Recency'].max()), 1e-6)

            scores = (
                (cluster_means['Monetary'] / mon_max) +
                (cluster_means['Frequency'] / freq_max) -
                (cluster_means['Recency'] / rec_max)
            )
            sorted_clusters = scores.sort_values(ascending=False).index.tolist()
            label_map = {
                cluster_id: segment_names[min(i, len(segment_names) - 1)]
                for i, cluster_id in enumerate(sorted_clusters)
            }
            rfm['Segment'] = rfm['Cluster'].map(label_map)

            if save_artifacts:
                import pickle
                os.makedirs(MODEL_DIR, exist_ok=True)
                with open(KMEANS_PATH, "wb") as kf:
                    pickle.dump({"n_clusters": effective_clusters, "label_map": label_map}, kf)
                with open(SCALER_PATH, "wb") as sf:
                    pickle.dump({"mean": mean, "std": std}, sf)
        except Exception as exc:
            print(f"RFM clustering fallback note: {exc}")
            # Quantile rank fallback when data variance is near zero
            ranks = rfm['Monetary'].rank(method='first', pct=True)
            rfm['Cluster'] = pd.cut(ranks, bins=[-0.01, 0.25, 0.5, 0.75, 1.01], labels=[3, 2, 1, 0]).astype(int)
            rfm['Segment'] = rfm['Cluster'].map({i: segment_names[i] for i in range(4)})

    if save_artifacts:
        os.makedirs(os.path.dirname(RFM_DATA_PATH), exist_ok=True)
        rfm.to_csv(RFM_DATA_PATH, index=False)

    return rfm


def load_rfm_data(df: pd.DataFrame = None) -> pd.DataFrame:
    """Load cached RFM data or compute and save if not found."""
    if os.path.exists(RFM_DATA_PATH):
        return pd.read_csv(RFM_DATA_PATH)
    elif df is not None:
        return train_customer_segmentation(df)
    else:
        raise ValueError("RFM data file missing and no DataFrame supplied.")


def fig_rfm_3d_scatter(rfm_df: pd.DataFrame):
    """3D Interactive Scatter Plot of RFM Segments."""
    import plotly.express as px
    fig = px.scatter_3d(
        rfm_df, x='Recency', y='Frequency', z='Monetary',
        color='Segment', hover_name='CustomerID',
        title="👥 3D Customer Segmentation (RFM Clusters)",
        labels={'Recency': 'Recency (Days)', 'Frequency': 'Frequency (Orders)', 'Monetary': 'Monetary (£)'},
        color_discrete_map={
            "VIP Customers": "#10B981",
            "Loyal Customers": "#3B82F6",
            "Regular Customers": "#F59E0B",
            "At Risk Customers": "#EF4444"
        },
        opacity=0.8
    )
    fig.update_layout(template="plotly_dark", height=550, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def fig_segment_distribution(rfm_df: pd.DataFrame):
    """Pie chart of Customer Segments."""
    import plotly.express as px
    seg_counts = rfm_df['Segment'].value_counts().reset_index()
    seg_counts.columns = ['Segment', 'Count']
    
    fig = px.pie(
        seg_counts, names='Segment', values='Count',
        title="📊 Customer Segment Breakdown",
        hole=0.4,
        color='Segment',
        color_discrete_map={
            "VIP Customers": "#10B981",
            "Loyal Customers": "#3B82F6",
            "Regular Customers": "#F59E0B",
            "At Risk Customers": "#EF4444"
        }
    )
    fig.update_layout(template="plotly_dark", height=400, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def fig_segment_revenue(rfm_df: pd.DataFrame):
    """Total Monetary Revenue by Customer Segment."""
    import plotly.express as px
    seg_rev = rfm_df.groupby('Segment')['Monetary'].sum().reset_index()
    
    fig = px.bar(
        seg_rev, x='Segment', y='Monetary',
        title="💰 Revenue Contribution by Customer Segment",
        labels={'Monetary': 'Total Revenue (£)', 'Segment': 'Customer Segment'},
        color='Segment',
        color_discrete_map={
            "VIP Customers": "#10B981",
            "Loyal Customers": "#3B82F6",
            "Regular Customers": "#F59E0B",
            "At Risk Customers": "#EF4444"
        }
    )
    fig.update_layout(template="plotly_dark", height=400, margin=dict(l=20, r=20, t=50, b=20))
    return fig
