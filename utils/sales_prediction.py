import os
import pickle
import numpy as np
import pandas as pd


def mean_absolute_error(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def mean_squared_error(y_true, y_pred):
    return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def r2_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - (ss_res / (ss_tot + 1e-8)))


MODEL_DIR = "models"
LSTM_MODEL_PATH = os.path.join(MODEL_DIR, "sales_forecast_lstm.pkl")
ANN_MODEL_PATH = os.path.join(MODEL_DIR, "sales_forecast_ann.pkl")
DAILY_SALES_PATH = os.path.join("data", "processed", "daily_sales.csv")

# In-memory cache keyed by (num_days, total_revenue, model_type) to make slider horizon updates instant
_FORECAST_CACHE = {}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clipped))


class NumpyANNRegressor:
    """Lightweight pure-NumPy 2-hidden-layer MLP trained with Adam (zero PyTorch RSS overhead)."""

    def __init__(self, input_dim: int, h1: int = 32, h2: int = 16, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": (rng.standard_normal((input_dim, h1)) * np.sqrt(1.0 / max(1, input_dim))).astype(np.float64),
            "b1": np.zeros((1, h1), dtype=np.float64),
            "W2": (rng.standard_normal((h1, h2)) * np.sqrt(1.0 / h1)).astype(np.float64),
            "b2": np.zeros((1, h2), dtype=np.float64),
            "W3": (rng.standard_normal((h2, 1)) * np.sqrt(1.0 / h2)).astype(np.float64),
            "b3": np.zeros((1, 1), dtype=np.float64),
        }

    def forward(self, X: np.ndarray, cache: bool = False):
        z1 = X @ self.params["W1"] + self.params["b1"]
        a1 = np.tanh(z1)
        z2 = a1 @ self.params["W2"] + self.params["b2"]
        a2 = np.tanh(z2)
        out = a2 @ self.params["W3"] + self.params["b3"]
        if cache:
            return out, (X, a1, a2)
        return out

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 240, lr: float = 0.02, weight_decay: float = 1e-3):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        n = max(1, len(X))
        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for t in range(1, epochs + 1):
            preds, (x_in, a1, a2) = self.forward(X, cache=True)
            err = preds - y
            # Smooth Huber gradient
            abs_err = np.abs(err)
            d_out = np.where(abs_err <= 1.0, err, np.sign(err)) / n

            dW3 = a2.T @ d_out + weight_decay * self.params["W3"]
            db3 = np.sum(d_out, axis=0, keepdims=True)
            da2 = d_out @ self.params["W3"].T
            dz2 = da2 * (1.0 - a2 * a2)

            dW2 = a1.T @ dz2 + weight_decay * self.params["W2"]
            db2 = np.sum(dz2, axis=0, keepdims=True)
            da1 = dz2 @ self.params["W2"].T
            dz1 = da1 * (1.0 - a1 * a1)

            dW1 = x_in.T @ dz1 + weight_decay * self.params["W1"]
            db1 = np.sum(dz1, axis=0, keepdims=True)

            grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2, "W3": dW3, "b3": db3}
            for k, g in grads.items():
                np.clip(g, -5.0, 5.0, out=g)
                m[k] = beta1 * m[k] + (1.0 - beta1) * g
                v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                m_hat = m[k] / (1.0 - beta1 ** t)
                v_hat = v[k] / (1.0 - beta2 ** t)
                self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(np.asarray(X, dtype=np.float64), cache=False).flatten()


class NumpyLSTMRegressor:
    """Pure-NumPy recurrent LSTM sequence network fused with calendar context features."""

    def __init__(self, seq_input_dim: int = 8, ctx_dim: int = 12, hidden_dim: int = 16, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.hidden_dim = hidden_dim
        concat_dim = seq_input_dim + hidden_dim
        scale_lstm = np.sqrt(1.0 / concat_dim)
        head_in = hidden_dim + ctx_dim
        self.params = {
            "W_lstm": (rng.standard_normal((concat_dim, 4 * hidden_dim)) * scale_lstm).astype(np.float64),
            "b_lstm": np.zeros((1, 4 * hidden_dim), dtype=np.float64),
            "W_h1": (rng.standard_normal((head_in, 20)) * np.sqrt(1.0 / head_in)).astype(np.float64),
            "b_h1": np.zeros((1, 20), dtype=np.float64),
            "W_h2": (rng.standard_normal((20, 1)) * np.sqrt(1.0 / 20.0)).astype(np.float64),
            "b_h2": np.zeros((1, 1), dtype=np.float64),
        }
        # Initialize forget-gate bias slightly positive for stable temporal memory
        self.params["b_lstm"][:, :hidden_dim] = 1.0

    def forward(self, seq_x: np.ndarray, ctx_x: np.ndarray, cache: bool = False):
        n, seq_len, _ = seq_x.shape
        H = self.hidden_dim
        h = np.zeros((n, H), dtype=np.float64)
        c = np.zeros((n, H), dtype=np.float64)
        step_caches = [] if cache else None

        for t in range(seq_len):
            xh = np.concatenate([seq_x[:, t, :], h], axis=1)
            gates = xh @ self.params["W_lstm"] + self.params["b_lstm"]
            f_g = _sigmoid(gates[:, 0:H])
            i_g = _sigmoid(gates[:, H:2 * H])
            g_c = np.tanh(gates[:, 2 * H:3 * H])
            o_g = _sigmoid(gates[:, 3 * H:4 * H])
            c_next = f_g * c + i_g * g_c
            tanh_c = np.tanh(c_next)
            h_next = o_g * tanh_c
            if cache:
                step_caches.append((xh, c, f_g, i_g, g_c, o_g, tanh_c))
            h, c = h_next, c_next

        comb = np.concatenate([h, ctx_x], axis=1)
        z1 = comb @ self.params["W_h1"] + self.params["b_h1"]
        a1 = np.tanh(z1)
        out = a1 @ self.params["W_h2"] + self.params["b_h2"]
        if cache:
            return out, (step_caches, comb, a1, seq_len)
        return out

    def fit(self, seq_x: np.ndarray, ctx_x: np.ndarray, y: np.ndarray, epochs: int = 140, lr: float = 0.02, weight_decay: float = 1e-3):
        seq_x = np.asarray(seq_x, dtype=np.float64)
        ctx_x = np.asarray(ctx_x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)
        n = max(1, len(seq_x))
        H = self.hidden_dim

        m = {k: np.zeros_like(v) for k, v in self.params.items()}
        v = {k: np.zeros_like(v) for k, v in self.params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for t_step in range(1, epochs + 1):
            preds, (step_caches, comb, a1, seq_len) = self.forward(seq_x, ctx_x, cache=True)
            d_out = (preds - y) / n

            dW_h2 = a1.T @ d_out + weight_decay * self.params["W_h2"]
            db_h2 = np.sum(d_out, axis=0, keepdims=True)
            da1 = d_out @ self.params["W_h2"].T
            dz1 = da1 * (1.0 - a1 * a1)

            dW_h1 = comb.T @ dz1 + weight_decay * self.params["W_h1"]
            db_h1 = np.sum(dz1, axis=0, keepdims=True)
            d_comb = dz1 @ self.params["W_h1"].T

            dh_next = d_comb[:, :H]
            dc_next = np.zeros_like(dh_next)
            dW_lstm = np.zeros_like(self.params["W_lstm"])
            db_lstm = np.zeros_like(self.params["b_lstm"])

            for t in reversed(range(seq_len)):
                xh, c_prev, f_g, i_g, g_c, o_g, tanh_c = step_caches[t]
                do_g = dh_next * tanh_c
                dc = dc_next + dh_next * o_g * (1.0 - tanh_c * tanh_c)
                df_g = dc * c_prev
                di_g = dc * g_c
                dg_c = dc * i_g
                dc_next = dc * f_g

                d_gates = np.concatenate([
                    df_g * f_g * (1.0 - f_g),
                    di_g * i_g * (1.0 - i_g),
                    dg_c * (1.0 - g_c * g_c),
                    do_g * o_g * (1.0 - o_g),
                ], axis=1)

                dW_lstm += xh.T @ d_gates
                db_lstm += np.sum(d_gates, axis=0, keepdims=True)
                dxh = d_gates @ self.params["W_lstm"].T
                dh_next = dxh[:, -H:]

            dW_lstm += weight_decay * self.params["W_lstm"]
            grads = {
                "W_lstm": dW_lstm,
                "b_lstm": db_lstm,
                "W_h1": dW_h1,
                "b_h1": db_h1,
                "W_h2": dW_h2,
                "b_h2": db_h2,
            }
            for k, g in grads.items():
                np.clip(g, -5.0, 5.0, out=g)
                m[k] = beta1 * m[k] + (1.0 - beta1) * g
                v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                m_hat = m[k] / (1.0 - beta1 ** t_step)
                v_hat = v[k] / (1.0 - beta2 ** t_step)
                self.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def predict(self, seq_x: np.ndarray, ctx_x: np.ndarray) -> np.ndarray:
        return self.forward(np.asarray(seq_x, dtype=np.float64), np.asarray(ctx_x, dtype=np.float64), cache=False).flatten()


def prepare_daily_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate total revenue per day."""
    dates = pd.to_datetime(df["InvoiceDate"]).dt.normalize()
    daily = df.groupby(dates)["TotalPrice"].sum().reset_index()
    daily.columns = ["Date", "TotalPrice"]
    daily["Date"] = pd.to_datetime(daily["Date"])
    daily = daily.sort_values("Date").reset_index(drop=True)

    full_range = pd.date_range(start=daily["Date"].min(), end=daily["Date"].max(), freq="D")
    daily = daily.set_index("Date").reindex(full_range, fill_value=0.0).reset_index()
    daily.columns = ["Date", "TotalPrice"]
    return daily


def _build_ann_features(daily_df: pd.DataFrame, max_lag: int) -> tuple[pd.DataFrame, list[str]]:
    df_feat = daily_df.copy()
    dow = df_feat["Date"].dt.dayofweek
    for d in range(7):
        df_feat[f"dow_{d}"] = (dow == d).astype(np.float32)
    df_feat["month_norm"] = (df_feat["Date"].dt.month / 12.0).astype(np.float32)

    if max_lag >= 28:
        df_feat["lag_1"] = df_feat["TotalPrice"].shift(1)
        df_feat["lag_7"] = df_feat["TotalPrice"].shift(7)
        df_feat["lag_14"] = df_feat["TotalPrice"].shift(14)
        df_feat["lag_28"] = df_feat["TotalPrice"].shift(28)
        df_feat["rolling_7"] = df_feat["TotalPrice"].shift(1).rolling(7).mean()
        df_feat["rolling_14"] = df_feat["TotalPrice"].shift(1).rolling(14).mean()
        lag_cols = ["lag_1", "lag_7", "lag_14", "lag_28", "rolling_7", "rolling_14"]
    elif max_lag >= 7:
        df_feat["lag_1"] = df_feat["TotalPrice"].shift(1)
        df_feat["lag_7"] = df_feat["TotalPrice"].shift(7)
        df_feat["rolling_7"] = df_feat["TotalPrice"].shift(1).rolling(7).mean()
        lag_cols = ["lag_1", "lag_7", "rolling_7"]
    else:
        df_feat["lag_1"] = df_feat["TotalPrice"].shift(1)
        lag_cols = ["lag_1"]

    df_feat = df_feat.dropna().reset_index(drop=True)
    feature_cols = [f"dow_{d}" for d in range(7)] + ["month_norm"] + lag_cols
    return df_feat, feature_cols


def _train_ann(daily: pd.DataFrame, save_artifacts: bool = True) -> dict:
    n_days = len(daily)
    max_lag = 28 if n_days >= 45 else (7 if n_days >= 15 else 1)
    df_feat, feature_cols = _build_ann_features(daily, max_lag=max_lag)

    X = df_feat[feature_cols].values.astype(np.float64)
    y = df_feat["TotalPrice"].values.astype(np.float64)
    dates = df_feat["Date"]

    split_idx = max(1, min(len(X) - 1, int(len(X) * 0.8)))
    X_mean = X[:split_idx].mean(axis=0)
    X_std = X[:split_idx].std(axis=0) + 1e-6
    y_mean = float(y[:split_idx].mean())
    y_std = float(y[:split_idx].std() + 1e-6)

    X_tr = (X[:split_idx] - X_mean) / X_std
    X_te = (X[split_idx:] - X_mean) / X_std
    y_tr = (y[:split_idx] - y_mean) / y_std
    y_actual = y[split_idx:].flatten()

    model = NumpyANNRegressor(input_dim=len(feature_cols), seed=42)
    model.fit(X_tr, y_tr, epochs=240, lr=0.02, weight_decay=5e-3)
    preds = np.clip(model.predict(X_te) * y_std + y_mean, 0.0, None)

    mae = float(mean_absolute_error(y_actual, preds))
    rmse = float(np.sqrt(mean_squared_error(y_actual, preds)))
    r2 = float(r2_score(y_actual, preds))

    bundle = {
        "model": model,
        "X_mean": X_mean,
        "X_std": X_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "feature_cols": feature_cols,
        "max_lag": max_lag,
    }
    if save_artifacts:
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(ANN_MODEL_PATH, "wb") as f:
            pickle.dump(bundle, f)

    return {
        "model_type": "ann",
        "model_label": "ANN (Multi-Layer Perceptron)",
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "dates_test": dates.iloc[split_idx:],
        "y_test": y_actual,
        "preds": preds,
        "bundle": bundle,
    }


def _train_lstm(daily: pd.DataFrame, save_artifacts: bool = True) -> dict:
    y_raw = daily["TotalPrice"].values.astype(np.float64)
    dow_all = daily["Date"].dt.dayofweek.values
    dow_oh = np.eye(7, dtype=np.float64)[dow_all]
    m_feat = (daily["Date"].dt.month.values / 12.0).astype(np.float64).reshape(-1, 1)

    seq_len = 14 if len(daily) >= 35 else max(3, min(7, len(daily) // 3))
    sp_raw = max(seq_len + 1, int(len(y_raw) * 0.8))
    y_mean = float(y_raw[:sp_raw].mean())
    y_std = float(y_raw[:sp_raw].std() + 1e-6)
    y_sc = (y_raw - y_mean) / y_std

    Xs, Xc, ys_list, target_dates = [], [], [], []
    for i in range(seq_len, len(y_sc)):
        seq_mat = np.column_stack([y_sc[i - seq_len:i].reshape(-1, 1), dow_oh[i - seq_len:i]])
        lag_7 = y_sc[i - 7] if i >= 7 else y_sc[i - 1]
        lag_14 = y_sc[i - 14] if i >= 14 else y_sc[i - seq_len:i].mean()
        ctx_vec = np.concatenate([
            dow_oh[i],
            m_feat[i],
            [y_sc[i - 1], lag_7, lag_14, y_sc[i - seq_len:i].mean()],
        ])
        Xs.append(seq_mat)
        Xc.append(ctx_vec)
        ys_list.append(y_sc[i])
        target_dates.append(daily["Date"].iloc[i])

    Xs_arr = np.array(Xs, dtype=np.float64)
    Xc_arr = np.array(Xc, dtype=np.float64)
    ys_arr = np.array(ys_list, dtype=np.float64)

    split_idx = max(1, min(len(Xs_arr) - 1, int(len(Xs_arr) * 0.8)))
    y_actual = ys_arr[split_idx:].flatten() * y_std + y_mean

    model = NumpyLSTMRegressor(seq_input_dim=8, ctx_dim=12, hidden_dim=16, seed=42)
    model.fit(Xs_arr[:split_idx], Xc_arr[:split_idx], ys_arr[:split_idx], epochs=140, lr=0.02, weight_decay=5e-3)
    preds = np.clip(model.predict(Xs_arr[split_idx:], Xc_arr[split_idx:]) * y_std + y_mean, 0.0, None)

    mae = float(mean_absolute_error(y_actual, preds))
    rmse = float(np.sqrt(mean_squared_error(y_actual, preds)))
    r2 = float(r2_score(y_actual, preds))

    bundle = {
        "model": model,
        "y_mean": y_mean,
        "y_std": y_std,
        "seq_len": seq_len,
    }
    if save_artifacts:
        os.makedirs(MODEL_DIR, exist_ok=True)
        with open(LSTM_MODEL_PATH, "wb") as f:
            pickle.dump(bundle, f)

    return {
        "model_type": "lstm",
        "model_label": "LSTM (Recurrent Neural Network)",
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "dates_test": pd.Series(target_dates[split_idx:]),
        "y_test": y_actual,
        "preds": preds,
        "bundle": bundle,
    }


def train_sales_forecaster(df: pd.DataFrame, model_type: str = "lstm", save_artifacts: bool = True) -> dict:
    """
    Train lightweight pure-NumPy LSTM or ANN neural network on daily sales.
    Evaluates using MAE, RMSE, R2 Score and caches trained weights cleanly without heavy runtime memory.
    """
    model_key = (model_type or "lstm").strip().lower()
    if model_key not in ("lstm", "ann"):
        model_key = "lstm"

    daily = prepare_daily_sales(df)
    if save_artifacts:
        os.makedirs(os.path.dirname(DAILY_SALES_PATH), exist_ok=True)
        daily.to_csv(DAILY_SALES_PATH, index=False)

    cache_sig = (len(daily), round(float(daily["TotalPrice"].sum()), 2), model_key)
    if cache_sig in _FORECAST_CACHE:
        return _FORECAST_CACHE[cache_sig]

    if len(daily) < 12:
        avg_val = float(daily["TotalPrice"].mean()) if not daily.empty else 0.0
        res = {
            "model_type": model_key,
            "model_label": "LSTM (Recurrent Neural Network)" if model_key == "lstm" else "ANN (Multi-Layer Perceptron)",
            "mae": 0.0,
            "rmse": 0.0,
            "r2": 0.0,
            "dates_test": daily["Date"],
            "y_test": daily["TotalPrice"].values,
            "preds": np.full(len(daily), avg_val),
            "bundle": None,
        }
        _FORECAST_CACHE[cache_sig] = res
        return res

    res = _train_ann(daily, save_artifacts=save_artifacts) if model_key == "ann" else _train_lstm(daily, save_artifacts=save_artifacts)
    _FORECAST_CACHE[cache_sig] = res
    return res


def forecast_future_sales(daily_df: pd.DataFrame, days_ahead: int = 14, model_type: str = "lstm") -> pd.DataFrame:
    """Recursively forecast sales for N days into the future using trained LSTM or ANN."""
    model_key = (model_type or "lstm").strip().lower()
    if model_key not in ("lstm", "ann"):
        model_key = "lstm"

    daily = daily_df.copy()
    daily["Date"] = pd.to_datetime(daily["Date"])
    daily = daily.sort_values("Date").reset_index(drop=True)

    cache_sig = (len(daily), round(float(daily["TotalPrice"].sum()), 2), model_key)
    cached = _FORECAST_CACHE.get(cache_sig)
    bundle = cached.get("bundle") if cached else None

    if bundle is None and cached is None:
        ckpt_path = ANN_MODEL_PATH if model_key == "ann" else LSTM_MODEL_PATH
        if os.path.exists(ckpt_path):
            try:
                with open(ckpt_path, "rb") as f:
                    bundle = pickle.load(f)
            except Exception:
                bundle = None

    last_known_date = daily["Date"].max()
    future_rows = []

    if bundle is None:
        avg_val = max(0.0, float(daily["TotalPrice"].mean()))
        for i in range(1, days_ahead + 1):
            next_date = last_known_date + pd.Timedelta(days=i)
            future_rows.append({"Date": next_date, "Predicted_Sales": avg_val, "Type": "Forecast"})
        return pd.DataFrame(future_rows)

    model = bundle["model"]

    if model_key == "ann":
        X_mean = bundle["X_mean"]
        X_std = bundle["X_std"]
        y_mean = bundle["y_mean"]
        y_std = bundle["y_std"]
        max_lag = bundle["max_lag"]

        sales_hist = list(daily["TotalPrice"].astype(float).values)
        for i in range(1, days_ahead + 1):
            next_date = last_known_date + pd.Timedelta(days=i)
            dow = next_date.dayofweek
            dow_vec = [1.0 if d == dow else 0.0 for d in range(7)]
            month_norm = [next_date.month / 12.0]

            s = pd.Series(sales_hist)
            lag_1 = float(s.iloc[-1])
            if max_lag >= 28:
                lag_7 = float(s.iloc[-7]) if len(s) >= 7 else float(s.mean())
                lag_14 = float(s.iloc[-14]) if len(s) >= 14 else float(s.mean())
                lag_28 = float(s.iloc[-28]) if len(s) >= 28 else float(s.mean())
                roll_7 = float(s.tail(7).mean())
                roll_14 = float(s.tail(14).mean())
                lag_vals = [lag_1, lag_7, lag_14, lag_28, roll_7, roll_14]
            elif max_lag >= 7:
                lag_7 = float(s.iloc[-7]) if len(s) >= 7 else float(s.mean())
                roll_7 = float(s.tail(7).mean())
                lag_vals = [lag_1, lag_7, roll_7]
            else:
                lag_vals = [lag_1]

            raw_vec = np.array(dow_vec + month_norm + lag_vals, dtype=np.float64)
            norm_vec = ((raw_vec - X_mean) / X_std).reshape(1, -1)
            pred_val = max(0.0, float(model.predict(norm_vec)[0] * y_std + y_mean))

            future_rows.append({"Date": next_date, "Predicted_Sales": pred_val, "Type": "Forecast"})
            sales_hist.append(pred_val)
    else:
        y_mean = bundle["y_mean"]
        y_std = bundle["y_std"]
        seq_len = bundle["seq_len"]

        sales_sc = list(((daily["TotalPrice"].astype(np.float64).values - y_mean) / y_std))
        dow_hist = list(daily["Date"].dt.dayofweek.values)

        for i in range(1, days_ahead + 1):
            next_date = last_known_date + pd.Timedelta(days=i)
            dow = next_date.dayofweek
            dow_oh_target = np.eye(7, dtype=np.float64)[dow]
            month_norm = np.array([next_date.month / 12.0], dtype=np.float64)

            win_sales = np.array(sales_sc[-seq_len:], dtype=np.float64).reshape(-1, 1)
            win_dows = np.eye(7, dtype=np.float64)[dow_hist[-seq_len:]]
            seq_mat = np.column_stack([win_sales, win_dows]).reshape(1, seq_len, 8)

            lag_1 = sales_sc[-1]
            lag_7 = sales_sc[-7] if len(sales_sc) >= 7 else lag_1
            lag_14 = sales_sc[-14] if len(sales_sc) >= 14 else float(np.mean(sales_sc[-seq_len:]))
            ctx_vec = np.concatenate([
                dow_oh_target,
                month_norm,
                np.array([lag_1, lag_7, lag_14, float(np.mean(sales_sc[-seq_len:]))], dtype=np.float64),
            ]).reshape(1, -1)

            pred_sc = float(model.predict(seq_mat, ctx_vec)[0])
            pred_val = max(0.0, pred_sc * y_std + y_mean)
            pred_sc_clamped = (pred_val - y_mean) / y_std

            future_rows.append({"Date": next_date, "Predicted_Sales": pred_val, "Type": "Forecast"})
            sales_sc.append(pred_sc_clamped)
            dow_hist.append(dow)

    return pd.DataFrame(future_rows)
