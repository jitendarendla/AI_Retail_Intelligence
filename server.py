import os
import gc
import re
import sys
import io
import gzip
import json
import time
import uuid
import shutil
import ctypes
import subprocess
import threading
import datetime
import warnings
from collections import defaultdict, deque
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from typing import Optional, List
from fastapi import FastAPI, Query, HTTPException, UploadFile, File, Form, Body, Depends, Request, Response
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware

# Append root directory to sys.path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from utils.data_loader import get_cleaned_data, get_dataset_summary, get_column_explanations
from utils.eda_analytics import calculate_kpis, filter_data
from utils.segmentation import calculate_rfm, train_customer_segmentation, load_rfm_data
from utils.market_basket import load_association_rules, recommend_products, generate_market_basket_rules
from utils.sales_prediction import prepare_daily_sales, train_sales_forecaster, forecast_future_sales
from utils.rag_assistant import RAGAssistant
from utils.schema_adapter import read_uploaded_dataframe, adapt_dataframe, stream_adapt_and_export_csv, read_csv_low_memory
import database

EXPOSE_API_DOCS = os.getenv("EXPOSE_API_DOCS", "false").strip().lower() == "true"
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "25") or "25") * 1024 * 1024
SESSION_COOKIE_NAME = "retail_ai_session"

app = FastAPI(
    title="Retail AI Platform",
    description="Enterprise Multi-Dataset Analytics Workspace",
    version="4.0.0",
    docs_url="/docs" if EXPOSE_API_DOCS else None,
    redoc_url="/redoc" if EXPOSE_API_DOCS else None,
    openapi_url="/openapi.json" if EXPOSE_API_DOCS else None,
)

# Restrict CORS to explicit allowed origins
_raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000")
ALLOWED_ORIGINS = [o.strip().rstrip("/") for o in _raw_origins.split(",") if o.strip()]
_render_url = os.getenv("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
if _render_url and _render_url not in ALLOWED_ORIGINS:
    ALLOWED_ORIGINS.append(_render_url)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

ARCHIVE_DIR = os.path.join(os.path.dirname(__file__), "uploads_archive")
os.makedirs(ARCHIVE_DIR, exist_ok=True)

DATA_CACHE = {
    "datasets_registry": {}
}
MAX_CACHED_DATASETS = 1
_ACTIVE_DATA_LOCK = threading.RLock()
_INGEST_LOCK = threading.Lock()


def _malloc_trim():
    """Return freed heap arenas to Linux OS kernel so container cgroup RSS drops immediately."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _cache_dataset_entry(dataset_id: str, entry: dict):
    """Store dataset entry in bounded LRU-like memory cache (prevents OOM on 512MB hosts)."""
    reg = DATA_CACHE["datasets_registry"]
    if dataset_id in reg:
        reg.pop(dataset_id, None)
    while len(reg) >= MAX_CACHED_DATASETS:
        oldest_id = next(iter(reg))
        reg.pop(oldest_id, None)
        RAG_ASSISTANTS_BY_DATASET.pop(oldest_id, None)
    reg[dataset_id] = entry
    gc.collect()

RAG_ASSISTANTS_BY_DATASET = {}
_AUTH_RATE_BUCKETS: dict[str, deque] = defaultdict(deque)
_AUTH_RATE_LIMIT = 20
_AUTH_RATE_WINDOW_SEC = 60


def check_auth_rate_limit(request: Request):
    """Sliding-window rate limiter on authentication & password endpoints."""
    forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    client_ip = forwarded or (request.client.host if request.client else "unknown")
    now = time.monotonic()
    q = _AUTH_RATE_BUCKETS[client_ip]
    while q and now - q[0] > _AUTH_RATE_WINDOW_SEC:
        q.popleft()
    if len(q) >= _AUTH_RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Too many authentication attempts. Please wait a minute and try again.")
    q.append(now)


def _set_session_cookie(response: Response, request: Request, token: str):
    is_https = request.url.scheme == "https" or request.headers.get("X-Forwarded-Proto", "").lower() == "https"
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=is_https,
        max_age=7 * 24 * 3600,
        path="/",
    )


def get_dataset_rag_assistant(dataset_id: str) -> RAGAssistant:
    """Return an isolated RAGAssistant instance per dataset_id."""
    if dataset_id not in RAG_ASSISTANTS_BY_DATASET:
        RAG_ASSISTANTS_BY_DATASET[dataset_id] = RAGAssistant()
    return RAG_ASSISTANTS_BY_DATASET[dataset_id]


def extract_token_from_request(request: Request) -> Optional[str]:
    """Extract session token from Authorization Bearer header or HttpOnly session cookie (never URL query)."""
    auth_header = request.headers.get("Authorization", "").strip()
    if auth_header.lower().startswith("bearer "):
        bearer = auth_header[7:].strip()
        if bearer:
            return bearer
    cookie_tok = request.cookies.get(SESSION_COOKIE_NAME, "").strip()
    if cookie_tok:
        return cookie_tok
    return None


def get_current_user(request: Request) -> dict:
    """Authenticate API request and return user context."""
    tok = extract_token_from_request(request)
    if not tok:
        raise HTTPException(status_code=401, detail="Authentication required.")
    user = database.validate_session_token(tok)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid or expired session.")
    return user


def get_optional_user(request: Request) -> Optional[dict]:
    """Optionally authenticate request without raising if unauthenticated."""
    tok = extract_token_from_request(request)
    if not tok:
        return None
    return database.validate_session_token(tok)


GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()

def clean_dataframe(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Universal adaptive cleaning & schema mapping pipeline for any uploaded dataset."""
    cleaned_df, _ = adapt_dataframe(raw_df)
    return cleaned_df


def init_default_dataset():
    """Load default dataset into registry."""
    if "default" not in DATA_CACHE["datasets_registry"]:
        print("Initializing default UCI Online Retail dataset...")
        df = get_cleaned_data()
        rfm = load_rfm_data(df)
        rules = load_association_rules(df)
        daily = prepare_daily_sales(df)
        
        meta = {
            "dataset_id": "default",
            "user_id": 1,
            "filename": "Online Retail.xlsx (Default)",
            "upload_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "raw_rows": 541909,
            "cleaned_rows": len(df),
            "total_revenue": round(float(df['TotalPrice'].sum()), 2),
            "total_customers": int(df['CustomerID'].nunique()),
            "total_products": int(df['Description'].nunique()),
            "mined_rules": len(rules),
            "is_default": True,
            "is_active": True
        }
        
        DATA_CACHE["datasets_registry"]["default"] = {
            "metadata": meta,
            "df": df,
            "rfm": rfm,
            "rules": rules,
            "daily": daily
        }


def load_dataset_from_storage(dataset_id: str, user_id: int) -> Optional[dict]:
    """Load dataset DataFrames from disk or PostgreSQL storage scoped to owner user_id (single-flight)."""
    with _ACTIVE_DATA_LOCK:
        cached = DATA_CACHE["datasets_registry"].get(dataset_id)
        if cached and cached.get("metadata", {}).get("user_id") == user_id:
            return cached

        conn = database.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT d.*, a.cleaned_path, a.rfm_path, a.rules_path, a.daily_path, a.raw_blob, a.raw_filename
            FROM datasets d
            LEFT JOIN dataset_artifacts a ON d.dataset_id = a.dataset_id
            WHERE d.dataset_id = %s AND d.user_id = %s;
        """, (dataset_id, user_id))
        row = cursor.fetchone()
        cursor.close()
        conn.close()

        if not row:
            return None

        meta = {
            "dataset_id": row["dataset_id"],
            "user_id": row["user_id"],
            "filename": row["filename"],
            "upload_time": row["upload_time"],
            "raw_rows": row["raw_rows"],
            "cleaned_rows": row["cleaned_rows"],
            "total_revenue": round(float(row["total_revenue"]), 2),
            "total_customers": row["total_customers"],
            "total_products": row["total_products"],
            "mined_rules": row["mined_rules"],
            "is_default": bool(row["is_default"]),
            "is_active": bool(row["is_active"])
        }

        cleaned_path = row["cleaned_path"]
        rfm_path = row["rfm_path"]
        rules_path = row["rules_path"]
        daily_path = row["daily_path"]
        is_default_ds = bool(row["is_default"])

        # Evict any prior cached dataset & RAG references BEFORE loading to avoid two large DataFrames in RAM
        if DATA_CACHE["datasets_registry"] or RAG_ASSISTANTS_BY_DATASET:
            DATA_CACHE["datasets_registry"].clear()
            RAG_ASSISTANTS_BY_DATASET.clear()
            gc.collect()
            _malloc_trim()

        if cleaned_path and os.path.exists(cleaned_path):
            df = read_csv_low_memory(cleaned_path)
        elif is_default_ds:
            df = get_cleaned_data()
        elif row.get("raw_blob"):
            # Rehydrate dataset cleanly after ephemeral filesystem reset (e.g. Render restart)
            blob_name = row.get("raw_filename") or row["filename"]
            blob_data = row["raw_blob"]
            del row
            if blob_name == "__cleaned__.csv.gz":
                df = read_csv_low_memory(io.BytesIO(blob_data), compression="gzip")
                del blob_data
            else:
                blob_bytes = bytes(blob_data)
                del blob_data
                raw_df = read_uploaded_dataframe(blob_name, blob_bytes)
                del blob_bytes
                df, _ = adapt_dataframe(raw_df, mutate_in_place=True)
                del raw_df
        else:
            return None

        if 'InvoiceDate' in df.columns:
            df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
        for int_col, dtype_str in (("Year", "int16"), ("Month", "int8"), ("Day", "int8"), ("Hour", "int8")):
            if int_col in df.columns:
                df[int_col] = df[int_col].astype(dtype_str)
        gc.collect()

        if not os.path.exists(cleaned_path or "") and not is_default_ds:
            rfm = train_customer_segmentation(df, save_artifacts=False)
            try:
                rules = generate_market_basket_rules(df, save_artifacts=False)
            except Exception:
                rules = pd.DataFrame(columns=['antecedents', 'consequents', 'support', 'confidence', 'lift'])
            daily = prepare_daily_sales(df)
            entry = {
                "metadata": meta,
                "df": df,
                "rfm": rfm,
                "rules": rules,
                "daily": daily
            }
            _cache_dataset_entry(dataset_id, entry)
            return entry

        if rfm_path and os.path.exists(rfm_path):
            rfm = pd.read_csv(rfm_path, low_memory=False)
        elif is_default_ds:
            rfm = load_rfm_data(df)
        else:
            rfm = train_customer_segmentation(df, save_artifacts=False)

        if rules_path and os.path.exists(rules_path):
            rules = pd.read_csv(rules_path, low_memory=False)
        elif is_default_ds:
            rules = load_association_rules(df)
        else:
            try:
                rules = generate_market_basket_rules(df, save_artifacts=False)
            except Exception:
                rules = pd.DataFrame(columns=['antecedents', 'consequents', 'support', 'confidence', 'lift'])

        if daily_path and os.path.exists(daily_path):
            daily = pd.read_csv(daily_path, low_memory=False)
            if 'Date' in daily.columns:
                daily['Date'] = pd.to_datetime(daily['Date'])
        else:
            daily = prepare_daily_sales(df)

        entry = {
            "metadata": meta,
            "df": df,
            "rfm": rfm,
            "rules": rules,
            "daily": daily
        }
        _cache_dataset_entry(dataset_id, entry)
        return entry


def get_active_data(user_id: int) -> Optional[dict]:
    """Retrieve active dataset for a specific user from memory cache or PostgreSQL storage."""
    active_row = database.get_active_dataset_record(user_id)
    if not active_row:
        return None

    active_id = active_row["dataset_id"]

    with _ACTIVE_DATA_LOCK:
        if active_id == "default":
            init_default_dataset()
            return DATA_CACHE["datasets_registry"].get("default")

        cached = DATA_CACHE["datasets_registry"].get(active_id)
        if cached and cached.get("metadata", {}).get("user_id") == user_id:
            return cached

        return load_dataset_from_storage(active_id, user_id)


@app.on_event("startup")
def startup_event():
    print("🚀 Initializing AI Retail Intelligence Multi-Dataset Backend Server...")
    try:
        database.init_db()
        print("✅ Production PostgreSQL Database & Per-User Dataset Registry ready!")
    except Exception as e:
        print(f"⚠️ Startup warning: {e}")


# ==========================================
# 🔐 AUTHENTICATION ENDPOINTS
# ==========================================

@app.post("/api/auth/login")
def api_login(request: Request, response: Response, payload: dict = Body(...)):
    check_auth_rate_limit(request)
    username = str(payload.get("username", "")).strip()
    password = str(payload.get("password", "")).strip()

    auth_res = database.authenticate_user(username, password)
    if not auth_res:
        raise HTTPException(status_code=401, detail="Invalid username/email or password.")

    _set_session_cookie(response, request, auth_res["token"])
    return {
        "success": True,
        "token": auth_res["token"],
        "user": auth_res["user"]
    }


@app.post("/api/auth/register")
def api_register(request: Request, response: Response, payload: dict = Body(...)):
    check_auth_rate_limit(request)
    username = str(payload.get("username", "")).strip()
    email = str(payload.get("email", "")).strip()
    password = str(payload.get("password", "")).strip()
    full_name = str(payload.get("full_name", username)).strip()
    role = str(payload.get("role", "Retail Analyst")).strip()
    company = str(payload.get("company", "Enterprise Suite")).strip()

    if not username or not email or not password:
        raise HTTPException(status_code=400, detail="Username, email, and password are required.")

    try:
        database.create_user(username, email, password, full_name, role, company)
        auth_res = database.authenticate_user(username, password)
        _set_session_cookie(response, request, auth_res["token"])
        return {
            "success": True,
            "message": "User registered successfully.",
            "token": auth_res["token"],
            "user": auth_res["user"]
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as ex:
        print(f"Registration error: {ex}")
        raise HTTPException(status_code=500, detail="Registration could not be completed.")


@app.post("/api/auth/google")
def api_google_auth(request: Request, response: Response, payload: dict = Body(...)):
    check_auth_rate_limit(request)
    if not GOOGLE_CLIENT_ID:
        raise HTTPException(status_code=503, detail="Google OAuth is not configured on this server.")

    credential = str(payload.get("credential", "")).strip()
    access_token = str(payload.get("access_token", "")).strip()

    if not credential and not access_token:
        raise HTTPException(status_code=400, detail="Google credential or access token is required.")

    user_info = None

    # Case 1: OAuth2 Access Token (from official Google tokenClient popup)
    if access_token:
        try:
            import requests
            headers = {"Authorization": f"Bearer {access_token}"}
            resp = requests.get("https://www.googleapis.com/oauth2/v3/userinfo", headers=headers, timeout=6)
            if resp.ok:
                user_info = resp.json()
            else:
                raise HTTPException(status_code=401, detail="Failed to verify Google access token.")
        except HTTPException:
            raise
        except Exception as e_acc:
            print(f"Google access token verification error: {e_acc}")
            raise HTTPException(status_code=401, detail="Google authentication failed.")

    # Case 2: Credential ID Token (from Google Identity Services)
    elif credential:
        try:
            from google.oauth2 import id_token
            from google.auth.transport import requests as google_requests
            idinfo = id_token.verify_oauth2_token(credential, google_requests.Request(), GOOGLE_CLIENT_ID)
            user_info = idinfo
        except Exception:
            try:
                import requests
                resp = requests.get(f"https://oauth2.googleapis.com/tokeninfo?id_token={credential}", timeout=6)
                if resp.ok:
                    token_data = resp.json()
                    if token_data.get("aud") == GOOGLE_CLIENT_ID:
                        user_info = token_data
                    else:
                        raise HTTPException(status_code=400, detail="Google token client ID mismatch.")
                else:
                    raise HTTPException(status_code=401, detail="Invalid Google token.")
            except HTTPException:
                raise
            except Exception as e_http:
                print(f"Google authentication error: {e_http}")
                raise HTTPException(status_code=401, detail="Google authentication failed.")

    if not user_info or not user_info.get("email"):
        raise HTTPException(status_code=400, detail="Could not extract verified email from Google account.")

    email = user_info.get("email").strip().lower()
    full_name = user_info.get("name") or email.split("@")[0]
    picture = user_info.get("picture")

    try:
        auth_res = database.get_or_create_google_user(email=email, full_name=full_name, avatar=picture)
        _set_session_cookie(response, request, auth_res["token"])
        return {
            "success": True,
            "token": auth_res["token"],
            "user": auth_res["user"]
        }
    except Exception as ex:
        print(f"Google sign-in error: {ex}")
        raise HTTPException(status_code=500, detail="Google sign-in could not be completed.")


@app.get("/api/auth/config")
def api_auth_config():
    return {
        "google_enabled": bool(GOOGLE_CLIENT_ID),
        "google_client_id": GOOGLE_CLIENT_ID if GOOGLE_CLIENT_ID else None,
    }


@app.post("/api/auth/logout")
def api_logout(request: Request, response: Response, payload: dict = Body(default={})):
    token = extract_token_from_request(request) or str(payload.get("token", "")).strip()
    if token:
        database.invalidate_session_token(token)
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"success": True, "message": "Logged out successfully."}


@app.get("/api/auth/me")
def api_get_me(current_user: dict = Depends(get_current_user)):
    return {"authenticated": True, "user": current_user}


@app.get("/api/profile")
def api_get_profile(request: Request):
    tok = extract_token_from_request(request)
    if not tok:
        raise HTTPException(status_code=401, detail="Authentication required.")
    profile = database.get_user_profile_by_token(tok)
    if not profile:
        raise HTTPException(status_code=401, detail="Invalid or expired session.")
    return {"success": True, "user": profile}


@app.put("/api/profile")
def api_update_profile(request: Request, payload: dict = Body(...)):
    token = extract_token_from_request(request) or str(payload.get("token", "")).strip()
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required.")

    try:
        updated_user = database.update_user_profile(token, payload)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as ex:
        print(f"Profile update error: {ex}")
        raise HTTPException(status_code=500, detail="Profile update could not be completed.")

    old_pw = str(payload.get("old_password", ""))
    new_pw = str(payload.get("new_password", ""))
    repeat_pw = str(payload.get("repeat_password", ""))
    password_changed = False

    if old_pw or new_pw or repeat_pw:
        check_auth_rate_limit(request)
        if not old_pw or not new_pw or not repeat_pw:
            raise HTTPException(status_code=400, detail="Please fill in Old password, New password, and Repeat New Password to change your password.")
        if new_pw != repeat_pw:
            raise HTTPException(status_code=400, detail="New password and Repeat New Password do not match.")
        try:
            database.change_user_password(token, old_pw, new_pw)
            password_changed = True
        except ValueError as ve:
            raise HTTPException(status_code=400, detail=str(ve))
        except Exception as ex:
            print(f"Password update error: {ex}")
            raise HTTPException(status_code=500, detail="Password update could not be completed.")

    return {
        "success": True,
        "user": updated_user,
        "password_changed": password_changed
    }


@app.post("/api/profile/password")
def api_change_password(request: Request, payload: dict = Body(...)):
    check_auth_rate_limit(request)
    token = extract_token_from_request(request) or str(payload.get("token", "")).strip()
    if not token:
        raise HTTPException(status_code=401, detail="Authentication required.")

    old_pw = str(payload.get("old_password", ""))
    new_pw = str(payload.get("new_password", ""))
    repeat_pw = str(payload.get("repeat_password", ""))

    if not old_pw or not new_pw or not repeat_pw:
        raise HTTPException(status_code=400, detail="Please fill in all three password fields.")
    if new_pw != repeat_pw:
        raise HTTPException(status_code=400, detail="New password and Repeat New Password do not match.")

    try:
        database.change_user_password(token, old_pw, new_pw)
        return {"success": True, "message": "Password updated successfully."}
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as ex:
        print(f"Password update error: {ex}")
        raise HTTPException(status_code=500, detail="Password update could not be completed.")


# ==========================================
# 📜 MULTI-DATASET HISTORY & ARCHIVE ENDPOINTS
# ==========================================

@app.get("/api/datasets")
def api_list_datasets(current_user: dict = Depends(get_current_user)):
    user_id = current_user["user_id"]
    db_datasets = database.list_datasets_from_db(user_id)
    active_row = database.get_active_dataset_record(user_id)
    active_id = active_row["dataset_id"] if active_row else None

    return {
        "has_dataset": bool(db_datasets),
        "active_id": active_id,
        "datasets": db_datasets
    }


@app.post("/api/datasets/select/{dataset_id}")
def api_select_dataset(dataset_id: str, current_user: dict = Depends(get_current_user)):
    if not re.match(r"^[a-zA-Z0-9_-]{1,50}$", dataset_id):
        raise HTTPException(status_code=400, detail="Invalid dataset identifier.")
    user_id = current_user["user_id"]
    meta = database.set_active_dataset_in_db(dataset_id, user_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Dataset ID not found in your archive.")

    # Load into memory if not present
    if dataset_id == "default":
        init_default_dataset()
    elif dataset_id not in DATA_CACHE["datasets_registry"]:
        load_dataset_from_storage(dataset_id, user_id)

    active_data = DATA_CACHE["datasets_registry"].get(dataset_id)
    if not active_data:
        raise HTTPException(status_code=404, detail="Dataset files could not be loaded from storage.")

    print(f"🔄 Switched active analysis dataset for user {user_id} to: {meta['filename']} (ID: {dataset_id})")

    # Sync RAG Assistant Knowledge Base with selected dataset
    try:
        assistant = get_dataset_rag_assistant(dataset_id)
        assistant.build_knowledge_base(
            active_data["df"],
            active_data.get("rules"),
            active_data.get("rfm"),
            dataset_name=meta.get("filename", "Active Dataset"),
            save_to_disk=False
        )
    except Exception as ex:
        print(f"RAG rebuild warning on dataset switch: {ex}")

    return {
        "success": True,
        "active_id": dataset_id,
        "metadata": meta
    }


@app.delete("/api/datasets/{dataset_id}")
def api_delete_dataset(dataset_id: str, current_user: dict = Depends(get_current_user)):
    if not re.match(r"^[a-zA-Z0-9_-]{1,50}$", dataset_id):
        raise HTTPException(status_code=400, detail="Invalid dataset identifier.")
    if dataset_id == "default":
        raise HTTPException(status_code=400, detail="Cannot delete default system dataset.")

    user_id = current_user["user_id"]
    deleted = database.delete_dataset_from_db(dataset_id, user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    if dataset_id in DATA_CACHE["datasets_registry"]:
        del DATA_CACHE["datasets_registry"][dataset_id]
    if dataset_id in RAG_ASSISTANTS_BY_DATASET:
        del RAG_ASSISTANTS_BY_DATASET[dataset_id]

    return {"success": True, "message": "Dataset permanently removed from database archive."}


_UPLOAD_JOBS: dict[str, dict] = {}
_UPLOAD_JOBS_LOCK = threading.Lock()


def _prune_old_upload_jobs():
    now = time.monotonic()
    with _UPLOAD_JOBS_LOCK:
        stale = [jid for jid, info in _UPLOAD_JOBS.items() if now - info.get("created_at", now) > 1800]
        for jid in stale:
            _UPLOAD_JOBS.pop(jid, None)


def _process_uploaded_dataset_sync(user_id: int, dataset_id: str, safe_name: str, raw_path: str) -> dict:
    """Stream-parse, clean, analyze, and persist uploaded dataset in-process with bounded chunk RAM."""
    ds_dir = os.path.dirname(raw_path)
    cleaned_path = os.path.join(ds_dir, "cleaned.csv")
    rfm_path = os.path.join(ds_dir, "rfm.csv")
    rules_path = os.path.join(ds_dir, "rules.csv")
    daily_path = os.path.join(ds_dir, "daily.csv")

    try:
        with _INGEST_LOCK:
            # Free prior caches & Linux heap arenas before streaming ingestion
            DATA_CACHE["datasets_registry"].clear()
            RAG_ASSISTANTS_BY_DATASET.clear()
            gc.collect()
            _malloc_trim()

            try:
                raw_row_count, schema_mapping = stream_adapt_and_export_csv(safe_name, raw_path, cleaned_path)
            except ValueError as ve:
                raise HTTPException(status_code=400, detail=str(ve))

            gc.collect()
            _malloc_trim()

            # Load compact deduplicated cleaned DataFrame once parser/adapter memory is 100% freed
            cleaned_df = read_csv_low_memory(cleaned_path)
            if 'InvoiceDate' in cleaned_df.columns:
                cleaned_df['InvoiceDate'] = pd.to_datetime(cleaned_df['InvoiceDate'])
            for int_col, dtype_str in (("Year", "int16"), ("Month", "int8"), ("Day", "int8"), ("Hour", "int8")):
                if int_col in cleaned_df.columns:
                    cleaned_df[int_col] = cleaned_df[int_col].astype(dtype_str)
            gc.collect()

            print(f"📥 Processed uploaded dataset for user {user_id}: {safe_name} ({raw_row_count:,} raw -> {len(cleaned_df):,} clean rows)...")

            rfm_df = train_customer_segmentation(cleaned_df, save_artifacts=False)
            try:
                rules_df = generate_market_basket_rules(cleaned_df, save_artifacts=False)
            except Exception as ex:
                print(f"Warning mining rules: {ex}")
                rules_df = pd.DataFrame(columns=['antecedents', 'consequents', 'support', 'confidence', 'lift'])
            daily_df = prepare_daily_sales(cleaned_df)

            rfm_df.to_csv(rfm_path, index=False)
            rules_df.to_csv(rules_path, index=False)
            daily_df.to_csv(daily_path, index=False)

            upload_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            metadata = {
                "dataset_id": dataset_id,
                "user_id": user_id,
                "filename": safe_name,
                "file_path": raw_path,
                "upload_time": upload_time,
                "raw_rows": raw_row_count,
                "cleaned_rows": len(cleaned_df),
                "total_revenue": round(float(cleaned_df['TotalPrice'].sum()), 2),
                "total_customers": int(cleaned_df['CustomerID'].nunique()),
                "total_products": int(cleaned_df['Description'].nunique()),
                "mined_rules": len(rules_df),
                "schema_mapping": schema_mapping,
                "is_default": False,
                "is_active": True
            }

            raw_blob = None
            blob_name = safe_name
            raw_size = os.path.getsize(raw_path) if os.path.exists(raw_path) else 0
            if 0 < raw_size <= 5 * 1024 * 1024:
                with open(raw_path, "rb") as rf:
                    raw_blob = rf.read()
            elif os.path.exists(cleaned_path):
                gz_buf = io.BytesIO()
                with open(cleaned_path, "rb") as cf, gzip.GzipFile(fileobj=gz_buf, mode="wb", compresslevel=5) as gz_f:
                    shutil.copyfileobj(cf, gz_f, length=1024 * 1024)
                gz_bytes = gz_buf.getvalue()
                if len(gz_bytes) <= 12 * 1024 * 1024:
                    raw_blob = gz_bytes
                    blob_name = "__cleaned__.csv.gz"
                del gz_bytes, gz_buf

            database.save_dataset_record(metadata, {
                "cleaned_path": cleaned_path,
                "rfm_path": rfm_path,
                "rules_path": rules_path,
                "daily_path": daily_path,
                "raw_blob": raw_blob,
                "raw_filename": blob_name
            }, set_active=True)

            del raw_blob
            gc.collect()
            _malloc_trim()

            _cache_dataset_entry(dataset_id, {
                "metadata": metadata,
                "df": cleaned_df,
                "rfm": rfm_df,
                "rules": rules_df,
                "daily": daily_df
            })

            try:
                assistant = get_dataset_rag_assistant(dataset_id)
                assistant.build_knowledge_base(
                    cleaned_df,
                    rules_df,
                    rfm_df,
                    dataset_name=metadata.get("filename", "Active Dataset"),
                    save_to_disk=False
                )
            except Exception as ex:
                print(f"RAG rebuild warning on upload: {ex}")

            return {
                "success": True,
                "dataset_id": dataset_id,
                "metadata": metadata
            }
    except Exception:
        shutil.rmtree(ds_dir, ignore_errors=True)
        raise


def _run_upload_job(job_id: str, user_id: int, dataset_id: str, safe_name: str, raw_path: str):
    try:
        result = _process_uploaded_dataset_sync(user_id, dataset_id, safe_name, raw_path)
        with _UPLOAD_JOBS_LOCK:
            _UPLOAD_JOBS[job_id] = {
                "status": "completed",
                "user_id": user_id,
                "created_at": time.monotonic(),
                **result,
            }
    except HTTPException as he:
        with _UPLOAD_JOBS_LOCK:
            _UPLOAD_JOBS[job_id] = {
                "status": "failed",
                "user_id": user_id,
                "created_at": time.monotonic(),
                "detail": str(he.detail),
            }
    except Exception as ex:
        print(f"Upload job error ({job_id}): {ex}")
        with _UPLOAD_JOBS_LOCK:
            _UPLOAD_JOBS[job_id] = {
                "status": "failed",
                "user_id": user_id,
                "created_at": time.monotonic(),
                "detail": "Error processing uploaded dataset.",
            }
    finally:
        gc.collect()


@app.post("/api/upload", status_code=202)
def api_upload_dataset(file: UploadFile = File(...), current_user: dict = Depends(get_current_user)):
    user_id = current_user["user_id"]
    raw_filename = file.filename or "dataset.csv"
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", os.path.basename(raw_filename)).lstrip(".") or "dataset.csv"
    ext = os.path.splitext(safe_name)[1].lower()
    if ext not in (".csv", ".tsv", ".txt", ".xlsx", ".xls"):
        raise HTTPException(status_code=400, detail="Unsupported file format. Please upload a .csv, .tsv, .xlsx, or .xls file.")

    dataset_id = str(uuid.uuid4())[:8]
    ds_dir = os.path.join(ARCHIVE_DIR, dataset_id)
    os.makedirs(ds_dir, exist_ok=True)
    raw_path = os.path.join(ds_dir, f"raw_{safe_name}")

    total_bytes = 0
    try:
        with open(raw_path, "wb") as out_file:
            while True:
                chunk = file.file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
                    )
                out_file.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    except Exception:
        shutil.rmtree(ds_dir, ignore_errors=True)
        raise

    _prune_old_upload_jobs()
    job_id = uuid.uuid4().hex[:12]
    with _UPLOAD_JOBS_LOCK:
        _UPLOAD_JOBS[job_id] = {
            "status": "processing",
            "user_id": user_id,
            "filename": safe_name,
            "created_at": time.monotonic(),
        }

    worker = threading.Thread(
        target=_run_upload_job,
        args=(job_id, user_id, dataset_id, safe_name, raw_path),
        daemon=True,
    )
    worker.start()

    return {
        "accepted": True,
        "status": "processing",
        "job_id": job_id,
        "filename": safe_name,
    }


@app.get("/api/upload/status/{job_id}")
def api_upload_status(job_id: str, current_user: dict = Depends(get_current_user)):
    if not re.match(r"^[a-fA-F0-9]{6,24}$", job_id):
        raise HTTPException(status_code=400, detail="Invalid upload job identifier.")
    with _UPLOAD_JOBS_LOCK:
        job = _UPLOAD_JOBS.get(job_id)
        if not job or job.get("user_id") != current_user["user_id"]:
            raise HTTPException(status_code=404, detail="Upload job not found.")
        return dict(job)


# ==========================================
# 📊 SYSTEM & DATABASE HEALTH ENDPOINTS
# ==========================================

@app.get("/api/health")
def api_health():
    return {"status": "healthy"}


@app.get("/api/db/stats")
def api_db_stats(current_user: dict = Depends(get_current_user)):
    return database.get_db_statistics(user_id=current_user["user_id"])


# ==========================================
# 📊 REST API ENDPOINTS
# ==========================================

@app.get("/api/summary")
def api_summary(current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return {
            "has_dataset": False,
            "active_dataset": None,
            "summary": {
                "num_rows": 0,
                "num_columns": 0,
                "duplicate_rows": 0,
                "unique_counts": {}
            },
            "columns": []
        }

    df = active_data["df"]
    summary = get_dataset_summary(df)
    cols = get_column_explanations()

    clean_summary = {
        "num_rows": int(summary.get("num_rows", len(df))),
        "num_columns": int(summary.get("num_columns", len(df.columns))),
        "duplicate_rows": int(summary.get("duplicate_rows", 0)),
        "unique_counts": {str(k): int(v) for k, v in summary.get("unique_counts", {}).items()} if hasattr(summary.get("unique_counts"), "items") else {}
    }

    return {
        "has_dataset": True,
        "active_dataset": active_data["metadata"],
        "summary": clean_summary,
        "columns": [{"column": k, "description": v} for k, v in cols.items()]
    }


@app.get("/api/kpis")
def api_kpis(country: Optional[str] = Query(None), current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return {
            "has_dataset": False,
            "active_dataset": None,
            "kpis": {
                "total_revenue": 0.0,
                "total_orders": 0,
                "total_customers": 0,
                "total_products": 0,
                "avg_order_value": 0.0
            },
            "active_records": 0,
            "countries": ["All"]
        }

    df = active_data["df"]

    countries_list = [country] if country and country != "All" else ["All"]
    df_filtered = filter_data(df, countries=countries_list)
    kpis = calculate_kpis(df_filtered)

    all_countries = ["All"] + sorted(df['Country'].unique().tolist())

    return {
        "has_dataset": True,
        "active_dataset": active_data["metadata"],
        "kpis": kpis,
        "active_records": len(df_filtered),
        "countries": all_countries
    }


@app.get("/api/charts/monthly-revenue")
def api_monthly_revenue(country: Optional[str] = Query(None), current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return []
    df = active_data["df"]

    countries_list = [country] if country and country != "All" else ["All"]
    df_filtered = filter_data(df, countries=countries_list)

    monthly_s = df_filtered['TotalPrice'].groupby(df_filtered['InvoiceDate'].dt.to_period('M')).sum().sort_index()
    monthly = monthly_s.reset_index()
    monthly['InvoiceDate'] = monthly['InvoiceDate'].astype(str)
    monthly.columns = ['YearMonth', 'Revenue']
    monthly['Revenue'] = monthly['Revenue'].round(2)

    return monthly.to_dict(orient="records")


@app.get("/api/charts/daily-sales")
def api_daily_sales(country: Optional[str] = Query(None), current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return []
    df = active_data["df"]

    countries_list = [country] if country and country != "All" else ["All"]
    df_filtered = filter_data(df, countries=countries_list)

    daily_s = df_filtered['TotalPrice'].groupby(df_filtered['InvoiceDate'].dt.date).sum().sort_index()
    daily = daily_s.reset_index()
    daily['InvoiceDate'] = daily['InvoiceDate'].astype(str)
    daily.columns = ['Date', 'Revenue']
    daily['Revenue'] = daily['Revenue'].round(2)

    return daily.to_dict(orient="records")


@app.get("/api/charts/top-products")
def api_top_products(country: Optional[str] = Query(None), top_n: int = 10, current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return []
    df = active_data["df"]

    countries_list = [country] if country and country != "All" else ["All"]
    df_filtered = filter_data(df, countries=countries_list)

    top_prod = df_filtered.groupby('Description')['TotalPrice'].sum().reset_index()
    top_prod = top_prod.sort_values('TotalPrice', ascending=False).head(top_n)
    top_prod.columns = ['Product', 'Revenue']
    top_prod['Revenue'] = top_prod['Revenue'].round(2)

    return top_prod.to_dict(orient="records")


@app.get("/api/charts/top-customers")
def api_top_customers(country: Optional[str] = Query(None), top_n: int = 10, current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return []
    df = active_data["df"]

    countries_list = [country] if country and country != "All" else ["All"]
    df_filtered = filter_data(df, countries=countries_list)

    top_cust = df_filtered.groupby('CustomerID')['TotalPrice'].sum().reset_index()
    top_cust['CustomerID'] = top_cust['CustomerID'].astype(str).apply(
        lambda v: f"ID {v}" if v.isdigit() else v
    )
    top_cust = top_cust.sort_values('TotalPrice', ascending=False).head(top_n)
    top_cust.columns = ['Customer', 'Revenue']
    top_cust['Revenue'] = top_cust['Revenue'].round(2)

    return top_cust.to_dict(orient="records")


@app.get("/api/charts/country-revenue")
def api_country_revenue(top_n: int = 10, current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return []
    df = active_data["df"]

    country_df = df.groupby('Country')['TotalPrice'].sum().reset_index()
    country_df = country_df.sort_values('TotalPrice', ascending=False).head(top_n)
    country_df.columns = ['Country', 'Revenue']
    country_df['Revenue'] = country_df['Revenue'].round(2)

    return country_df.to_dict(orient="records")


@app.get("/api/charts/weekday-hour")
def api_weekday_hour(current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return {"weekday": [], "hourly": []}
    df = active_data["df"]

    weekday_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    weekday_df = df.groupby('Weekday')['TotalPrice'].sum().reindex(weekday_order).dropna().reset_index()
    weekday_df.columns = ['Weekday', 'Revenue']
    weekday_df['Revenue'] = weekday_df['Revenue'].round(2)

    hourly_df = df.groupby('Hour')['TotalPrice'].sum().reset_index()
    hourly_df.columns = ['Hour', 'Revenue']
    hourly_df['Hour'] = hourly_df['Hour'].astype(str) + ":00"
    hourly_df['Revenue'] = hourly_df['Revenue'].round(2)

    return {
        "weekday": weekday_df.to_dict(orient="records"),
        "hourly": hourly_df.to_dict(orient="records")
    }


@app.get("/api/segmentation")
def api_segmentation(current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return {"has_dataset": False, "summary": [], "sample": []}
    rfm_df = active_data["rfm"]

    segments_summary = rfm_df.groupby('Segment').agg(
        count=('CustomerID', 'count'),
        total_spend=('Monetary', 'sum'),
        avg_recency=('Recency', 'mean'),
        avg_frequency=('Frequency', 'mean'),
        avg_monetary=('Monetary', 'mean')
    ).reset_index()

    segments_summary['total_spend'] = segments_summary['total_spend'].round(2)
    segments_summary['avg_recency'] = segments_summary['avg_recency'].round(1)
    segments_summary['avg_frequency'] = segments_summary['avg_frequency'].round(1)
    segments_summary['avg_monetary'] = segments_summary['avg_monetary'].round(2)

    scatter_sample = rfm_df[['CustomerID', 'Recency', 'Frequency', 'Monetary', 'Segment']].head(500).to_dict(orient="records")

    return {
        "has_dataset": True,
        "summary": segments_summary.to_dict(orient="records"),
        "sample": scatter_sample
    }


@app.get("/api/segmentation/customer/{customer_id}")
def api_customer_lookup(customer_id: str, current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        raise HTTPException(status_code=404, detail="No active dataset uploaded yet.")
    rfm_df = active_data["rfm"]

    cust_res = rfm_df[rfm_df['CustomerID'].astype(str) == customer_id.strip()]
    if cust_res.empty:
        raise HTTPException(status_code=404, detail="Customer ID not found in active dataset.")

    row = cust_res.iloc[0].to_dict()
    row['Recency'] = float(row['Recency'])
    row['Frequency'] = float(row['Frequency'])
    row['Monetary'] = round(float(row['Monetary']), 2)
    return row


@app.get("/api/market-basket")
def api_market_basket(min_lift: float = 1.5, top_n: int = 50, current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return {
            "stats": {
                "total_rules": 0,
                "filtered_rules": 0,
                "max_lift": 0,
                "max_confidence": 0
            },
            "rules": []
        }
    rules_df = active_data["rules"]

    filtered = rules_df[rules_df['lift'] >= min_lift].sort_values('lift', ascending=False).head(top_n) if not rules_df.empty else pd.DataFrame()

    if not filtered.empty:
        records = filtered[['antecedents', 'consequents', 'support', 'confidence', 'lift']].copy()
        records['support'] = (records['support'] * 100).round(2)
        records['confidence'] = (records['confidence'] * 100).round(2)
        records['lift'] = records['lift'].round(2)
        rec_list = records.to_dict(orient="records")
    else:
        rec_list = []

    stats = {
        "total_rules": len(rules_df),
        "filtered_rules": len(filtered),
        "max_lift": round(float(rules_df['lift'].max()), 2) if not rules_df.empty else 0,
        "max_confidence": round(float(rules_df['confidence'].max()) * 100, 2) if not rules_df.empty else 0
    }

    return {
        "stats": stats,
        "rules": rec_list
    }


@app.get("/api/recommend")
def api_recommend(product: str, top_n: int = 5, current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return {
            "product": product,
            "recommendations": [],
            "is_fallback": False
        }
    rules_df = active_data["rules"]
    df = active_data["df"]

    recs = recommend_products(product, rules_df, top_n=top_n)

    is_fallback = False
    if not recs:
        is_fallback = True
        recs = df['Description'].value_counts().head(top_n).index.tolist()

    return {
        "product": product,
        "recommendations": recs,
        "is_fallback": is_fallback
    }


@app.get("/api/forecast")
def api_forecast(days: int = 14, model: str = "lstm", current_user: dict = Depends(get_current_user)):
    model_type = (model or "lstm").strip().lower()
    if model_type not in ("lstm", "ann"):
        model_type = "lstm"
    model_label = "ANN (Multi-Layer Perceptron)" if model_type == "ann" else "LSTM (Recurrent Neural Network)"

    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return {
            "has_dataset": False,
            "model_type": model_type,
            "model_label": model_label,
            "metrics": {"mae": 0.0, "rmse": 0.0, "r2": 0.0},
            "historical": [],
            "future": []
        }

    df = active_data["df"]
    daily_df = active_data["daily"]

    try:
        eval_res = train_sales_forecaster(df, model_type=model_type, save_artifacts=False)
        future_df = forecast_future_sales(daily_df, days_ahead=days, model_type=model_type)
        metrics = {
            "mae": round(eval_res['mae'], 2),
            "rmse": round(eval_res['rmse'], 2),
            "r2": round(eval_res['r2'], 4)
        }
        model_label = eval_res.get("model_label", model_label)
    except Exception as ex:
        print(f"Warning in forecast execution: {ex}")
        eval_res = {'mae': 0.0, 'rmse': 0.0, 'r2': 0.0}
        future_df = pd.DataFrame({
            'Date': pd.date_range(start=daily_df['Date'].max() + pd.Timedelta(days=1), periods=days),
            'Predicted_Sales': [daily_df['TotalPrice'].mean()] * days
        })
        metrics = eval_res

    historical = daily_df.tail(60).copy()
    historical['Date'] = historical['Date'].dt.date.astype(str)
    historical['TotalPrice'] = historical['TotalPrice'].round(2)

    future = future_df.copy()
    future['Date'] = future['Date'].dt.date.astype(str)
    future['Predicted_Sales'] = future['Predicted_Sales'].round(2)

    return {
        "has_dataset": True,
        "model_type": model_type,
        "model_label": model_label,
        "metrics": metrics,
        "historical": historical[['Date', 'TotalPrice']].rename(columns={'TotalPrice': 'Revenue'}).to_dict(orient="records"),
        "future": future.to_dict(orient="records")
    }


@app.post("/api/chat")
def api_chat(payload: dict = Body(...), current_user: dict = Depends(get_current_user)):
    query_text = payload.get("query", "").strip()
    if not query_text:
        return {"response": "Please enter a question about your dataset."}

    try:
        active_data = get_active_data(current_user["user_id"])
        if not active_data:
            return {
                "response": "You haven't uploaded a dataset yet. Go to Upload Dataset to add your CSV or Excel file first, then I can analyze it and answer your questions.",
                "active_dataset": None,
                "recommendations": []
            }

        active_meta = active_data["metadata"]
        dataset_id = active_meta.get("dataset_id", "unknown")
        ds_name = active_meta.get("filename", "Active Dataset")
        assistant = get_dataset_rag_assistant(dataset_id)

        # Ensure RAG Assistant is bound to this user's active dataset
        if assistant.df is None or not assistant.documents or assistant.dataset_name != ds_name:
            assistant.build_knowledge_base(
                active_data["df"],
                active_data.get("rules"),
                active_data.get("rfm"),
                dataset_name=ds_name,
                save_to_disk=False
            )

        response = assistant.query(query_text)

        # Log interaction into PostgreSQL database
        try:
            is_violation = not assistant.is_domain_question(query_text)
            database.log_chat_query(
                dataset_id=dataset_id,
                username=current_user.get("username", "retail_user"),
                query=query_text,
                response=response,
                is_violation=is_violation
            )
        except Exception as log_ex:
            print(f"Chat log warning: {log_ex}")

        return {
            "response": response,
            "active_dataset": ds_name,
            "recommendations": []
        }
    except Exception as e:
        return {"response": f"Error querying AI assistant: {e}", "active_dataset": "Unknown", "recommendations": []}


@app.get("/api/search")
def api_search(q: str, current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return {"found": False, "query": q}
    df = active_data["df"]
    q_str = q.strip().lower()

    matching_prods = [p for p in df['Description'].unique() if q_str in str(p).lower()]

    if not matching_prods:
        return {"found": False, "query": q}

    top_match = matching_prods[0]
    item_df = df[df['Description'] == top_match]

    return {
        "found": True,
        "product": top_match,
        "total_revenue": round(float(item_df['TotalPrice'].sum()), 2),
        "units_sold": int(item_df['Quantity'].sum()),
        "distinct_customers": int(item_df['CustomerID'].nunique()),
        "avg_unit_price": round(float(item_df['UnitPrice'].mean()), 2),
        "all_matches": matching_prods[:10]
    }


@app.get("/api/products")
def api_products(current_user: dict = Depends(get_current_user)):
    active_data = get_active_data(current_user["user_id"])
    if not active_data:
        return {"products": []}
    df = active_data["df"]
    prods = sorted(df['Description'].unique().tolist())
    return {"products": prods}


# Mount Static Frontend Files
web_dir = os.path.join(os.path.dirname(__file__), "web_frontend")
os.makedirs(web_dir, exist_ok=True)

@app.middleware("http")
async def security_and_no_cache_middleware(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
    response.headers["Cross-Origin-Opener-Policy"] = "same-origin-allow-popups"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; "
        "script-src 'self' https://cdn.jsdelivr.net https://cdn.plot.ly https://unpkg.com https://accounts.google.com; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://accounts.google.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data: https:; "
        "connect-src 'self' https://accounts.google.com https://oauth2.googleapis.com https://cdn.jsdelivr.net https://unpkg.com; "
        "frame-src https://accounts.google.com; "
        "base-uri 'self'; form-action 'self';"
    )
    return response

app.mount("/static", StaticFiles(directory=web_dir), name="static")

@app.get("/", response_class=HTMLResponse)
def serve_index():
    index_path = os.path.join(web_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path, headers={
            "Cache-Control": "no-cache, no-store, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0"
        })
    return "<h1>AI Retail Intelligence Platform Web App is Running!</h1>"

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
