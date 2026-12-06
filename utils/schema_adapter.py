import io
import re
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


def _norm_col(name: object) -> str:
    """Normalize a column header into lowercase snake tokens for matching."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def read_uploaded_dataframe(filename: str, contents: bytes) -> pd.DataFrame:
    """Read CSV, TSV, TXT, XLSX, or XLS bytes flexibly across encodings and delimiters."""
    lower = (filename or "").lower()

    if lower.endswith(".xlsx") or lower.endswith(".xls"):
        # Stream .xlsx with openpyxl read_only mode first to cut peak RAM & parse time drastically
        if lower.endswith(".xlsx"):
            try:
                import openpyxl
                wb = openpyxl.load_workbook(io.BytesIO(contents), read_only=True, data_only=True)
                try:
                    df = pd.DataFrame()
                    for sheet_name in wb.sheetnames:
                        ws = wb[sheet_name]
                        rows_iter = ws.iter_rows(values_only=True)
                        header_row = next(rows_iter, None)
                        if not header_row:
                            continue
                        headers = [
                            str(h).strip() if h is not None and str(h).strip() else f"Column_{i + 1}"
                            for i, h in enumerate(header_row)
                        ]
                        data_rows = [r for r in rows_iter if any(v is not None for v in r)]
                        if data_rows:
                            df = pd.DataFrame(data_rows, columns=headers)
                            df = df.dropna(axis=1, how="all")
                            if not df.empty:
                                df.columns = [str(c).strip() for c in df.columns]
                                return df
                finally:
                    wb.close()
            except Exception:
                pass

        excel_file = pd.ExcelFile(io.BytesIO(contents))
        df = pd.DataFrame()
        for sheet in excel_file.sheet_names:
            candidate = pd.read_excel(excel_file, sheet_name=sheet)
            candidate = candidate.dropna(how="all").dropna(axis=1, how="all")
            if not candidate.empty:
                df = candidate
                break
        if df.empty:
            raise ValueError("Uploaded Excel workbook contains no usable data rows.")
        df.columns = [str(c).strip() for c in df.columns]
        return df

    if lower.endswith(".csv") or lower.endswith(".tsv") or lower.endswith(".txt"):
        last_err = None
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
            try:
                text = contents.decode(enc)
                # First try standard comma CSV (or tab for .tsv)
                default_sep = "\t" if lower.endswith(".tsv") else ","
                df = pd.read_csv(io.StringIO(text), sep=default_sep)
                if df.shape[1] == 1:
                    # Try automatic delimiter sniffing for semicolon, tab, or pipe CSVs
                    df_auto = pd.read_csv(io.StringIO(text), sep=None, engine="python")
                    if df_auto.shape[1] > 1:
                        df = df_auto
                df = df.dropna(how="all").dropna(axis=1, how="all")
                if not df.empty:
                    df.columns = [str(c).strip() for c in df.columns]
                    return df
            except Exception as exc:
                last_err = exc
                continue
        if last_err:
            raise ValueError(f"Could not parse tabular file: {last_err}")
        raise ValueError("Uploaded file contains no usable rows.")

    raise ValueError("Unsupported file format. Please upload a .csv, .tsv, .xlsx, or .xls file.")


def _parse_numeric_series(series: pd.Series) -> pd.Series:
    """Parse numeric values safely even when formatted with currency symbols or commas."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace(r"[£$€₹,\s]", "", regex=True)
        .str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _find_best_column(
    columns: List[str],
    norm_map: Dict[str, str],
    aliases: List[str],
    used_cols: set,
    exact_only: bool = False,
) -> Optional[str]:
    """Match the highest-priority column by normalized alias list."""
    available = [c for c in columns if c not in used_cols]
    # Pass 1: exact normalized equality in priority order
    for alias in aliases:
        for col in available:
            if norm_map[col] == alias:
                return col
    if exact_only:
        return None
    # Pass 2: token / substring containment in priority order
    for alias in aliases:
        if len(alias) < 4:
            continue
        for col in available:
            ncol = norm_map[col]
            if alias in ncol or ncol in alias:
                return col
    return None


def _detect_datetime_column(df: pd.DataFrame, used_cols: set) -> Optional[str]:
    """Detect any datetime column or string column that parses as dates."""
    for col in df.columns:
        if col in used_cols:
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    for col in df.columns:
        if col in used_cols or pd.api.types.is_numeric_dtype(df[col]):
            continue
        sample = df[col].dropna().astype(str).head(50)
        if sample.empty:
            continue
        # Require date-like separators so random text/numbers aren't treated as timestamps
        date_like_ratio = sample.str.contains(r"[-/:T]|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec", case=False, regex=True).mean()
        if date_like_ratio < 0.5:
            continue
        parsed = pd.to_datetime(sample, errors="coerce")
        if parsed.notna().mean() >= 0.6:
            return col
    return None


def _format_id_series(series: pd.Series) -> pd.Series:
    """Vectorized clean formatting for numeric or alphanumeric identifiers."""
    if pd.api.types.is_integer_dtype(series):
        return series.astype(str)
    s = series.where(series.notna(), "").astype(str).str.strip()
    s = s.str.replace(r"\.0+$", "", regex=True)
    return s.replace({"nan": "", "None": "", "NaT": "", "<NA>": ""})


def _pick_best_categorical_col(df: pd.DataFrame, exclude: set) -> Optional[str]:
    """Pick the most informative text/categorical column as a fallback label."""
    best_col = None
    best_score = -1.0
    n_rows = max(1, len(df))

    for col in df.columns:
        if col in exclude:
            continue
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        non_null = s.dropna().astype(str).str.strip()
        non_null = non_null[non_null != ""]
        if non_null.empty:
            continue
        uniq_ratio = non_null.nunique() / max(1, len(non_null))
        avg_len = non_null.head(100).str.len().mean()
        # Prefer descriptive labels with moderate cardinality and readable length
        score = (1.0 - abs(uniq_ratio - 0.35)) + min(avg_len / 20.0, 1.0) + (len(non_null) / n_rows)
        if score > best_score:
            best_score = score
            best_col = col
    return best_col


def _pick_best_numeric_col(df: pd.DataFrame, exclude: set) -> Optional[str]:
    """Pick the strongest non-ID numeric metric column as a fallback value."""
    id_hints = ("id", "code", "zip", "postal", "phone", "year", "month", "day", "hour", "lat", "lon", "index")
    best_col = None
    best_score = -1.0

    for col in df.columns:
        if col in exclude:
            continue
        ncol = _norm_col(col)
        if any(h == ncol or ncol.endswith(f"_{h}") for h in id_hints):
            continue
        parsed = _parse_numeric_series(df[col]).dropna()
        if len(parsed) < max(1, int(len(df) * 0.3)):
            continue
        if parsed.nunique() <= 1 and (parsed == 0).all():
            continue
        pos_ratio = float((parsed > 0).mean())
        score = pos_ratio * 2.0 + (len(parsed) / max(1, len(df)))
        if score > best_score:
            best_score = score
            best_col = col
    return best_col


def adapt_dataframe(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Adapt any retail, e-commerce, sales, or general tabular dataset into the canonical
    analytics schema required by KPI, EDA, RFM, Market Basket, Forecasting, and RAG modules.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("Uploaded dataset is empty.")

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").drop_duplicates().reset_index(drop=True)
    if df.empty:
        raise ValueError("Uploaded dataset contains no valid rows after removing empty lines.")

    cols = list(df.columns)
    norm_map = {c: _norm_col(c) for c in cols}
    used: set = set()
    mapping: Dict[str, str] = {}

    # 1. Date / Timestamp detection
    date_aliases = [
        "invoicedate", "invoice_date", "order_date", "orderdate", "transaction_date",
        "transactiondate", "sale_date", "sales_date", "purchase_date", "purchasedate",
        "created_at", "created_date", "date", "timestamp", "datetime", "billing_date",
        "ship_date", "order_timestamp", "txn_date", "time", "period"
    ]
    date_col = _find_best_column(cols, norm_map, date_aliases, used)
    if not date_col:
        date_col = _detect_datetime_column(df, used)

    if date_col:
        used.add(date_col)
        mapping["InvoiceDate"] = date_col
        parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
        if parsed_dates.notna().mean() < 0.5:
            parsed_dayfirst = pd.to_datetime(df[date_col], errors="coerce", dayfirst=True)
            if parsed_dayfirst.notna().mean() > parsed_dates.notna().mean():
                parsed_dates = parsed_dayfirst
        # If there are valid dates, drop only invalid date rows when >= 20% rows parsed
        if parsed_dates.notna().any():
            valid_mask = parsed_dates.notna()
            df = df.loc[valid_mask].copy()
            df["InvoiceDate"] = parsed_dates.loc[valid_mask]
        else:
            date_col = None

    if not date_col:
        # Check separate Year / Month (/ Day) columns
        year_col = _find_best_column(cols, norm_map, ["year"], used, exact_only=True)
        month_col = _find_best_column(cols, norm_map, ["month"], used, exact_only=True)
        day_col = _find_best_column(cols, norm_map, ["day"], used, exact_only=True)
        if year_col and month_col:
            y_vals = pd.to_numeric(df[year_col], errors="coerce").fillna(2025).astype(int)
            m_vals = pd.to_numeric(df[month_col], errors="coerce").fillna(1).clip(1, 12).astype(int)
            d_vals = pd.to_numeric(df[day_col], errors="coerce").fillna(1).clip(1, 28).astype(int) if day_col else 1
            df["InvoiceDate"] = pd.to_datetime({"year": y_vals, "month": m_vals, "day": d_vals}, errors="coerce")
            df["InvoiceDate"] = df["InvoiceDate"].fillna(pd.Timestamp.today().normalize())
            mapping["InvoiceDate"] = f"{year_col}+{month_col}"
        else:
            # Synthesize daily timestamps ending today so all time-series widgets work seamlessly
            end_dt = pd.Timestamp.today().normalize()
            n_rows = len(df)
            span = min(max(n_rows, 1), 180)
            synth_dates = pd.date_range(end=end_dt, periods=span, freq="D")
            idx = np.linspace(0, span - 1, n_rows).astype(int)
            df["InvoiceDate"] = synth_dates[idx]
            mapping["InvoiceDate"] = "Synthesized Timeline"

    # 2. Numeric Value Columns (TotalPrice, UnitPrice, Quantity)
    total_aliases = [
        "totalprice", "total_price", "total_amount", "total_sales", "total_revenue",
        "total_spent", "total", "sales", "revenue", "amount", "line_total", "net_sales",
        "gross_sales", "subtotal", "order_total", "price_total", "gmv", "income", "value", "spend", "profit"
    ]
    unit_price_aliases = [
        "unitprice", "unit_price", "price_per_unit", "item_price", "selling_price",
        "price", "rate", "mrp", "unit_cost", "cost", "avg_price", "lineitem_price"
    ]
    qty_aliases = [
        "quantity", "qty", "quantities", "units_sold", "units", "order_quantity",
        "lineitem_quantity", "item_count", "items", "volume", "count", "num_items"
    ]

    total_col = _find_best_column(cols, norm_map, total_aliases, used)
    if total_col:
        used.add(total_col)
    unit_col = _find_best_column(cols, norm_map, unit_price_aliases, used)
    if unit_col:
        used.add(unit_col)
    qty_col = _find_best_column(cols, norm_map, qty_aliases, used)
    if qty_col:
        used.add(qty_col)

    qty_s = _parse_numeric_series(df[qty_col]) if qty_col else None
    unit_s = _parse_numeric_series(df[unit_col]) if unit_col else None
    tot_s = _parse_numeric_series(df[total_col]) if total_col else None

    if qty_s is not None and unit_s is not None and tot_s is None:
        df["Quantity"] = qty_s
        df["UnitPrice"] = unit_s
        df["TotalPrice"] = (qty_s * unit_s).round(2)
        mapping["Quantity"] = qty_col
        mapping["UnitPrice"] = unit_col
        mapping["TotalPrice"] = f"{qty_col} * {unit_col}"
    elif tot_s is not None:
        df["TotalPrice"] = tot_s.round(2)
        mapping["TotalPrice"] = total_col
        if qty_s is not None and unit_s is not None:
            df["Quantity"] = qty_s.fillna(1.0)
            df["UnitPrice"] = unit_s.fillna(tot_s)
            mapping["Quantity"] = qty_col
            mapping["UnitPrice"] = unit_col
        elif qty_s is not None:
            safe_qty = qty_s.replace(0, np.nan).fillna(1.0)
            df["Quantity"] = safe_qty
            df["UnitPrice"] = (tot_s / safe_qty).round(2)
            mapping["Quantity"] = qty_col
            mapping["UnitPrice"] = f"{total_col} / {qty_col}"
        elif unit_s is not None:
            safe_unit = unit_s.replace(0, np.nan).fillna(1.0)
            df["UnitPrice"] = safe_unit
            df["Quantity"] = (tot_s / safe_unit).round(2)
            mapping["UnitPrice"] = unit_col
            mapping["Quantity"] = f"{total_col} / {unit_col}"
        else:
            df["Quantity"] = 1
            df["UnitPrice"] = tot_s.round(2)
            mapping["Quantity"] = "Default (1)"
            mapping["UnitPrice"] = total_col
    elif unit_s is not None:
        df["UnitPrice"] = unit_s.round(2)
        df["Quantity"] = qty_s.fillna(1.0) if qty_s is not None else 1
        df["TotalPrice"] = (df["Quantity"] * df["UnitPrice"]).round(2)
        mapping["UnitPrice"] = unit_col
        mapping["Quantity"] = qty_col or "Default (1)"
        mapping["TotalPrice"] = unit_col
    elif qty_s is not None:
        df["Quantity"] = qty_s
        df["UnitPrice"] = 1.0
        df["TotalPrice"] = qty_s.round(2)
        mapping["Quantity"] = qty_col
        mapping["UnitPrice"] = "Default (1.0)"
        mapping["TotalPrice"] = qty_col
    else:
        fallback_num = _pick_best_numeric_col(df, used)
        if fallback_num:
            used.add(fallback_num)
            num_s = _parse_numeric_series(df[fallback_num]).fillna(0.0)
            df["Quantity"] = 1
            df["UnitPrice"] = num_s.round(2)
            df["TotalPrice"] = num_s.round(2)
            mapping["TotalPrice"] = fallback_num
        else:
            df["Quantity"] = 1
            df["UnitPrice"] = 1.0
            df["TotalPrice"] = 1.0
            mapping["TotalPrice"] = "Row Count (1.0)"

    # Clean numeric rows without accidentally wiping an entire dataset
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce").fillna(1.0)
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce").fillna(0.0)
    df["TotalPrice"] = pd.to_numeric(df["TotalPrice"], errors="coerce").fillna(0.0)

    positive_mask = (df["TotalPrice"] > 0) & (df["Quantity"] > 0)
    if positive_mask.any():
        df = df.loc[positive_mask].copy()
    else:
        # Handle datasets where values may be zero or mixed signs
        df["TotalPrice"] = df["TotalPrice"].abs()
        df["Quantity"] = df["Quantity"].abs().replace(0, 1)
        df["UnitPrice"] = df["UnitPrice"].abs()

    # 3. Description (Product / Item / Primary Entity Label)
    desc_aliases = [
        "description", "product_name", "productname", "product", "item_name", "item_description",
        "item", "lineitem_name", "sku_name", "title", "goods", "merchandise",
        "sub_category", "subcategory", "category", "service", "plan", "course", "name", "label"
    ]
    desc_col = _find_best_column(cols, norm_map, desc_aliases, used)
    if desc_col:
        used.add(desc_col)
    else:
        desc_col = _pick_best_categorical_col(df, used)
        if desc_col:
            used.add(desc_col)

    if desc_col:
        df["Description"] = df[desc_col].fillna("Unknown Item").astype(str).str.strip()
        df.loc[df["Description"] == "", "Description"] = "Unknown Item"
        mapping["Description"] = desc_col
    else:
        df["Description"] = [f"Record {i + 1}" for i in range(len(df))]
        mapping["Description"] = "Synthesized Item"

    # 4. StockCode (Product / SKU ID)
    sku_aliases = [
        "stockcode", "stock_code", "product_code", "product_id", "productid",
        "sku", "item_code", "item_id", "asin", "upc", "barcode", "part_number", "category_id"
    ]
    sku_col = _find_best_column(cols, norm_map, sku_aliases, used)
    if sku_col:
        used.add(sku_col)
        df["StockCode"] = df[sku_col].fillna("SKU_UNKNOWN").astype(str).str.strip()
        mapping["StockCode"] = sku_col
    else:
        codes, _ = pd.factorize(df["Description"])
        df["StockCode"] = [f"SKU_{c + 1:04d}" for c in codes]
        mapping["StockCode"] = "Derived from Description"

    # 5. CustomerID (Buyer / Client / Account)
    cust_aliases = [
        "customerid", "customer_id", "customer_name", "customername", "customer",
        "client_id", "client_name", "client", "user_id", "userid", "user_name", "user",
        "buyer_id", "buyer", "account_id", "account_name", "account", "member_id",
        "email", "customer_email", "segment", "rep", "salesperson"
    ]
    cust_col = _find_best_column(cols, norm_map, cust_aliases, used)
    if cust_col:
        used.add(cust_col)
        formatted_cust = _format_id_series(df[cust_col])
        formatted_cust = formatted_cust.replace("", "GUEST_USER")
        df["CustomerID"] = formatted_cust
        mapping["CustomerID"] = cust_col
    else:
        fallback_cust = _pick_best_categorical_col(df, used)
        if fallback_cust:
            used.add(fallback_cust)
            df["CustomerID"] = _format_id_series(df[fallback_cust]).replace("", "GUEST_USER")
            mapping["CustomerID"] = fallback_cust
        else:
            df["CustomerID"] = [f"CUST_{(i % max(1, min(len(df), 25))) + 1}" for i in range(len(df))]
            mapping["CustomerID"] = "Synthesized Customers"

    # 6. InvoiceNo (Order / Transaction ID)
    inv_aliases = [
        "invoiceno", "invoice_no", "invoice_number", "invoice", "order_id", "orderid",
        "order_number", "transaction_id", "transactionid", "txn_id", "receipt_no",
        "bill_no", "ticket_id", "reference", "id"
    ]
    inv_col = _find_best_column(cols, norm_map, inv_aliases, used)
    if inv_col:
        used.add(inv_col)
        df["InvoiceNo"] = _format_id_series(df[inv_col]).replace("", "ORD_UNKNOWN")
        # Remove UCI-style cancellation lines only when genuine non-cancelled rows remain
        if norm_map[inv_col].startswith("invoice"):
            non_cancel = ~df["InvoiceNo"].str.upper().str.startswith("C")
            if non_cancel.any() and (~non_cancel).sum() < len(df):
                df = df.loc[non_cancel].copy()
        mapping["InvoiceNo"] = inv_col
    else:
        # Group rows sharing the same customer + date into a single transaction order
        date_key = df["InvoiceDate"].dt.strftime("%Y%m%d")
        grp_codes, _ = pd.factorize(df["CustomerID"].astype(str) + "_" + date_key)
        df["InvoiceNo"] = [f"ORD_{c + 1:06d}" for c in grp_codes]
        mapping["InvoiceNo"] = "Grouped Order ID"

    # 7. Country / Region / Store
    country_aliases = [
        "country", "region", "market", "territory", "state", "city",
        "location", "area", "store", "branch", "billing_country"
    ]
    country_col = _find_best_column(cols, norm_map, country_aliases, used)
    if country_col:
        used.add(country_col)
        df["Country"] = df[country_col].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
        mapping["Country"] = country_col
    else:
        df["Country"] = "Global"
        mapping["Country"] = "Default (Global)"

    # 8. Derived Date Dimensions
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"]).copy()
    df["Year"] = df["InvoiceDate"].dt.year
    df["Month"] = df["InvoiceDate"].dt.month
    df["Day"] = df["InvoiceDate"].dt.day
    df["Weekday"] = df["InvoiceDate"].dt.day_name()
    df["Hour"] = df["InvoiceDate"].dt.hour

    return df.reset_index(drop=True), mapping
