import gc
import io
import os
import re
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


def _norm_col(name: object) -> str:
    """Normalize a column header into lowercase snake tokens for matching."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _dedup_object_series(s: pd.Series) -> pd.Series:
    """Share identical Python objects across repeated object values (saves tens of MBs on repeated strings)."""
    if s.dtype != object or len(s) < 5000:
        return s
    try:
        codes, uniques = pd.factorize(s, sort=False)
        if len(uniques) >= int(len(s) * 0.65):
            return s
        arr = np.empty(len(codes), dtype=object)
        valid = codes >= 0
        arr[valid] = uniques.to_numpy(dtype=object)[codes[valid]]
        if not valid.all():
            arr[~valid] = None
        return pd.Series(arr, index=s.index, dtype=object)
    except Exception:
        return s


def read_csv_low_memory(source, **kwargs) -> pd.DataFrame:
    """Read CSV/gzip CSV in 40k-row chunks while pooling repeated strings to bound peak RSS."""
    chunks = []
    str_pool: Dict[str, str] = {}
    kwargs = dict(kwargs)
    kwargs.setdefault("chunksize", 40000)
    kwargs.setdefault("low_memory", False)
    try:
        reader = pd.read_csv(source, **kwargs)
        for chunk in reader:
            if chunk.empty:
                continue
            for col_name in chunk.columns:
                s = chunk[col_name]
                if s.dtype == object:
                    arr = s.to_numpy(dtype=object, copy=True)
                    for idx in range(len(arr)):
                        v = arr[idx]
                        if isinstance(v, str):
                            arr[idx] = str_pool.setdefault(v, v)
                    chunk[col_name] = pd.Series(arr, index=s.index, dtype=object)
            chunks.append(chunk)
        str_pool.clear()
        if not chunks:
            return pd.DataFrame()
        df = chunks[0] if len(chunks) == 1 else pd.concat(chunks, ignore_index=True)
        chunks.clear()
        gc.collect()
        return df
    except Exception:
        str_pool.clear()
        chunks.clear()
        raise


def read_uploaded_dataframe(filename: str, source: Union[bytes, str]) -> pd.DataFrame:
    """Read CSV, TSV, TXT, XLSX, or XLS from file path or bytes with bounded peak memory."""
    lower = (filename or "").lower()
    is_path = isinstance(source, str)

    if lower.endswith(".xlsx") or lower.endswith(".xls"):
        # 1. Try fast Rust calamine reader with immediate workbook release & chunked string-pooled slicing
        try:
            from python_calamine import CalamineWorkbook
            wb = CalamineWorkbook.from_path(source) if is_path else CalamineWorkbook.from_filelike(io.BytesIO(source))
            sheet_names = list(wb.sheet_names)
            for sheet_name in sheet_names:
                rows = wb.get_sheet_by_name(sheet_name).to_python(skip_empty_area=True)
                if not rows or len(rows) < 2:
                    continue
                del wb
                gc.collect()

                header_row = rows.pop(0)
                headers = [
                    str(h).strip() if h is not None and str(h).strip() else f"Column_{i + 1}"
                    for i, h in enumerate(header_row)
                ]
                n_cols = len(headers)
                chunk_size = 35000
                chunks = []
                str_pool: Dict[str, str] = {}
                while rows:
                    slice_rows = rows[:chunk_size]
                    del rows[:chunk_size]
                    batch = []
                    for r in slice_rows:
                        if any(v is not None for v in r):
                            if len(r) != n_cols:
                                r = (list(r) + [None] * n_cols)[:n_cols]
                            batch.append(
                                tuple(str_pool.setdefault(v, v) if isinstance(v, str) else v for v in r)
                            )
                    del slice_rows
                    if batch:
                        chunks.append(pd.DataFrame(batch, columns=headers))
                        batch.clear()
                del rows
                str_pool.clear()
                if chunks:
                    df = chunks[0] if len(chunks) == 1 else pd.concat(chunks, ignore_index=True)
                    chunks.clear()
                    gc.collect()
                    df.dropna(axis=1, how="all", inplace=True)
                    if not df.empty:
                        df.columns = [str(c).strip() for c in df.columns]
                        return df
            try:
                del wb
            except Exception:
                pass
        except Exception:
            pass

        # 2. Fall back to bounded chunked openpyxl streaming for .xlsx
        if lower.endswith(".xlsx"):
            try:
                import openpyxl
                target = source if is_path else io.BytesIO(source)
                wb = openpyxl.load_workbook(target, read_only=True, data_only=True)
                try:
                    chunk_size = 40000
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
                        chunks = []
                        batch = []
                        str_pool: Dict[str, str] = {}
                        for row in rows_iter:
                            if any(v is not None for v in row):
                                batch.append(
                                    tuple(str_pool.setdefault(v, v) if isinstance(v, str) else v for v in row)
                                )
                                if len(batch) >= chunk_size:
                                    chunks.append(pd.DataFrame(batch, columns=headers))
                                    batch.clear()
                        if batch:
                            chunks.append(pd.DataFrame(batch, columns=headers))
                            batch.clear()
                        str_pool.clear()
                        if chunks:
                            df = chunks[0] if len(chunks) == 1 else pd.concat(chunks, ignore_index=True)
                            chunks.clear()
                            gc.collect()
                            df.dropna(axis=1, how="all", inplace=True)
                            if not df.empty:
                                df.columns = [str(c).strip() for c in df.columns]
                                return df
                finally:
                    wb.close()
            except Exception:
                pass

        target = source if is_path else io.BytesIO(source)
        excel_file = pd.ExcelFile(target)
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
        default_sep = "\t" if lower.endswith(".tsv") else ","
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
            try:
                csv_target = source if is_path else io.BytesIO(source)
                df = read_csv_low_memory(csv_target, sep=default_sep, encoding=enc)
                if df.shape[1] == 1:
                    csv_target_auto = source if is_path else io.BytesIO(source)
                    df_auto = pd.read_csv(csv_target_auto, sep=None, engine="python", encoding=enc)
                    if df_auto.shape[1] > 1:
                        df = df_auto
                df.dropna(how="all", inplace=True)
                df.dropna(axis=1, how="all", inplace=True)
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
    """Vectorized low-memory formatting for numeric or alphanumeric identifiers via unique mapping."""
    if len(series) >= 5000:
        try:
            codes, uniques = pd.factorize(series, sort=False)
            if len(uniques) < int(len(series) * 0.7):
                u_s = uniques.to_series().fillna("").astype(str).str.strip()
                u_s = u_s.str.replace(r"\.0+$", "", regex=True)
                u_s = u_s.replace({"nan": "", "None": "", "NaT": "", "<NA>": ""})
                u_arr = u_s.to_numpy(dtype=object)
                arr = np.empty(len(codes), dtype=object)
                valid = codes >= 0
                arr[valid] = u_arr[codes[valid]]
                if not valid.all():
                    arr[~valid] = ""
                return pd.Series(arr, index=series.index, dtype=object)
        except Exception:
            pass

    if pd.api.types.is_integer_dtype(series):
        return series.astype(str)
    s = series.where(series.notna(), "").astype(str).str.strip()
    s = s.str.replace(r"\.0+$", "", regex=True)
    return s.replace({"nan": "", "None": "", "NaT": "", "<NA>": ""})


def _clean_text_series(series: pd.Series, fallback: str) -> pd.Series:
    """Trim text series and replace empty/missing values via unique mapping to avoid temporary string copies."""
    if len(series) >= 5000:
        try:
            codes, uniques = pd.factorize(series, sort=False)
            if len(uniques) < int(len(series) * 0.7):
                u_s = uniques.to_series().fillna(fallback).astype(str).str.strip()
                u_s = u_s.replace({"": fallback, "nan": fallback, "None": fallback, "NaT": fallback, "<NA>": fallback})
                u_arr = u_s.to_numpy(dtype=object)
                arr = np.empty(len(codes), dtype=object)
                valid = codes >= 0
                arr[valid] = u_arr[codes[valid]]
                if not valid.all():
                    arr[~valid] = fallback
                return pd.Series(arr, index=series.index, dtype=object)
        except Exception:
            pass
    s = series.fillna(fallback).astype(str).str.strip()
    return s.replace("", fallback)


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


def _iter_raw_chunks(filename: str, path: str, chunk_size: int = 35000):
    """Yield raw DataFrame chunks cleanly from disk without loading an entire large Excel/CSV file at once."""
    lower = (filename or "").lower()

    if lower.endswith(".xlsx") or lower.endswith(".xls"):
        # 1. Fast Rust calamine reader with immediate workbook release & chunked string-pooled slicing
        try:
            from python_calamine import CalamineWorkbook
            wb = CalamineWorkbook.from_path(path)
            sheet_names = list(wb.sheet_names)
            for sheet_name in sheet_names:
                rows = wb.get_sheet_by_name(sheet_name).to_python(skip_empty_area=True)
                if not rows or len(rows) < 2:
                    continue
                del wb
                gc.collect()

                header_row = rows.pop(0)
                headers = [
                    str(h).strip() if h is not None and str(h).strip() else f"Column_{i + 1}"
                    for i, h in enumerate(header_row)
                ]
                n_cols = len(headers)
                str_pool: Dict[str, str] = {}
                while rows:
                    slice_rows = rows[:chunk_size]
                    del rows[:chunk_size]
                    batch = []
                    for r in slice_rows:
                        if any(v is not None for v in r):
                            if len(r) != n_cols:
                                r = (list(r) + [None] * n_cols)[:n_cols]
                            batch.append(
                                tuple(str_pool.setdefault(v, v) if isinstance(v, str) else v for v in r)
                            )
                    del slice_rows
                    if batch:
                        chunk_df = pd.DataFrame(batch, columns=headers)
                        batch.clear()
                        chunk_df.columns = [str(c).strip() for c in chunk_df.columns]
                        yield chunk_df
                del rows
                str_pool.clear()
                return
            try:
                del wb
            except Exception:
                pass
        except Exception:
            pass

        # 2. Chunked openpyxl read_only streaming
        if lower.endswith(".xlsx"):
            try:
                import openpyxl
                wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
                try:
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
                        str_pool = {}
                        batch = []
                        yielded = False
                        for row in rows_iter:
                            if any(v is not None for v in row):
                                batch.append(
                                    tuple(str_pool.setdefault(v, v) if isinstance(v, str) else v for v in row)
                                )
                                if len(batch) >= chunk_size:
                                    yielded = True
                                    chunk_df = pd.DataFrame(batch, columns=headers)
                                    batch.clear()
                                    chunk_df.columns = [str(c).strip() for c in chunk_df.columns]
                                    yield chunk_df
                        if batch:
                            yielded = True
                            chunk_df = pd.DataFrame(batch, columns=headers)
                            batch.clear()
                            chunk_df.columns = [str(c).strip() for c in chunk_df.columns]
                            yield chunk_df
                        str_pool.clear()
                        if yielded:
                            return
                finally:
                    wb.close()
            except Exception:
                pass

        # 3. Legacy fallback (.xls)
        yield read_uploaded_dataframe(filename, path)
        return

    if lower.endswith(".csv") or lower.endswith(".tsv") or lower.endswith(".txt"):
        default_sep = "\t" if lower.endswith(".tsv") else ","
        last_err = None
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
            try:
                probe = pd.read_csv(path, sep=default_sep, encoding=enc, nrows=5)
                sep_to_use = default_sep
                if probe.shape[1] == 1:
                    probe_auto = pd.read_csv(path, sep=None, engine="python", encoding=enc, nrows=5)
                    if probe_auto.shape[1] > 1:
                        sep_to_use = None
                csv_kwargs = {
                    "sep": sep_to_use,
                    "encoding": enc,
                    "chunksize": chunk_size,
                }
                if sep_to_use is None:
                    csv_kwargs["engine"] = "python"
                else:
                    csv_kwargs["low_memory"] = False
                reader = pd.read_csv(path, **csv_kwargs)
                str_pool = {}
                for chunk in reader:
                    chunk.dropna(how="all", inplace=True)
                    if chunk.empty:
                        continue
                    chunk.columns = [str(c).strip() for c in chunk.columns]
                    for col_name in chunk.columns:
                        s = chunk[col_name]
                        if s.dtype == object:
                            arr = s.to_numpy(dtype=object, copy=True)
                            for idx in range(len(arr)):
                                v = arr[idx]
                                if isinstance(v, str):
                                    arr[idx] = str_pool.setdefault(v, v)
                            chunk[col_name] = pd.Series(arr, index=s.index, dtype=object)
                    yield chunk
                str_pool.clear()
                return
            except Exception as exc:
                last_err = exc
                continue
        if last_err:
            raise ValueError(f"Could not parse tabular file: {last_err}")
        raise ValueError("Uploaded file contains no usable rows.")

    raise ValueError("Unsupported file format. Please upload a .csv, .tsv, .xlsx, or .xls file.")


def stream_adapt_and_export_csv(filename: str, raw_path: str, cleaned_csv_path: str) -> Tuple[int, Dict[str, str]]:
    """Stream raw Excel/CSV chunks directly to cleaned_csv_path with minimal peak RAM."""
    raw_rows = 0
    cleaned_rows = 0
    mapping: Dict[str, str] = {}
    seen_hashes: set = set()
    all_cols: Optional[List[str]] = None
    first_chunk = True

    for raw_chunk in _iter_raw_chunks(filename, raw_path, chunk_size=35000):
        raw_rows += len(raw_chunk)
        if all_cols is None:
            all_cols = list(raw_chunk.columns)
        try:
            cleaned_chunk, chunk_map = adapt_dataframe(raw_chunk, mutate_in_place=True)
        except ValueError:
            del raw_chunk
            continue
        del raw_chunk

        if not mapping:
            mapping = chunk_map

        if first_chunk:
            export_cols = list(cleaned_chunk.columns)
        else:
            for c in export_cols:
                if c not in cleaned_chunk.columns:
                    cleaned_chunk[c] = ""
            cleaned_chunk = cleaned_chunk[export_cols]

        # Global exact-row deduplication across chunks via 64-bit hashes
        row_hashes = pd.util.hash_pandas_object(cleaned_chunk, index=False).tolist()
        keep_mask = []
        for h in row_hashes:
            if h in seen_hashes:
                keep_mask.append(False)
            else:
                seen_hashes.add(h)
                keep_mask.append(True)
        del row_hashes
        if not all(keep_mask):
            cleaned_chunk = cleaned_chunk.loc[keep_mask]
        del keep_mask

        if not cleaned_chunk.empty:
            cleaned_rows += len(cleaned_chunk)
            cleaned_chunk.to_csv(
                cleaned_csv_path,
                mode="w" if first_chunk else "a",
                header=first_chunk,
                index=False,
            )
            first_chunk = False
        del cleaned_chunk
        gc.collect()

    seen_hashes.clear()
    gc.collect()
    if raw_rows == 0 or cleaned_rows == 0:
        raise ValueError("Uploaded dataset contains no valid rows after removing empty lines.")
    return raw_rows, mapping


def read_and_adapt_dataframe(filename: str, source: Union[bytes, str]) -> Tuple[int, pd.DataFrame, Dict[str, str]]:
    """Read dataset from disk/bytes and adapt in-place without retaining a caller raw_df reference."""
    df_holder = [read_uploaded_dataframe(filename, source)]
    raw_rows = len(df_holder[0])
    cleaned_df, mapping = adapt_dataframe(df_holder.pop(), mutate_in_place=True)
    return raw_rows, cleaned_df, mapping


def adapt_dataframe(raw_df: pd.DataFrame, mutate_in_place: bool = False) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Adapt any retail, e-commerce, sales, or general tabular dataset into the canonical
    analytics schema required by KPI, EDA, RFM, Market Basket, Forecasting, and RAG modules.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("Uploaded dataset is empty.")

    df = raw_df if mutate_in_place else raw_df.copy()
    if mutate_in_place:
        del raw_df
    df.columns = [str(c).strip() for c in df.columns]
    df.dropna(how="all", inplace=True)
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    gc.collect()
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
            if valid_mask.all():
                df["InvoiceDate"] = parsed_dates
            else:
                df = df.loc[valid_mask]
                df["InvoiceDate"] = parsed_dates.loc[valid_mask]
                gc.collect()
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
        if not positive_mask.all():
            df = df.loc[positive_mask]
            gc.collect()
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
        df["Description"] = _clean_text_series(df[desc_col], "Unknown Item")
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
        df["StockCode"] = _clean_text_series(df[sku_col], "SKU_UNKNOWN")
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
        formatted_cust = _format_id_series(df[cust_col]).replace("", "GUEST_USER")
        df["CustomerID"] = _dedup_object_series(formatted_cust)
        del formatted_cust
        mapping["CustomerID"] = cust_col
    else:
        fallback_cust = _pick_best_categorical_col(df, used)
        if fallback_cust:
            used.add(fallback_cust)
            df["CustomerID"] = _dedup_object_series(_format_id_series(df[fallback_cust]).replace("", "GUEST_USER"))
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
        df["InvoiceNo"] = _dedup_object_series(_format_id_series(df[inv_col]).replace("", "ORD_UNKNOWN"))
        # Remove UCI-style cancellation lines only when genuine non-cancelled rows remain
        if norm_map[inv_col].startswith("invoice"):
            non_cancel = ~df["InvoiceNo"].str.upper().str.startswith("C")
            if non_cancel.any() and not non_cancel.all():
                df = df.loc[non_cancel]
                gc.collect()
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
        df["Country"] = _clean_text_series(df[country_col], "Unknown")
        mapping["Country"] = country_col
    else:
        df["Country"] = "Global"
        mapping["Country"] = "Default (Global)"

    # 8. Derived Date Dimensions
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    if df["InvoiceDate"].isna().any():
        df.dropna(subset=["InvoiceDate"], inplace=True)
    df["Year"] = df["InvoiceDate"].dt.year.astype("int16")
    df["Month"] = df["InvoiceDate"].dt.month.astype("int8")
    df["Day"] = df["InvoiceDate"].dt.day.astype("int8")
    df["Weekday"] = _dedup_object_series(df["InvoiceDate"].dt.day_name())
    df["Hour"] = df["InvoiceDate"].dt.hour.astype("int8")

    df.reset_index(drop=True, inplace=True)
    gc.collect()
    return df, mapping
