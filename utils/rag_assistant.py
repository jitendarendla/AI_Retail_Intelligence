import os
import pickle
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Optional vector/embedding imports handled gracefully
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    ST_AVAILABLE = True
except ImportError:
    ST_AVAILABLE = False

VECTOR_DIR = "vector_db"
FAISS_INDEX_PATH = os.path.join(VECTOR_DIR, "faiss_index.bin")
METADATA_PATH = os.path.join(VECTOR_DIR, "product_metadata.pkl")

INTERNAL_TECH_COLS = {
    "InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
    "UnitPrice", "CustomerID", "Country", "TotalPrice",
    "Year", "Month", "Day", "Weekday", "Hour", "WeekdayNum",
}

FILLER_WORDS = {
    "what", "which", "who", "whom", "whose", "when", "where", "how", "why", "is", "are",
    "was", "were", "be", "been", "being", "the", "a", "an", "for", "of", "in", "on", "to",
    "with", "and", "or", "by", "from", "at", "as", "into", "about", "me", "my", "our", "us",
    "tell", "show", "give", "find", "check", "get", "list", "explain", "describe", "please",
    "can", "you", "could", "would", "did", "do", "does", "have", "has", "had", "this", "that",
    "these", "those", "there", "here", "many", "much", "all", "any", "each", "every",
    "recommend", "recommendations", "recommended", "suggest", "suggestion", "cross-sell",
    "bought", "together", "pairs", "pair", "buy", "customers", "people", "also", "item",
    "items", "product", "products", "revenue", "sales", "total", "average", "avg", "mean",
    "often", "frequently", "usually", "dataset", "active", "uploaded", "file", "data",
}

OUT_OF_DOMAIN_PATTERNS = [
    r"\bprime\s+minister\b", r"\bpm\s+of\b", r"\bpresident\b", r"\bgovernor\b",
    r"\bcapital\s+of\b", r"\bpopulation\s+of\b", r"\belection\b", r"\bpolitics\b",
    r"\bgovernment\b", r"\bparliament\b", r"\bmodi\b", r"\bbiden\b", r"\btrump\b",
    r"\bsunak\b", r"\bstarmer\b", r"\bweather\b", r"\bforecast\s+for\s+(?:tomorrow|today)\s+in\b",
    r"\btemperature\s+in\b", r"\brain\s+today\b", r"\bmovie\b", r"\bmovies\b",
    r"\bactor\b", r"\bactress\b", r"\bbollywood\b", r"\bhollywood\b", r"\bnetflix\b",
    r"\bcricket\b", r"\bfootball\b", r"\bsoccer\b", r"\bnba\b", r"\bfifa\b", r"\bipl\b",
    r"\bipl\s+score\b", r"\bworld\s+cup\b", r"\bolympics\b", r"\bsports\b",
    r"\brecipe\b", r"\bcook\b", r"\bingredients\b", r"\bpython\s+code\b",
    r"\bjavascript\b", r"\bjava\s+code\b", r"\bhtml\s+code\b", r"\bsort\s+a\s+list\b",
    r"\bwrite\s+(?:a\s+)?(?:python|js|c\+\+|java|sql|program|script|poem|essay|story)\b",
    r"\bphysics\b", r"\bchemistry\b", r"\bbiology\b", r"\bquantum\b", r"\bsolar\s+system\b",
    r"\bplanet\b", r"\bplanets\b", r"\bgalaxy\b", r"\buniverse\b", r"\bworld\s+war\b",
    r"\bwho\s+invented\b", r"\bwho\s+discovered\b", r"\bwho\s+created\b",
    r"\bwho\s+is\s+the\b", r"\bwho\s+was\s+the\b", r"\btell\s+me\s+a\s+joke\b",
    r"\bsing\s+a\s+song\b", r"\bbitcoin\b", r"\bcrypto\b", r"\bstock\s+market\b",
    r"\biphone\b", r"\bandroid\b", r"\bcelebrity\b", r"\bhoroscope\b",
]


def _fmt_id(val: Any) -> str:
    s = str(val).strip()
    if s.endswith(".0") and s[:-2].lstrip("-").isdigit():
        return s[:-2]
    return s


def _norm_text(val: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(val).lower()).strip()


class RAGAssistant:
    def __init__(self, embedding_model_name: str = "all-MiniLM-L6-v2"):
        self.embedding_model_name = embedding_model_name
        self.st_model = None
        self.index = None
        self.documents: List[Dict[str, str]] = []
        self.initialized = False

        self.df: Optional[pd.DataFrame] = None
        self.rules_df: Optional[pd.DataFrame] = None
        self.rfm_df: Optional[pd.DataFrame] = None
        self.dataset_name: str = "Active Dataset"

    def _init_models(self):
        if self.initialized:
            return
        if ST_AVAILABLE:
            try:
                self.st_model = SentenceTransformer(self.embedding_model_name)
            except Exception as e:
                print(f"Embedding model load notice: {e}")
                self.st_model = None
        self.initialized = True

    def bind_active_data(
        self,
        df: Optional[pd.DataFrame],
        rules_df: Optional[pd.DataFrame] = None,
        rfm_df: Optional[pd.DataFrame] = None,
        dataset_name: str = "Active Dataset",
    ):
        """Attach live DataFrames so every query computes exact answers strictly from the selected dataset."""
        self.df = df
        self.rules_df = rules_df
        self.rfm_df = rfm_df
        self.dataset_name = dataset_name or "Active Dataset"

    def _has_active_data(self) -> bool:
        return self.df is not None and not self.df.empty

    def build_knowledge_base(
        self,
        df: pd.DataFrame,
        rules_df: pd.DataFrame = None,
        rfm_df: pd.DataFrame = None,
        dataset_name: str = "Active Dataset",
        save_to_disk: bool = False,
    ):
        """Build structured plain-English knowledge documents strictly from the active dataset."""
        self.bind_active_data(df, rules_df, rfm_df, dataset_name=dataset_name)
        docs: List[Dict[str, str]] = []

        if df is None or df.empty:
            self.documents = docs
            return

        total_rev = float(df["TotalPrice"].sum())
        total_orders = int(df["InvoiceNo"].nunique())
        total_cust = int(df["CustomerID"].nunique())
        total_prod = int(df["Description"].nunique())
        total_units = int(df["Quantity"].sum())
        avg_order = total_rev / total_orders if total_orders > 0 else 0.0

        docs.append({
            "topic": "sales_summary",
            "content": (
                f"The active dataset ({self.dataset_name}) generated £{total_rev:,.2f} in total revenue across "
                f"{total_orders:,} orders and {total_cust:,} customers, totaling {total_units:,} units "
                f"across {total_prod:,} distinct items (average order value: £{avg_order:,.2f})."
            ),
        })

        top_prods = df.groupby("Description")["TotalPrice"].sum().sort_values(ascending=False).head(15)
        if not top_prods.empty:
            top_prod_str = ", ".join([f"{p} (£{r:,.2f})" for p, r in top_prods.items()])
            docs.append({
                "topic": "top_products",
                "content": (
                    f"The highest-revenue item in {self.dataset_name} is '{top_prods.index[0]}' at £{top_prods.iloc[0]:,.2f}. "
                    f"Leading items include: {top_prod_str}."
                ),
            })

        top_custs = df.groupby("CustomerID")["TotalPrice"].sum().sort_values(ascending=False).head(10)
        if not top_custs.empty:
            top_cust_str = ", ".join([f"{_fmt_id(c)} (£{r:,.2f})" for c, r in top_custs.items()])
            docs.append({
                "topic": "top_customers",
                "content": (
                    f"Top account {_fmt_id(top_custs.index[0])} spent £{top_custs.iloc[0]:,.2f}. "
                    f"Top accounts overall: {top_cust_str}."
                ),
            })

        if "Country" in df.columns:
            top_countries = df.groupby("Country")["TotalPrice"].sum().sort_values(ascending=False).head(10)
            if not top_countries.empty:
                c_str = ", ".join([f"{c} (£{r:,.2f})" for c, r in top_countries.items()])
                docs.append({
                    "topic": "country_breakdown",
                    "content": f"Top markets/regions in {self.dataset_name}: {c_str}.",
                })

        if rules_df is not None and not rules_df.empty:
            top_rules = rules_df.sort_values(["lift", "confidence"], ascending=[False, False]).head(10)
            rules_str_list = [
                f"'{r['antecedents']}' with '{r['consequents']}' (confidence {r['confidence']:.1%}, lift {r['lift']:.2f}x)"
                for _, r in top_rules.iterrows()
            ]
            docs.append({
                "topic": "bought_together",
                "content": "Strongest product pairings: " + "; ".join(rules_str_list) + ".",
            })

        if rfm_df is not None and not rfm_df.empty:
            seg_summary = rfm_df.groupby("Segment")["Monetary"].agg(["count", "sum"]).reset_index()
            seg_str = ", ".join(
                [f"{r['Segment']}: {int(r['count']):,} customers (£{r['sum']:,.2f})" for _, r in seg_summary.iterrows()]
            )
            docs.append({
                "topic": "customer_segments",
                "content": f"Customer segment distribution: {seg_str}.",
            })

        try:
            dates = pd.to_datetime(df["InvoiceDate"], errors="coerce").dropna()
            if not dates.empty:
                temp = df.loc[dates.index].copy()
                temp["_dt"] = dates
                monthly = temp.groupby(temp["_dt"].dt.to_period("M"))["TotalPrice"].sum()
                best_m = monthly.idxmax()
                docs.append({
                    "topic": "time_trends",
                    "content": (
                        f"Transactions span from {dates.min().strftime('%b %d, %Y')} to {dates.max().strftime('%b %d, %Y')}. "
                        f"The strongest month was {best_m} with £{monthly.max():,.2f} in revenue."
                    ),
                })
        except Exception:
            pass

        self.documents = docs
        if save_to_disk:
            self._index_documents()

    def _index_documents(self):
        """Optionally index documents into local FAISS vector storage."""
        self._init_models()
        texts = [doc["content"] for doc in self.documents]

        if self.st_model and FAISS_AVAILABLE and texts:
            try:
                embeddings = self.st_model.encode(texts, convert_to_numpy=True)
                dim = embeddings.shape[1]
                self.index = faiss.IndexFlatL2(dim)
                self.index.add(embeddings.astype("float32"))

                os.makedirs(VECTOR_DIR, exist_ok=True)
                faiss.write_index(self.index, FAISS_INDEX_PATH)
                with open(METADATA_PATH, "wb") as f:
                    pickle.dump(self.documents, f)
                return
            except Exception as e:
                print(f"FAISS indexing note: {e}")

        os.makedirs(VECTOR_DIR, exist_ok=True)
        with open(METADATA_PATH, "wb") as f:
            pickle.dump(self.documents, f)

    def load_vector_db(self):
        """Load local vector DB files only when offline CLI explicitly requests it."""
        if os.path.exists(METADATA_PATH):
            with open(METADATA_PATH, "rb") as f:
                self.documents = pickle.load(f)

        if FAISS_AVAILABLE and os.path.exists(FAISS_INDEX_PATH):
            try:
                self.index = faiss.read_index(FAISS_INDEX_PATH)
            except Exception as e:
                print(f"Could not load FAISS index: {e}")

    # ==========================================================
    # Entity & Column Matching Strictly Against Active Dataset
    # ==========================================================

    def _find_matching_products(self, query_text: str, limit: int = 5) -> List[str]:
        if not self._has_active_data() or "Description" not in self.df.columns:
            return []

        q_lower = query_text.lower().strip()
        prods = [str(p) for p in self.df["Description"].dropna().unique()]

        # 1. Exact SKU match first
        if "StockCode" in self.df.columns:
            q_tokens_upper = set(re.findall(r"[A-Z0-9\-_]{3,}", query_text.upper()))
            if q_tokens_upper:
                sku_rows = self.df[self.df["StockCode"].astype(str).str.upper().isin(q_tokens_upper)]
                if not sku_rows.empty:
                    return list(dict.fromkeys(sku_rows["Description"].astype(str).tolist()))[:limit]

        # 2. Direct full item name containment
        direct = [p for p in prods if len(p) >= 3 and re.search(rf"(?<!\w){re.escape(p.lower())}(?!\w)", q_lower)]
        if direct:
            direct.sort(key=len, reverse=True)
            return direct[:limit]

        # 3. Token overlap matching
        tokens = [t for t in re.findall(r"[a-z0-9\-]+", q_lower) if len(t) >= 3 and t not in FILLER_WORDS]
        if not tokens:
            return []

        scored = []
        for p in prods:
            p_low = p.lower()
            hits = sum(1 for tok in tokens if re.search(rf"\b{re.escape(tok)}", p_low))
            if hits > 0:
                scored.append((hits, -len(p), p))

        if not scored:
            return []

        scored.sort(reverse=True)
        best_hits = scored[0][0]
        min_req = 2 if len(tokens) >= 2 else 1
        if best_hits < min_req:
            return []

        return [item[2] for item in scored if item[0] == best_hits][:limit]

    def _find_matching_customer(self, query_text: str) -> Optional[str]:
        if not self._has_active_data() or "CustomerID" not in self.df.columns:
            return None

        q_lower = query_text.lower().strip()
        custs = [_fmt_id(c) for c in self.df["CustomerID"].dropna().unique()]
        cust_lookup = {c.lower(): c for c in custs if c}

        # Direct customer ID/name mention
        for c_low, c_orig in sorted(cust_lookup.items(), key=lambda x: len(x[0]), reverse=True):
            if len(c_low) >= 3 and re.search(rf"(?<!\w){re.escape(c_low)}(?!\w)", q_lower):
                return c_orig

        # Explicit "customer <id>" phrasing
        m = re.search(r"\b(?:customer|buyer|client|account|user)\s+(?:id\s+|#)?([a-z0-9_\-\.]+)\b", q_lower)
        if m:
            cand = m.group(1).lower()
            if cand in cust_lookup:
                return cust_lookup[cand]
        return None

    def _find_matching_countries(self, query_text: str) -> List[str]:
        if not self._has_active_data() or "Country" not in self.df.columns:
            return []
        q_lower = query_text.lower()
        countries = [str(c).strip() for c in self.df["Country"].dropna().unique() if str(c).strip()]
        matches = [
            c for c in sorted(countries, key=len, reverse=True)
            if len(c) >= 2 and re.search(rf"(?<!\w){re.escape(c.lower())}(?!\w)", q_lower)
        ]
        return matches

    def _find_matching_columns(self, q_lower: str) -> List[str]:
        """Match any column names present in the active dataset (excluding synthetic helper columns if unused)."""
        if not self._has_active_data():
            return []
        q_norm = f" {_norm_text(q_lower)} "
        matched = []
        for col in self.df.columns:
            c_norm = _norm_text(col)
            if not c_norm or len(c_norm) < 3:
                continue
            if f" {c_norm} " in q_norm or (len(c_norm) >= 4 and c_norm in q_norm):
                matched.append(col)
        return matched

    def _references_dataset_entity(self, user_question: str) -> bool:
        """Check whether the query references any entity, column, or value in the selected dataset."""
        if not self._has_active_data():
            return False
        q_lower = user_question.lower()
        if (
            self._find_matching_columns(q_lower)
            or self._find_matching_products(user_question, limit=1)
            or self._find_matching_customer(user_question)
            or self._find_matching_countries(user_question)
        ):
            return True

        # Check date / period references present in the selected dataset's InvoiceDate
        if "InvoiceDate" in self.df.columns:
            dates = pd.to_datetime(self.df["InvoiceDate"], errors="coerce").dropna()
            if not dates.empty:
                ym_match = re.search(r"\b(20\d{2})[-/](\d{1,2})\b", q_lower)
                if ym_match:
                    period_str = f"{int(ym_match.group(1))}-{int(ym_match.group(2)):02d}"
                    if period_str in set(dates.dt.to_period("M").astype(str).unique()):
                        return True
                for yr in set(dates.dt.year.astype(str).unique()):
                    if re.search(rf"\b{re.escape(yr)}\b", q_lower):
                        return True
                for mname in set(dates.dt.month_name().str.lower().unique()):
                    if re.search(rf"\b{re.escape(mname)}\b", q_lower):
                        return True
                for wname in set(dates.dt.day_name().str.lower().unique()):
                    if re.search(rf"\b{re.escape(wname)}\b", q_lower):
                        return True

        # Check arbitrary string/categorical values in custom columns (sample top 150 unique per column)
        q_tokens = set(re.findall(r"[a-z0-9]{3,}", q_lower)) - FILLER_WORDS
        if not q_tokens:
            return False
        for col in self.df.columns:
            if col in INTERNAL_TECH_COLS or pd.api.types.is_numeric_dtype(self.df[col]):
                continue
            vals = self.df[col].dropna().astype(str).unique()[:150]
            for v in vals:
                v_low = v.strip().lower()
                if len(v_low) >= 3 and re.search(rf"(?<!\w){re.escape(v_low)}(?!\w)", q_lower):
                    return True
        return False

    def is_domain_question(self, user_question: str) -> bool:
        """Strict guardrail: allow only greetings or questions grounded in the selected dataset."""
        q_clean = (user_question or "").strip()
        q_lower = q_clean.lower()
        if not q_lower:
            return False

        # 1. Explicit out-of-domain guardrails always take precedence
        for pat in OUT_OF_DOMAIN_PATTERNS:
            if re.search(pat, q_lower):
                return False

        # 2. Greetings / assistant capabilities
        greetings = [
            "hi", "hello", "hey", "help", "what can you do", "who are you",
            "capabilities", "what are you", "good morning", "good evening", "good afternoon",
            "thanks", "thank you",
        ]
        if any(q_lower == g or q_lower.startswith(g + " ") or q_lower.rstrip("!?.,") == g for g in greetings):
            return True

        # 3. Direct dataset schema/entity/value references in the selected dataset
        if self._references_dataset_entity(q_clean):
            return True

        # 4. Analytics / dataset / store metrics keywords
        strict_domain_keywords = [
            "sale", "sales", "revenue", "product", "products", "customer", "customers",
            "order", "orders", "invoice", "invoices", "basket", "recommend", "recommendation",
            "recommendations", "rfm", "segment", "segments", "segmentation", "forecast",
            "prediction", "predict", "aov", "buyer", "buyers", "unit price", "quantity",
            "weekday", "weekend", "peak hour", "busiest", "sku", "skus", "dataset",
            "schema", "columns", "column", "rows", "records", "transactions", "retail",
            "spending", "spend", "spent", "frequency", "recency", "monetary", "lift",
            "confidence", "support", "bought together", "co-purchased", "association",
            "vip", "loyal", "at risk", "at-risk", "churn", "country", "countries", "region",
            "regions", "market", "markets", "summary", "overview", "insight", "insights",
            "kpi", "kpis", "dashboard", "cheapest", "most expensive", "monthly", "daily",
            "yearly", "hourly", "trend", "trends",
        ]
        if any(kw in q_lower for kw in strict_domain_keywords):
            return True

        return False

    # ==========================================================
    # Ordered Human-Readable Analytical Handlers
    # ==========================================================

    def _extract_top_n(self, q_lower: str, default: int = 5, max_n: int = 20) -> int:
        match = re.search(
            r"\b(?:top|best|worst|lowest|highest|bottom|first|which)\s+(\d+)\b"
            r"|\b(\d+)\s+(?:top|best|highest|lowest|worst|bottom|products|items|customers|buyers|countries|regions|sellers)\b",
            q_lower,
        )
        if match:
            val = int(match.group(1) or match.group(2))
            return max(1, min(val, max_n))
        return default

    def _answer_greetings(self) -> str:
        if not self._has_active_data():
            return (
                "Hello! I am your Retail Analytics Assistant. No dataset is active yet — "
                "upload a CSV or Excel file in **Upload Dataset**, and then ask me any question about it."
            )

        sample_prod = str(self.df["Description"].value_counts().index[0]) if "Description" in self.df.columns else "top items"
        extra_cols = [c for c in self.df.columns if c not in INTERNAL_TECH_COLS]
        extra_hint = f'\n- "Show total and breakdown by {extra_cols[0]}"' if extra_cols else ""
        return (
            f"Hello! I am connected strictly to **{self.dataset_name}** ({len(self.df):,} rows).\n\n"
            "Ask me anything about this dataset in plain English, for example:\n"
            '- "Give me an overview and key KPIs of this dataset"\n'
            '- "Which 5 products generated the highest revenue?"\n'
            '- "Who are our top 5 customers and what are our RFM segments?"\n'
            '- "Which countries or months performed best?"\n'
            '- "Predict sales for the next 14 days"\n'
            f'- "Recommend cross-sell items for {sample_prod}"'
            f"{extra_hint}"
        )

    def _answer_dataset_info(self, q_lower: str) -> Optional[str]:
        if not self._has_active_data():
            return None

        asks_schema = any(k in q_lower for k in [
            "what columns", "list columns", "column names", "schema", "fields in",
            "which dataset", "what dataset", "dataset name", "describe dataset",
            "describe this dataset", "about this dataset", "dataset info", "date range",
            "start date", "end date", "first date", "last date", "time span", "how many columns",
        ])
        if not asks_schema:
            return None

        rows, ncols = self.df.shape
        dates = pd.to_datetime(self.df["InvoiceDate"], errors="coerce").dropna()
        span_line = (
            f"**Date Span:** {dates.min().strftime('%b %d, %Y')} to {dates.max().strftime('%b %d, %Y')}"
            if not dates.empty
            else "**Date Span:** Not available"
        )
        col_list = ", ".join(f"`{c}`" for c in self.df.columns if c not in {"Year", "Month", "Day", "Weekday", "Hour"})
        return (
            f"Here are the details for the currently selected dataset **{self.dataset_name}**:\n\n"
            f"- **Rows:** {rows:,} cleaned records across {ncols} columns\n"
            f"- {span_line}\n"
            f"- **Distinct Items:** {int(self.df['Description'].nunique()):,}\n"
            f"- **Distinct Accounts:** {int(self.df['CustomerID'].nunique()):,}\n"
            f"- **Columns:** {col_list}"
        )

    def _answer_recommendations(self, query_text: str) -> Optional[str]:
        q_lower = query_text.lower()
        is_rec_intent = any(k in q_lower for k in [
            "recommend", "cross-sell", "cross sell", "co-purchased", "bought with",
            "bought together", "pair", "pairs", "alongside", "basket rule", "association",
        ])
        if not is_rec_intent:
            return None

        matched_prods = self._find_matching_products(query_text, limit=3)

        # Check if user asked for recommendations for a specific named item that isn't in active dataset
        if not matched_prods:
            m_target = re.search(
                r"(?:recommend(?:ations)?(?:\s+(?:items|products|things|options))?\s+(?:for|with)|cross[- ]?sell(?:\s+(?:items|products))?\s+(?:for|with)|bought\s+with|pair(?:s)?\s+(?:for|with))\s+(.+)$",
                query_text.strip(),
                flags=re.IGNORECASE,
            )
            if m_target:
                asked_item = m_target.group(1).strip(" ?.!\"'")
                if asked_item and asked_item.lower() not in {"items", "products", "top items", "top products", "this dataset"}:
                    return (
                        f"I couldn't find **{asked_item}** in the currently selected dataset (**{self.dataset_name}**). "
                        "Please check the item name or pick one from this dataset's catalog."
                    )

        if matched_prods and self._has_active_data():
            target = matched_prods[0]
            recs_info = []

            if self.rules_df is not None and not self.rules_df.empty:
                m = self.rules_df[
                    self.rules_df["antecedents"].astype(str).str.upper().str.contains(target.upper(), regex=False, na=False)
                ].sort_values(["lift", "confidence"], ascending=[False, False])

                seen = set()
                for _, row in m.iterrows():
                    for item in [x.strip() for x in str(row["consequents"]).split(",")]:
                        if item.upper() != target.upper() and item not in seen:
                            seen.add(item)
                            recs_info.append((item, float(row["confidence"]), float(row["lift"])))
                        if len(recs_info) >= 5:
                            break
                    if len(recs_info) >= 5:
                        break

            if recs_info:
                lines = [
                    f"- **{item}** (bought together {conf:.1%} of the time, {lift:.2f}x lift)"
                    for item, conf, lift in recs_info
                ]
                return (
                    f"Based on multi-item orders in **{self.dataset_name}**, customers who buy "
                    f"**{target}** most frequently also add:\n\n" + "\n".join(lines)
                )

            target_invoices = self.df[self.df["Description"] == target]["InvoiceNo"].unique()
            if len(target_invoices) > 0:
                co_df = self.df[(self.df["InvoiceNo"].isin(target_invoices)) & (self.df["Description"] != target)]
                co_counts = co_df.groupby("Description")["InvoiceNo"].nunique().sort_values(ascending=False).head(5)
                if not co_counts.empty:
                    lines = [f"- **{item}** (co-occurred in {int(cnt):,} orders)" for item, cnt in co_counts.items()]
                    return (
                        f"In **{self.dataset_name}**, **{target}** appears in {len(target_invoices):,} orders. "
                        f"Its most common basket companions are:\n\n" + "\n".join(lines)
                    )

            return (
                f"**{target}** appears in **{self.dataset_name}**, but orders containing it do not share "
                "enough companion items to form cross-sell recommendations."
            )

        if self.rules_df is not None and not self.rules_df.empty:
            top_rules = self.rules_df.sort_values(["lift", "confidence"], ascending=[False, False]).head(5)
            lines = [
                f"- **{r['antecedents']}** + **{r['consequents']}** ({r['confidence']:.1%} confidence, {r['lift']:.2f}x lift)"
                for _, r in top_rules.iterrows()
            ]
            return (
                f"Across **{len(self.rules_df):,}** discovered pairings in **{self.dataset_name}**, "
                f"the strongest combinations are:\n\n" + "\n".join(lines)
            )

        return (
            f"No multi-item market basket rules were found in **{self.dataset_name}** "
            "(this usually means each order contains only a single line item)."
        )

    def _answer_products(self, q_lower: str) -> Optional[str]:
        if not self._has_active_data():
            return None

        # 1. Price extremes ("most expensive", "cheapest", "highest price", "lowest price")
        if any(k in q_lower for k in ["most expensive", "highest price", "highest priced", "priciest", "cheapest", "lowest price", "lowest priced"]):
            cheap = any(k in q_lower for k in ["cheapest", "lowest price", "lowest priced"])
            n = self._extract_top_n(q_lower, default=5)
            grouped = (
                self.df.groupby("Description")
                .agg(avg_price=("UnitPrice", "mean"), max_price=("UnitPrice", "max"), revenue=("TotalPrice", "sum"))
                .sort_values("avg_price", ascending=cheap)
                .head(n)
            )
            if grouped.empty:
                return None
            label = "cheapest" if cheap else "most expensive"
            lines = [
                f"{idx}. **{name}** — avg £{row['avg_price']:,.2f} (total revenue £{row['revenue']:,.2f})"
                for idx, (name, row) in enumerate(grouped.iterrows(), start=1)
            ]
            return (
                f"In **{self.dataset_name}**, the {label} item is **{grouped.index[0]}** "
                f"at an average price of **£{grouped.iloc[0]['avg_price']:,.2f}**.\n\n"
                f"Here are the {label} {len(grouped)} items:\n\n" + "\n".join(lines)
            )

        # 2. Top / Bottom product rankings
        is_product_q = any(k in q_lower for k in ["product", "products", "item", "items", "sku", "skus", "selling", "popular"])
        is_rank_q = any(k in q_lower for k in ["top", "best", "highest", "most", "popular", "worst", "lowest", "least", "bottom"])
        if not (is_product_q and is_rank_q):
            return None

        n = self._extract_top_n(q_lower, default=5)
        ascending = any(k in q_lower for k in ["worst", "lowest", "least", "bottom"])
        by_orders = any(k in q_lower for k in ["most ordered", "frequently ordered", "popular", "order count", "orders"])
        by_units = any(k in q_lower for k in ["quantity", "units", "volume", "most sold", "times sold"])

        grouped = (
            self.df.groupby("Description")
            .agg(
                revenue=("TotalPrice", "sum"),
                units=("Quantity", "sum"),
                orders=("InvoiceNo", "nunique"),
                avg_price=("UnitPrice", "mean"),
            )
        )
        sort_col = "orders" if by_orders else ("units" if by_units else "revenue")
        grouped = grouped.sort_values(sort_col, ascending=ascending).head(n)
        if grouped.empty:
            return None

        direction = "lowest" if ascending else "top"
        basis = "order count" if by_orders else ("units sold" if by_units else "revenue")
        leader = grouped.index[0]
        leader_row = grouped.iloc[0]

        lines = [
            f"{idx}. **{name}** — £{row['revenue']:,.2f} revenue ({int(row['units']):,} units across {int(row['orders']):,} orders, avg £{row['avg_price']:,.2f})"
            for idx, (name, row) in enumerate(grouped.iterrows(), start=1)
        ]
        return (
            f"Looking at **{self.dataset_name}** by {basis}, **{leader}** leads with "
            f"**£{leader_row['revenue']:,.2f}** ({int(leader_row['units']):,} units across {int(leader_row['orders']):,} orders).\n\n"
            f"Here are the {direction} {len(grouped)} items by {basis}:\n\n" + "\n".join(lines)
        )

    def _answer_specific_product(self, query_text: str) -> Optional[str]:
        if not self._has_active_data():
            return None

        q_lower = query_text.lower()
        if any(k in q_lower for k in ["top ", "highest", "best selling", "most popular", "worst", "lowest", "most expensive", "cheapest"]):
            return None

        matched_prods = self._find_matching_products(query_text, limit=3)
        if not matched_prods:
            return None

        target = matched_prods[0]
        sub = self.df[self.df["Description"] == target]
        if sub.empty:
            return None

        rev = float(sub["TotalPrice"].sum())
        total_ds_rev = float(self.df["TotalPrice"].sum()) or 1.0
        rev_share = rev / total_ds_rev * 100
        units = int(sub["Quantity"].sum())
        orders = int(sub["InvoiceNo"].nunique())
        customers = int(sub["CustomerID"].nunique())
        avg_price = float(sub["UnitPrice"].mean())

        extra = ""
        if "Country" in sub.columns:
            top_mkt = sub.groupby("Country")["TotalPrice"].sum().idxmax()
            extra = f"\n- **Top Market:** {top_mkt}"

        return (
            f"Here are the exact numbers for **{target}** in **{self.dataset_name}**:\n\n"
            f"- **Total Revenue:** £{rev:,.2f} ({rev_share:.2f}% of dataset total)\n"
            f"- **Units Sold:** {units:,} units across {orders:,} orders\n"
            f"- **Distinct Buyers:** {customers:,} customers\n"
            f"- **Average Unit Price:** £{avg_price:,.2f}{extra}"
        )

    def _answer_customers(self, query_text: str, q_lower: str) -> Optional[str]:
        if not self._has_active_data():
            return None

        # 1. Specific customer lookup
        cust_id = self._find_matching_customer(query_text)
        if cust_id:
            sub = self.df[self.df["CustomerID"].map(_fmt_id) == cust_id]
            if not sub.empty:
                spend = float(sub["TotalPrice"].sum())
                orders = int(sub["InvoiceNo"].nunique())
                units = int(sub["Quantity"].sum())
                dates = pd.to_datetime(sub["InvoiceDate"], errors="coerce").dropna()
                top_items = sub.groupby("Description")["TotalPrice"].sum().sort_values(ascending=False).head(3)
                items_str = ", ".join(f"{p} (£{v:,.2f})" for p, v in top_items.items())

                seg_info = ""
                if self.rfm_df is not None and not self.rfm_df.empty:
                    rmatch = self.rfm_df[self.rfm_df["CustomerID"].map(_fmt_id) == cust_id]
                    if not rmatch.empty:
                        r0 = rmatch.iloc[0]
                        seg_info = f"\n- **RFM Segment:** {r0['Segment']} (recency: {int(r0['Recency'])} days)"

                span_txt = (
                    f"{dates.min().strftime('%b %d, %Y')} to {dates.max().strftime('%b %d, %Y')}"
                    if not dates.empty
                    else "N/A"
                )
                return (
                    f"Here is the profile for customer **{cust_id}** in **{self.dataset_name}**:\n\n"
                    f"- **Total Spend:** £{spend:,.2f}\n"
                    f"- **Orders & Units:** {orders:,} orders ({units:,} units)\n"
                    f"- **Active Dates:** {span_txt}{seg_info}\n"
                    f"- **Top Purchased Items:** {items_str}"
                )

        # 2. Top / Bottom customer rankings
        is_cust_q = any(k in q_lower for k in ["customer", "customers", "buyer", "buyers", "spender", "spenders", "client", "clients", "account", "accounts"])
        is_rank_q = any(k in q_lower for k in ["top", "best", "highest", "most", "biggest", "worst", "lowest", "least", "bottom"])
        if not (is_cust_q and is_rank_q):
            return None

        ascending = any(k in q_lower for k in ["worst", "lowest", "least", "bottom"])
        n = self._extract_top_n(q_lower, default=5)
        grouped = (
            self.df.groupby("CustomerID")
            .agg(spend=("TotalPrice", "sum"), orders=("InvoiceNo", "nunique"), units=("Quantity", "sum"))
            .sort_values("spend", ascending=ascending)
            .head(n)
        )
        if grouped.empty:
            return None

        direction = "lowest-spending" if ascending else "top"
        lines = [
            f"{idx}. **{_fmt_id(cid)}** — £{row['spend']:,.2f} across {int(row['orders']):,} orders ({int(row['units']):,} units)"
            for idx, (cid, row) in enumerate(grouped.iterrows(), start=1)
        ]
        leader_id = _fmt_id(grouped.index[0])
        return (
            f"The {direction} customer in **{self.dataset_name}** is **{leader_id}** "
            f"with **£{grouped.iloc[0]['spend']:,.2f}** across {int(grouped.iloc[0]['orders']):,} orders.\n\n"
            f"Here are the {direction} {len(grouped)} customers:\n\n" + "\n".join(lines)
        )

    def _answer_segments(self, q_lower: str) -> Optional[str]:
        if not any(k in q_lower for k in ["segment", "rfm", "vip", "loyal", "regular", "at risk", "at-risk", "churn"]):
            return None

        if self.rfm_df is None or self.rfm_df.empty:
            return f"No customer segments were generated for **{self.dataset_name}**."

        total_cust = len(self.rfm_df)
        total_spend = float(self.rfm_df["Monetary"].sum())

        seg_map = [
            ("vip", "vip", "VIP"),
            ("loyal", "loyal", "Loyal"),
            ("regular", "regular", "Regular"),
            ("at risk", "at risk", "At Risk"),
            ("at-risk", "at risk", "At Risk"),
            ("churn", "at risk", "At Risk"),
        ]
        for q_key, seg_substr, display_label in seg_map:
            if q_key in q_lower and not any(w in q_lower for w in ("all", "breakdown", "summary", "every", "compare")):
                sub = self.rfm_df[
                    self.rfm_df["Segment"].astype(str).str.lower().str.replace("-", " ").str.contains(seg_substr, regex=False)
                ]
                if not sub.empty:
                    cnt = len(sub)
                    spend = float(sub["Monetary"].sum())
                    avg_s = float(sub["Monetary"].mean())
                    pct = (cnt / total_cust * 100) if total_cust else 0.0
                    rev_pct = (spend / total_spend * 100) if total_spend else 0.0
                    return (
                        f"In **{self.dataset_name}**, there are **{cnt:,} {display_label} customers** "
                        f"({pct:.1f}% of your {total_cust:,} customers).\n\n"
                        f"Together they generated **£{spend:,.2f}** ({rev_pct:.1f}% of total customer spend), "
                        f"averaging **£{avg_s:,.2f}** per customer."
                    )

        summary = (
            self.rfm_df.groupby("Segment")["Monetary"]
            .agg(count="count", sum="sum", mean="mean")
            .sort_values("sum", ascending=False)
        )
        lines = [
            f"- **{seg}:** {int(row['count']):,} customers ({(row['count'] / total_cust * 100) if total_cust else 0:.1f}%) — £{row['sum']:,.2f} spend (avg £{row['mean']:,.2f})"
            for seg, row in summary.iterrows()
        ]
        return (
            f"Customer segmentation breakdown across **{total_cust:,}** customers in **{self.dataset_name}**:\n\n"
            + "\n".join(lines)
        )

    def _answer_countries(self, query_text: str, q_lower: str) -> Optional[str]:
        if not self._has_active_data() or "Country" not in self.df.columns:
            return None

        # 1. Specific country/region mentioned
        matched_countries = self._find_matching_countries(query_text)
        if matched_countries and not any(k in q_lower for k in ["all countr", "top countr", "top region", "which countr", "compare"]):
            target = matched_countries[0]
            sub = self.df[self.df["Country"] == target]
            if not sub.empty:
                rev = float(sub["TotalPrice"].sum())
                total_rev = float(self.df["TotalPrice"].sum()) or 1.0
                pct = rev / total_rev * 100
                orders = int(sub["InvoiceNo"].nunique())
                custs = int(sub["CustomerID"].nunique())
                top_item = sub.groupby("Description")["TotalPrice"].sum().idxmax()
                return (
                    f"Here is the performance for **{target}** in **{self.dataset_name}**:\n\n"
                    f"- **Total Revenue:** £{rev:,.2f} ({pct:.1f}% of total dataset revenue)\n"
                    f"- **Orders & Customers:** {orders:,} orders across {custs:,} distinct accounts\n"
                    f"- **Top Item in {target}:** {top_item}"
                )

        # 2. Country / region summary or ranking
        if not any(k in q_lower for k in ["country", "countries", "region", "regions", "market", "markets", "location", "locations"]):
            return None

        n = self._extract_top_n(q_lower, default=7)
        ascending = any(k in q_lower for k in ["worst", "lowest", "least", "bottom"])
        grouped = (
            self.df.groupby("Country")
            .agg(revenue=("TotalPrice", "sum"), orders=("InvoiceNo", "nunique"), customers=("CustomerID", "nunique"))
            .sort_values("revenue", ascending=ascending)
        )
        total_countries = len(grouped)
        if "how many countr" in q_lower or "number of countr" in q_lower:
            return (
                f"**{self.dataset_name}** spans **{total_countries:,}** countries/regions, "
                f"led by **{grouped.index[0]}** (£{grouped.iloc[0]['revenue']:,.2f})."
            )

        top_g = grouped.head(n)
        total_rev = float(self.df["TotalPrice"].sum()) or 1.0
        direction = "lowest" if ascending else "top"
        lines = [
            f"{idx}. **{c}** — £{row['revenue']:,.2f} ({row['revenue'] / total_rev * 100:.1f}%) across {int(row['orders']):,} orders"
            for idx, (c, row) in enumerate(top_g.iterrows(), start=1)
        ]
        return (
            f"**{self.dataset_name}** includes {total_countries:,} countries/regions. "
            f"Here are the {direction} {len(top_g)}:\n\n" + "\n".join(lines)
        )

    def _answer_time_trends(self, q_lower: str) -> Optional[str]:
        if not self._has_active_data():
            return None

        dates = pd.to_datetime(self.df["InvoiceDate"], errors="coerce").dropna()
        if dates.empty:
            return None

        temp = self.df.loc[dates.index].copy()
        temp["_dt"] = dates

        # 1. Check specific month-year (e.g. 2011-11, Nov 2011, January)
        month_names = {
            "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
            "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
            "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
            "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
        }
        ym_match = re.search(r"\b(20\d{2})[-/](\d{1,2})\b", q_lower)
        year_match = re.search(r"\b(19\d{2}|20\d{2})\b", q_lower)
        found_month = next((mnum for mname, mnum in month_names.items() if re.search(rf"\b{mname}\b", q_lower)), None)

        if ym_match:
            yr, mo = int(ym_match.group(1)), int(ym_match.group(2))
            sub = temp[(temp["_dt"].dt.year == yr) & (temp["_dt"].dt.month == mo)]
            label = f"{yr}-{mo:02d}"
        elif found_month:
            sub = temp[temp["_dt"].dt.month == found_month]
            if year_match:
                yr = int(year_match.group(1))
                sub = sub[sub["_dt"].dt.year == yr]
                label = f"{pd.Timestamp(year=yr, month=found_month, day=1).strftime('%B %Y')}"
            else:
                label = pd.Timestamp(year=2025, month=found_month, day=1).strftime("%B")
        elif year_match and "forecast" not in q_lower and "predict" not in q_lower:
            yr = int(year_match.group(1))
            sub = temp[temp["_dt"].dt.year == yr]
            label = f"year {yr}"
        else:
            sub = None
            label = ""

        if sub is not None and not sub.empty:
            rev = float(sub["TotalPrice"].sum())
            orders = int(sub["InvoiceNo"].nunique())
            custs = int(sub["CustomerID"].nunique())
            top_item = sub.groupby("Description")["TotalPrice"].sum().idxmax()
            return (
                f"For **{label}** in **{self.dataset_name}**:\n\n"
                f"- **Total Revenue:** £{rev:,.2f}\n"
                f"- **Orders & Buyers:** {orders:,} orders from {custs:,} customers\n"
                f"- **Top Item:** {top_item}"
            )
        if sub is not None and sub.empty:
            return f"There are no recorded transactions for **{label}** in **{self.dataset_name}**."

        # 2. Specific weekday or weekend question
        weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        for wd in weekdays:
            if re.search(rf"\b{wd}\b", q_lower):
                sub = temp[temp["_dt"].dt.day_name().str.lower() == wd]
                if sub.empty:
                    return f"There are no transactions recorded on **{wd.title()}** in **{self.dataset_name}**."
                return (
                    f"On **{wd.title()}s** in **{self.dataset_name}**, sales totaled **£{sub['TotalPrice'].sum():,.2f}** "
                    f"across **{int(sub['InvoiceNo'].nunique()):,}** orders."
                )

        if "weekend" in q_lower:
            wknd = temp[temp["_dt"].dt.dayofweek >= 5]
            wkdy = temp[temp["_dt"].dt.dayofweek < 5]
            return (
                f"In **{self.dataset_name}**:\n\n"
                f"- **Weekdays (Mon–Fri):** £{wkdy['TotalPrice'].sum():,.2f} across {int(wkdy['InvoiceNo'].nunique()):,} orders\n"
                f"- **Weekends (Sat–Sun):** £{wknd['TotalPrice'].sum():,.2f} across {int(wknd['InvoiceNo'].nunique()):,} orders"
            )

        # 3. General timeline / trend summary
        if not any(k in q_lower for k in [
            "month", "monthly", "day", "daily", "week", "weekday", "hour",
            "hours", "peak", "busiest", "trend", "trends", "date", "when", "period", "year", "yearly",
        ]):
            return None

        monthly = temp.groupby(temp["_dt"].dt.to_period("M"))["TotalPrice"].sum()
        weekday = temp.groupby(temp["_dt"].dt.day_name())["TotalPrice"].sum()
        hourly = temp.groupby(temp["_dt"].dt.hour)["TotalPrice"].sum()

        if any(k in q_lower for k in ["monthly", "every month", "each month", "by month"]):
            m_lines = [f"- **{str(m)}:** £{v:,.2f}" for m, v in monthly.tail(12).items()]
            return f"Monthly revenue breakdown in **{self.dataset_name}**:\n\n" + "\n".join(m_lines)

        best_month, worst_month = monthly.idxmax(), monthly.idxmin()
        best_day = weekday.idxmax()
        best_hour = int(hourly.idxmax())
        return (
            f"Timeline summary for **{self.dataset_name}** ({dates.min().strftime('%b %d, %Y')} to {dates.max().strftime('%b %d, %Y')}):\n\n"
            f"- **Strongest Month:** {best_month} (£{monthly.max():,.2f})\n"
            f"- **Quietest Month:** {worst_month} (£{monthly.min():,.2f})\n"
            f"- **Busiest Day of Week:** {best_day} (£{weekday.max():,.2f})\n"
            f"- **Peak Hour:** {best_hour:02d}:00–{best_hour:02d}:59 (£{hourly.max():,.2f})"
        )

    def _answer_forecast(self, q_lower: str) -> Optional[str]:
        if not any(k in q_lower for k in ["forecast", "predict", "prediction", "future", "projection", "next week", "next month"]):
            return None
        if not self._has_active_data():
            return "Upload or select a dataset first to generate a sales forecast."

        days = 14
        m_days = re.search(r"\b(\d+)\s*(?:day|days)\b", q_lower)
        if m_days:
            days = max(1, min(int(m_days.group(1)), 60))
        elif "next week" in q_lower or "7 day" in q_lower:
            days = 7
        elif "next month" in q_lower or "30 day" in q_lower:
            days = 30

        model_type = "ann" if re.search(r"\bann\b|multi-layer|mlp", q_lower) else "lstm"

        try:
            from utils.sales_prediction import prepare_daily_sales, train_sales_forecaster, forecast_future_sales

            daily = prepare_daily_sales(self.df)
            eval_res = train_sales_forecaster(self.df, model_type=model_type, save_artifacts=False)
            future_df = forecast_future_sales(daily, days_ahead=days, model_type=model_type)

            proj_total = float(future_df["Predicted_Sales"].sum())
            proj_avg = float(future_df["Predicted_Sales"].mean())
            hist_avg = float(daily["TotalPrice"].mean())
            model_name = eval_res.get("model_label", model_type.upper())

            preview = "\n".join(
                f"- {pd.Timestamp(r['Date']).strftime('%Y-%m-%d')}: £{float(r['Predicted_Sales']):,.2f}"
                for _, r in future_df.head(5).iterrows()
            )
            acc_line = (
                f"- **Validation Accuracy:** MAE £{eval_res['mae']:,.2f}, RMSE £{eval_res['rmse']:,.2f}, R² {eval_res['r2']:.4f}\n"
                if len(daily) >= 12
                else "- **Note:** Historical span has fewer than 12 daily points, so projections use the historical daily mean.\n"
            )
            return (
                f"**{days}-Day Sales Forecast ({model_name}) for {self.dataset_name}:**\n\n"
                f"- **Projected {days}-Day Total:** £{proj_total:,.2f}\n"
                f"- **Projected Daily Average:** £{proj_avg:,.2f} (historical avg: £{hist_avg:,.2f})\n"
                f"{acc_line}\n"
                f"**First {min(5, len(future_df))} Forecast Days:**\n{preview}"
            )
        except Exception as exc:
            return f"Could not compute forecast for **{self.dataset_name}**: {exc}"

    def _answer_dynamic_columns(self, query_text: str, q_lower: str) -> Optional[str]:
        """Answer questions referencing any custom/adapted column or categorical value in the dataset."""
        if not self._has_active_data():
            return None

        matched_cols = [c for c in self._find_matching_columns(q_lower) if c not in {"Year", "Month", "Day", "Weekday", "Hour"}]
        numeric_cols = [c for c in matched_cols if pd.api.types.is_numeric_dtype(self.df[c])]
        cat_cols = [c for c in matched_cols if not pd.api.types.is_numeric_dtype(self.df[c])]

        # Also inspect categorical value mentions in custom non-internal columns
        value_filter: Optional[Tuple[str, str]] = None
        for col in self.df.columns:
            if col in INTERNAL_TECH_COLS or pd.api.types.is_numeric_dtype(self.df[col]):
                continue
            vals = self.df[col].dropna().astype(str).unique()[:150]
            for v in vals:
                v_clean = v.strip()
                if len(v_clean) >= 3 and re.search(rf"(?<!\w){re.escape(v_clean.lower())}(?!\w)", q_lower):
                    value_filter = (col, v_clean)
                    break
            if value_filter:
                break

        metric_col = numeric_cols[0] if numeric_cols else "TotalPrice"
        is_currency = _norm_text(metric_col) not in {"quantity", "qty", "units", "count", "items", "age", "score", "rating"}
        fmt_val = (lambda v: f"£{v:,.2f}") if is_currency else (lambda v: f"{v:,.2f}")

        # Case 1: Specific custom category value mentioned (e.g., "Engineering", "Furniture")
        if value_filter:
            col, val = value_filter
            sub = self.df[self.df[col].astype(str).str.strip().str.lower() == val.lower()]
            if not sub.empty:
                val_series = pd.to_numeric(sub[metric_col], errors="coerce").dropna()
                tot = float(val_series.sum())
                avg = float(val_series.mean()) if not val_series.empty else 0.0
                return (
                    f"In **{self.dataset_name}** where **{col} = {val}** ({len(sub):,} records):\n\n"
                    f"- **Total {metric_col}:** {fmt_val(tot)}\n"
                    f"- **Average {metric_col}:** {fmt_val(avg)}\n"
                    f"- **Top Item:** {sub.groupby('Description')['TotalPrice'].sum().idxmax()}"
                )

        # Case 2: Group-by breakdown on a mentioned categorical column (e.g., "by Department", "top Categories")
        if cat_cols:
            group_col = cat_cols[0]
            n = self._extract_top_n(q_lower, default=8)
            ascending = any(k in q_lower for k in ["worst", "lowest", "least", "bottom", "min"])
            grouped = (
                self.df.groupby(group_col)[metric_col]
                .agg(total="sum", count="count", mean="mean")
                .sort_values("total", ascending=ascending)
                .head(n)
            )
            if "how many" in q_lower or "count" in q_lower or "unique" in q_lower or "distinct" in q_lower:
                uniq_n = int(self.df[group_col].nunique())
                return (
                    f"**{self.dataset_name}** contains **{uniq_n:,}** distinct values in **{group_col}**, "
                    f"led by **{grouped.index[0]}** ({fmt_val(grouped.iloc[0]['total'])})."
                )
            lines = [
                f"{idx}. **{grp}** — {fmt_val(row['total'])} across {int(row['count']):,} records (avg {fmt_val(row['mean'])})"
                for idx, (grp, row) in enumerate(grouped.iterrows(), start=1)
            ]
            return f"Breakdown by **{group_col}** ({metric_col}) in **{self.dataset_name}**:\n\n" + "\n".join(lines)

        # Case 3: Pure numeric custom column statistics (e.g., "total Budget", "average Profit")
        if numeric_cols:
            col = numeric_cols[0]
            s = pd.to_numeric(self.df[col], errors="coerce").dropna()
            if s.empty:
                return f"Column **{col}** in **{self.dataset_name}** has no numeric values."
            return (
                f"Statistics for **{col}** in **{self.dataset_name}** ({len(s):,} values):\n\n"
                f"- **Total:** {fmt_val(float(s.sum()))}\n"
                f"- **Average:** {fmt_val(float(s.mean()))} (median: {fmt_val(float(s.median()))})\n"
                f"- **Range:** {fmt_val(float(s.min()))} to {fmt_val(float(s.max()))}"
            )

        return None

    def _answer_summary_or_kpis(self, q_lower: str) -> Optional[str]:
        if not self._has_active_data():
            return None

        total_rev = float(self.df["TotalPrice"].sum())
        total_orders = int(self.df["InvoiceNo"].nunique())
        total_cust = int(self.df["CustomerID"].nunique())
        total_prod = int(self.df["StockCode"].nunique())
        total_units = int(self.df["Quantity"].sum())
        avg_order = total_rev / total_orders if total_orders > 0 else 0.0
        row_count = len(self.df)

        if "average order" in q_lower or "aov" in q_lower or "basket size" in q_lower:
            return (
                f"The average order value (AOV) in **{self.dataset_name}** is **£{avg_order:,.2f}**, "
                f"calculated across **{total_orders:,}** orders totaling **£{total_rev:,.2f}**."
            )

        if any(k in q_lower for k in ["how many row", "how many record", "how many transaction", "total row", "total record"]):
            return (
                f"**{self.dataset_name}** contains **{row_count:,}** cleaned records "
                f"spanning **{total_orders:,}** distinct orders."
            )

        if any(k in q_lower for k in ["how many customer", "number of customer", "total customer", "unique customer"]) and "vip" not in q_lower:
            return (
                f"There are **{total_cust:,}** distinct customers recorded in **{self.dataset_name}**, "
                f"spending an average of **£{(total_rev / total_cust if total_cust else 0):,.2f}** each."
            )

        if any(k in q_lower for k in ["how many product", "how many item", "number of product", "total product", "unique product", "sku"]):
            return (
                f"**{self.dataset_name}** includes **{total_prod:,}** distinct items (SKUs), "
                f"with **{total_units:,}** total units."
            )

        if any(k in q_lower for k in ["revenue", "total sales", "how much did we make", "total order", "summary", "overview", "stat", "insight", "kpi"]):
            return (
                f"Summary of **{self.dataset_name}**:\n\n"
                f"- **Total Revenue:** £{total_rev:,.2f}\n"
                f"- **Total Orders:** {total_orders:,} (average order value: £{avg_order:,.2f})\n"
                f"- **Distinct Accounts:** {total_cust:,}\n"
                f"- **Distinct Items:** {total_prod:,} ({total_units:,} total units across {row_count:,} rows)"
            )

        return None

    def _search_indexed_docs_strictly(self, query_text: str) -> Optional[str]:
        """Fallback token-overlap lookup strictly within the active dataset's indexed documents."""
        if not self.documents:
            return None

        tokens = [t for t in re.findall(r"[a-z0-9]+", query_text.lower()) if len(t) >= 3 and t not in FILLER_WORDS]
        if not tokens:
            return None

        best_score = 0
        best_doc = None
        for doc in self.documents:
            content_low = doc["content"].lower()
            score = sum(1 for tok in tokens if tok in content_low)
            if score > best_score:
                best_score = score
                best_doc = doc["content"]

        if best_score > 0 and best_doc:
            return f"From **{self.dataset_name}**:\n\n{best_doc}"
        return None

    def query(self, user_question: str) -> str:
        """
        Dataset-bound, human-English Retail Analytics Assistant:
        1. Requires an active selected dataset (never leaks global or disk datasets).
        2. Strictly rejects questions outside the selected dataset.
        3. Computes exact human-readable answers directly from the active dataset.
        """
        q_clean = (user_question or "").strip()
        q_lower = q_clean.lower()

        # 1. Greetings / Help / Gratitude
        if any(q_lower == g or q_lower.startswith(g + " ") or q_lower.rstrip("!?.,") == g for g in [
            "hi", "hello", "hey", "help", "who are you", "what can you do",
            "capabilities", "good morning", "good evening", "good afternoon", "thanks", "thank you",
        ]):
            return self._answer_greetings()

        # 2. Must have an active selected dataset (never fall back to global vector DB files)
        if not self._has_active_data():
            return (
                "No dataset is currently selected. Please upload or select a dataset first, "
                "and then I can answer questions using that dataset."
            )

        # 3. Strict selected-dataset domain guardrail
        if not self.is_domain_question(q_clean):
            return (
                f"I can only answer questions about your currently selected dataset (**{self.dataset_name}**) — "
                "such as its revenue, items, customers, regions, market basket pairs, time trends, forecasts, or columns. "
                "I cannot answer unrelated or out-of-dataset questions."
            )

        # Ensure live documents reflect active dataset only
        if not self.documents:
            self.build_knowledge_base(self.df, self.rules_df, self.rfm_df, dataset_name=self.dataset_name, save_to_disk=False)

        # 4. Run ordered exact analytical handlers
        for handler in (
            lambda: self._answer_dataset_info(q_lower),
            lambda: self._answer_recommendations(q_clean),
            lambda: self._answer_products(q_lower),
            lambda: self._answer_customers(q_clean, q_lower),
            lambda: self._answer_segments(q_lower),
            lambda: self._answer_specific_product(q_clean),
            lambda: self._answer_countries(q_clean, q_lower),
            lambda: self._answer_forecast(q_lower),
            lambda: self._answer_time_trends(q_lower),
            lambda: self._answer_dynamic_columns(q_clean, q_lower),
            lambda: self._answer_summary_or_kpis(q_lower),
        ):
            ans = handler()
            if ans:
                return ans

        # 5. Strict token-overlap lookup strictly on the active dataset's indexed insights
        strict_doc = self._search_indexed_docs_strictly(q_clean)
        if strict_doc:
            return strict_doc

        cols_preview = ", ".join(c for c in self.df.columns[:8] if c not in {"Year", "Month", "Day", "Weekday", "Hour"})
        return (
            f"I couldn't find matching records for that in **{self.dataset_name}**. "
            f"Please ask about metrics, items, customers, regions, trends, forecasts, or columns present in this dataset "
            f"(available columns include: {cols_preview})."
        )


_assistant_instance = None


def get_rag_assistant() -> RAGAssistant:
    """Singleton getter for backward compatibility."""
    global _assistant_instance
    if _assistant_instance is None:
        _assistant_instance = RAGAssistant()
    return _assistant_instance
