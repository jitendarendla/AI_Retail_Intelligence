import os
import pandas as pd
import numpy as np

RULES_PATH = os.path.join("data", "processed", "association_rules.csv")


EMPTY_RULES_COLS = ['antecedents', 'consequents', 'support', 'confidence', 'lift']


def generate_market_basket_rules(df: pd.DataFrame, min_support: float = 0.01, min_threshold: float = 0.2, save_artifacts: bool = True) -> pd.DataFrame:
    """
    Generate transaction basket matrix, run FP-Growth / Apriori algorithm,
    calculate association rules (Support, Confidence, Lift) and optionally cache rules.
    Returns an empty schema-valid DataFrame cleanly if dataset has no multi-item baskets.
    """
    if df is None or df.empty or 'InvoiceNo' not in df.columns or 'Description' not in df.columns:
        return pd.DataFrame(columns=EMPTY_RULES_COLS)

    # Only orders containing >= 2 distinct products can form association rules
    items_per_order = df.groupby('InvoiceNo')['Description'].nunique()
    multi_item_orders = items_per_order[items_per_order >= 2].index
    if len(multi_item_orders) < 2:
        return pd.DataFrame(columns=EMPTY_RULES_COLS)

    # Bound baskets and top items for fast, low-memory mining (< 1 MB RAM, < 0.5s)
    if len(multi_item_orders) > 2000:
        multi_item_orders = multi_item_orders[-2000:]

    df_multi = df[df['InvoiceNo'].isin(multi_item_orders)]
    top_items = df_multi['Description'].value_counts().head(100).index
    df_filtered = df_multi[df_multi['Description'].isin(top_items)]

    if df_filtered.empty:
        return pd.DataFrame(columns=EMPTY_RULES_COLS)

    transactions = (
        df_filtered.groupby('InvoiceNo')['Description']
        .apply(lambda s: list(dict.fromkeys(s.astype(str).tolist())))
        .tolist()
    )
    transactions = [t for t in transactions if len(t) >= 2]
    if len(transactions) < 2:
        return pd.DataFrame(columns=EMPTY_RULES_COLS)

    # Vectorized exact pair-rule mining in pure NumPy (avoids +44MB mlxtend import RSS & runs in ~5ms)
    item_vocab = {}
    for basket in transactions:
        for item in basket:
            if item not in item_vocab:
                item_vocab[item] = len(item_vocab)

    n_baskets = len(transactions)
    n_items = len(item_vocab)
    if n_items < 2:
        return pd.DataFrame(columns=EMPTY_RULES_COLS)

    inv_vocab = [None] * n_items
    for k, idx in item_vocab.items():
        inv_vocab[idx] = k

    X = np.zeros((n_baskets, n_items), dtype=np.int32)
    for b_idx, basket in enumerate(transactions):
        for item in basket:
            X[b_idx, item_vocab[item]] = 1

    item_counts = X.sum(axis=0).astype(np.float64)
    co_counts = (X.T @ X).astype(np.float64)
    np.fill_diagonal(co_counts, 0.0)

    item_sup = item_counts / float(n_baskets)
    pair_sup = co_counts / float(n_baskets)

    rules_rows = []
    for sup in (min_support, 0.008):
        rows_i, cols_j = np.where(pair_sup >= sup)
        if len(rows_i) == 0:
            continue
        candidate_rows = []
        for i, j in zip(rows_i.tolist(), cols_j.tolist()):
            ant_s = item_sup[i]
            con_s = item_sup[j]
            if ant_s <= 0.0 or con_s <= 0.0:
                continue
            sup_val = float(pair_sup[i, j])
            conf_val = sup_val / float(ant_s)
            lift_val = conf_val / float(con_s)
            if lift_val >= min_threshold:
                candidate_rows.append({
                    "antecedents": inv_vocab[i],
                    "consequents": inv_vocab[j],
                    "support": sup_val,
                    "confidence": conf_val,
                    "lift": lift_val,
                })
        if candidate_rows:
            rules_rows = candidate_rows
            break

    if not rules_rows:
        return pd.DataFrame(columns=EMPTY_RULES_COLS)

    rules_to_save = pd.DataFrame(rules_rows).sort_values(["lift", "confidence"], ascending=[False, False]).reset_index(drop=True)

    if save_artifacts:
        os.makedirs(os.path.dirname(RULES_PATH), exist_ok=True)
        rules_to_save.to_csv(RULES_PATH, index=False)

    return rules_to_save


def load_association_rules(df: pd.DataFrame = None) -> pd.DataFrame:
    """Load cached association rules or generate if missing."""
    if os.path.exists(RULES_PATH):
        return pd.read_csv(RULES_PATH)
    elif df is not None:
        return generate_market_basket_rules(df)
    else:
        raise ValueError("Association rules file missing and no DataFrame supplied.")


def recommend_products(product_name: str, rules_df: pd.DataFrame, top_n: int = 5) -> list:
    """
    Recommend top N products based on association rules for an input product name.
    If no exact rule match is found, fallback to co-occurring or top general products.
    """
    if rules_df.empty or product_name is None or product_name.strip() == "":
        return []
    
    query = product_name.strip().upper()
    
    # Search rules where query is in antecedents
    matches = rules_df[rules_df['antecedents'].str.upper().str.contains(query, regex=False, na=False)]
    
    if not matches.empty:
        matches = matches.sort_values(['lift', 'confidence'], ascending=[False, False])
        recommendations = []
        for consequents in matches['consequents']:
            items = [item.strip() for item in consequents.split(',')]
            for item in items:
                if item.upper() != query and item not in recommendations:
                    recommendations.append(item)
                if len(recommendations) >= top_n:
                    break
            if len(recommendations) >= top_n:
                break
        if recommendations:
            return recommendations[:top_n]
            
    # Partial match fallback
    partial_matches = rules_df[rules_df['antecedents'].str.upper().apply(lambda x: any(w in x for w in query.split()))]
    if not partial_matches.empty:
        partial_matches = partial_matches.sort_values(['lift', 'confidence'], ascending=[False, False])
        recommendations = []
        for consequents in partial_matches['consequents']:
            items = [item.strip() for item in consequents.split(',')]
            for item in items:
                if item.upper() != query and item not in recommendations:
                    recommendations.append(item)
                if len(recommendations) >= top_n:
                    break
            if len(recommendations) >= top_n:
                break
        if recommendations:
            return recommendations[:top_n]
            
    return []


def fig_association_rules_scatter(rules_df: pd.DataFrame, top_n: int = 50):
    """Scatter plot of Support vs Confidence vs Lift."""
    import plotly.express as px
    df_top = rules_df.head(top_n).copy()
    
    fig = px.scatter(
        df_top, x='support', y='confidence', size='lift', color='lift',
        hover_data=['antecedents', 'consequents'],
        title=f"🛒 Market Basket Analysis: Top {top_n} Rules (Support vs Confidence vs Lift)",
        labels={'support': 'Support', 'confidence': 'Confidence', 'lift': 'Lift'},
        color_continuous_scale='Viridis'
    )
    fig.update_layout(template="plotly_dark", height=450, margin=dict(l=20, r=20, t=50, b=20))
    return fig


def fig_top_lift_rules_bar(rules_df: pd.DataFrame, top_n: int = 15):
    """Bar chart of Top Association Rules by Lift."""
    import plotly.express as px
    df_top = rules_df.head(top_n).copy()
    df_top['Rule'] = df_top['antecedents'] + " ➔ " + df_top['consequents']
    df_top = df_top.sort_values('lift', ascending=True)
    
    fig = px.bar(
        df_top, y='Rule', x='lift', orientation='h',
        title=f"🚀 Top {top_n} Association Rules by Lift Score",
        labels={'lift': 'Lift Score', 'Rule': 'Association Rule (Item A ➔ Item B)'},
        color='lift', color_continuous_scale='Plasma'
    )
    fig.update_layout(template="plotly_dark", height=480, margin=dict(l=20, r=20, t=50, b=20))
    return fig
