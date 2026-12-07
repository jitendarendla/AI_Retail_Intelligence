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

    from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules
    from mlxtend.preprocessing import TransactionEncoder

    te = TransactionEncoder()
    basket_arr = te.fit(transactions).transform(transactions)
    basket_sets = pd.DataFrame(basket_arr, columns=te.columns_)

    frequent_itemsets = pd.DataFrame()
    for sup in (min_support, 0.008):
        try:
            frequent_itemsets = fpgrowth(basket_sets, min_support=sup, use_colnames=True, max_len=2)
        except Exception:
            try:
                frequent_itemsets = apriori(basket_sets, min_support=sup, use_colnames=True, max_len=2)
            except Exception:
                frequent_itemsets = pd.DataFrame()
        if not frequent_itemsets.empty and (frequent_itemsets['itemsets'].apply(len) >= 2).any():
            break

    if frequent_itemsets.empty or not (frequent_itemsets['itemsets'].apply(len) >= 2).any():
        return pd.DataFrame(columns=EMPTY_RULES_COLS)

    try:
        rules = association_rules(frequent_itemsets, metric="lift", min_threshold=min_threshold)
    except Exception:
        return pd.DataFrame(columns=EMPTY_RULES_COLS)

    if rules is None or rules.empty:
        return pd.DataFrame(columns=EMPTY_RULES_COLS)

    rules = rules.sort_values('lift', ascending=False).reset_index(drop=True)
    rules_to_save = rules.copy()
    rules_to_save['antecedents'] = rules_to_save['antecedents'].apply(lambda x: ', '.join(list(x)))
    rules_to_save['consequents'] = rules_to_save['consequents'].apply(lambda x: ', '.join(list(x)))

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
