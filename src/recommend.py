import joblib
import pandas as pd

from src.config import MODEL_PATH


def load_artifacts():
    """Load recommendation artifacts."""
    return joblib.load(MODEL_PATH)


def get_product_display_names(catalog):
    """Create display names for product selector."""
    catalog = catalog.copy()

    catalog["DisplayName"] = (
        catalog["Description"].astype(str)
        + " | Code: "
        + catalog["StockCode"].astype(str)
    )

    return catalog


def recommend_similar_products(stock_code, artifacts, top_n=8):
    """Recommend products similar to a selected product."""
    similarity_df = artifacts["similarity_df"]
    catalog = artifacts["catalog"]

    if stock_code not in similarity_df.index:
        return pd.DataFrame()

    scores = (
        similarity_df.loc[stock_code]
        .drop(labels=[stock_code], errors="ignore")
        .sort_values(ascending=False)
        .head(top_n)
    )

    result = pd.DataFrame(
        {
            "StockCode": scores.index,
            "SimilarityScore": scores.values,
        }
    )

    result = result.merge(catalog, on="StockCode", how="left")

    return result


def recommend_for_customer(customer_id, artifacts, top_n=8):
    """Recommend products for a customer based on purchase history."""
    similarity_df = artifacts["similarity_df"]
    catalog = artifacts["catalog"]
    customer_history = artifacts["customer_history"]

    purchased_products = customer_history.get(str(customer_id), [])

    valid_products = [
        product for product in purchased_products
        if product in similarity_df.index
    ]

    if not valid_products:
        return pd.DataFrame(), purchased_products

    scores = pd.Series(dtype=float)

    for product in valid_products:
        product_scores = similarity_df.loc[product]
        scores = scores.add(product_scores, fill_value=0)

    scores = scores.drop(labels=valid_products, errors="ignore")
    scores = scores.sort_values(ascending=False).head(top_n)

    result = pd.DataFrame(
        {
            "StockCode": scores.index,
            "RecommendationScore": scores.values,
        }
    )

    result = result.merge(catalog, on="StockCode", how="left")

    return result, purchased_products


def search_products(query, catalog, top_n=20):
    """Search product catalog by description."""
    if not query:
        return catalog.head(top_n)

    query = query.upper()

    result = catalog[
        catalog["Description"].str.contains(query, case=False, na=False)
    ].head(top_n)

    return result