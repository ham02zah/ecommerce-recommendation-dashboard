import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    DATA_PATH,
    MODEL_PATH,
    REPORTS_DIR,
    VISUALIZATIONS_DIR,
    MAX_PRODUCTS,
    RANDOM_STATE,
)
from src.data_processing import (
    load_ecommerce_dataset,
    clean_ecommerce_data,
    build_product_catalog,
)


def create_directories():
    """Create output folders."""
    os.makedirs("models", exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)


def filter_top_products(df, catalog, max_products):
    """Keep top products to make recommendation matrix efficient."""
    top_products = catalog.head(max_products)["StockCode"].tolist()
    filtered_df = df[df["StockCode"].isin(top_products)].copy()

    return filtered_df


def build_similarity_matrix(df):
    """
    Build item-item similarity matrix.

    Rows: customers
    Columns: products
    Values: whether customer purchased product
    """

    customer_product_matrix = pd.pivot_table(
        df,
        index="CustomerID",
        columns="StockCode",
        values="Quantity",
        aggfunc="sum",
        fill_value=0,
    )

    binary_matrix = (customer_product_matrix > 0).astype(int)

    item_customer_matrix = binary_matrix.T

    similarity = cosine_similarity(item_customer_matrix)

    similarity_df = pd.DataFrame(
        similarity,
        index=item_customer_matrix.index,
        columns=item_customer_matrix.index,
    )

    return customer_product_matrix, similarity_df


def recommend_from_similarity(purchased_products, similarity_df, top_n=10):
    """Recommend products based on products already purchased."""
    scores = pd.Series(dtype=float)

    valid_products = [
        product for product in purchased_products
        if product in similarity_df.index
    ]

    if not valid_products:
        return []

    for product in valid_products:
        product_scores = similarity_df.loc[product]
        scores = scores.add(product_scores, fill_value=0)

    scores = scores.drop(labels=valid_products, errors="ignore")
    scores = scores.sort_values(ascending=False)

    return scores.head(top_n).index.tolist()


def evaluate_recommender(df, top_k_values=(5, 10), max_customers=1000):
    """
    Evaluate recommender using a simple temporal holdout.

    For each customer:
    - Use earlier purchased products as history
    - Hide one latest product as test item
    - Check if recommender returns hidden product
    """

    sorted_df = df.sort_values(["CustomerID", "InvoiceDate"])

    eligible_customers = []

    for customer_id, customer_df in sorted_df.groupby("CustomerID"):
        unique_products = customer_df.drop_duplicates("StockCode")["StockCode"].tolist()

        if len(unique_products) >= 3:
            eligible_customers.append(customer_id)

    if len(eligible_customers) > max_customers:
        rng = np.random.default_rng(RANDOM_STATE)
        eligible_customers = rng.choice(
            eligible_customers,
            size=max_customers,
            replace=False,
        ).tolist()

    test_items = {}
    train_rows = []

    for customer_id, customer_df in sorted_df.groupby("CustomerID"):
        customer_df = customer_df.copy()

        if customer_id not in eligible_customers:
            train_rows.append(customer_df)
            continue

        product_sequence = customer_df.drop_duplicates("StockCode")["StockCode"].tolist()

        test_product = product_sequence[-1]
        train_products = product_sequence[:-1]

        test_items[customer_id] = {
            "train_products": train_products,
            "test_product": test_product,
        }

        train_customer_df = customer_df[customer_df["StockCode"] != test_product]
        train_rows.append(train_customer_df)

    train_df = pd.concat(train_rows, axis=0)

    _, similarity_df = build_similarity_matrix(train_df)

    hits = {k: 0 for k in top_k_values}
    total = 0
    recommended_unique_products = set()

    for customer_id, item_data in test_items.items():
        train_products = item_data["train_products"]
        test_product = item_data["test_product"]

        recommendations = recommend_from_similarity(
            train_products,
            similarity_df,
            top_n=max(top_k_values),
        )

        recommended_unique_products.update(recommendations)

        total += 1

        for k in top_k_values:
            if test_product in recommendations[:k]:
                hits[k] += 1

    metrics = {}

    for k in top_k_values:
        metrics[f"hit_rate_at_{k}"] = float(hits[k] / total) if total else 0.0

    metrics["evaluated_customers"] = int(total)
    metrics["catalog_coverage"] = float(
        len(recommended_unique_products) / similarity_df.shape[0]
    ) if similarity_df.shape[0] else 0.0

    return metrics


def plot_top_products_by_revenue(catalog):
    """Save top products by revenue chart."""
    top_products = catalog.head(15)

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=top_products,
        x="TotalRevenue",
        y="Description",
        hue="Description",
        palette="viridis",
        legend=False,
    )

    plt.title("Top Products by Revenue")
    plt.xlabel("Revenue")
    plt.ylabel("Product")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/top_products_by_revenue.png")
    plt.close()


def plot_top_products_by_quantity(catalog):
    """Save top products by quantity chart."""
    top_products = catalog.sort_values(by="TotalQuantity", ascending=False).head(15)

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=top_products,
        x="TotalQuantity",
        y="Description",
        hue="Description",
        palette="mako",
        legend=False,
    )

    plt.title("Top Products by Quantity Sold")
    plt.xlabel("Quantity Sold")
    plt.ylabel("Product")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/top_products_by_quantity.png")
    plt.close()


def plot_revenue_by_country(df):
    """Save revenue by country chart."""
    country_revenue = (
        df.groupby("Country")["Revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(12)
        .reset_index()
    )

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=country_revenue,
        x="Revenue",
        y="Country",
        hue="Country",
        palette="rocket",
        legend=False,
    )

    plt.title("Top Countries by Revenue")
    plt.xlabel("Revenue")
    plt.ylabel("Country")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/revenue_by_country.png")
    plt.close()


def plot_monthly_revenue(df):
    """Save monthly revenue trend chart."""
    monthly_revenue = (
        df.groupby("InvoiceMonth")["Revenue"]
        .sum()
        .reset_index()
        .sort_values("InvoiceMonth")
    )

    plt.figure(figsize=(11, 5))

    sns.lineplot(
        data=monthly_revenue,
        x="InvoiceMonth",
        y="Revenue",
        marker="o",
        color="darkcyan",
    )

    plt.title("Monthly Revenue Trend")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/monthly_revenue.png")
    plt.close()


def plot_recommendation_metrics(metrics):
    """Save recommendation metrics chart."""
    metric_names = ["hit_rate_at_5", "hit_rate_at_10", "catalog_coverage"]
    values = [metrics.get(metric, 0) for metric in metric_names]

    plt.figure(figsize=(8, 5))

    sns.barplot(
        x=metric_names,
        y=values,
        hue=metric_names,
        palette="crest",
        legend=False,
    )

    plt.title("Recommendation Evaluation Metrics")
    plt.xlabel("Metric")
    plt.ylabel("Score")
    plt.ylim(0, 1)

    for index, value in enumerate(values):
        plt.text(index, value + 0.02, f"{value:.3f}", ha="center")

    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/recommendation_metrics.png")
    plt.close()


def plot_similarity_heatmap(similarity_df, catalog):
    """Save similarity heatmap for top products."""
    top_stock_codes = catalog.head(15)["StockCode"].tolist()
    available_codes = [code for code in top_stock_codes if code in similarity_df.index]

    heatmap_data = similarity_df.loc[available_codes, available_codes]

    name_map = dict(zip(catalog["StockCode"], catalog["Description"]))
    labels = [
        name_map.get(code, code)[:22]
        for code in available_codes
    ]

    plt.figure(figsize=(10, 8))

    sns.heatmap(
        heatmap_data,
        cmap="mako",
        xticklabels=labels,
        yticklabels=labels,
    )

    plt.title("Product Similarity Heatmap")
    plt.xticks(rotation=75)
    plt.yticks(rotation=0)
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/similarity_heatmap.png")
    plt.close()


def build_customer_history(df):
    """Build customer purchase history dictionary."""
    customer_history = {}

    for customer_id, customer_df in df.groupby("CustomerID"):
        products = customer_df["StockCode"].drop_duplicates().tolist()
        customer_history[str(customer_id)] = products

    return customer_history


def train_recommender():
    """Build, evaluate, and save recommendation system artifacts."""
    create_directories()

    print("Loading dataset...")
    raw_df = load_ecommerce_dataset(DATA_PATH)

    print("Cleaning dataset...")
    df = clean_ecommerce_data(raw_df)

    print("Building product catalog...")
    catalog = build_product_catalog(df)

    print("Filtering top products...")
    filtered_df = filter_top_products(df, catalog, MAX_PRODUCTS)

    filtered_catalog = build_product_catalog(filtered_df)

    print("Building similarity matrix...")
    customer_product_matrix, similarity_df = build_similarity_matrix(filtered_df)

    print("Evaluating recommender...")
    metrics = evaluate_recommender(filtered_df)

    metrics.update(
        {
            "total_transactions": int(filtered_df["InvoiceNo"].nunique()),
            "total_customers": int(filtered_df["CustomerID"].nunique()),
            "total_products": int(filtered_df["StockCode"].nunique()),
            "total_revenue": float(filtered_df["Revenue"].sum()),
        }
    )

    print("Creating visualizations...")
    plot_top_products_by_revenue(filtered_catalog)
    plot_top_products_by_quantity(filtered_catalog)
    plot_revenue_by_country(filtered_df)
    plot_monthly_revenue(filtered_df)
    plot_recommendation_metrics(metrics)
    plot_similarity_heatmap(similarity_df, filtered_catalog)

    customer_history = build_customer_history(filtered_df)

    artifacts = {
        "catalog": filtered_catalog,
        "similarity_df": similarity_df,
        "customer_product_matrix": customer_product_matrix,
        "customer_history": customer_history,
        "metrics": metrics,
    }

    filtered_catalog.to_csv(f"{REPORTS_DIR}/product_catalog.csv", index=False)

    with open(f"{REPORTS_DIR}/metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    joblib.dump(artifacts, MODEL_PATH)

    print(f"Artifacts saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {REPORTS_DIR}/metrics.json")
    print(f"Product catalog saved to: {REPORTS_DIR}/product_catalog.csv")
    print(f"Visualizations saved inside: {VISUALIZATIONS_DIR}/")


if __name__ == "__main__":
    train_recommender()