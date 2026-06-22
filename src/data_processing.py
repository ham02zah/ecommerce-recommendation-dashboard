import pandas as pd


def load_ecommerce_dataset(data_path):
    """Load e-commerce transaction dataset."""
    df = pd.read_csv(data_path, encoding="latin-1")

    required_columns = [
        "InvoiceNo",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "UnitPrice",
        "CustomerID",
        "Country",
    ]

    missing_columns = [column for column in required_columns if column not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    return df


def clean_ecommerce_data(df):
    """
    Clean e-commerce transaction data.

    Steps:
    - Remove missing customer/product rows
    - Remove cancelled invoices
    - Remove invalid quantity and price values
    - Create revenue column
    - Convert invoice date
    """

    data = df.copy()

    data = data.dropna(subset=["CustomerID", "Description"])

    data["InvoiceNo"] = data["InvoiceNo"].astype(str)
    data = data[~data["InvoiceNo"].str.startswith("C")]

    data["Quantity"] = pd.to_numeric(data["Quantity"], errors="coerce")
    data["UnitPrice"] = pd.to_numeric(data["UnitPrice"], errors="coerce")

    data = data[(data["Quantity"] > 0) & (data["UnitPrice"] > 0)]

    data["CustomerID"] = data["CustomerID"].astype(int).astype(str)
    data["StockCode"] = data["StockCode"].astype(str)
    data["Description"] = data["Description"].astype(str).str.strip().str.upper()

    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"], errors="coerce")
    data = data.dropna(subset=["InvoiceDate"])

    data["Revenue"] = data["Quantity"] * data["UnitPrice"]
    data["InvoiceMonth"] = data["InvoiceDate"].dt.to_period("M").astype(str)

    return data


def build_product_catalog(df):
    """Create product-level summary catalog."""
    catalog = (
        df.groupby("StockCode")
        .agg(
            Description=("Description", lambda x: x.mode().iloc[0] if not x.mode().empty else x.iloc[0]),
            TotalQuantity=("Quantity", "sum"),
            TotalRevenue=("Revenue", "sum"),
            AverageUnitPrice=("UnitPrice", "mean"),
            CustomerCount=("CustomerID", "nunique"),
            TransactionCount=("InvoiceNo", "nunique"),
        )
        .reset_index()
    )

    catalog = catalog.sort_values(by="TotalRevenue", ascending=False)

    return catalog