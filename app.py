import os
import json

import joblib
import streamlit as st

from src.config import MODEL_PATH
from src.recommend import (
    get_product_display_names,
    recommend_similar_products,
    recommend_for_customer,
    search_products,
)


METRICS_PATH = "reports/metrics.json"

PAGES = [
    "Product Recommendations",
    "Customer Personalization",
    "Product Explorer",
    "Model Insights",
    "Visualization Gallery",
]


st.set_page_config(
    page_title="E-Commerce Recommendation Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="collapsed",
)


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at top left, rgba(16, 185, 129, 0.32), transparent 28%),
        radial-gradient(circle at top right, rgba(245, 158, 11, 0.30), transparent 30%),
        radial-gradient(circle at bottom left, rgba(20, 184, 166, 0.28), transparent 32%),
        linear-gradient(135deg, #022c22 0%, #111827 48%, #020617 100%);
    color: white;
}

header[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stDecoration"] {
    display: none;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

label,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
.stSelectbox label,
.stTextInput label,
.stNumberInput label,
.stRadio label {
    color: #ffffff !important;
    font-weight: 700 !important;
}

.stTextInput input,
.stNumberInput input {
    background-color: #ffffff !important;
    color: #000000 !important;
    border-radius: 12px !important;
}

div[data-baseweb="select"] > div {
    background-color: #ffffff !important;
    color: #000000 !important;
    border-radius: 12px !important;
}

div[data-baseweb="select"] span {
    color: #000000 !important;
}

ul[role="listbox"] {
    background-color: #ffffff !important;
}

li[role="option"],
li[role="option"] span,
li[role="option"] div {
    color: #000000 !important;
    background-color: #ffffff !important;
}

li[role="option"]:hover,
li[role="option"]:hover span,
li[role="option"]:hover div {
    color: #000000 !important;
    background-color: #d1fae5 !important;
}

.main-title {
    font-size: 3rem;
    line-height: 1.05;
    font-weight: 800;
    margin-bottom: 0.6rem;
    background: linear-gradient(90deg, #34d399, #fbbf24, #2dd4bf);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.main-subtitle {
    font-size: 1.05rem;
    color: #d1fae5;
    max-width: 980px;
    margin-bottom: 1.5rem;
}

.glass-card {
    padding: 1.5rem;
    border-radius: 24px;
    background: rgba(255, 255, 255, 0.075);
    border: 1px solid rgba(255, 255, 255, 0.14);
    box-shadow: 0 22px 45px rgba(0, 0, 0, 0.28);
    backdrop-filter: blur(16px);
    margin-bottom: 1.2rem;
}

.section-title {
    font-size: 1.55rem;
    font-weight: 800;
    margin-bottom: 0.5rem;
    color: #ffffff;
}

.section-caption {
    color: #d1d5db;
    font-size: 0.95rem;
}

.nav-title {
    font-size: 1.7rem;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 0.3rem;
}

.nav-subtitle {
    color: #d1fae5;
    font-size: 0.95rem;
    font-weight: 600;
    margin-bottom: 1rem;
}

.nav-section {
    color: #ffffff;
    font-size: 1.05rem;
    font-weight: 800;
    margin-top: 1rem;
    margin-bottom: 0.6rem;
}

.feature-box {
    margin-top: 1rem;
    padding: 1rem;
    border-radius: 18px;
    color: #d1d5db;
    font-size: 0.95rem;
    line-height: 1.9;
    background: rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.12);
}

[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 28px !important;
    background:
        linear-gradient(180deg, rgba(6, 78, 59, 0.94), rgba(17, 24, 39, 0.90)),
        rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    box-shadow: 0 22px 50px rgba(0, 0, 0, 0.34) !important;
}

div[role="radiogroup"] label {
    background: rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-radius: 18px !important;
    padding: 0.9rem 1rem !important;
    margin-bottom: 0.75rem !important;
    width: 100% !important;
}

div[role="radiogroup"] label:hover {
    background: linear-gradient(90deg, #059669, #f59e0b, #14b8a6) !important;
}

div[role="radiogroup"] p {
    color: #ffffff !important;
    font-weight: 800 !important;
}

.product-card {
    padding: 1.1rem;
    border-radius: 20px;
    background:
        linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(245, 158, 11, 0.12)),
        rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.14);
    margin-bottom: 0.8rem;
}

.product-title {
    font-size: 1.05rem;
    font-weight: 800;
    color: #ffffff;
}

.product-meta {
    font-size: 0.9rem;
    color: #d1d5db;
    margin-top: 0.3rem;
}

.metric-card {
    padding: 1.2rem;
    border-radius: 20px;
    background:
        linear-gradient(135deg, rgba(16, 185, 129, 0.18), rgba(245, 158, 11, 0.13)),
        rgba(255, 255, 255, 0.07);
    border: 1px solid rgba(255, 255, 255, 0.14);
    text-align: center;
}

.metric-value {
    font-size: 1.8rem;
    font-weight: 800;
    color: #fbbf24;
}

.metric-label {
    font-size: 0.85rem;
    color: #d1d5db;
}

div.stButton > button:first-child {
    width: 100%;
    border-radius: 18px;
    height: 3.1rem;
    border: none;
    font-size: 0.95rem;
    font-weight: 800;
    color: white;
    background: linear-gradient(90deg, #059669, #f59e0b, #14b8a6);
}

div.stButton > button:first-child:hover {
    transform: translateY(-1px);
    box-shadow: 0 18px 45px rgba(245, 158, 11, 0.35);
}

.stTabs [data-baseweb="tab"] {
    border-radius: 999px;
    padding: 10px 18px;
    background: rgba(255, 255, 255, 0.08);
    color: white;
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #059669, #f59e0b);
}
</style>
"""


st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


if "menu_open" not in st.session_state:
    st.session_state.menu_open = True

if "page" not in st.session_state:
    st.session_state.page = "Product Recommendations"


def toggle_menu():
    st.session_state.menu_open = not st.session_state.menu_open


@st.cache_resource
def load_artifacts():
    """Load recommendation artifacts."""
    if not os.path.exists(MODEL_PATH):
        return None

    return joblib.load(MODEL_PATH)


def load_metrics():
    """Load recommendation metrics."""
    if not os.path.exists(METRICS_PATH):
        return None

    with open(METRICS_PATH, "r") as file:
        return json.load(file)


def display_metric_card(label, value):
    """Render custom metric card."""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{value}</div>
            <div class="metric-label">{label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def display_product_card(product):
    """Render product recommendation card."""
    st.markdown(
        f"""
        <div class="product-card">
            <div class="product-title">{product.get("Description", "Unknown Product")}</div>
            <div class="product-meta">Stock Code: {product.get("StockCode", "")}</div>
            <div class="product-meta">Revenue: £{product.get("TotalRevenue", 0):,.2f}</div>
            <div class="product-meta">Customers Purchased: {int(product.get("CustomerCount", 0))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


artifacts = load_artifacts()
metrics = load_metrics()


top_col1, top_col2 = st.columns([0.16, 0.84])

with top_col1:
    button_label = "☰ Open Menu" if not st.session_state.menu_open else "✕ Close Menu"
    st.button(button_label, on_click=toggle_menu)

with top_col2:
    st.markdown(
        """
        <div class="main-title">E-Commerce Recommendation Dashboard</div>
        <div class="main-subtitle">
            A modern product recommendation system that suggests similar products,
            personalizes customer recommendations, evaluates recommendation quality,
            and visualizes marketplace insights.
        </div>
        """,
        unsafe_allow_html=True,
    )


if artifacts is None:
    st.error(
        "Recommendation artifacts not found. Train the recommender first by running: "
        "`python3.11 -m src.train_recommender`"
    )
    st.stop()


catalog = artifacts["catalog"]
catalog_display = get_product_display_names(catalog)


if st.session_state.menu_open:
    menu_col, content_col = st.columns([0.25, 0.75], gap="large")
else:
    content_col = st.container()


if st.session_state.menu_open:
    with menu_col:
        with st.container(border=True):
            st.markdown(
                """
                <div class="nav-title">🛒 Commerce AI</div>
                <div class="nav-subtitle">Recommendation Dashboard</div>
                <div class="nav-section">Navigation</div>
                """,
                unsafe_allow_html=True,
            )

            selected_page = st.radio(
                label="Select dashboard section",
                options=PAGES,
                index=PAGES.index(st.session_state.page),
                label_visibility="collapsed",
            )

            st.session_state.page = selected_page

            st.markdown(
                """
                <div class="nav-section">Project Features</div>
                <div class="feature-box">
                    • Item-item recommendations<br>
                    • Customer personalization<br>
                    • Product similarity engine<br>
                    • Hit-rate evaluation<br>
                    • Marketplace visualizations<br>
                    • Modern commerce UI
                </div>
                """,
                unsafe_allow_html=True,
            )


with content_col:
    page = st.session_state.page

    if page == "Product Recommendations":
        left_col, right_col = st.columns([1.0, 1.0])

        with left_col:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="section-title">Similar Product Recommendation</div>
                    <div class="section-caption">
                        Select a product and generate similar product recommendations based on customer purchase behavior.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            selected_display_name = st.selectbox(
                "Select Product",
                catalog_display["DisplayName"].tolist(),
            )

            selected_stock_code = catalog_display[
                catalog_display["DisplayName"] == selected_display_name
            ]["StockCode"].iloc[0]

            top_n = st.slider("Number of Recommendations", 3, 12, 6)

            generate_button = st.button("Generate Product Recommendations")

        with right_col:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="section-title">Recommended Products</div>
                    <div class="section-caption">
                        Products frequently purchased by similar customer segments.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if generate_button:
                recommendations = recommend_similar_products(
                    selected_stock_code,
                    artifacts,
                    top_n=top_n,
                )

                if recommendations.empty:
                    st.warning("No recommendations found for this product.")
                else:
                    for _, product in recommendations.iterrows():
                        display_product_card(product)
            else:
                st.info("Select a product and click the recommendation button.")

    elif page == "Customer Personalization":
        left_col, right_col = st.columns([0.9, 1.1])

        with left_col:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="section-title">Customer-Based Recommendation</div>
                    <div class="section-caption">
                        Select a customer ID to generate personalized recommendations based on purchase history.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            customer_ids = sorted(list(artifacts["customer_history"].keys()))

            selected_customer = st.selectbox("Select Customer ID", customer_ids)

            customer_top_n = st.slider("Number of Customer Recommendations", 3, 12, 6)

            customer_button = st.button("Generate Customer Recommendations")

        with right_col:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="section-title">Personalized Recommendations</div>
                    <div class="section-caption">
                        Product suggestions based on the selected customer's previous purchase behavior.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if customer_button:
                recommendations, purchased_products = recommend_for_customer(
                    selected_customer,
                    artifacts,
                    top_n=customer_top_n,
                )

                display_metric_card("Purchased Product Types", str(len(purchased_products)))
                st.write("")

                if recommendations.empty:
                    st.warning("Not enough customer history for personalized recommendations.")
                else:
                    for _, product in recommendations.iterrows():
                        display_product_card(product)
            else:
                st.info("Select a customer and click the recommendation button.")

    elif page == "Product Explorer":
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-title">Product Catalog Explorer</div>
                <div class="section-caption">
                    Search product catalog and inspect revenue, quantity, and customer reach.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        search_query = st.text_input("Search Product", placeholder="Example: heart, bag, candle, lunch")

        search_results = search_products(search_query, catalog, top_n=25)

        if search_results.empty:
            st.warning("No products found.")
        else:
            for _, product in search_results.iterrows():
                display_product_card(product)

    elif page == "Model Insights":
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-title">Recommendation System Summary</div>
                <div class="section-caption">
                    Evaluation metrics and marketplace statistics generated during recommender training.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if metrics:
            col1, col2, col3, col4 = st.columns(4)

            with col1:
                display_metric_card("Hit Rate @ 5", f"{metrics['hit_rate_at_5']:.3f}")
            with col2:
                display_metric_card("Hit Rate @ 10", f"{metrics['hit_rate_at_10']:.3f}")
            with col3:
                display_metric_card("Catalog Coverage", f"{metrics['catalog_coverage']:.3f}")
            with col4:
                display_metric_card("Customers", f"{metrics['total_customers']:,}")

            st.write("")

            col5, col6, col7 = st.columns(3)

            with col5:
                display_metric_card("Products", f"{metrics['total_products']:,}")
            with col6:
                display_metric_card("Transactions", f"{metrics['total_transactions']:,}")
            with col7:
                display_metric_card("Revenue", f"£{metrics['total_revenue']:,.0f}")
        else:
            st.warning("Metrics not found. Run training first.")

        insight_graphs = {
            "Recommendation Metrics": "visualizations/recommendation_metrics.png",
            "Product Similarity Heatmap": "visualizations/similarity_heatmap.png",
        }

        for title, path in insight_graphs.items():
            if os.path.exists(path):
                st.markdown(f"### {title}")
                st.image(path, use_container_width=True)

    elif page == "Visualization Gallery":
        st.markdown(
            """
            <div class="glass-card">
                <div class="section-title">Visualization Gallery</div>
                <div class="section-caption">
                    Explore product performance, revenue trends, marketplace geography, and recommender quality.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        graph_paths = {
            "Top Products by Revenue": "visualizations/top_products_by_revenue.png",
            "Top Products by Quantity": "visualizations/top_products_by_quantity.png",
            "Revenue by Country": "visualizations/revenue_by_country.png",
            "Monthly Revenue": "visualizations/monthly_revenue.png",
            "Recommendation Metrics": "visualizations/recommendation_metrics.png",
            "Similarity Heatmap": "visualizations/similarity_heatmap.png",
        }

        tabs = st.tabs(list(graph_paths.keys()))

        for tab, (title, path) in zip(tabs, graph_paths.items()):
            with tab:
                if os.path.exists(path):
                    st.image(path, use_container_width=True)
                else:
                    st.warning(f"{title} graph not found. Run training to generate it.")