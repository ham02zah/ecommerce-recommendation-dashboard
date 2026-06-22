# E-Commerce Product Recommendation Dashboard

## Project Overview

This project is an intermediate-level recommendation system dashboard that suggests products based on customer purchase behavior.

The project uses real e-commerce transaction data to build an item-item collaborative filtering recommendation system. It includes data cleaning, product catalog creation, product similarity modeling, customer-level recommendations, recommender evaluation, marketplace visualizations, and a modern Streamlit dashboard.

---

## Dataset

Dataset used:

E-Commerce Data  
https://www.kaggle.com/datasets/carrie1/ecommerce-data

Download the dataset and place the CSV file here:

```text
data/ecommerce_data.csv
```

If the downloaded file is named:

```text
data.csv
```

rename it to:

```text
ecommerce_data.csv
```

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

---

## Recommendation Workflow

1. Load e-commerce transaction dataset
2. Clean cancelled and invalid transactions
3. Create revenue and monthly transaction features
4. Build product catalog
5. Filter top products for efficient recommendation
6. Create customer-product interaction matrix
7. Build item-item cosine similarity matrix
8. Generate similar product recommendations
9. Generate customer-personalized recommendations
10. Evaluate recommender using temporal holdout
11. Save artifacts and visualizations
12. Build Streamlit recommendation dashboard

---

## Recommendation Methods

This project uses:

- Item-item collaborative filtering
- Customer purchase history recommendations
- Cosine similarity
- Popularity-based product analysis
- Temporal holdout evaluation

---

## Evaluation Metrics

The recommender is evaluated using:

- Hit Rate @ 5
- Hit Rate @ 10
- Catalog Coverage
- Number of evaluated customers
- Product catalog size
- Revenue and transaction summaries

---

## Dashboard Features

- Modern multi-gradient Streamlit UI
- Collapsible navigation menu
- Similar product recommendations
- Customer-personalized recommendations
- Product catalog search
- Recommendation quality metrics
- Product similarity heatmap
- Revenue and product performance visualizations

---

## Project Structure

```text
ecommerce-recommendation-dashboard/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   └── ecommerce_data.csv
│
├── models/
│   └── recommender_artifacts.joblib
│
├── reports/
│   ├── metrics.json
│   └── product_catalog.csv
│
├── visualizations/
│   ├── top_products_by_revenue.png
│   ├── top_products_by_quantity.png
│   ├── revenue_by_country.png
│   ├── monthly_revenue.png
│   ├── recommendation_metrics.png
│   └── similarity_heatmap.png
│
└── src/
    ├── __init__.py
    ├── config.py
    ├── data_processing.py
    ├── train_recommender.py
    └── recommend.py
```

---

## How to Run

### 1. Install dependencies

```bash
python3.11 -m pip install -r requirements.txt
```

### 2. Add dataset

Place the dataset here:

```text
data/ecommerce_data.csv
```

### 3. Train recommender

```bash
python3.11 -m src.train_recommender
```

### 4. Run dashboard

```bash
python3.11 -m streamlit run app.py
```

---

## Example Use Case

An online store can use this dashboard to recommend similar products, personalize recommendations for returning customers, and identify top revenue-generating products.

---

## Future Improvements

- Add hybrid recommendations using product descriptions
- Add customer segmentation
- Add real-time recommendation API
- Add product image support
- Deploy dashboard on Streamlit Cloud
- Add database integration
- Add basket-level recommendations

---

## Author

Hamzah Jawad