# Customer Segmentation Using K-Means Clustering

An interactive machine learning web application built with **Streamlit** and **Scikit-learn** to segment retail mall customers into meaningful groups using **K-Means Clustering**.

## Project Objectives
- Load and explore the **Mall Customer Segmentation** dataset (`data/Mall_Customers.csv`).
- Inspect data quality (missing values, duplicates, data types) and visualize feature distributions.
- Preprocess numerical features cleanly by excluding identifier columns (`CustomerID`) and standardizing with `StandardScaler`.
- Evaluate candidate cluster counts ($K$) using the **Elbow Method (WCSS / Inertia)** and **Silhouette Score**.
- Train a reproducible **K-Means** model (`random_state=42`) and visualize segments and centroids interactively with **Plotly**.
- Profile each cluster's demographics and purchasing behavior, derive business strategies, and download the labeled dataset.
- Persist the trained model and fitted scaler with **Joblib** (`models/kmeans_bundle.joblib`).

## Project Structure
```text
customer-segmentation-kmeans/
├── app/
│   ├── Home.py                        # Main entry point & project overview
│   ├── pages/
│   │   ├── 1_Data_Exploration.py      # EDA, distributions, scatter & correlation heatmap
│   │   ├── 2_Data_Preprocessing.py    # Feature selection & StandardScaler
│   │   ├── 3_Clustering_Analysis.py   # Elbow Method, Silhouette Score, K-Means & Joblib save
│   │   └── 4_Cluster_Insights.py      # Cluster profiles, business strategies & CSV export
│   └── utils/
│       ├── data_loader.py             # CSV loading, validation & summary statistics
│       ├── preprocessing.py           # Duplicate/null handling & StandardScaler
│       ├── clustering.py              # K-Means evaluation, fitting & Joblib persistence
│       └── visualizations.py          # Plotly, Matplotlib & Seaborn charts
├── data/
│   └── Mall_Customers.csv             # Original dataset (200 customers, 5 features)
├── models/
│   └── kmeans_bundle.joblib           # Saved K-Means model, scaler & metadata
├── reports/
│   └── Customer_Segmentation_Report.pdf
├── assets/                            # Report charts, screenshots & deployment QR code
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation & Local Execution

1. **Clone the repository:**
   ```bash
   git clone https://github.com/zunairkashif/customer-segmentation-kmeans.git
   cd customer-segmentation-kmeans
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit application:**
   ```bash
   streamlit run app/Home.py
   ```

## Deploying to Streamlit Community Cloud
1. Push all project files to your GitHub repository (`zunairkashif/customer-segmentation-kmeans`).
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) with GitHub.
3. Click **New app**, select:
   - **Repository:** `zunairkashif/customer-segmentation-kmeans`
   - **Branch:** `main`
   - **Main file path:** `app/Home.py`
4. Click **Deploy**. Streamlit Community Cloud will install packages from `requirements.txt` and launch the app.

## Dataset Source
- **Mall Customer Segmentation Data:** [Kaggle Dataset](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
- **Dimensions:** 200 rows × 5 columns (`CustomerID`, `Gender`, `Age`, `Annual Income (k$)`, `Spending Score (1-100)`), with 0 missing values and 0 duplicate records.
