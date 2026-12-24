# 🛒 Brazilian E-Commerce (Olist) — Exploratory Data Analysis & Statistical Modeling

![Python](https://img.shields.io/badge/Python-3.11-blue)
![NumPy](https://img.shields.io/badge/NumPy-Matrix%20%26%20Stats-orange)
![pandas](https://img.shields.io/badge/pandas-Data%20Wrangling-green)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualizations-blueviolet)
![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Plots-teal)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

## 🎯 Objective
An end-to-end Exploratory Data Analysis (EDA), statistical hypothesis testing, and pure-NumPy mathematical modeling project on **100,000+ real Brazilian e-commerce orders** from Olist (2016–2018). The goal is to uncover key drivers of customer satisfaction, revenue growth, logistics performance, and customer segmentation.

---

## 📁 Dataset
- **Source:** [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
- **Scale:** 9 relational CSV files merged into **110,840+ delivered order-item records**
- **Domains Covered:** Orders, Customers, Order Items, Payments, Reviews, Products, Sellers, Geolocation, and Category Translations.

---

## 🔧 Tools & Libraries
- **Python 3.11** — Core programming & modular `src/` utilities
- **NumPy** — Descriptive stats, IQR outlier bounds, Normal Equation linear regression, eigendecomposition PCA, moving averages (`np.convolve`)
- **pandas** — Multi-table relational joins, datetime feature engineering, RFM segmentation, time-series resampling
- **Matplotlib & Seaborn** — Publication-quality distributions, heatmaps, violin/pair/joint plots, and executive dashboard
- **SciPy** — Shapiro-Wilk normality tests, Pearson vs. Spearman correlations, Chi-Square, ANOVA, Kruskal-Wallis, T-Test, Mann-Whitney U, Confidence Intervals

---

## 📂 Project Structure
```text
data-science-eda-minor_project/
├── data/
│   ├── raw/                  # Original 9 Kaggle CSVs (gitignored)
│   └── processed/            # Cleaned dataset & exported summary tables
├── notebooks/
│   ├── 01_data_loading.ipynb       # Loading 9 CSVs, schemas, missing values, NumPy stats
│   ├── 02_data_cleaning.ipynb      # Merging, datetime features, IQR outlier capping, engineering
│   ├── 03_eda_univariate.ipynb     # Distributions, normality tests, categories, boxplots
│   ├── 04_eda_bivariate.ipynb      # Correlations, scatter, violin, chi-square, ANOVA, t-test
│   ├── 05_numpy_math.ipynb         # Normal Equation regression, Bayes, CLT, CIs, manual PCA
│   └── 06_advanced_insights.ipynb  # Time-series, moving averages, heatmaps, RFM, dashboard
├── src/
│   ├── cleaning.py           # Reusable IQR & missing value helpers
│   ├── math_ops.py           # Pure-NumPy OLS, PCA, CIs, Cohen's d
│   └── plotting.py           # Reusable visualization helpers
├── visuals/                  # 18+ saved PNG charts & executive dashboard
├── requirements.txt
├── LICENSE
└── README.md

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Meet-Tank/data-science-eda-minor_project.git
   cd data-science-eda-minor_project
   ```

2. **Create & activate environment:**
   ```bash
   conda create -n olist_eda python=3.11 -y
   conda activate olist_eda
   pip install -r requirements.txt
   ```

3. **Download the dataset:**
   Download from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and extract all 9 CSV files into `data/raw/`.

4. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook
   ```
   Run notebooks `01` through `06` in order.

---

## 📝 License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.