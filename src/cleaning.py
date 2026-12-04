"""Reusable cleaning functions for Olist E-Commerce project."""
import numpy as np
import pandas as pd


def detect_outliers_iqr(series):
    """Return lower and upper IQR bounds for a pandas Series."""
    Q1, Q3 = np.percentile(series.dropna(), [25, 75])
    IQR = Q3 - Q1
    return Q1 - 1.5 * IQR, Q3 + 1.5 * IQR


def cap_outliers(df, columns):
    """Cap outliers in the specified DataFrame columns using IQR bounds."""
    df = df.copy()
    for col in columns:
        lower, upper = detect_outliers_iqr(df[col])
        df[col] = df[col].clip(lower=lower, upper=upper)
    return df


def missing_summary(df):
    """Return a summary DataFrame of columns with missing values."""
    missing = df.isnull().sum()
    pct = (missing / len(df) * 100).round(2)
    return (
        pd.DataFrame({'count': missing, 'pct': pct})
        .query('count > 0')
        .sort_values('pct', ascending=False)
    )
