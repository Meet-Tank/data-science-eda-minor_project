"""Reusable NumPy mathematical and statistical functions for Olist EDA."""
import numpy as np
from scipy import stats


def linear_regression_normal_eq(X, y):
    """Fit OLS linear regression using the Normal Equation: (X^T X)^(-1) X^T y."""
    X_arr = np.asarray(X)
    if X_arr.ndim == 1:
        X_arr = X_arr.reshape(-1, 1)
    X_design = np.column_stack([np.ones(len(X_arr)), X_arr])
    beta = np.linalg.inv(X_design.T @ X_design) @ X_design.T @ np.asarray(y)
    y_pred = X_design @ beta
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    rmse = np.sqrt(np.mean((y - y_pred) ** 2))
    return beta, r2, rmse


def manual_pca(data, n_components=2):
    """Perform PCA via NumPy eigendecomposition on standardized features."""
    data_std = (data - np.mean(data, axis=0)) / np.std(data, axis=0)
    cov_matrix = np.cov(data_std, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx].real
    eigenvectors = eigenvectors[:, idx].real
    explained_var = eigenvalues / np.sum(eigenvalues) * 100
    projected = data_std @ eigenvectors[:, :n_components]
    return projected, explained_var, eigenvalues


def confidence_interval(data, confidence=0.95):
    """Return (mean, lower, upper) t-confidence interval for a 1D array."""
    arr = np.asarray(data)
    mean = np.mean(arr)
    se = stats.sem(arr)
    lower, upper = stats.t.interval(confidence, df=len(arr) - 1, loc=mean, scale=se)
    return mean, lower, upper


def cohens_d(group1, group2):
    """Compute Cohen's d effect size between two independent samples."""
    g1, g2 = np.asarray(group1), np.asarray(group2)
    pooled_std = np.sqrt(
        ((len(g1) - 1) * np.var(g1, ddof=1) + (len(g2) - 1) * np.var(g2, ddof=1))
        / (len(g1) + len(g2) - 2)
    )
    return (np.mean(g1) - np.mean(g2)) / pooled_std
