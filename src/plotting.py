"""Reusable plotting utilities for Olist E-Commerce EDA."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def set_plot_style():
    """Apply consistent publication-style defaults."""
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette('husl')


def plot_distribution_with_stats(series, title, save_path=None):
    """Plot histogram + KDE with vertical Mean and Median reference lines."""
    data = series.dropna()
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data, kde=True, ax=ax, color='steelblue', bins=40)
    ax.axvline(np.mean(data), color='red', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(data):.2f}')
    ax.axvline(np.median(data), color='green', linestyle='--', linewidth=2,
               label=f'Median: {np.median(data):.2f}')
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()


def plot_correlation_heatmap(df, columns, title='Correlation Matrix', save_path=None):
    """Plot lower-triangle annotated correlation heatmap."""
    corr = df[columns].dropna().corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    plt.figure(figsize=(12, 9))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                center=0, square=True, linewidths=0.5)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.show()
