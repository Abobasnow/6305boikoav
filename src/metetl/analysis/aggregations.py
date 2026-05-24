import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Generator
import os
from metetl.logging_config import setup_logger

logger = setup_logger()

CURRENT_YEAR = 2026
CHUNK_SIZE = 10000
MOVING_WINDOW = 5

def chunk_reader(file_path: str, chunk_size: int = CHUNK_SIZE):
    for chunk in pd.read_csv(file_path, chunksize=chunk_size, usecols=['Department', 'Object Begin Date']):
        yield chunk

def preprocess(chunks):
    for chunk in chunks:
        chunk['Object Begin Date'] = pd.to_numeric(chunk['Object Begin Date'], errors='coerce')
        chunk = chunk.dropna(subset=['Department', 'Object Begin Date'])
        chunk['Age'] = CURRENT_YEAR - chunk['Object Begin Date']
        chunk = chunk[chunk['Age'] >= 0].copy()
        yield chunk

def local_aggregate(chunks):
    for chunk in chunks:
        chunk['Age_sq'] = chunk['Age'] ** 2
        chunk['Year'] = chunk['Object Begin Date']
        stats_chunk = chunk.groupby('Department').agg(
            count=('Age', 'count'),
            sum_age=('Age', 'sum'),
            sum_sq_age=('Age_sq', 'sum')
        )
        hist_chunk = chunk.groupby(['Department', 'Year']).agg(count=('Age', 'count'))
        yield stats_chunk, hist_chunk

def global_aggregate(agg_gen):
    df_stats = None
    df_hist = None
    for stats_chunk, hist_chunk in agg_gen:
        if df_stats is None:
            df_stats, df_hist = stats_chunk, hist_chunk
        else:
            df_stats = df_stats.add(stats_chunk, fill_value=0)
            df_hist = df_hist.add(hist_chunk, fill_value=0)
    return df_stats, df_hist

def calculate_metrics(df_stats):
    df_stats = df_stats[df_stats['count'] >= 2].copy()
    df_stats['mean'] = df_stats['sum_age'] / df_stats['count']
    variance = (df_stats['sum_sq_age'] / df_stats['count']) - (df_stats['mean'] ** 2)
    df_stats['std'] = np.sqrt(variance.clip(lower=0))
    df_stats['ci_lower'] = df_stats['mean'] - 1.96 * (df_stats['std'] / np.sqrt(df_stats['count']))
    df_stats['ci_upper'] = df_stats['mean'] + 1.96 * (df_stats['std'] / np.sqrt(df_stats['count']))
    df_stats['scatter_lower'] = df_stats['mean'] - 1.96 * df_stats['std']
    df_stats['scatter_upper'] = df_stats['mean'] + 1.96 * df_stats['std']
    return df_stats

def save_plot(fig, path):
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def plot_means(metrics_df, output_dir):
    fig, ax = plt.subplots(figsize=(12,6))
    x = range(len(metrics_df.index))
    ax.bar(x, metrics_df['mean'], color='skyblue')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df.index, rotation=45, ha='right')
    ax.set_ylabel('Средний возраст (лет)')
    ax.set_title('Средний возраст по отделам')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    save_plot(fig, os.path.join(output_dir, 'means.png'))

def plot_confidence_intervals(metrics_df, output_dir):
    fig, ax = plt.subplots(figsize=(12,6))
    x = range(len(metrics_df))
    means = metrics_df['mean']
    ci_low = metrics_df['ci_lower']
    ci_high = metrics_df['ci_upper']
    ax.errorbar(x, means, yerr=[means - ci_low, ci_high - means],
                fmt='o', ecolor='black', capsize=8, label='95% ДИ')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df.index, rotation=45, ha='right')
    ax.set_ylabel('Средний возраст (лет)')
    ax.set_title('Доверительные интервалы среднего возраста')
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    save_plot(fig, os.path.join(output_dir, 'confidence_intervals.png'))

def plot_scatter_intervals(metrics_df, output_dir):
    fig, ax = plt.subplots(figsize=(12,6))
    x = range(len(metrics_df))
    for i, (low, high) in enumerate(zip(metrics_df['scatter_lower'], metrics_df['scatter_upper'])):
        ax.plot([i,i], [low,high], color='red', linewidth=2, alpha=0.7)
        ax.plot(i, low, 'v', color='red', markersize=6)
        ax.plot(i, high, '^', color='red', markersize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df.index, rotation=45, ha='right')
    ax.set_ylabel('Возраст (лет)')
    ax.set_title('95% интервалы рассеяния возрастов')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    save_plot(fig, os.path.join(output_dir, 'scatter_intervals.png'))

def plot_time_series(hist, dept_name, output_dir):
    hist = hist.sort_index()
    moving_avg = hist['count'].rolling(window=MOVING_WINDOW, center=True, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(14,6))
    ax.bar(hist.index, hist['count'], width=0.8, alpha=0.5, color='steelblue')
    ax.plot(moving_avg.index, moving_avg.values, color='red', linewidth=3)
    ax.set_xlabel('Год создания')
    ax.set_ylabel('Количество объектов')
    ax.set_title(f'Временной ряд создания объектов в отделе "{dept_name}"')
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    safe_name = dept_name.replace('/', '_').replace('\\', '_')
    save_plot(fig, os.path.join(output_dir, f'timeseries_{safe_name}.png'))

def run_analysis(csv_path, output_dir):
    """Запускает полный анализ и сохраняет графики."""
    logger.info(f"Начат анализ файла {csv_path}")
    os.makedirs(output_dir, exist_ok=True)
    raw_chunks = chunk_reader(csv_path)
    prep_chunks = preprocess(raw_chunks)
    local_gen = local_aggregate(prep_chunks)
    df_stats, df_hist = global_aggregate(local_gen)
    if df_stats is None or df_stats.empty:
        logger.error("Нет данных для анализа.")
        return
    metrics = calculate_metrics(df_stats)

    plot_means(metrics, output_dir)
    plot_confidence_intervals(metrics, output_dir)
    plot_scatter_intervals(metrics, output_dir)

    max_std_dept = metrics['std'].idxmax()
    logger.info(f"Отдел с максимальным разбросом дат: {max_std_dept}, std = {metrics.loc[max_std_dept, 'std']:.2f} лет")
    hist_dept = df_hist.xs(max_std_dept, level='Department').copy()
    plot_time_series(hist_dept, max_std_dept, output_dir)

    logger.info(f"Графики сохранены в {output_dir}")