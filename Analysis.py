import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Generator

CURRENT_YEAR = 2026
CHUNK_SIZE = 10000
MOVING_WINDOW = 5

def chunk_reader(file_path: str, chunk_size: int = 10000) -> Generator[pd.DataFrame, None, None]:
    cols = ['Department', 'Object Begin Date']
    for chunk in pd.read_csv(file_path, chunksize=chunk_size, usecols=cols):
        yield chunk

def preprocess(chunks: Generator[pd.DataFrame, None, None]) -> Generator[pd.DataFrame, None, None]:
    for chunk in chunks:
        chunk['Object Begin Date'] = pd.to_numeric(chunk['Object Begin Date'], errors='coerce')
        chunk = chunk.dropna(subset=['Department', 'Object Begin Date'])
        chunk['Age'] = CURRENT_YEAR - chunk['Object Begin Date']
        chunk = chunk[chunk['Age'] >= 0].copy()
        yield chunk

def local_aggregate(chunks: Generator[pd.DataFrame, None, None]) -> Generator[tuple[pd.DataFrame, pd.DataFrame], None, None]:
    for chunk in chunks:
        chunk['Age_sq'] = chunk['Age'] ** 2
        chunk['Year'] = chunk['Object Begin Date']
        stats_chunk = chunk.groupby('Department').agg(
            count=('Age', 'count'),
            sum_age=('Age', 'sum'),
            sum_sq_age=('Age_sq', 'sum')
        )
        hist_chunk = chunk.groupby(['Department', 'Year']).agg(
            count=('Age', 'count')
        )
        yield stats_chunk, hist_chunk

def global_aggregate(agg_gen: Generator[tuple[pd.DataFrame, pd.DataFrame], None, None]) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_stats = None
    df_hist = None
    for stats_chunk, hist_chunk in agg_gen:
        if df_stats is None:
            df_stats = stats_chunk
            df_hist = hist_chunk
        else:
            df_stats = df_stats.add(stats_chunk, fill_value=0)
            df_hist = df_hist.add(hist_chunk, fill_value=0)
    return df_stats, df_hist

def calculate_metrics(df_stats: pd.DataFrame) -> pd.DataFrame:
    df_stats = df_stats[df_stats['count'] >= 2].copy()
    df_stats['mean'] = df_stats['sum_age'] / df_stats['count']
    variance = (df_stats['sum_sq_age'] / df_stats['count']) - (df_stats['mean'] ** 2)
    df_stats['std'] = np.sqrt(variance.clip(lower=0))
    df_stats['ci_lower'] = df_stats['mean'] - 1.96 * (df_stats['std'] / np.sqrt(df_stats['count']))
    df_stats['ci_upper'] = df_stats['mean'] + 1.96 * (df_stats['std'] / np.sqrt(df_stats['count']))
    df_stats['scatter_lower'] = df_stats['mean'] - 1.96 * df_stats['std']
    df_stats['scatter_upper'] = df_stats['mean'] + 1.96 * df_stats['std']
    return df_stats

def plot_means(metrics_df: pd.DataFrame):
    plt.figure(figsize=(12, 6))
    plt.bar(metrics_df.index, metrics_df['mean'], color='skyblue')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Средний возраст (лет)')
    plt.title('Средний возраст по отделам')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()

def plot_confidence_intervals(metrics_df: pd.DataFrame):
    depts = metrics_df.index
    means = metrics_df['mean'].values
    ci_low = metrics_df['ci_lower'].values
    ci_high = metrics_df['ci_upper'].values
    x = range(len(depts))
    plt.figure(figsize=(12, 6))
    plt.errorbar(x, means, yerr=[means - ci_low, ci_high - means],
                 fmt='o', ecolor='black', capsize=8, capthick=2, elinewidth=2,
                 label='95% доверительный интервал среднего')
    plt.xticks(x, depts, rotation=45, ha='right')
    plt.ylabel('Средний возраст (лет)')
    plt.title('Доверительные интервалы среднего возраста по отделам')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()

def plot_scatter_intervals(metrics_df: pd.DataFrame):
    depts = metrics_df.index
    sc_low = metrics_df['scatter_lower'].values
    sc_high = metrics_df['scatter_upper'].values
    x = range(len(depts))
    plt.figure(figsize=(12, 6))
    for i, (low, high) in enumerate(zip(sc_low, sc_high)):
        plt.plot([i, i], [low, high], color='red', linewidth=2, alpha=0.7)
        plt.plot(i, low, 'v', color='red', markersize=6)
        plt.plot(i, high, '^', color='red', markersize=6)
    plt.xticks(x, depts, rotation=45, ha='right')
    plt.ylabel('Возраст (лет)')
    plt.title('95% интервалы рассеяния возрастов по отделам')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()

def plot_time_series(hist: pd.DataFrame, dept_name: str):
    hist = hist.sort_index()
    moving_avg = hist['count'].rolling(window=MOVING_WINDOW, center=True, min_periods=1).mean()
    plt.figure(figsize=(14, 6))
    plt.bar(hist.index, hist['count'], width=0.8, alpha=0.5, color='steelblue')
    plt.plot(moving_avg.index, moving_avg.values, color='red', linewidth=3)
    plt.xlabel('Год создания')
    plt.ylabel('Количество объектов')
    plt.title(f'Временной ряд создания объектов в отделе "{dept_name}"')
    plt.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()

raw_chunks = chunk_reader("MetObjects.csv", CHUNK_SIZE)
prep_chunks = preprocess(raw_chunks)
local_gen = local_aggregate(prep_chunks)
df_stats, df_hist = global_aggregate(local_gen)

if df_stats is None or df_stats.empty:
    print("Нет данных для анализа.")
else:
    metrics = calculate_metrics(df_stats)

    plot_means(metrics)
    plot_confidence_intervals(metrics)
    plot_scatter_intervals(metrics)

    max_std_dept = metrics['std'].idxmax()
    max_std_value = metrics.loc[max_std_dept, 'std']
    print(f"Отдел с максимальным разбросом дат: {max_std_dept}, std = {max_std_value:.2f} лет")

    hist_dept = df_hist.xs(max_std_dept, level='Department').copy()
    plot_time_series(hist_dept, max_std_dept)

    plt.show()