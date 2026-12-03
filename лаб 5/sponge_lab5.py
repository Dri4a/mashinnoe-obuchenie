from __future__ import annotations
import re
import sys
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score, adjusted_mutual_info_score
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "sponge_data"
RESULTS = ROOT / "results"
DATA_URL = "https://archive.ics.uci.edu/static/public/97/sponge.zip"
RANDOM_STATE = 42


def ensure_data() -> None:
    data_file = DATA_DIR / "sponge.data"
    info_file = DATA_DIR / "sponge.info"
    if data_file.exists() and info_file.exists():
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive = ROOT / "sponge.zip"
    print("Скачиваю официальный архив UCI Sponge...")
    urlretrieve(DATA_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(DATA_DIR)


def read_reference_classes(info_path: Path) -> dict[str, int]:
    """Достаёт справочные классы из sponge.info только для внешней оценки."""
    text = info_path.read_text(encoding="latin-1")
    result: dict[str, int] = {}
    pattern = r"-- Class (\d+):[\s\S]*?- Objects \(\d+ sponges\):(?P<body>[\s\S]*?)(?=-- Class \d+:|\Z)"
    for match in re.finditer(pattern, text):
        class_id = int(match.group(1))
        body = match.group("body")
        for name in re.findall(r"[A-Z][A-Z0-9_.-]*", body):
            result[name.rstrip(".")] = class_id
    return result


def make_preprocessor(X: pd.DataFrame):
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", MinMaxScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    prep = ColumnTransformer([
        ("num", numeric, numeric_cols),
        ("cat", categorical, categorical_cols),
    ], remainder="drop", verbose_feature_names_out=False)
    return prep, numeric_cols, categorical_cols


def valid_scores(X: np.ndarray, labels: np.ndarray, y_true: np.ndarray) -> dict:
    labels = np.asarray(labels)
    non_noise = labels != -1
    found = np.unique(labels[non_noise])
    if len(found) < 2 or non_noise.sum() <= len(found):
        sil = np.nan
    else:
        sil = float(silhouette_score(X[non_noise], labels[non_noise], metric="euclidean"))
    return {
        "silhouette": sil,
        "ARI": float(adjusted_rand_score(y_true, labels)),
        "AMI": float(adjusted_mutual_info_score(y_true, labels)),
        "clusters": int(len(found)),
        "noise_fraction": float((~non_noise).mean()),
    }


def main() -> None:
    ensure_data()
    RESULTS.mkdir(exist_ok=True)
    raw = pd.read_csv(DATA_DIR / "sponge.data", header=None, na_values=["?"], skipinitialspace=True)
    if raw.shape[1] != 46:
        raise ValueError(f"Ожидалось 46 полей (имя объекта + 45 признаков), получено {raw.shape[1]}.")
    names = raw.iloc[:, 0].astype(str).str.strip()
    X = raw.iloc[:, 1:].copy()
    X.columns = [f"признак_{i:02d}" for i in range(1, X.shape[1] + 1)]
    
    for col in X.columns:
        converted = pd.to_numeric(X[col], errors="coerce")
        non_missing = X[col].notna().sum()
        if non_missing and converted.notna().sum() == non_missing:
            X[col] = converted
        else:
            X[col] = X[col].astype("object")
    X = X.replace("?", np.nan)

    class_map = read_reference_classes(DATA_DIR / "sponge.info")
    y_series = names.map(class_map)
    if y_series.isna().any():
        absent = names[y_series.isna()].tolist()
        raise ValueError("Не найдены справочные классы для объектов: " + ", ".join(absent))
    y_true = y_series.to_numpy(dtype=int)

    preprocessor, numeric_cols, categorical_cols = make_preprocessor(X)
    X_scaled = preprocessor.fit_transform(X).astype(float)
    
    print(f"Объектов: {len(X)}; исходных признаков: {X.shape[1]}; после кодирования: {X_scaled.shape[1]}")
    print(f"Числовые признаки: {len(numeric_cols)}; категориальные/булевы: {len(categorical_cols)}")
    print(f"Пропуски до обработки: {int(raw.isna().sum().sum())}; справочных классов: {len(np.unique(y_true))}")

    all_rows: list[dict] = []
    
    # 1. K-Means
    for k in range(2, 13):
        model = KMeans(n_clusters=k, n_init=30, random_state=RANDOM_STATE)
        labels = model.fit_predict(X_scaled)
        all_rows.append({"algorithm": "K-Means", "parameters": f"k={k}", **valid_scores(X_scaled, labels, y_true)})

    # 2. Agglomerative
    for linkage in ("average", "complete", "ward"):
        for k in range(2, 13):
            model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
            labels = model.fit_predict(X_scaled)
            all_rows.append({"algorithm": "Agglomerative", "parameters": f"k={k}, linkage={linkage}", **valid_scores(X_scaled, labels, y_true)})

    # 3. DBSCAN
    for min_samples in (3, 5, 8):
        nn = NearestNeighbors(n_neighbors=min_samples).fit(X_scaled)
        distances, _ = nn.kneighbors(X_scaled)
        kth = distances[:, -1]
        eps_values = np.unique(np.quantile(kth, np.linspace(0.15, 0.95, 17)))
        for eps in eps_values:
            model = DBSCAN(eps=float(eps), min_samples=min_samples)
            labels = model.fit_predict(X_scaled)
            all_rows.append({"algorithm": "DBSCAN", "parameters": f"eps={eps:.3f}, min_samples={min_samples}", **valid_scores(X_scaled, labels, y_true)})

    runs = pd.DataFrame(all_rows)
    runs.to_csv(RESULTS / "all_experiments.csv", index=False, encoding="utf-8-sig")
    
    eligible = runs.dropna(subset=["silhouette"]).copy()
    eligible = eligible[(eligible["clusters"] >= 2) & (eligible["clusters"] <= 12) & (eligible["noise_fraction"] <= 0.40)]
    if eligible.empty:
        raise RuntimeError("Не удалось получить ни одного допустимого разбиения для silhouette.")
    
    eligible["silhouette"] = pd.to_numeric(eligible["silhouette"])
    eligible = eligible.sort_values(["algorithm", "silhouette", "noise_fraction"], ascending=[True, False, True])
    best_by_algo = eligible.groupby("algorithm", as_index=False).first()
    best_by_algo.to_csv(RESULTS / "best_by_algorithm.csv", index=False, encoding="utf-8-sig")
    
    overall = best_by_algo.sort_values(["silhouette", "noise_fraction"], ascending=[False, True]).iloc[0]
    best_alg = str(overall["algorithm"])
    best_params = str(overall["parameters"])
    best_run = eligible[(eligible.algorithm == best_alg) & (eligible.parameters == best_params)].iloc[0]

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    best_model_labels = None
    params = dict(re.findall(r"(\w+)=([\w.]+)", best_params))
    
    if best_alg == "K-Means":
        best_model_labels = KMeans(n_clusters=int(params["k"]), n_init=30, random_state=RANDOM_STATE).fit_predict(X_scaled)
    elif best_alg == "Agglomerative":
        best_model_labels = AgglomerativeClustering(n_clusters=int(params["k"]), linkage=params["linkage"]).fit_predict(X_scaled)
    else:
        best_model_labels = DBSCAN(eps=float(params["eps"]), min_samples=int(params["min_samples"])).fit_predict(X_scaled)

    # График сравнения
    order = best_by_algo.sort_values("AMI", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    palette = ["#2864a5", "#29a37a", "#e19a2d"] # 3 цвета для 3 алгоритмов
    axes[0].bar(order.algorithm, order.silhouette, color=palette[:len(order)])
    axes[0].set_title("Внутренняя оценка: silhouette")
    axes[0].set_ylabel("Чем выше, тем компактнее и дальше кластеры")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", alpha=.25)
    axes[1].bar(order.algorithm, order.AMI, color=palette[:len(order)])
    axes[1].set_title("Сходство со справочными классами: AMI")
    axes[1].set_ylabel("От 0 (случайное) до 1 (полное совпадение)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", alpha=.25)
    fig.suptitle("Sponge: лучшие настройки трёх алгоритмов", fontsize=15)
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # График PCA
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    sc1 = axes[0].scatter(coords[:, 0], coords[:, 1], c=y_true, cmap="tab20", s=45, edgecolor="white", linewidth=.35)
    axes[0].set_title("Справочные классы (12 групп)")
    axes[1].scatter(coords[:, 0], coords[:, 1], c=best_model_labels, cmap="tab20", s=45, edgecolor="white", linewidth=.35)
    axes[1].set_title(f"{best_alg}: {best_params}")
    for ax in axes:
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% дисперсии)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% дисперсии)")
        ax.grid(alpha=.15)
    fig.suptitle("Проекция PCA для иллюстрации кластеров")
    fig.tight_layout()
    fig.savefig(RESULTS / "pca_clusters.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary = pd.DataFrame([{
        "samples": len(X), "original_features": X.shape[1], "encoded_features": X_scaled.shape[1],
        "missing_cells": int(raw.isna().sum().sum()), "numeric_features": len(numeric_cols),
        "categorical_features": len(categorical_cols), "reference_classes": len(np.unique(y_true)),
        "selected_algorithm": best_alg, "selected_parameters": best_params,
        "silhouette": float(best_run.silhouette), "ARI": float(best_run.ARI), "AMI": float(best_run.AMI),
        "clusters": int(best_run.clusters), "noise_fraction": float(best_run.noise_fraction),
        "pca_variance_2d": float(pca.explained_variance_ratio_[:2].sum())
    }])
    summary.to_csv(RESULTS / "summary.csv", index=False, encoding="utf-8-sig")
    
    print("\nЛучшие настройки по алгоритмам (silhouette):")
    print(best_by_algo[["algorithm", "parameters", "silhouette", "ARI", "AMI", "clusters", "noise_fraction"]].to_string(index=False))
    print(f"\nРезультаты сохранены: {RESULTS}")
    print(f"Выбранный по silhouette алгоритм для подробной иллюстрации: {best_alg}, {best_params}")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        raise