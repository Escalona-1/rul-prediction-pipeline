"""
Diagnóstico de identificabilidad de RUL.

Métricas de screening previo al modelado para evaluar si un dataset
tiene suficiente estructura inter-trayectoria para predecir RUL.

Referencia: adaptado de metodología de memoria de título (Arauco, 2024).
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LinearRegression
from dtaidistance import dtw



# Métricas por variable

def monotonicity(series: np.ndarray) -> float:

    """
    Fracción de cambios consecutivos en la dirección dominante.
    Retorna valor en [0.5, 1.0]. Mayor valor implica más monotonicidad.
    """

    diffs = np.diff(series)
    n = len(diffs)

    if n == 0:
        return np.nan
    
    return max(np.sum(diffs > 0), np.sum(diffs < 0)) / n


def spearman_with_rul(df: pd.DataFrame, feature: str, rul_col: str) -> float:
    """Correlación de Spearman entre una variable y el RUL en todos los timesteps."""
    corr, _ = spearmanr(df[feature], df[rul_col])
    return float(corr)


def kendall_with_rul(df: pd.DataFrame, feature: str, rul_col: str) -> float:
    """Tau de Kendall entre una variable y el RUL en todos los timesteps."""
    tau, _ = kendalltau(df[feature], df[rul_col])
    return float(tau)


def mean_monotonicity(df: pd.DataFrame, feature: str, traj_col: str) -> float:

    """Monotonicidad promedio de una variable a través de las trayectorias."""
    vals = []

    for _, traj in df.groupby(traj_col):
        series = traj[feature].values

        if len(series) >= 2:
            vals.append(monotonicity(series))

    return float(np.nanmean(vals))


def rank_consistency(df: pd.DataFrame, feature: str,
                     rul_col: str, traj_col: str) -> float:
    
    """
    Tau de Kendall entre la media por trayectoria de la variable
    y la media por trayectoria del RUL.
    Mide si las trayectorias con mayor valor promedio de la variable
    también tienen mayor RUL promedio (o consistentemente menor).
    """

    feat_means = df.groupby(traj_col)[feature].mean()
    rul_means  = df.groupby(traj_col)[rul_col].mean()

    common = feat_means.index.intersection(rul_means.index)

    if len(common) < 3:
        return np.nan
    
    tau, _ = kendalltau(feat_means.loc[common], rul_means.loc[common])

    return float(tau)


def slope_variance(df: pd.DataFrame, feature: str, rul_col: str, traj_col: str, min_len: int = 10) -> float:
    """
    Varianza de las pendientes lineales por trayectoria (variable ~ RUL).
    Baja varianza → trayectorias con comportamiento consistente.
    Alta varianza → la relación variable-RUL es inconsistente entre trayectorias.
    """
    slopes = []
    for _, traj in df.groupby(traj_col):

        if len(traj) < min_len:
            continue

        X = traj[[feature]].values
        y = traj[rul_col].values

        coef = LinearRegression().fit(X, y).coef_[0]
        slopes.append(coef)

    if len(slopes) < 2:
        return np.nan
    
    return float(np.var(slopes))

# Dispersión DTW (similitud de forma entre trayectorias)

def dtw_dispersion(df: pd.DataFrame, feature: str, traj_col: str, min_len: int = 5) -> tuple[float, float]:
    
    """
    Media y desviación estándar de las distancias DTW entre pares de
    trayectorias normalizadas.
    Media baja  → trayectorias comparten una forma de degradación común.
    Media alta  → trayectorias heterogéneas.
    """
    series = []
    for _, traj in df.groupby(traj_col):
        s = traj[feature].values

        if len(s) < min_len:
            continue

        # normalización de la serie
        s = (s - np.mean(s)) / (np.std(s) + 1e-8)
        series.append(s)

    if len(series) < 2:
        return np.nan, np.nan

    # calcular distancias entre todos los pares de trayectorias
    dists = [
        dtw.distance(series[i], series[j])
        for i in range(len(series))
        for j in range(i + 1, len(series))
    ]

    dists = np.array(dists)

    return float(dists.mean()), float(dists.std())


# KNN-Var

def knn_rul_variance(df: pd.DataFrame, features: list[str], rul_col: str, k: int = 10) -> float:

    """
    Varianza promedio del RUL dentro de los k vecinos más cercanos
    en el espacio de features.
    Valor alto → vectores de features similares corresponden a RUL muy distintos,
                 es decir, las features no identifican unívocamente el estado de degradación.
    Valor bajo → el espacio de features es predictivo del RUL.
    """

    X = df[features].values
    y = df[rul_col].values

    if len(X) < k + 2:
        return np.nan
    
    # varianza local de RUL usando vecinos cercanos en el espacio de features
    _, indices = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    local_vars = [np.var(y[idx[1:]]) for idx in indices]

    return float(np.mean(local_vars))

# Diagnóstico principal: combina todas las métricas en un solo DataFrame

def compute_diagnostics(df: pd.DataFrame, features: list[str], rul_col: str = "RUL", traj_col: str = "traj_id", knn_k: int = 10) -> pd.DataFrame:
    
    """
    Ejecuta todos los diagnósticos previos al modelado para un dataset.

    Retorna un DataFrame indexado por variable con columnas:
        spearman_corr, kendall_tau, monotonic_frac, rank_consistency,
        slope_variance, dtw_mean, dtw_std, knn_rul_var
    Más una fila '__KNN_VAR__' con la métrica multivariada KNN-Var.

    Parámetros
    ----------
    df       : DataFrame con columnas de features, rul_col y traj_col.
    features : lista de nombres de variables a analizar.
    rul_col  : nombre de la columna RUL.
    traj_col : nombre de la columna identificadora de trayectoria.
    knn_k    : número de vecinos para KNN-Var.
    """
    rows = []

    for feat in features:
        dtw_mean, dtw_std = dtw_dispersion(df, feat, traj_col)
        rows.append({
            "feature":          feat,
            "spearman_corr":    spearman_with_rul(df, feat, rul_col),
            "kendall_tau":      kendall_with_rul(df, feat, rul_col),
            "monotonic_frac":   mean_monotonicity(df, feat, traj_col),
            "rank_consistency": rank_consistency(df, feat, rul_col, traj_col),
            "slope_variance":   slope_variance(df, feat, rul_col, traj_col),
            "dtw_mean":         dtw_mean,
            "dtw_std":          dtw_std,
            "knn_rul_var":      np.nan,
        })

    # métrica multivariada en fila separada
    rows.append({
        "feature":          "__KNN_VAR__",
        "spearman_corr":    np.nan,
        "kendall_tau":      np.nan,
        "monotonic_frac":   np.nan,
        "rank_consistency": np.nan,
        "slope_variance":   np.nan,
        "dtw_mean":         np.nan,
        "dtw_std":          np.nan,
        "knn_rul_var":      knn_rul_variance(df, features, rul_col, knn_k),
    })

    return pd.DataFrame(rows).set_index("feature")