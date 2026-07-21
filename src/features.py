"""
Ingeniería de features para estimación de RUL.

Calcula estadísticos de ventana deslizante (mean, std, median, min, max)
sobre múltiples tamaños de ventana, por trayectoria de forma independiente.

Adaptado de metodología de memoria de título (Arauco, 2024).
CMAPSS usa ciclos enteros en lugar de ventanas temporales.
"""

import numpy as np
import pandas as pd


# Tamaños de ventana en ciclos
DEFAULT_WINDOWS = [5, 15, 30, 60, 120]

# Estadísticos a calcular por variable y ventana
STATS = {
    "mean":   lambda x, w: x.rolling(w, min_periods=1).mean(),
    "std": lambda x, w: x.rolling(w, min_periods=1).std(ddof=0),
    "median": lambda x, w: x.rolling(w, min_periods=1).median(),
    "min":    lambda x, w: x.rolling(w, min_periods=1).min(),
    "max":    lambda x, w: x.rolling(w, min_periods=1).max(),
    "slope": lambda x, w: (
    x.rolling(w, min_periods=1).apply(
            lambda s: 0.0 if len(s) < 2
            else np.polyfit(np.arange(len(s)), s, 1)[0],
            raw=True
        )
    )
}


def compute_rolling_features(df: pd.DataFrame, features: list[str],
                              windows: list[int] = DEFAULT_WINDOWS,
                              traj_col: str = "traj_id") -> pd.DataFrame:
    """
    Calcula estadísticos de ventana deslizante para cada variable y ventana.

    Las ventanas se calculan de forma independiente por trayectoria para
    evitar que el final de una trayectoria contamine el inicio de la siguiente.
    min_periods=1 permite que ventanas iniciales se comporten como acumulativas,
    igual que en la implementación original de la memoria.

    Retorna un DataFrame con las columnas originales más las features generadas.
    Nombre de columna: {stat}_{feature}_w{window}  (ej: mean_T50_w10)

    Parámetros
    ----------
    df       : DataFrame con columnas de sensores y traj_col.
    features : lista de sensores sobre los que calcular features.
    windows  : lista de tamaños de ventana en ciclos.
    traj_col : nombre de la columna identificadora de trayectoria.
    """
    new_cols = {}

    for feat in features:
        grouped = df.groupby(traj_col)[feat]

        for w in windows:
            for stat_name, stat_fn in STATS.items():
                col_name = f"{stat_name}_{feat}_w{w}"
                new_cols[col_name] = grouped.transform(
                    lambda x, w=w, fn=stat_fn: fn(x, w)
                )

    # concatenar todo de una vez para evitar fragmentación del DataFrame
    return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)


def get_feature_names(features: list[str],
                      windows: list[int] = DEFAULT_WINDOWS) -> list[str]:
    """
    Retorna la lista de nombres de features generadas por compute_rolling_features,
    sin necesidad de correr el cálculo. Útil para referenciar columnas downstream.
    """
    return [
        f"{stat}_{feat}_w{w}"
        for feat in features
        for w in windows
        for stat in STATS
    ]