"""
Entrenamiento y búsqueda de hiperparámetros para un modelo Ridge
mediante validación cruzada por trayectorias.

Para cada combinación del parámetro de regularización (alpha) y
del número de características seleccionadas (k), el modelo se
entrena utilizando los rankings de importancia precomputados para
cada fold, evitando fuga de información entre entrenamiento y
validación.

Cada configuración se evalúa mediante K-Fold por trayectoria,
retornando el promedio de RMSE y R² sobre todos los folds.
"""


from itertools import product
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import KFold

import pandas as pd
import numpy as np

from utils import precompute_pca


def train_ridge(df_features: pd.DataFrame,
                alpha_param: list[float],
                top_feats: list[int],
                fold_rankings: dict[int, pd.DataFrame]
                )-> list[dict]:
    
    """
    Búsqueda de hiperparámetros para un modelo Ridge Regression.

    Evalúa distintas combinaciones de alpha y cantidad de
    características utilizando validación cruzada por trayectorias
    y rankings de variables precomputados.

    Retorna una lista con las métricas promedio obtenidas para
    cada configuración.
    """

    results = []

    traj_ids = df_features["traj_id"].unique()

    # Se utiliza el mismo número de folds empleado durante el cálculo
    # de los rankings para asegurar que cada fold utilice su ranking
    # correspondiente.

    n_splits = len(fold_rankings.keys())

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Se evalúan todas las combinaciones de hiperparámetros
    # especificadas por grid search.

    for alpha, k in product(
        alpha_param,
        top_feats
    ):

        fold_r2 = []
        fold_rmse = []

        # Cada fold utiliza un conjunto distinto de trayectorias para
        # validación, mientras el resto se emplea para entrenar el modelo.

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(traj_ids)):

            train_trajs = traj_ids[train_idx]
            val_trajs = traj_ids[val_idx]

            train_df = df_features[df_features["traj_id"].isin(train_trajs)]
            val_df = df_features[df_features["traj_id"].isin(val_trajs)]


            
            # Ranking precomputado para cada fold
            selected_features = (
                fold_rankings[fold_idx]
                .head(k)["feature"]
                .tolist()
            )
            
            X_train = train_df[selected_features].values
            y_train = train_df["RUL"].values

            X_val = val_df[selected_features].values
            y_val = val_df["RUL"].values
        
            # Estandarización utilizando únicamente las estadísticas
            # del conjunto de entrenamiento para evitar fuga de
            # información hacia validación.

            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_val = scaler.transform(X_val)

            # Entrenamiento del modelo Ridge con el valor actual del
            # parámetro de regularización.

            ridge = Ridge(alpha=alpha)
            ridge.fit(X_train, y_train)

            y_pred = ridge.predict(X_val)

            # Evaluación del modelo sobre el conjunto de validación
            # correspondiente al fold actual.

            fold_rmse.append(np.sqrt(mean_squared_error(y_val, y_pred)))
            fold_r2.append(r2_score(y_val, y_pred))

        # Se promedian las métricas obtenidas en todos los folds para
        # estimar el desempeño general de la configuración evaluada.

        avg_rmse = np.mean(fold_rmse)
        avg_r2 = np.mean(fold_r2)

        # Se almacena el resumen de la configuración para facilitar
        # la comparación entre hiperparámetros.

        results.append({
            "alpha": alpha,
            "k": k,
            "avg_rmse": avg_rmse,
            "avg_r2": avg_r2,
        })

    return results