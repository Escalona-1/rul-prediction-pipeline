"""
Entrenamiento y búsqueda de hiperparámetros para un modelo
XGBoost Regressor mediante validación cruzada por trayectorias.

Cada combinación de hiperparámetros se evalúa utilizando los
rankings de características precomputados para cada fold,
evitando fuga de información entre entrenamiento y validación.

La evaluación de las distintas configuraciones se paraleliza
mediante Joblib para reducir el tiempo total de búsqueda.
"""

from itertools import product

import numpy as np
import pandas as pd

from joblib import Parallel, delayed
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb



def _evaluate_combination(
    n_estimators,
    max_depth,
    lr,
    subsample,
    colsample_bytree,

    k,
    fold_data,
    fold_rankings,
):
    
    """
    Evalúa una combinación de hiperparámetros de XGBoost mediante
    validación cruzada por trayectorias.

    Para cada fold selecciona las k variables más importantes,
    entrena un modelo XGBoost y calcula RMSE y R² sobre el
    conjunto de validación.

    Retorna el promedio de ambas métricas junto con la
    configuración evaluada.
    """

    fold_rmse = []
    fold_r2 = []

    # Cada trayectoria actúa exactamente una vez como conjunto
    # de validación mientras el resto se utiliza para entrenar
    # el modelo.

    for fold_idx, (train_df, val_df) in enumerate(fold_data):


        # Selección de las k características más relevantes
        # utilizando el ranking correspondiente al fold actual.

        selected_features = (
            fold_rankings[fold_idx]
            .head(k)["feature"]
            .tolist()
        )

        X_train = train_df[selected_features].to_numpy()
        y_train = train_df["RUL"].to_numpy()

        X_val = val_df[selected_features].to_numpy()
        y_val = val_df["RUL"].to_numpy()

        # Estandarización utilizando únicamente las estadísticas
        # del conjunto de entrenamiento para evitar fuga de
        # información.

        scaler = StandardScaler()

        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)

        # Entrenamiento del modelo XGBoost utilizando la
        # configuración actual de hiperparámetros.

        model = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=n_estimators,
            learning_rate=lr,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=42,
            n_jobs=1
        )

        model.fit(X_train, y_train)

        pred = model.predict(X_val)

        # Evaluación del modelo sobre el conjunto de validación
        # correspondiente al fold actual.

        fold_rmse.append(np.sqrt(mean_squared_error(y_val, pred)))
        fold_r2.append(r2_score(y_val, pred))

    # Se retorna el promedio de las métricas obtenido sobre
    # todos los folds para esta configuración.

    return {

        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": lr,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,


        "top_features": k,
        "avg_rmse": np.mean(fold_rmse),
        "avg_r2": np.mean(fold_r2),
    }


def train_xgb(
    df_features,

    n_estimators_param,
    max_depth_param,
    learning_rate_param,
    subsample_param,
    colsample_bytree_param,

    top_feats,
    fold_rankings,
    n_jobs=-1,
):

    """
    Búsqueda de hiperparámetros para un modelo XGBoost Regressor.

    Genera todas las combinaciones de hiperparámetros,
    distribuye su evaluación entre múltiples procesos y
    retorna un DataFrame con el desempeño promedio de cada
    configuración.
    """

    traj_ids = df_features["traj_id"].unique()

    kf = KFold(
        n_splits=len(fold_rankings),
        shuffle=True,
        random_state=42,
    )

    # Se precomputan los conjuntos de entrenamiento y
    # validación de cada fold para evitar reconstruirlos
    # durante la evaluación de cada configuración.

    fold_data = []

    # Cada fold contiene las trayectorias que formarán los
    # conjuntos de entrenamiento y validación.

    for train_idx, val_idx in kf.split(traj_ids):

        train_trajs = traj_ids[train_idx]
        val_trajs = traj_ids[val_idx]

        train_df = df_features[
            df_features["traj_id"].isin(train_trajs)
        ]

        val_df = df_features[
            df_features["traj_id"].isin(val_trajs)
        ]

        fold_data.append((train_df, val_df))

    # Se genera la grilla completa de combinaciones de
    # hiperparámetros a evaluar.

    params = list(product(
        n_estimators_param,
        max_depth_param,
        learning_rate_param,
        subsample_param,
        colsample_bytree_param,
        top_feats,
    ))

    # Las distintas configuraciones son independientes entre
    # sí, por lo que pueden evaluarse en paralelo mediante
    # Joblib para reducir el tiempo de búsqueda.
    #
    # Cada proceso utiliza un único hilo de XGBoost
    # (n_jobs=1) para evitar sobreasignación de CPU.

    results = Parallel(
        n_jobs=n_jobs,
        backend="loky",
        verbose=10,
    )(
        delayed(_evaluate_combination)(
            
            n_estimators,
            max_depth,
            lr,
            subsample,
            colsample_bytree,
            k,
            fold_data,
            fold_rankings,
        )
        for (
            n_estimators,
            max_depth,
            lr,
            subsample,
            colsample_bytree,
            k,
        ) in params
    )

    # Cada fila del DataFrame corresponde a una combinación de
    # hiperparámetros junto con su desempeño promedio sobre la
    # validación cruzada.

    return pd.DataFrame(results)