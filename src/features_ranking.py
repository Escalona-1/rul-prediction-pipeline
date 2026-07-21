"""
Métodos de ranking de características para predicción de Remaining Useful Life (RUL).

Se implementan dos estrategias de selección de variables:

- PLS-VIP (Variable Importance in Projection), orientada a modelos
  lineales y basada en la contribución de cada variable a las
  componentes latentes.

- XGBoost Gain, basada en la reducción promedio de la función de
  pérdida producida por cada variable durante la construcción de
  los árboles.

Ambos rankings se utilizan posteriormente para seleccionar las
k características más relevantes durante el entrenamiento de los
modelos predictivos.
"""

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.model_selection import KFold

from collections import defaultdict


def compute_vip(pls: PLSRegression, X: np.ndarray) -> np.ndarray:
    
    """
    Calcula el índice Variable Importance in Projection (VIP)
    para un modelo PLS previamente ajustado.

    El VIP resume la contribución de cada variable a las
    componentes latentes ponderada por la cantidad de varianza
    explicada. De manera convencional, variables con VIP > 1
    suelen considerarse relevantes para el modelo.
    """

    T = pls.x_scores_
    W = pls.x_weights_
    Q = pls.y_loadings_.reshape(-1)

    p, h = W.shape
    vip = np.zeros(p)

    # Varianza explicada por cada componente latente.
    s = np.array([
        np.sum(T[:, i] ** 2) * (Q[i] ** 2)
        for i in range(h)
    ])

    total_s = np.sum(s)

    # Cálculo del índice VIP para cada característica.
    for j in range(p):
        vip[j] = np.sqrt(p * np.sum((W[j, :] ** 2) * s) / total_s)

    return vip


def pls_rank(df: pd.DataFrame, 
                   features: list[str],
                   rul_col: str = "RUL", 
                   traj_col: str = "traj_id",
                   max_components: int = 20,
                   ) -> pd.DataFrame:
    
    """
    Genera un ranking de características utilizando PLS-VIP.

    Primero se determina el número óptimo de componentes PLS
    mediante el mínimo RMSE de entrenamiento. Posteriormente
    se calcula el VIP de cada variable y se construye un
    ranking ordenado de mayor a menor importancia.

    Retorna un DataFrame con el promedio y desviación estándar
    del VIP para cada característica.
    """

    feature_names = np.array(features)
    vip_matrix = []
 
    X = df[features].values
    y = df[rul_col].values


    # PLS es sensible a la escala de las variables, por lo que
    # todas las características se estandarizan previamente.

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # selección del número óptimo de componentes por mínimo RMSE de entrenamiento
    best_rmse = np.inf
    best_n = 1
    max_n = min(max_components, X_scaled.shape[1], len(y) - 1)

    for n in range(1, max_n + 1):

        pls = PLSRegression(n_components=n)
        pls.fit(X_scaled, y)

        pred = pls.predict(X_scaled).ravel()
        
        rmse = np.sqrt(np.mean((pred - y) ** 2))

        if rmse < best_rmse:
            best_rmse = rmse
            best_n = n

    # modelo final con número óptimo de componentes
    pls = PLSRegression(n_components=best_n)
    pls.fit(X_scaled, y)

    vip = compute_vip(pls, X_scaled)
    vip_matrix.append(vip)
 
    vip_matrix = np.array(vip_matrix)
    mean_vip = vip_matrix.mean(axis=0)
    std_vip = vip_matrix.std(axis=0)

    # Ajuste del modelo definitivo utilizando el número óptimo
    # de componentes y cálculo del VIP correspondiente.
 
    result = pd.DataFrame({
        "feature":  feature_names,
        "mean_vip": mean_vip,
        "std_vip":  std_vip,
    }).sort_values("mean_vip", ascending=False).reset_index(drop=True)
 
    return result
 
def xgb_rank(
    df: pd.DataFrame,
    features: list[str],
    rul_col: str = "RUL",
    xgb_params: dict | None = None,
) -> pd.DataFrame:

    """
    Genera un ranking de características utilizando la métrica
    Gain de XGBoost.

    La importancia de cada variable corresponde a la reducción
    promedio de la función de pérdida producida cuando dicha
    variable es utilizada para dividir un nodo del árbol.

    Retorna un DataFrame ordenado por importancia descendente.
    """

    # Parámetros por defecto utilizados para construir el modelo
    # de referencia empleado en el cálculo de importancias.

    if xgb_params is None:
        xgb_params = {
            "objective": "reg:squarederror",
            "n_estimators": 300,
            "max_depth": 6,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": 42,
            "n_jobs": -1,
        }

    X = df[features].to_numpy()
    y = df[rul_col].to_numpy()

    model = XGBRegressor(**xgb_params)
    model.fit(X, y)

    booster = model.get_booster()


    # Recupera la importancia tipo "gain", es decir, la reducción
    # promedio de la función objetivo atribuida a cada variable.

    gain = booster.get_score(importance_type="gain")

    importance = np.array([
        gain.get(f"f{i}", 0.0)
        for i in range(len(features))
    ])

    # Construcción del ranking ordenado de mayor a menor
    # importancia.

    result = (
        pd.DataFrame({
            "feature": features,
            "mean_gain": importance,
            "std_gain": np.zeros(len(features)),
        })
        .sort_values("mean_gain", ascending=False)
        .reset_index(drop=True)
    )

    return result
