"""
Regresión lineal simple con validación leave-one-out (por trayectoria),
corrida para cada valor de cap. Sirve como tercera señal -basada en error
de predicción real- para comparar contra Spearman y KNN-Var normalizado
al momento de elegir el cap.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
import time

from src.cap_sensitivity import compute_rul


def loo_linear_regression(df: pd.DataFrame, features: list[str],
                           rul_col: str = "RUL", traj_col: str = "traj_id"
                           ) -> pd.DataFrame:
    """
    Leave-one-out por trayectoria con regresión lineal multivariada.

    Por cada trayectoria dejada fuera: entrena con el resto, predice
    sobre la trayectoria excluida, y guarda RUL real, RUL predicho y
    el traj_id, fila por fila (no solo el resumen).
    """
    traj_ids = df[traj_col].unique()
    rows = []

    for held_out in traj_ids:
        train = df[df[traj_col] != held_out]
        test = df[df[traj_col] == held_out]

        # escalado: ajustado solo con train, para evitar fuga de información
        scaler = StandardScaler()
        X_train = scaler.fit_transform(train[features].values)
        X_test = scaler.transform(test[features].values)

        y_train = train[rul_col].values
        y_test = test[rul_col].values

        model = LinearRegression().fit(X_train, y_train)
        y_pred = model.predict(X_test)

        for cycle, y_true, y_hat in zip(test["cycle"].values, y_test, y_pred):
            rows.append({
                "traj_id": held_out,
                "cycle": cycle,
                "rul_true": y_true,
                "rul_pred": y_hat,
            })

    return pd.DataFrame(rows)


def run_cap_regression_sweep(df: pd.DataFrame, features: list[str],
                              cap_values: list[int | None],
                              traj_col: str = "traj_id",
                              cycle_col: str = "cycle",
                              verbose: bool = True) -> dict[str, pd.DataFrame]:
    """
    Corre LOO con regresión lineal para cada valor de cap.

    Retorna:
        'per_row'  : predicciones fila por fila (traj_id, cycle, rul_true,
                      rul_pred, cap) -> para inspección detallada
        'summary'  : R2 y MAE agregados por cap
    """
    all_rows = []
    summary_rows = []

    for cap in cap_values:
        t0 = time.time()
        df_cap = df.copy()
        df_cap["RUL"] = compute_rul(df_cap, traj_col, cycle_col, cap=cap)

        preds = loo_linear_regression(df_cap, features, "RUL", traj_col)
        cap_label = cap if cap is not None else -1
        preds["cap"] = cap_label
        all_rows.append(preds)

        r2 = r2_score(preds["rul_true"], preds["rul_pred"])
        mae = mean_absolute_error(preds["rul_true"], preds["rul_pred"])

        summary_rows.append({"cap": cap_label, "r2": r2, "mae": mae})

        if verbose:
            print(f"cap={cap_label}: R2={r2:.4f}  MAE={mae:.2f}  ({time.time()-t0:.1f}s)")

    per_row = pd.concat(all_rows, ignore_index=True)
    summary = pd.DataFrame(summary_rows).sort_values("cap")

    return {"per_row": per_row, "summary": summary}