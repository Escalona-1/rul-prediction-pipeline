"""
Entrenamiento y búsqueda de hiperparámetros para un modelo LSTM
mediante validación cruzada por trayectorias.

Para cada combinación de hiperparámetros se generan secuencias
temporales, se normalizan las variables utilizando únicamente
el conjunto de entrenamiento y se seleccionan las k variables
más importantes según el ranking obtenido previamente.

Cada configuración es evaluada utilizando K-Fold por trayectoria,
almacenando RMSE y R² para cada fold y retornando el promedio
de ambas métricas.
"""


from itertools import product
import gc
import os

import numpy as np
import pandas as pd
import tensorflow as tf

from joblib import Parallel, delayed

from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout

from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers.schedules import ExponentialDecay
from tensorflow.keras import backend as K


"""
Wrapper sobre ExponentialDecay que impone un límite inferior
para la tasa de aprendizaje.

Una vez alcanzado el valor mínimo, el learning rate deja de
decrecer para evitar que el entrenamiento continúe con pasos
demasiado pequeños.
"""

class ExponentialDecayWithMin(
    tf.keras.optimizers.schedules.LearningRateSchedule
):

    def __init__(self, base_schedule, min_lr):
        self.base_schedule = base_schedule
        self.min_lr = min_lr

    def __call__(self, step):
        return tf.maximum(
            self.base_schedule(step),
            self.min_lr,
        )


def train_lstm(
    df_features, 
    lstm_units_param, dropout_param, fully_connected_param,
    seq_len_param, step_param, top_feats, fold_rankings, n_splits,
    initial_lr_param, min_lr_param, decay_rate_param, decay_steps_param,    

):
    
    """
    Búsqueda de hiperparámetros para un modelo LSTM.

    Para cada combinación de:
        - longitud de secuencia,
        - paso entre ventanas,
        - número de características,
        - arquitectura de la red,
        - parámetros del scheduler,

    el modelo se evalúa mediante validación cruzada por
    trayectorias.

    Retorna un DataFrame con el promedio de RMSE y R²
    obtenido para cada configuración.
    """
    
    traj_ids = df_features["traj_id"].unique()

    FEATURES = df_features.drop(columns=['traj_id', 'RUL']).columns.to_list()
    feature_to_idx = {f: i for i, f in enumerate(FEATURES)}

    # Se generan los folds utilizando trayectorias completas 

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    fold_data = []

    for train_idx, val_idx in kf.split(traj_ids):

        train_trajs = traj_ids[train_idx]
        val_trajs = traj_ids[val_idx]

        train_df = df_features[df_features.traj_id.isin(train_trajs)]
        val_df = df_features[df_features.traj_id.isin(val_trajs)]

        fold_data.append((train_df, val_df))

    
    # Diccionario donde se almacenan las métricas obtenidas por cada
    # combinación de hiperparámetros a lo largo de todos los folds.

    results = {}

    # Cada fold actúa exactamente una vez como conjunto de
    # validación mientras el resto de las trayectorias se utilizan
    # para entrenar el modelo.

    for fold_idx, (train_df, val_df) in enumerate(fold_data):

        fold_rmse = []
        fold_r2 = []

        print(f"Fold {fold_idx+1}/{n_splits}")

        for seq_len in seq_len_param:
            for step in step_param:


                X_train_seq = []
                y_train_seq = []

                X_val_seq = []
                y_val_seq = []

                # Construcción de secuencias temporales mediante
                # ventanas deslizantes. El objetivo asociado a cada
                # secuencia corresponde al RUL del último instante
                # contenido en ella.

                for _, group in train_df.groupby("traj_id"):

                    X_raw = group[FEATURES].to_numpy()
                    y_raw = group["RUL"].to_numpy()

                    for start in range(0, len(group) - seq_len + 1, step):

                        end = start + seq_len

                        X_train_seq.append(X_raw[start:end])
                        y_train_seq.append(y_raw[end - 1])

                for _, group in val_df.groupby("traj_id"):

                    X_raw = group[FEATURES].to_numpy()
                    y_raw = group["RUL"].to_numpy()

                    for start in range(0, len(group) - seq_len + 1, step):

                        end = start + seq_len

                        X_val_seq.append(X_raw[start:end])
                        y_val_seq.append(y_raw[end - 1])

                # Estandarización de las variables utilizando únicamente
                # las estadísticas del conjunto de entrenamiento para
                # evitar fuga de información hacia validación.

                X_train = np.asarray(X_train_seq)
                X_val = np.asarray(X_val_seq)

                y_train = np.asarray(y_train_seq, dtype=np.float32)
                y_val = np.asarray(y_val_seq, dtype=np.float32)

                n_features = X_train.shape[-1]

                scaler = StandardScaler()

                X_train2d = scaler.fit_transform(X_train.reshape(-1, n_features))
                X_val2d = scaler.transform(X_val.reshape(-1, n_features))



                for k in top_feats:

                    if k != -1:
                        selected_features = fold_rankings[fold_idx].head(k)["feature"].tolist()
                        selected_idx = np.array([feature_to_idx[f] for f in selected_features])

                        X_train2d_selected = X_train2d[:, selected_idx]
                        X_val2d_selected = X_val2d[:, selected_idx]

                    else:
                        X_train2d_selected = X_train2d
                        X_val2d_selected = X_val2d

                    X_train_fold = X_train2d_selected.reshape(
                        X_train.shape[0],
                        X_train.shape[1],
                        X_train2d_selected.shape[1]
                    ).astype(np.float32)

                    X_val_fold = X_val2d_selected.reshape(
                        X_val.shape[0],
                        X_val.shape[1],
                        X_val2d_selected.shape[1]
                    ).astype(np.float32)

                    # Se evalúan todas las combinaciones de
                    # hiperparámetros de la arquitectura y del
                    # optimizador sobre el mismo conjunto de datos.

                    model_params = product(
                        lstm_units_param,
                        dropout_param,
                        fully_connected_param,
                        initial_lr_param,
                        min_lr_param,
                        decay_rate_param,
                        decay_steps_param,
                    )

                    for (
                        lstm_units,
                        dropout_rate,
                        fully_connected,
                        initial_lr,
                        min_lr,
                        decay_rate,
                        decay_steps,
                    ) in model_params:
                        
                        K.clear_session()

                        model = Sequential([
                            Input(shape=(X_train_fold.shape[1],X_train_fold.shape[2],)),
                            LSTM(lstm_units,return_sequences=False),
                            Dropout(dropout_rate),
                            Dense(fully_connected,activation="relu"),
                            Dense(1),
                        ])

                        # Scheduler exponencial con límite inferior para
                        # controlar la disminución de la tasa de aprendizaje
                        # durante el entrenamiento.

                        base_schedule = ExponentialDecay(
                            initial_learning_rate=initial_lr,
                            decay_steps=decay_steps,
                            decay_rate=decay_rate,
                            staircase=True,
                        )

                        lr_schedule = ExponentialDecayWithMin(
                            base_schedule,
                            min_lr,
                        )

                        model.compile(optimizer=Adam(lr_schedule), loss="mse", metrics=["mae"],)

                        callbacks = [
                            EarlyStopping(
                                monitor="val_loss",
                                patience=5,
                                restore_best_weights=True,
                            ),
                        ]

                        # Entrenamiento con Early Stopping utilizando la
                        # pérdida de validación como criterio para detener
                        # el aprendizaje y restaurar los mejores pesos.

                        model.fit(
                            X_train_fold,
                            y_train,
                            validation_data=(X_val_fold, y_val),
                            epochs=500,
                            batch_size=128,
                            verbose=0,
                            callbacks=callbacks,
                        )


                        pred = model.predict(
                            X_val_fold,
                            verbose=0,
                        )

                        # Evaluación del modelo sobre el fold de validación.

                        fold_rmse = np.sqrt(mean_squared_error(y_val, pred))
                        fold_r2 = r2_score(y_val, pred)

                        # Cada combinación de hiperparámetros se identifica
                        # mediante una clave única para acumular las métricas
                        # obtenidas en todos los folds.

                        key = (
                            seq_len,
                            step,
                            k,
                            lstm_units,
                            dropout_rate,
                            fully_connected,
                            initial_lr,
                            min_lr,
                            decay_rate,
                            decay_steps,
                        )

                        if key not in results:
                            results[key] = {
                                "rmse": [],
                                "r2": [],
                            }

                        results[key]["rmse"].append(fold_rmse)
                        results[key]["r2"].append(fold_r2)

                        del model
                        gc.collect()

    # Se calcula el promedio de RMSE y R² para cada configuración de
    # hiperparámetros utilizando los resultados acumulados en todos
    # los folds de la validación cruzada.

    rows = []

    for key, scores in results.items():

        (
            seq_len,
            step,
            k,
            lstm_units,
            dropout_rate,
            fully_connected,
            initial_lr,
            min_lr,
            decay_rate,
            decay_steps,
        ) = key

        rows.append({
            "seq_len": seq_len,
            "step": step,
            "top_features": k,

            "lstm_units": lstm_units,
            "dropout_rate": dropout_rate,
            "fully_connected": fully_connected,

            "initial_lr": initial_lr,
            "min_lr": min_lr,
            "decay_rate": decay_rate,
            "decay_steps": decay_steps,

            "avg_rmse": np.mean(scores["rmse"]),
            "avg_r2": np.mean(scores["r2"]),
        })

    return pd.DataFrame(rows)