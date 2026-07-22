# RUL Prediction Pipeline

Pipeline de predicción de **Vida Útil Remanente (RUL)** sobre el benchmark público [NASA CMAPSS](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).

El pipeline integra diagnóstico previo al modelado, ingeniería de features, selección de variables y estimación de RUL mediante cinco métodos de aprendizaje automático, evaluados con validación cruzada leave-one-out por trayectoria.

> **Estado:** FD001 completo · FD002–FD004 en progreso

---

## Motivación

El trabajo está inspirado en el desarrollo de un sistema de predicción de RUL para equipos industriales reales (Celulosa Arauco, Chile), adaptado al dataset público CMAPSS para garantizar reproducibilidad y comparabilidad con la literatura.

La contribución metodológica central es un **módulo de diagnóstico previo al modelado** que evalúa la viabilidad de predicción de RUL antes de comprometer recursos en entrenamiento, usando métricas de coherencia inter-trayectoria (Spearman, DTW, KNN-Var, fracción monótona).

---

## Estructura del proyecto

```
rul-prediction-pipeline/
├── data/
│   └── raw/                        # datos CMAPSS descargados aquí (no incluidos)
├── notebooks/
│   ├── diagnostics/
│   │   ├── diagnosticsFD001.ipynb  # screening previo al modelado
│   │   ├── diagnosticsFD002.ipynb
│   │   ├── diagnosticsFD003.ipynb
│   │   └── diagnosticsFD004.ipynb
│   ├── features/
│   │   └── featuresFD001.ipynb     # ingeniería y selección de features
│   └── training/
│       ├── LSTM/LSTM_FD001.ipynb
│       ├── Ridge/Ridge_FD001.ipynb
│       ├── SVR/SVR_FD001.ipynb
│       └── XGBoost/XGBoost_FD001.ipynb
├── src/
│   ├── diagnostics.py              # KNN-Var, DTW, Spearman, fracción monótona
│   ├── features.py                 # features de ventana deslizante
│   ├── features_ranking.py         # ranking XGBoost gain con k-fold
│   ├── cap_regression_sweep.py     # análisis de sensibilidad al cap de RUL
│   └── training_scripts/
│       ├── ridge.py
│       ├── svr.py
│       ├── xgb.py
│       └── lstm.py
├── requirements.txt
└── README.md
```

---

## Pipeline

```
Datos CMAPSS (train_FD00X.txt)
        │
        ▼
Análisis de identificabilidad      ← src/diagnostics.py
(Spearman, DTW, KNN-Var,
 fracción monótona por subset)
        │
        ▼
Selección de cap de RUL            ← src/cap_regression_sweep.py
(barrido empírico por R² LOO
 con regresión lineal)
        │
        ▼
Ingeniería de features             ← src/features.py
(estadísticos de ventana:
 mean, std, median, min, max,
 slope · ventanas: 5,15,30,60,120)
        │
        ▼
Ranking de features                ← src/features_ranking.py
(XGBoost gain o PLS VIPs · k-fold k=20
 sin fuga de información)
        │
        ▼
Entrenamiento + grid search        ← src/training_scripts/
(Ridge · SVR · XGBoost · LSTM
 validación k-fold k=20 por trayectoria)
        │
        ▼
Resultados y métricas (R², RMSE)
```

---

## Decisiones metodológicas destacadas

**Cap de RUL seleccionado empíricamente.** En lugar de adoptar el valor convencional de 125 ciclos (Heimes, 2008), el cap se seleccionó mediante un barrido sobre valores de 50 a 160 ciclos, evaluando R² con regresión lineal LOO. Para FD001 el óptimo resultó en 90 ciclos.

**Diagnóstico previo al modelado.** Antes de entrenar cualquier modelo se evalúa la estructura inter-trayectoria del dataset mediante cuatro métricas complementarias. Esto permite anticipar qué subconjuntos son modelables y cuáles no, sin requerir un modelo entrenado.

**Ranking de features sin fuga de información.** El ranking XGBoost gain se calcula dentro de cada fold de validación cruzada, usando únicamente los datos de entrenamiento de ese fold. La selección de features nunca ve las trayectorias de validación.

**Validación leave-one-out por trayectoria.** La evaluación final usa k=20 folds sobre trayectorias (no sobre filas individuales), garantizando que cada trayectoria sea evaluada de forma independiente y evitando la correlación temporal entre train y test.

---

## Resultados — FD001

Evaluación con k-fold k=20 por trayectoria · cap=90 ciclos · ranking XGBoost gain

| Modelo  | Top-K features | R²    | RMSE |
|---------|----------------|-------|------|
| Ridge   | 590            | 0.908 | 8.57 |
| SVR     | 100            | 0.952 | 6.18 |
| XGBoost | 100            | 0.953 | 6.00 |
| LSTM    | 75             | 0.954 | 6.38 |

RBF SVR, XGBoost y LSTM convergen a R²≈0.95, consistente con resultados reportados en literatura para FD001 bajo condición operacional única.

---

## Datos

Los datos **no están incluidos** en el repositorio. Descargar desde NASA:

```
https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
```

Colocar los archivos `train_FD00X.txt`, `test_FD00X.txt` y `RUL_FD00X.txt` en `data/raw/`.

---

## Instalación

```bash
git clone https://github.com/Escalona-1/rul-prediction-pipeline
cd rul-prediction-pipeline
pip install -r requirements.txt
```

> Requiere Python 3.11+. Se recomienda un entorno virtual.

---

## Uso

Ejecutar los notebooks en orden dentro de cada subset:

```
1. notebooks/diagnostics/diagnosticsFD001.ipynb
2. notebooks/features/featuresFD001.ipynb
3. notebooks/training/{modelo}/FD001.ipynb
```

Los módulos en `src/` son importados directamente desde los notebooks y pueden usarse de forma independiente:

```python
from src.diagnostics import compute_diagnostics
from src.features import compute_rolling_features
from src.features_ranking import xgb_rank_kfold
```

---

## Autor

**Lucas Gabriel Escalona Samson**
Ingeniero Civil Informático · Universidad de Concepción, Chile
[GitHub](https://github.com/Escalona-1)