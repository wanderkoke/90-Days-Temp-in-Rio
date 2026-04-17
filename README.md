# 90-Days-Temp-in-Rio
# Rio de Janeiro 90-Day Weather Exporter ☀️🌧️

A simple, fast Python script that automatically retrieves historical weather data for Rio de Janeiro, Brazil, over the past 90 days. 

Utilizing the free and open-source [Open-Meteo API](https://open-meteo.com/), this tool extracts daily minimum temperatures, maximum temperatures, and total precipitation, structuring the results and exporting them directly into a clean `.csv` file for data analysis, plotting, or spreadsheet management.

## 🚀 Features
* **Automated Timeframe:** Dynamically calculates the date range to always fetch exactly the last 90 days of data from the day the script is run.
* **No API Key Required:** Works out-of-the-box using Open-Meteo's public archive endpoint.
* **Data Ready for Analysis:** Outputs a formatted CSV (`temperatura_rio_90dias_oficial.csv`) powered by `pandas`.

## 🛠️ Built With
* [Python](https://www.python.org/)
* [Requests](https://pypi.org/project/requests/) - For handling API calls.
* [Pandas](https://pandas.pydata.org/) - For data manipulation and CSV export.

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, train_test_split

# ============================================================
# Configuración
# ============================================================
CSV_PATH = Path("datos_temperatura_cdmx.csv")
COLUMNA_OBJETIVO = "Temperatura"
COLUMNA_FECHA = "Fecha"
N_REZAGOS = 3
N_SPLITS_CV = 5
TEST_SIZE_FINAL = 0.2
OUTPUT_PLOT = Path("prediccion_vs_real.png")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("temp_cdmx")


# ============================================================
# 1. Carga robusta del CSV
# ============================================================
def cargar_csv_robusto(path: Path) -> pd.DataFrame:
    """
    Lee el CSV tolerando:
      - Comillas envolviendo líneas completas ("Fecha,Temperatura" como cabecera literal).
      - Espacios en blanco alrededor de cabeceras y valores.
      - Line endings CRLF de Windows.
      - Variaciones de mayúsculas en nombres de columna.

    Lanza FileNotFoundError si el archivo no existe y ValueError si no hay columna de temperatura.
    """
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo: {path.resolve()}")

    # Primer intento: lectura estándar con limpieza de comillas y espacios
    df = pd.read_csv(path, quotechar='"', skipinitialspace=True)
    df.columns = df.columns.str.strip().str.strip('"')

    # Si solo hay 1 columna, el CSV probablemente tiene comillas envolventes mal formadas
    if df.shape[1] == 1:
        log.warning("CSV mal formado detectado — aplicando limpieza agresiva de comillas")
        texto_limpio = path.read_text(encoding="utf-8").replace('"', "").replace("\r", "")
        from io import StringIO
        df = pd.read_csv(StringIO(texto_limpio))
        df.columns = df.columns.str.strip()

    # Normalizar búsqueda de columna de temperatura (tolera "Temperatura", "temperatura", "temp", etc.)
    col_temp = next(
        (c for c in df.columns if c.lower().strip() in {"temperatura", "temp", "temperature"}),
        None,
    )
    if col_temp is None:
        raise ValueError(
            f"No se encontró columna de temperatura. Columnas disponibles: {df.columns.tolist()}"
        )
    if col_temp != COLUMNA_OBJETIVO:
        df = df.rename(columns={col_temp: COLUMNA_OBJETIVO})

    # Convertir a numérico y eliminar NaN resultantes de valores no parseables
    df[COLUMNA_OBJETIVO] = pd.to_numeric(df[COLUMNA_OBJETIVO], errors="coerce")
    filas_invalidas = df[COLUMNA_OBJETIVO].isna().sum()
    if filas_invalidas > 0:
        log.warning("Descartando %d filas con temperatura inválida", filas_invalidas)
        df = df.dropna(subset=[COLUMNA_OBJETIVO]).reset_index(drop=True)

    # Parsear fecha si existe (útil para el eje X de las gráficas)
    if COLUMNA_FECHA in df.columns:
        df[COLUMNA_FECHA] = pd.to_datetime(df[COLUMNA_FECHA], errors="coerce")

    return df


# ============================================================
# 2. Ingeniería de características (lags)
# ============================================================
def construir_features_lag(df: pd.DataFrame, n_rezagos: int) -> tuple[pd.DataFrame, list[str]]:
    """
    Genera columnas Temp_Dia_Menos_1 ... Temp_Dia_Menos_N a partir de la serie.
    Retorna el DataFrame con lags aplicados (sin NaN) y la lista ordenada de nombres de features.
    """
    df_out = df.copy()
    features = [f"Temp_Dia_Menos_{i}" for i in range(1, n_rezagos + 1)]
    for i, feat in enumerate(features, start=1):
        df_out[feat] = df_out[COLUMNA_OBJETIVO].shift(i)
    df_out = df_out.dropna(subset=features).reset_index(drop=True)
    return df_out, features


# ============================================================
# 3. Evaluación con validación cruzada temporal
# ============================================================
def evaluar_con_timeseries_cv(
    X: pd.DataFrame, y: pd.Series, n_splits: int
) -> dict[str, float]:
    """
    TimeSeriesSplit respeta el orden temporal: entrena con pasado, valida con futuro.
    Es mucho más realista que train_test_split aleatorio para series temporales.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    maes, rmses = [], []

    for fold, (idx_train, idx_val) in enumerate(tscv.split(X), start=1):
        modelo = LinearRegression()
        modelo.fit(X.iloc[idx_train], y.iloc[idx_train])
        pred = modelo.predict(X.iloc[idx_val])
        mae = mean_absolute_error(y.iloc[idx_val], pred)
        rmse = np.sqrt(mean_squared_error(y.iloc[idx_val], pred))
        maes.append(mae)
        rmses.append(rmse)
        log.info("Fold %d | train=%d val=%d | MAE=%.3f RMSE=%.3f",
                 fold, len(idx_train), len(idx_val), mae, rmse)

    return {
        "mae_mean": float(np.mean(maes)),
        "mae_std": float(np.std(maes)),
        "rmse_mean": float(np.mean(rmses)),
        "rmse_std": float(np.std(rmses)),
    }


def baseline_naive(y_true: pd.Series, X_lags: pd.DataFrame) -> dict[str, float]:
    """
    Baseline: predecir T_hoy = T_ayer (Temp_Dia_Menos_1).
    Si el modelo no le gana a este baseline, no aporta valor.
    """
    pred_naive = X_lags["Temp_Dia_Menos_1"].values
    return {
        "mae": float(mean_absolute_error(y_true, pred_naive)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, pred_naive))),
    }


# ============================================================
# 4. Predicción del día siguiente (sin trucos de indexación)
# ============================================================
def predecir_dia_siguiente(
    modelo: LinearRegression, df: pd.DataFrame, features: list[str], n_rezagos: int
) -> float:
    """
    Construye el vector de features explícitamente:
      - Temp_Dia_Menos_1 = último valor observado
      - Temp_Dia_Menos_2 = penúltimo valor
      - Temp_Dia_Menos_N = hace N días
    Sin depender de [::-1] (más legible y a prueba de bugs).
    """
    ultimos = df[COLUMNA_OBJETIVO].tail(n_rezagos).values  # [T-3, T-2, T-1] orden ascendente
    # Invertimos semánticamente: Dia_Menos_1 es el más reciente (último del array)
    valores_lag = {f"Temp_Dia_Menos_{i}": ultimos[-i] for i in range(1, n_rezagos + 1)}
    X_nuevo = pd.DataFrame([valores_lag])[features]  # garantiza orden de columnas
    return float(modelo.predict(X_nuevo)[0])


# ============================================================
# 5. Visualización
# ============================================================
def generar_grafica(
    df_completo: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    y_pred_test: np.ndarray,
    fechas_train: pd.Series | None,
    fechas_test: pd.Series | None,
    metricas_cv: dict[str, float],
    baseline: dict[str, float],
    prediccion_futura: float,
    output: Path,
) -> None:
    """
    Genera una figura comprehensiva con 3 paneles:
      (1) Serie temporal completa: train + test + predicción + pronóstico día siguiente
      (2) Zoom al conjunto de prueba con valores anotados en cada punto
      (3) Residuos del conjunto de prueba

    Diseñada para 40-50 días de análisis, con anchura suficiente para que cada
    fecha sea legible sin superposición.
    """
    import matplotlib.dates as mdates

    # Métricas del conjunto de prueba (holdout)
    mae_test = mean_absolute_error(y_test, y_pred_test)
    rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))

    # Figura ancha: ~0.45 pulgadas por día para que las fechas respiren
    n_dias_total = len(df_completo)
    ancho_fig = max(16, n_dias_total * 0.42)

    fig = plt.figure(figsize=(ancho_fig, 12))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 1.8, 1.0], hspace=0.45)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    # ---------- Panel 1: serie temporal completa ----------
    usar_fechas = fechas_train is not None and fechas_test is not None
    x_train = fechas_train if usar_fechas else np.arange(len(y_train))
    x_test = fechas_test if usar_fechas else np.arange(len(y_train), len(y_train) + len(y_test))

    ax1.plot(x_train, y_train.values, "o-", color="#2E86AB", linewidth=1.8,
             markersize=5, label=f"Entrenamiento (n={len(y_train)})")
    ax1.plot(x_test, y_test.values, "o-", color="#06A77D", linewidth=2.2,
             markersize=8, label=f"Prueba real (n={len(y_test)})")
    ax1.plot(x_test, y_pred_test, "s--", color="#D62828", linewidth=2.2,
             markersize=8, alpha=0.85, label="Predicción del modelo")

    # Anotar cada valor real del conjunto de prueba
    for xi, yi in zip(x_test, y_test.values):
        ax1.annotate(f"{yi:.1f}", xy=(xi, yi), xytext=(0, 10),
                     textcoords="offset points", ha="center", fontsize=8,
                     color="#06A77D", fontweight="bold")
    # Anotar cada predicción
    for xi, yi in zip(x_test, y_pred_test):
        ax1.annotate(f"{yi:.1f}", xy=(xi, yi), xytext=(0, -15),
                     textcoords="offset points", ha="center", fontsize=8,
                     color="#D62828")

    # Marcar la predicción del día siguiente
    if usar_fechas:
        x_futuro = x_test.iloc[-1] + pd.Timedelta(days=1)
    else:
        x_futuro = len(y_train) + len(y_test)
    ax1.plot([x_futuro], [prediccion_futura], marker="*", markersize=22,
             color="#F77F00", markeredgecolor="black", markeredgewidth=1.2,
             label=f"Predicción día siguiente: {prediccion_futura:.2f}°C", zorder=5)
    ax1.annotate(f"  {prediccion_futura:.2f}°C", xy=(x_futuro, prediccion_futura),
                 xytext=(8, 0), textcoords="offset points", fontsize=10,
                 fontweight="bold", color="#F77F00", va="center")

    # Línea vertical separando train/test
    if usar_fechas:
        frontera = x_test.iloc[0] - pd.Timedelta(hours=12)
    else:
        frontera = len(y_train) - 0.5
    ax1.axvline(frontera, color="gray", linestyle=":", linewidth=1.5, alpha=0.6)
    ax1.text(frontera, ax1.get_ylim()[1] * 0.98, " inicio test →",
             fontsize=9, color="gray", va="top")

    ax1.set_ylabel("Temperatura (°C)", fontsize=11)
    ax1.set_title(f"Serie Temporal Completa — Predicción de Temperatura CDMX  "
                  f"(MAE test={mae_test:.2f}°C · RMSE test={rmse_test:.2f}°C)",
                  fontsize=13, fontweight="bold")
    ax1.legend(loc="best", fontsize=9, framealpha=0.9)
    ax1.grid(alpha=0.3)

    if usar_fechas:
        ax1.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d-%b"))
        plt.setp(ax1.get_xticklabels(), rotation=45, ha="right", fontsize=9)

    # ---------- Panel 2: zoom al conjunto de prueba ----------
    ancho_barra = 0.35
    indices = np.arange(len(y_test))
    ax2.bar(indices - ancho_barra/2, y_test.values, ancho_barra,
            color="#06A77D", label="Real", alpha=0.85)
    ax2.bar(indices + ancho_barra/2, y_pred_test, ancho_barra,
            color="#D62828", label="Predicción", alpha=0.85)

    # Etiquetas de valor encima de cada barra
    for i, (real, pred) in enumerate(zip(y_test.values, y_pred_test)):
        ax2.text(i - ancho_barra/2, real + 0.15, f"{real:.2f}",
                 ha="center", fontsize=9, fontweight="bold", color="#06A77D")
        ax2.text(i + ancho_barra/2, pred + 0.15, f"{pred:.2f}",
                 ha="center", fontsize=9, color="#D62828")

    # Etiquetas X: fechas legibles
    if usar_fechas:
        etiquetas_x = [f.strftime("%d-%b") for f in fechas_test]
    else:
        etiquetas_x = [str(i) for i in range(len(y_test))]
    ax2.set_xticks(indices)
    ax2.set_xticklabels(etiquetas_x, rotation=45, ha="right", fontsize=9)

    ax2.set_ylabel("Temperatura (°C)", fontsize=11)
    ax2.set_title("Zoom al Conjunto de Prueba — Valores Comparados día por día",
                  fontsize=12, fontweight="bold")
    ax2.legend(loc="best", fontsize=9)
    ax2.grid(alpha=0.3, axis="y")
    ax2.set_ylim(bottom=max(0, min(y_test.min(), y_pred_test.min()) - 2))

    # ---------- Panel 3: residuos ----------
    residuos = y_test.values - y_pred_test
    colores_res = ["#2A9D8F" if r >= 0 else "#E63946" for r in residuos]
    ax3.bar(indices, residuos, color=colores_res, alpha=0.85, edgecolor="black", linewidth=0.5)
    ax3.axhline(0, color="black", linewidth=1)
    ax3.axhline(mae_test, color="gray", linestyle="--", linewidth=1, alpha=0.6,
                label=f"±MAE={mae_test:.2f}°C")
    ax3.axhline(-mae_test, color="gray", linestyle="--", linewidth=1, alpha=0.6)

    for i, r in enumerate(residuos):
        offset = 0.08 if r >= 0 else -0.08
        va = "bottom" if r >= 0 else "top"
        ax3.text(i, r + offset, f"{r:+.2f}", ha="center", va=va, fontsize=8,
                 fontweight="bold")

    ax3.set_xticks(indices)
    ax3.set_xticklabels(etiquetas_x, rotation=45, ha="right", fontsize=9)
    ax3.set_ylabel("Residuo (°C)", fontsize=11)
    ax3.set_title("Residuos del Conjunto de Prueba  (Real − Predicción)",
                  fontsize=12, fontweight="bold")
    ax3.legend(loc="best", fontsize=9)
    ax3.grid(alpha=0.3, axis="y")

    # ---------- Caja de métricas global ----------
    mejora_pct = (baseline["mae"] - metricas_cv["mae_mean"]) / baseline["mae"] * 100
    texto_metricas = (
        f"CV temporal (k=5):  MAE={metricas_cv['mae_mean']:.2f}±{metricas_cv['mae_std']:.2f}°C  |  "
        f"RMSE={metricas_cv['rmse_mean']:.2f}±{metricas_cv['rmse_std']:.2f}°C\n"
        f"Baseline naive:     MAE={baseline['mae']:.2f}°C  |  RMSE={baseline['rmse']:.2f}°C  |  "
        f"Mejora modelo: {mejora_pct:+.1f}%"
    )
    fig.text(0.5, 0.005, texto_metricas, ha="center", fontsize=10,
             family="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8F9FA",
                       edgecolor="#ADB5BD", alpha=0.95))

    plt.savefig(output, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close()
    log.info("Gráfica guardada en: %s", output.resolve())


# ============================================================
# Pipeline principal
# ============================================================
def main() -> int:
    log.info("Iniciando predicción de temperatura CDMX")

    try:
        df = cargar_csv_robusto(CSV_PATH)
    except (FileNotFoundError, ValueError) as e:
        log.error("Error cargando datos: %s", e)
        return 1

    log.info("Cargadas %d muestras | rango: %.1f°C – %.1f°C",
             len(df), df[COLUMNA_OBJETIVO].min(), df[COLUMNA_OBJETIVO].max())

    if len(df) < N_REZAGOS + 10:
        log.error("Dataset demasiado pequeño (%d). Mínimo recomendado: %d",
                  len(df), N_REZAGOS + 10)
        return 1

    # Feature engineering
    df_lag, features = construir_features_lag(df, N_REZAGOS)
    X = df_lag[features]
    y = df_lag[COLUMNA_OBJETIVO]
    log.info("Features construidas | muestras válidas: %d | lags: %d", len(X), N_REZAGOS)

    # --- Validación cruzada temporal ---
    log.info("Ejecutando TimeSeriesSplit con %d folds", N_SPLITS_CV)
    cv_metricas = evaluar_con_timeseries_cv(X, y, N_SPLITS_CV)

    # --- Baseline naive para comparar ---
    baseline = baseline_naive(y, X)

    # --- Entrenamiento final con split holdout para la gráfica ---
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE_FINAL, shuffle=False)
    modelo_final = LinearRegression()
    modelo_final.fit(X_train, y_train)
    y_pred_test = modelo_final.predict(X_test)

    # --- Reporte ---
    print("\n" + "=" * 60)
    print("  REPORTE DE EVALUACIÓN")
    print("=" * 60)
    print(f"  Validación cruzada temporal (k={N_SPLITS_CV}):")
    print(f"    MAE  = {cv_metricas['mae_mean']:.3f} °C ± {cv_metricas['mae_std']:.3f}")
    print(f"    RMSE = {cv_metricas['rmse_mean']:.3f} °C ± {cv_metricas['rmse_std']:.3f}")
    print(f"\n  Baseline naive (T_hoy = T_ayer):")
    print(f"    MAE  = {baseline['mae']:.3f} °C")
    print(f"    RMSE = {baseline['rmse']:.3f} °C")

    mejora_pct = (baseline["mae"] - cv_metricas["mae_mean"]) / baseline["mae"] * 100
    if mejora_pct > 0:
        print(f"\n  ✓ El modelo mejora al baseline en {mejora_pct:.1f}% (MAE)")
    else:
        print(f"\n  ⚠ El modelo NO mejora al baseline ({mejora_pct:.1f}%) — reconsiderar features")

    print("\n  Coeficientes del modelo final:")
    for feat, coef in zip(features, modelo_final.coef_):
        print(f"    {feat:<22s} = {coef:+.4f}")
    print(f"    {'Intercepto':<22s} = {modelo_final.intercept_:+.4f}")

    # --- Predicción día siguiente ---
    prediccion = predecir_dia_siguiente(modelo_final, df, features, N_REZAGOS)
    ultimos = df[COLUMNA_OBJETIVO].tail(N_REZAGOS).tolist()

    print("\n" + "=" * 60)
    print(f"  PREDICCIÓN DÍA SIGUIENTE: {prediccion:.2f} °C")
    print("=" * 60)
    print(f"  Últimos {N_REZAGOS} días observados: {ultimos}")
    print(f"  Margen esperado (±MAE CV): [{prediccion - cv_metricas['mae_mean']:.2f}, "
          f"{prediccion + cv_metricas['mae_mean']:.2f}] °C\n")

    # --- Visualización ---
    if COLUMNA_FECHA in df_lag.columns:
        fechas_train = df_lag[COLUMNA_FECHA].iloc[X_train.index].reset_index(drop=True)
        fechas_test = df_lag[COLUMNA_FECHA].iloc[X_test.index].reset_index(drop=True)
    else:
        fechas_train = None
        fechas_test = None

    generar_grafica(
        df_completo=df,
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        y_pred_test=y_pred_test,
        fechas_train=fechas_train,
        fechas_test=fechas_test,
        metricas_cv=cv_metricas,
        baseline=baseline,
        prediccion_futura=prediccion,
        output=OUTPUT_PLOT,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
