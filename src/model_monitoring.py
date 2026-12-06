"""Monitoreo del modelo y detección de data drift (v1.2.0).

Toma los datos con sus pronósticos, los muestrea con una periodicidad definida
(mensual o semanal) y calcula, por variable, métricas que detectan cambios en la
población respecto de un período de referencia:

* Kolmogorov-Smirnov (KS) ........ variables numéricas
* PSI (Population Stability Index) numéricas y categóricas
* Divergencia de Jensen-Shannon ... numéricas y categóricas
* Chi-cuadrado ................... variables categóricas

Cada variable recibe un semáforo (verde / amarillo / rojo), y con eso se genera
un estado global por ventana y recomendaciones automáticas.

Uso (desde cualquier carpeta):
    python src/model_monitoring.py              # corre el trabajo y guarda los logs
    streamlit run src/model_monitoring.py       # abre la aplicación

Requiere en salidas/: modelo_<ganador>.joblib, preprocessor.joblib y
config_modelo.json (los genera model_training.ipynb).
Los logs se guardan en salidas/monitoreo_*.csv.
"""
import argparse
import json
import os
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
SALIDAS = os.path.abspath(os.path.join(BASE_DIR, "..", "salidas"))

from cargar_datos import cargarDatos  # noqa: E402
from ft_engineering import (COLUMNAS_CATEGORIC, COLUMNAS_ORDINAL, TARGET,  # noqa: E402
                            limpiar_datos)

# ======================================================================
# 1. Configuración
# ======================================================================
CONFIG_MONITOREO = {
    "columna_fecha": "fecha_prestamo",
    "meses_referencia": 6,        # los primeros meses de la base son el "histórico"
    "periodicidad": "M",          # "M" = mensual, "Q" = trimestral, "W" = semanal
    "muestra_por_ventana": 500,   # filas que se muestrean en cada ventana
    "min_filas_ventana": 30,      # ventanas con menos filas se omiten
    "n_minimo_confiable": 100,    # con menos filas por ventana las métricas son poco confiables
    "semilla": 1234,
    # Cálculo de las métricas
    "bins_psi": 10,               # deciles de la referencia
    "min_masa_bin": 0.05,         # los bins con menos de 5 % de la referencia se fusionan
    "max_valores_discreta": 10,   # numéricas con pocos valores se tratan como discretas
    # Semáforo por variable
    "psi_amarillo": 0.10, "psi_rojo": 0.25,
    "js_amarillo": 0.10, "js_rojo": 0.20,
    "alpha": 0.05,                # KS / chi-cuadrado: p < alpha => al menos amarillo
    "delta_nulos_amarillo": 0.10,  # cambio de 10 puntos en % de nulos => amarillo
    # Estado global y alertas
    "pct_rojas_critico": 0.15,    # umbral crítico: % de variables en rojo
    "pct_amarillas_alerta": 0.30,
    "cambio_rechazo_alerta": 0.50,  # cambio relativo de la tasa de rechazo
    "salto_psi_medio": 0.05,      # salto entre ventanas consecutivas = cambio abrupto
    "tendencia_psi_min": 0.02,    # alza mínima del PSI medio en 3 ventanas para marcar tendencia
}

EPS = 1e-4  # evita log(0) en el PSI
ORDEN_ESTADO = {"verde": 0, "amarillo": 1, "rojo": 2}


# ======================================================================
# 2. Métricas de drift (funciones puras, sin Streamlit)
# ======================================================================
def _proporciones(serie: pd.Series, categorias: list) -> np.ndarray:
    cont = serie.value_counts()
    p = np.array([cont.get(c, 0) for c in categorias], dtype=float)
    return p / p.sum() if p.sum() > 0 else p


def _distribuciones(ref: pd.Series, act: pd.Series, cfg: dict):
    """Proporciones de referencia y actual sobre las mismas categorías o bins.

    Numéricas continuas: bins por cuantiles de la referencia (deciles).
    Numéricas con pocos valores distintos: cada valor es una categoría.
    """
    if ref.nunique() <= cfg["max_valores_discreta"]:
        cats = sorted(set(ref.unique()) | set(act.unique()))
        return _proporciones(ref, cats), _proporciones(act, cats)
    # El PSI por azar crece con (bins - 1) / n: con muestras chicas se usan menos bins
    n_bins = int(np.clip(len(act) // 30, 3, cfg["bins_psi"]))
    bordes = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    bordes[0], bordes[-1] = -np.inf, np.inf  # los valores fuera de rango caen en los extremos

    def indices(x, b):
        return np.clip(np.searchsorted(b, x, side="right") - 1, 0, len(b) - 2)

    # Variables con muchos ceros (p. ej. saldo_mora) dejan bins casi vacíos: el
    # muestreo los infla y el PSI da falsas alarmas. Se fusionan los bins chicos.
    x_ref = ref.to_numpy()
    while len(bordes) > 3:
        cnt = np.bincount(indices(x_ref, bordes), minlength=len(bordes) - 1) / len(x_ref)
        i = int(np.argmin(cnt))
        if cnt[i] >= cfg["min_masa_bin"]:
            break
        if i == 0:
            quitar = 1
        elif i == len(cnt) - 1:
            quitar = len(bordes) - 2
        else:
            quitar = i if cnt[i - 1] <= cnt[i + 1] else i + 1
        bordes = np.delete(bordes, quitar)
    if len(bordes) < 3:
        # Un valor concentra casi toda la referencia (p. ej. el cero): se compara la
        # proporción de ese valor contra "cualquier otro valor"
        moda = ref.mode().iloc[0]
        pr, pa = float((ref == moda).mean()), float((act == moda).mean())
        return np.array([pr, 1 - pr]), np.array([pa, 1 - pa])

    def contar(x):
        c = np.bincount(indices(x, bordes), minlength=len(bordes) - 1).astype(float)
        return c / c.sum()

    return contar(x_ref), contar(act.to_numpy())


def psi(p: np.ndarray, q: np.ndarray) -> float:
    """Population Stability Index entre dos distribuciones discretas."""
    p, q = np.clip(p, EPS, None), np.clip(q, EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Distancia de Jensen-Shannon (base 2: va de 0 a 1)."""
    if p.sum() == 0 or q.sum() == 0:
        return np.nan
    return float(jensenshannon(p, q, base=2))


def metricas_numerica(ref: pd.Series, act: pd.Series, cfg: dict) -> dict:
    r = pd.to_numeric(ref, errors="coerce").dropna()
    a = pd.to_numeric(act, errors="coerce").dropna()
    vacio = {"ks_stat": np.nan, "ks_pvalue": np.nan, "psi": np.nan, "js": np.nan,
             "chi2_stat": np.nan, "chi2_pvalue": np.nan}
    if len(r) < 2 or len(a) < 2:
        return vacio
    ks = stats.ks_2samp(r, a)
    p, q = _distribuciones(r, a, cfg)
    return {**vacio, "ks_stat": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
            "psi": psi(p, q), "js": js_divergence(p, q)}


def metricas_categorica(ref: pd.Series, act: pd.Series, cfg: dict) -> dict:
    r, a = ref.dropna().astype(str), act.dropna().astype(str)
    vacio = {"ks_stat": np.nan, "ks_pvalue": np.nan, "psi": np.nan, "js": np.nan,
             "chi2_stat": np.nan, "chi2_pvalue": np.nan}
    if len(r) < 2 or len(a) < 2:
        return vacio
    cats = sorted(set(r) | set(a))
    cr = np.array([(r == c).sum() for c in cats], dtype=float)
    ca = np.array([(a == c).sum() for c in cats], dtype=float)
    p, q = cr / cr.sum(), ca / ca.sum()
    out = {**vacio, "psi": psi(p, q), "js": js_divergence(p, q)}
    if len(cats) >= 2:
        chi2, pval, _, _ = stats.chi2_contingency(np.vstack([cr, ca]))
        out.update(chi2_stat=float(chi2), chi2_pvalue=float(pval))
    return out


def clasificar(m: dict, nulos_ref: float, nulos_act: float, cfg: dict) -> str:
    """Semáforo de una variable.

    rojo     : PSI >= 0,25 o JS >= 0,20
    amarillo : PSI >= 0,10, JS >= 0,10, p-valor (KS o chi2) < alpha,
               o cambio grande en el % de nulos
    verde    : ninguna de las anteriores
    """
    pval = m["ks_pvalue"] if not np.isnan(m["ks_pvalue"]) else m["chi2_pvalue"]
    if m["psi"] >= cfg["psi_rojo"] or m["js"] >= cfg["js_rojo"]:
        return "rojo"
    if (m["psi"] >= cfg["psi_amarillo"] or m["js"] >= cfg["js_amarillo"]
            or pval < cfg["alpha"]
            or abs(nulos_act - nulos_ref) >= cfg["delta_nulos_amarillo"]):
        return "amarillo"
    return "verde"


def calcular_drift(ref: pd.DataFrame, act: pd.DataFrame, numericas: list,
                   categoricas: list, cfg: dict) -> pd.DataFrame:
    """Tabla con las métricas de drift de cada variable (referencia vs actual)."""
    filas = []
    for col in numericas + categoricas:
        es_num = col in numericas
        m = (metricas_numerica if es_num else metricas_categorica)(ref[col], act[col], cfg)
        n_ref, n_act = ref[col].isna().mean(), act[col].isna().mean()
        filas.append({"variable": col, "tipo": "numérica" if es_num else "categórica",
                      **m, "nulos_ref": n_ref, "nulos_act": n_act,
                      "estado": clasificar(m, n_ref, n_act, cfg)})
    return pd.DataFrame(filas)


# ======================================================================
# 3. Modelo, datos y predicciones
# ======================================================================
def cargar_artefactos(carpeta: str = SALIDAS):
    """Carga el modelo ganador, el preprocesador y la config (umbral)."""
    with open(os.path.join(carpeta, "config_modelo.json"), encoding="utf-8") as f:
        cfg_modelo = json.load(f)
    modelo = joblib.load(os.path.join(carpeta, f"modelo_{cfg_modelo['modelo']}.joblib"))
    pre = joblib.load(os.path.join(carpeta, "preprocessor.joblib"))
    return modelo, pre, cfg_modelo


def score_no_pago(modelo, X) -> np.ndarray:
    """Puntaje de 'no paga' (mayor = más riesgo), igual que en model_training."""
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, list(modelo.classes_).index(0)]
    return -modelo.decision_function(X)


def cargar_datos_monitoreo(cfg: dict = CONFIG_MONITOREO) -> pd.DataFrame:
    """Base limpia (misma limpieza que ft_engineering), ordenada por fecha."""
    df = limpiar_datos(cargarDatos())
    df[cfg["columna_fecha"]] = pd.to_datetime(df[cfg["columna_fecha"]])
    return df.sort_values(cfg["columna_fecha"]).reset_index(drop=True)


def columnas_monitoreo(pre) -> tuple[list, list]:
    """Variables que usa el modelo, separadas en numéricas y categóricas.

    Se monitorean los valores originales (antes del OneHot), porque el
    chi-cuadrado necesita categorías y no columnas 0/1.
    """
    cols = list(pre.feature_names_in_)
    cat = [c for c in cols if c in COLUMNAS_CATEGORIC + COLUMNAS_ORDINAL]
    return [c for c in cols if c not in cat], cat


def predecir(df: pd.DataFrame, modelo, pre, umbral: float) -> pd.DataFrame:
    """Agrega score_no_pago y prediccion (0 = rechaza, 1 = aprueba) con el umbral ajustado."""
    X = pd.DataFrame(pre.transform(df[list(pre.feature_names_in_)]),
                     columns=pre.get_feature_names_out(), index=df.index)
    out = df.copy()
    out["score_no_pago"] = score_no_pago(modelo, X)
    out["prediccion"] = np.where(out["score_no_pago"] >= umbral, 0, 1)
    return out


def simular_drift(df: pd.DataFrame, cfg: dict = CONFIG_MONITOREO,
                  ultimos_meses: int = 3) -> pd.DataFrame:
    """Solo para demostrar las alertas: deteriora la población de los últimos meses.

    Montos más altos, ingresos y edad menores, y más clientes con ingresos decrecientes.
    """
    df = df.copy()
    # Las columnas enteras no admiten valores decimales al multiplicarlas
    cols = ["capital_prestado", "salario_cliente", "edad_cliente"]
    df[cols] = df[cols].astype(float)
    fecha = cfg["columna_fecha"]
    desde = df[fecha].max() - pd.DateOffset(months=ultimos_meses)
    m = df[fecha] > desde
    rng = np.random.default_rng(cfg["semilla"])
    df.loc[m, "capital_prestado"] = df.loc[m, "capital_prestado"] * 1.6
    df.loc[m, "salario_cliente"] = df.loc[m, "salario_cliente"] * 0.7
    df.loc[m, "edad_cliente"] = (df.loc[m, "edad_cliente"] - 8).clip(lower=18)
    cambia = m & (rng.random(len(df)) < 0.5)
    df.loc[cambia, "tendencia_ingresos"] = "Decreciente"
    return df


# ======================================================================
# 4. Trabajo de monitoreo
# ======================================================================
def _estado_global(n_rojas, n_amarillas, n_vars, cfg) -> str:
    if n_rojas / n_vars >= cfg["pct_rojas_critico"]:
        return "rojo"
    if n_rojas >= 1 or n_amarillas / n_vars >= cfg["pct_amarillas_alerta"]:
        return "amarillo"
    return "verde"


def ejecutar_monitoreo(df: pd.DataFrame, modelo, pre, cfg_modelo: dict,
                       cfg: dict | None = None, simular: bool = False) -> dict:
    """Corre el monitoreo completo.

    1) Predice con el modelo ganador y su umbral.
    2) Separa la referencia (primeros meses) de las ventanas posteriores.
    3) En cada ventana toma una muestra y calcula las métricas de drift.
    Devuelve las tablas de drift, el resumen por ventana, la tabla de
    predicciones muestreadas y las recomendaciones de la última ventana.
    """
    cfg = {**CONFIG_MONITOREO, **(cfg or {})}
    fecha = cfg["columna_fecha"]
    if simular:
        df = simular_drift(df, cfg)
    df = predecir(df, modelo, pre, cfg_modelo["umbral"])
    numericas, categoricas = columnas_monitoreo(pre)

    corte = df[fecha].min() + pd.DateOffset(months=cfg["meses_referencia"])
    ref, act = df[df[fecha] < corte], df[df[fecha] >= corte].copy()
    if ref.empty or act.empty:
        raise ValueError("Con esos meses de referencia no queda ni referencia ni datos nuevos.")
    act["ventana"] = act[fecha].dt.to_period(cfg["periodicidad"]).astype(str)

    ejecucion = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ref_stats = {"tasa_rechazo": float((ref["prediccion"] == 0).mean()),
                 "tasa_mora_real": float((ref[TARGET] == 0).mean()),
                 "n": len(ref), "desde": ref[fecha].min(), "hasta": ref[fecha].max()}
    cols_log = [fecha, *pre.feature_names_in_, TARGET, "score_no_pago", "prediccion"]

    drift, resumen, muestras = [], [], []
    for ventana, grupo in act.groupby("ventana", sort=True):
        if len(grupo) < cfg["min_filas_ventana"]:
            continue
        m = grupo.sample(n=min(len(grupo), cfg["muestra_por_ventana"]),
                         random_state=cfg["semilla"])
        tabla = calcular_drift(ref, m, numericas, categoricas, cfg)
        tabla.insert(0, "ventana", ventana)
        n_r, n_a = int((tabla.estado == "rojo").sum()), int((tabla.estado == "amarillo").sum())
        top = tabla.loc[tabla["psi"].idxmax()]
        resumen.append({
            "ventana": ventana, "n_ventana": len(grupo), "n_muestra": len(m),
            "vars_rojas": n_r, "vars_amarillas": n_a, "vars_verdes": len(tabla) - n_r - n_a,
            "pct_rojas": n_r / len(tabla), "psi_medio": float(tabla["psi"].mean()),
            "psi_max": float(top["psi"]), "variable_psi_max": top["variable"],
            "tasa_rechazo": float((m["prediccion"] == 0).mean()),
            "tasa_mora_real": float((m[TARGET] == 0).mean()),
            "estado": _estado_global(n_r, n_a, len(tabla), cfg),
        })
        drift.append(tabla)
        muestras.append(m[cols_log].assign(ventana=ventana))
    if not resumen:
        raise ValueError("Ninguna ventana alcanzó el mínimo de filas.")

    drift_df = pd.concat(drift, ignore_index=True)
    resumen_df = pd.DataFrame(resumen)
    # Análisis temporal: salto brusco entre ventanas y tendencia creciente
    resumen_df["salto_psi_medio"] = resumen_df["psi_medio"].diff().fillna(0)
    resumen_df["cambio_abrupto"] = resumen_df["salto_psi_medio"] >= cfg["salto_psi_medio"]
    d1 = resumen_df["psi_medio"].diff()
    resumen_df["tendencia_creciente"] = (
        (d1.rolling(2).min() > 0)
        & (resumen_df["psi_medio"].diff(2) >= cfg["tendencia_psi_min"])).fillna(False)

    pred_df = pd.concat(muestras, ignore_index=True)
    for t in (drift_df, resumen_df, pred_df):
        t.insert(0, "ejecucion", ejecucion)

    return {"cfg": cfg, "ejecucion": ejecucion, "referencia": ref, "ref_stats": ref_stats,
            "numericas": numericas, "categoricas": categoricas,
            "drift": drift_df, "resumen": resumen_df, "predicciones": pred_df,
            "recomendaciones": recomendaciones(resumen_df.iloc[-1], drift_df, ref_stats, cfg)}


def recomendaciones(fila: pd.Series, drift_df: pd.DataFrame, ref_stats: dict,
                    cfg: dict) -> list[tuple[str, str]]:
    """Mensajes automáticos para una ventana: lista de (nivel, texto).

    Niveles: 'rojo' (se superó el umbral crítico), 'amarillo' (revisar) y 'verde'.
    """
    d = drift_df[drift_df["ventana"] == fila["ventana"]]
    rojas = d[d["estado"] == "rojo"].sort_values("psi", ascending=False)["variable"].tolist()
    amarillas = d[d["estado"] == "amarillo"]["variable"].tolist()
    msgs = []
    if fila["n_muestra"] < cfg["n_minimo_confiable"]:
        msgs.append(("amarillo",
                     f"Muestra pequeña en {fila['ventana']} ({int(fila['n_muestra'])} préstamos): "
                     "las métricas son poco confiables. Conviene confirmarlas con más datos "
                     "o usar una periodicidad más larga (trimestral)."))
    if fila["estado"] == "rojo":
        msgs.append(("rojo",
                     f"Umbral crítico superado en {fila['ventana']}: {len(rojas)} de {len(d)} "
                     f"variables en rojo ({', '.join(rojas)}). Se sugiere reentrenar el modelo "
                     "con datos recientes y volver a ajustar el umbral de decisión."))
    elif rojas:
        msgs.append(("amarillo",
                     f"Hay variables con drift fuerte ({', '.join(rojas)}) pero por debajo del "
                     "umbral crítico. Se sugiere revisarlas y vigilar la próxima ventana."))
    if amarillas and fila["estado"] != "rojo":
        msgs.append(("amarillo", f"Variables en observación: {', '.join(amarillas)}."))

    ref_r = ref_stats["tasa_rechazo"]
    # Con tasas de rechazo bajas (~1 %) una muestra chica varía mucho por azar: además
    # del cambio relativo se exige que la diferencia sea significativa (prueba binomial).
    k, n = int(round(fila["tasa_rechazo"] * fila["n_muestra"])), int(fila["n_muestra"])
    significativo = 0 < ref_r < 1 and stats.binomtest(k, n, ref_r).pvalue < cfg["alpha"]
    if ref_r > 0 and significativo and abs(fila["tasa_rechazo"] / ref_r - 1) >= cfg["cambio_rechazo_alerta"]:
        msgs.append(("amarillo",
                     f"La tasa de rechazo pasó de {ref_r:.1%} (referencia) a "
                     f"{fila['tasa_rechazo']:.1%}: el modelo está decidiendo distinto."))
    if fila.get("cambio_abrupto", False):
        msgs.append(("amarillo", "Cambio abrupto: el PSI medio saltó respecto de la ventana "
                                 "anterior. Conviene revisar qué cambió en el origen de los datos."))
    if fila.get("tendencia_creciente", False):
        msgs.append(("amarillo", "El PSI medio viene subiendo en ventanas consecutivas: "
                                 "tendencia que conviene seguir de cerca."))
    cambio_nulos = d[(d["nulos_act"] - d["nulos_ref"]).abs() >= cfg["delta_nulos_amarillo"]]
    if not cambio_nulos.empty:
        msgs.append(("amarillo", "Cambió el % de nulos en: "
                                 f"{', '.join(cambio_nulos['variable'])}. Revisar la captura del dato."))
    if not msgs:
        msgs.append(("verde", f"Sin alertas en {fila['ventana']}: la población se mantiene "
                              "estable respecto de la referencia."))
    return msgs


def guardar_logs(res: dict, carpeta: str = SALIDAS) -> None:
    """Agrega los resultados de esta ejecución a los logs (salidas/monitoreo_*.csv)."""
    os.makedirs(carpeta, exist_ok=True)
    for nombre, tabla in (("monitoreo_predicciones", res["predicciones"]),
                          ("monitoreo_drift", res["drift"]),
                          ("monitoreo_resumen", res["resumen"])):
        ruta = os.path.join(carpeta, f"{nombre}.csv")
        tabla.to_csv(ruta, mode="a", header=not os.path.exists(ruta), index=False)


def correr_trabajo(cfg: dict | None = None, simular: bool = False, guardar: bool = True) -> dict:
    """Trabajo completo: carga artefactos y datos, monitorea y (opcional) guarda los logs."""
    modelo, pre, cfg_modelo = cargar_artefactos()
    res = ejecutar_monitoreo(cargar_datos_monitoreo(), modelo, pre, cfg_modelo, cfg, simular)
    if guardar:
        guardar_logs(res)
    return res


# ======================================================================
# 5. Línea de comandos
# ======================================================================
def main():
    ap = argparse.ArgumentParser(description="Trabajo de monitoreo y data drift")
    ap.add_argument("--meses-referencia", type=int, default=CONFIG_MONITOREO["meses_referencia"])
    ap.add_argument("--periodicidad", choices=["M", "Q", "W"], default=CONFIG_MONITOREO["periodicidad"])
    ap.add_argument("--muestra", type=int, default=CONFIG_MONITOREO["muestra_por_ventana"])
    ap.add_argument("--simular", action="store_true", help="simula drift en los últimos 3 meses")
    ap.add_argument("--no-guardar", action="store_true", help="no escribe los logs")
    a = ap.parse_args()
    res = correr_trabajo({"meses_referencia": a.meses_referencia, "periodicidad": a.periodicidad,
                          "muestra_por_ventana": a.muestra}, a.simular, not a.no_guardar)
    cols = ["ventana", "n_muestra", "vars_rojas", "vars_amarillas", "psi_medio",
            "tasa_rechazo", "estado"]
    print(res["resumen"][cols].round(3).to_string(index=False))
    print("\nRecomendaciones (última ventana):")
    for nivel, texto in res["recomendaciones"]:
        print(f" [{nivel.upper()}] {texto}")
    if not a.no_guardar:
        print(f"\nLogs guardados en {SALIDAS}")


# ======================================================================
# 6. Aplicación Streamlit
# ======================================================================
COLORES = {"verde": "#2ca02c", "amarillo": "#f2c200", "rojo": "#d62728"}
ICONOS = {"verde": "🟢", "amarillo": "🟡", "rojo": "🔴"}


def app():
    import plotly.express as px
    import plotly.graph_objects as go
    import streamlit as st

    st.set_page_config(page_title="Monitoreo del modelo", layout="wide")
    st.title("📊 Monitoreo del modelo y detección de data drift")
    st.caption("Compara la población histórica (referencia) con cada ventana nueva usando "
               "KS, PSI, Jensen-Shannon y chi-cuadrado.")

    @st.cache_resource
    def _artefactos():
        return cargar_artefactos()

    @st.cache_data
    def _datos():
        return cargar_datos_monitoreo()

    @st.cache_data(show_spinner="Calculando métricas de drift...")
    def _monitoreo(meses_ref, periodicidad, muestra, simular, _modelo, _pre, _cfg_modelo, _df):
        return ejecutar_monitoreo(_df, _modelo, _pre, _cfg_modelo,
                                  {"meses_referencia": meses_ref, "periodicidad": periodicidad,
                                   "muestra_por_ventana": muestra}, simular)

    try:
        modelo, pre, cfg_modelo = _artefactos()
        df = _datos()
    except Exception as e:  # falta correr model_training o la base
        st.error(f"No se pudieron cargar el modelo o los datos: {e}")
        st.info("Primero ejecuta `src/model_training.ipynb` (genera `salidas/`) y verifica "
                "que `Base_de_datos.xlsx` esté en la raíz del proyecto.")
        st.stop()

    # ---- Barra lateral: parámetros del monitoreo ----
    st.sidebar.header("Parámetros")
    meses_ref = st.sidebar.slider("Meses de referencia (histórico)", 3, 12,
                                  CONFIG_MONITOREO["meses_referencia"])
    periodicidad = st.sidebar.radio("Periodicidad de las ventanas", ["M", "Q", "W"],
                                    format_func=lambda x: {"M": "Mensual", "Q": "Trimestral",
                                                           "W": "Semanal"}[x])
    muestra = st.sidebar.slider("Tamaño de la muestra por ventana", 100, 1000,
                                CONFIG_MONITOREO["muestra_por_ventana"], step=50)
    simular = st.sidebar.checkbox("Simular drift (demo)",
                                  help="Deteriora artificialmente los últimos 3 meses para "
                                       "ver cómo reaccionan las alertas.")
    try:
        res = _monitoreo(meses_ref, periodicidad, muestra, simular,
                         modelo, pre, cfg_modelo, df)
    except ValueError as e:
        st.warning(str(e))
        st.stop()
    cfg, drift, resumen = res["cfg"], res["drift"], res["resumen"]
    if st.sidebar.button("💾 Guardar esta ejecución en el log"):
        guardar_logs(res)
        st.sidebar.success("Resultados agregados a salidas/monitoreo_*.csv")
    if simular:
        st.sidebar.warning("Datos simulados: no guardes esta ejecución como real.")

    ventanas = resumen["ventana"].tolist()
    ventana = st.select_slider("Ventana a analizar", options=ventanas, value=ventanas[-1])
    fila = resumen[resumen["ventana"] == ventana].iloc[0]
    d = drift[drift["ventana"] == ventana].copy()
    ref_stats = res["ref_stats"]

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        ["🚦 Resumen", "📊 Drift por variable", "📈 Distribuciones", "⏱ Evolución", "📂 Logs"])

    # ---- Resumen: semáforo, indicadores y recomendaciones ----
    with tab1:
        st.subheader(f"{ICONOS[fila['estado']]} Estado de {ventana}: {fila['estado'].upper()}")
        st.caption(f"Muestra de la ventana: {int(fila['n_muestra'])} de {int(fila['n_ventana'])} préstamos.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Variables en rojo", f"{int(fila['vars_rojas'])} / {len(d)}")
        c2.metric("Variables en amarillo", int(fila["vars_amarillas"]))
        c3.metric("Tasa de rechazo", f"{fila['tasa_rechazo']:.1%}",
                  f"{(fila['tasa_rechazo'] - ref_stats['tasa_rechazo']) * 100:+.1f} pp vs referencia",
                  delta_color="off")
        c4.metric("Morosidad real (muestra)", f"{fila['tasa_mora_real']:.1%}",
                  f"{(fila['tasa_mora_real'] - ref_stats['tasa_mora_real']) * 100:+.1f} pp vs referencia",
                  delta_color="off")
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=fila["pct_rojas"] * 100,
            number={"suffix": " %"}, title={"text": "% de variables en rojo"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#333"},
                   "steps": [{"range": [0, cfg["pct_rojas_critico"] * 50], "color": COLORES["verde"]},
                             {"range": [cfg["pct_rojas_critico"] * 50, cfg["pct_rojas_critico"] * 100],
                              "color": COLORES["amarillo"]},
                             {"range": [cfg["pct_rojas_critico"] * 100, 100], "color": COLORES["rojo"]}],
                   "threshold": {"line": {"color": "black", "width": 3},
                                 "value": cfg["pct_rojas_critico"] * 100}}))
        gauge.update_layout(height=260, margin=dict(t=60, b=10))
        st.plotly_chart(gauge, width="stretch")
        st.caption(f"Umbral crítico: {cfg['pct_rojas_critico']:.0%} de las variables en rojo. "
                   f"Referencia: {ref_stats['n']:,} préstamos "
                   f"({ref_stats['desde']:%Y-%m-%d} a {ref_stats['hasta']:%Y-%m-%d}).")
        st.subheader("Recomendaciones")
        for nivel, texto in recomendaciones(fila, drift, ref_stats, cfg):
            {"rojo": st.error, "amarillo": st.warning, "verde": st.success}[nivel](texto)

    # ---- Tabla de drift por variable ----
    with tab2:
        st.subheader(f"Métricas por variable · {ventana}")
        orden = (d.assign(_o=d["estado"].map(ORDEN_ESTADO))
                  .sort_values(["_o", "psi"], ascending=[False, False]).drop(columns="_o"))
        vista = orden.drop(columns=["ejecucion"], errors="ignore").copy()
        vista.insert(1, "semáforo", vista["estado"].map(ICONOS))
        for c in ["ks_stat", "ks_pvalue", "psi", "js", "chi2_stat", "chi2_pvalue"]:
            vista[c] = vista[c].map(lambda v: "—" if pd.isna(v) else f"{v:.3f}")
        for c in ["nulos_ref", "nulos_act"]:
            vista[c] = vista[c].map(lambda v: "—" if pd.isna(v) else f"{v:.1%}")
        st.dataframe(vista, width="stretch", hide_index=True)
        st.caption("KS aplica a numéricas; chi-cuadrado a categóricas; PSI y JS a ambas. "
                   "Rojo: PSI ≥ 0,25 o JS ≥ 0,20. Amarillo: PSI ≥ 0,10, JS ≥ 0,10, "
                   f"p-valor < {cfg['alpha']} o cambio de nulos ≥ {cfg['delta_nulos_amarillo']:.0%}.")
        barras = px.bar(d.sort_values("psi"), x="psi", y="variable", color="estado",
                        color_discrete_map=COLORES, orientation="h",
                        title="PSI por variable (barras de riesgo)")
        barras.add_vline(x=cfg["psi_amarillo"], line_dash="dot", line_color="#f2c200")
        barras.add_vline(x=cfg["psi_rojo"], line_dash="dot", line_color="#d62728")
        barras.update_layout(height=max(380, 24 * len(d)))
        st.plotly_chart(barras, width="stretch")

    # ---- Distribución histórica vs actual ----
    with tab3:
        variable = st.selectbox("Variable", d["variable"].tolist())
        actual = res["predicciones"]
        actual = actual[actual["ventana"] == ventana]
        r, a = res["referencia"][variable], actual[variable]
        info = d[d["variable"] == variable].iloc[0]
        st.markdown(f"{ICONOS[info['estado']]} **{variable}** · PSI {info['psi']:.3f} · "
                    f"JS {info['js']:.3f}")
        if variable in res["numericas"]:
            positivas = (r.dropna() > 0).all() and (a.dropna() > 0).all()
            usar_log = positivas and st.checkbox(
                "Escala logarítmica (log10) en el eje X", key=f"log_{variable}",
                value=bool(r.dropna().skew() > 3),
                help="Útil para montos muy asimétricos, donde unos pocos valores enormes "
                     "aplastan el resto del gráfico.")
            if usar_log:
                r, a = np.log10(r.dropna()), np.log10(a.dropna())
            conj = pd.concat([r, a]).dropna()
            lo, hi = conj.quantile(0.005), conj.quantile(0.995)
            bins = dict(start=lo, end=hi, size=(hi - lo) / 30 if hi > lo else 1)
            fig = go.Figure()
            for x, nombre in ((r, "Referencia"), (a, f"Actual ({ventana})")):
                fig.add_histogram(x=x, name=nombre, histnorm="percent", opacity=0.55, xbins=bins)
            fig.update_layout(barmode="overlay", yaxis_title="% de préstamos",
                              xaxis_title=f"log10({variable})" if usar_log else variable)
            fig.update_xaxes(range=[lo, hi])
            st.caption("El eje X se recorta a los percentiles 0,5 y 99,5 para que la cola "
                       "extrema no aplaste el gráfico.")
        else:
            prop = pd.concat([
                r.astype(str).value_counts(normalize=True).rename("proporción").to_frame()
                 .assign(grupo="Referencia"),
                a.astype(str).value_counts(normalize=True).rename("proporción").to_frame()
                 .assign(grupo=f"Actual ({ventana})")]).reset_index()
            prop.columns = ["categoría", "proporción", "grupo"]
            fig = px.bar(prop, x="categoría", y="proporción", color="grupo", barmode="group")
        fig.update_layout(title="Distribución histórica vs actual")
        st.plotly_chart(fig, width="stretch")

    # ---- Análisis temporal ----
    with tab4:
        st.subheader("Evolución del drift")
        pivote = drift.pivot(index="variable", columns="ventana", values="psi")
        mapa = px.imshow(pivote, aspect="auto", zmin=0, zmax=0.4, color_continuous_scale="YlOrRd",
                         labels=dict(color="PSI"), title="PSI por variable y ventana")
        mapa.update_yaxes(dtick=1)  # muestra el nombre de todas las variables
        mapa.update_layout(height=max(450, 28 * len(pivote)))
        st.plotly_chart(mapa, width="stretch")
        c1, c2 = st.columns(2)
        lin = px.line(resumen, x="ventana", y="psi_medio", markers=True,
                      title="PSI medio por ventana")
        lin.add_hline(y=cfg["psi_amarillo"], line_dash="dot", line_color="#f2c200")
        c1.plotly_chart(lin, width="stretch")
        rech = go.Figure(go.Scatter(x=resumen["ventana"], y=resumen["tasa_rechazo"],
                                    mode="lines+markers", name="Tasa de rechazo"))
        rech.add_hline(y=ref_stats["tasa_rechazo"], line_dash="dot",
                       annotation_text="referencia")
        rech.update_layout(title="Tasa de rechazo por ventana", yaxis_tickformat=".1%")
        c2.plotly_chart(rech, width="stretch")
        alertas = resumen[resumen["cambio_abrupto"] | resumen["tendencia_creciente"]]
        if alertas.empty:
            st.success("No se detectan cambios abruptos ni tendencias crecientes.")
        else:
            st.warning("Ventanas con cambio abrupto o tendencia creciente del PSI medio:")
            st.dataframe(alertas[["ventana", "psi_medio", "salto_psi_medio", "cambio_abrupto",
                                  "tendencia_creciente", "estado"]].round(3),
                         width="stretch", hide_index=True)

    # ---- Logs ----
    with tab5:
        st.subheader("Datos con pronósticos (muestra de la ventana)")
        st.dataframe(res["predicciones"][res["predicciones"]["ventana"] == ventana].head(200),
                     width="stretch", hide_index=True)
        st.download_button("📥 Descargar muestra de la ventana (CSV)",
                           res["predicciones"][res["predicciones"]["ventana"] == ventana]
                           .to_csv(index=False), file_name=f"predicciones_{ventana}.csv")
        for nombre in ("monitoreo_resumen", "monitoreo_drift", "monitoreo_predicciones"):
            ruta = os.path.join(SALIDAS, f"{nombre}.csv")
            if os.path.exists(ruta):
                st.markdown(f"**`salidas/{nombre}.csv`** (últimas filas del log guardado)")
                st.dataframe(pd.read_csv(ruta).tail(10), width="stretch", hide_index=True)
            else:
                st.caption(f"Aún no existe salidas/{nombre}.csv: guarda una ejecución desde la barra lateral.")


def _en_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        try:
            return get_script_run_ctx(suppress_warning=True) is not None
        except TypeError:  # versiones antiguas de Streamlit
            return get_script_run_ctx() is not None
    except Exception:
        return False


if __name__ == "__main__":
    if _en_streamlit():
        app()
    else:
        main()
