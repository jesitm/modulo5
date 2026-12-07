"""Despliegue del modelo como API (v1.3.0).

Núcleo del despliegue: carga el modelo ganador (el que dejó model_training en
salidas/), recibe préstamos, aplica el mismo preprocesamiento del entrenamiento y
devuelve, para cada uno, el puntaje de "no paga a tiempo", la predicción con el
umbral de negocio ajustado y la decisión (aprobar / rechazar).

Endpoints
    GET  /health          estado del servicio
    GET  /modelo          modelo cargado, umbral, columnas esperadas y supuestos de negocio
    POST /predict         un préstamo (objeto JSON) o un lote: {"data": [{...}, ...]}
    POST /predict_batch   varios préstamos en una sola solicitud: {"registros": [{...}, ...]}
    POST /predict_csv     varios préstamos desde un archivo CSV (multipart/form-data)
    GET  /evaluation      gráfico comparativo de los modelos (salidas/comparacion_modelos.png)
    Documentación interactiva: http://localhost:8000/docs

Los datos se envían con los valores originales (sin transformar): el servicio
aplica la limpieza y el preprocesador guardado. Las columnas ausentes o nulas se
imputan como en el entrenamiento y se informan en "advertencias".

Uso local:   python src/model_deploy.py        (o: uvicorn model_deploy:app --app-dir src)
Docker:      docker build -t api-creditos .
             docker run -d -p 8000:8000 --name api-creditos-container api-creditos

Variables de entorno: MODEL_DIR (carpeta con config_modelo.json, modelo_*.joblib y
preprocessor.joblib; por defecto ../salidas) y MAX_REGISTROS (tope por solicitud, 5000).
"""
import csv
import importlib.util
import io
import json
import logging
import os
import sys
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(BASE_DIR, "..", "salidas"))
MAX_REGISTROS = int(os.environ.get("MAX_REGISTROS", "5000"))
VERSION_API = "1.3.0"

from ft_engineering import COLUMNAS_CATEGORIC, EDAD_MAXIMA, TENDENCIAS_VALIDAS  # noqa: E402

logger = logging.getLogger("api_creditos")
VALORES_NULOS = ["NA", "N/A", "null", "NULL", "?", "Sin dato", ""]  # igual que la limpieza del EDA
COLUMNAS_TEXTO = COLUMNAS_CATEGORIC   # tipo_laboral y tendencia_ingresos llegan como texto
# tipo_credito es un código numérico (4, 6, 9, 10) y el preprocesador lo espera como número


# Ejemplos que aparecen precargados en /docs (datos reales: un caso de alto riesgo y uno normal)
EJEMPLO_ALTO_RIESGO = {'capital_prestado': 8400000.0, 'plazo_meses': 36, 'edad_cliente': 46.0, 'salario_cliente': 1820000, 'total_otros_prestamos': 0, 'cuota_pactada': 283528, 'puntaje_datacredito': 857.0, 'cant_creditosvigentes': 0, 'huella_consulta': 3, 'saldo_mora': 0.0, 'saldo_total': 0.0, 'saldo_principal': None, 'saldo_mora_codeudor': None, 'creditos_sectorFinanciero': 0, 'creditos_sectorCooperativo': 0, 'creditos_sectorReal': 0, 'promedio_ingresos_datacredito': None, 'tipo_laboral': 'Independiente', 'tendencia_ingresos': None, 'tipo_credito': 4}
EJEMPLO_NORMAL = {'capital_prestado': 1477080.0, 'plazo_meses': 12, 'edad_cliente': 52.0, 'salario_cliente': 2000000, 'total_otros_prestamos': 500000, 'cuota_pactada': 115901, 'puntaje_datacredito': 761.0, 'cant_creditosvigentes': 3, 'huella_consulta': 2, 'saldo_mora': 0.0, 'saldo_total': 31104.0, 'saldo_principal': 31104.0, 'saldo_mora_codeudor': 0.0, 'creditos_sectorFinanciero': 0, 'creditos_sectorCooperativo': 1, 'creditos_sectorReal': 1, 'promedio_ingresos_datacredito': 1043556.0, 'tipo_laboral': 'Empleado', 'tendencia_ingresos': 'Decreciente', 'tipo_credito': 4}


class ErrorDeEntrada(ValueError):
    """Los datos recibidos no son válidos (la API responde 422)."""


# ======================================================================
# 1. Carga del modelo
# ======================================================================
@lru_cache(maxsize=1)
def cargar_artefactos(carpeta: str | None = None) -> dict:
    """Carga una sola vez el modelo ganador, el preprocesador y la configuración."""
    carpeta = os.path.abspath(carpeta or MODEL_DIR)
    ruta_cfg = os.path.join(carpeta, "config_modelo.json")
    if not os.path.exists(ruta_cfg):
        raise FileNotFoundError(
            f"No se encontró {ruta_cfg}. Ejecuta src/model_training.ipynb para generarlo "
            "o indica la carpeta con la variable de entorno MODEL_DIR.")
    with open(ruta_cfg, encoding="utf-8") as f:
        cfg = json.load(f)
    modelo = joblib.load(os.path.join(carpeta, f"modelo_{cfg['modelo']}.joblib"))
    pre = joblib.load(os.path.join(carpeta, "preprocessor.joblib"))
    columnas = list(pre.feature_names_in_)
    logger.info("Modelo %s cargado (umbral %.4f, %d columnas)",
                cfg["modelo"], cfg["umbral"], len(columnas))
    return {"modelo": modelo, "pre": pre, "cfg": cfg, "columnas": columnas}


# ======================================================================
# 2. Preparación de los datos y predicción (sin dependencia de FastAPI)
# ======================================================================
def _a_numerico(serie: pd.Series, columna: str) -> pd.Series:
    num = pd.to_numeric(serie, errors="coerce")
    malos = serie.notna() & num.isna()
    if malos.any():
        filas = [int(i) for i in serie.index[malos][:5]]
        raise ErrorDeEntrada(f"'{columna}' debe ser numérica y hay valores no válidos "
                             f"(registros {filas}).")
    return num


def preparar_dataframe(df: pd.DataFrame, columnas: list[str]):
    """Deja el DataFrame con las columnas del modelo y la misma limpieza del entrenamiento.

    Devuelve (X, columnas_faltantes, columnas_ignoradas). No elimina filas: cada
    registro recibido recibe una predicción.
    """
    df = df.replace(VALORES_NULOS, np.nan)
    faltantes = [c for c in columnas if c not in df.columns]
    ignoradas = [c for c in df.columns if c not in columnas]
    if len(faltantes) == len(columnas):
        raise ErrorDeEntrada("Ninguna de las columnas esperadas está en los datos. "
                             f"Columnas del modelo: {columnas}")
    for c in faltantes:
        df[c] = np.nan
    X = df[columnas].copy()
    for c in columnas:
        if c in COLUMNAS_TEXTO:
            X[c] = X[c].where(X[c].isna(), X[c].astype(str))
        else:
            X[c] = _a_numerico(X[c], c)
    if "edad_cliente" in X:   # edades imposibles -> nulo (se imputa con la mediana)
        X.loc[X["edad_cliente"] > EDAD_MAXIMA, "edad_cliente"] = np.nan
    if "tendencia_ingresos" in X:   # valores inválidos -> nulo
        X["tendencia_ingresos"] = X["tendencia_ingresos"].where(
            X["tendencia_ingresos"].isin(TENDENCIAS_VALIDAS), np.nan)
    return X, faltantes, ignoradas


def preparar_registros(registros: Any, columnas: list[str]):
    """Valida una lista de registros (diccionarios) y los convierte en DataFrame listo para el modelo."""
    if not isinstance(registros, list) or not registros:
        raise ErrorDeEntrada("Se necesita una lista con al menos un registro.")
    if len(registros) > MAX_REGISTROS:
        raise ErrorDeEntrada(f"Máximo {MAX_REGISTROS} registros por solicitud "
                             f"(se enviaron {len(registros)}).")
    if not all(isinstance(r, dict) for r in registros):
        raise ErrorDeEntrada("Cada registro debe ser un objeto JSON con las columnas del modelo.")
    return preparar_dataframe(pd.DataFrame(registros), columnas)


def predecir(X: pd.DataFrame, art: dict) -> list[dict]:
    """Puntaje de 'no paga' y decisión con el umbral de negocio ajustado."""
    modelo, pre, umbral = art["modelo"], art["pre"], art["cfg"]["umbral"]
    Xt = pd.DataFrame(pre.transform(X), columns=pre.get_feature_names_out(), index=X.index)
    if hasattr(modelo, "predict_proba"):
        score = modelo.predict_proba(Xt)[:, list(modelo.classes_).index(0)]
    else:
        score = -modelo.decision_function(Xt)
    resultados = []
    for i, s in enumerate(score):
        paga = int(s < umbral)   # 0 = rechaza (se predice que no paga), 1 = aprueba
        resultados.append({"indice": i, "score_no_pago": round(float(s), 6),
                           "prediccion": paga, "decision": "aprobar" if paga else "rechazar"})
    return resultados


def armar_respuesta(resultados: list[dict], art: dict, faltantes: list[str],
                    ignoradas: list[str]) -> dict:
    advertencias = []
    if faltantes:
        advertencias.append("Columnas ausentes (se imputan como en el entrenamiento): "
                            + ", ".join(faltantes))
    if ignoradas:
        advertencias.append("Columnas ignoradas (el modelo no las usa): " + ", ".join(ignoradas))
    return {"modelo": art["cfg"]["modelo"], "umbral": art["cfg"]["umbral"],
            "n": len(resultados), "predicciones": resultados,
            "predictions": [r["prediccion"] for r in resultados],   # 0 = rechaza, 1 = aprueba
            "advertencias": advertencias}


def predecir_registros(registros: Any, art: dict | None = None) -> dict:
    """Atajo: valida, predice y arma la respuesta de una lista de registros."""
    art = art or cargar_artefactos()
    X, faltantes, ignoradas = preparar_registros(registros, art["columnas"])
    return armar_respuesta(predecir(X, art), art, faltantes, ignoradas)


# ======================================================================
# 3. Servicio web (FastAPI)
# ======================================================================
def crear_app():
    from fastapi import Body, FastAPI, File, HTTPException, UploadFile
    from fastapi.responses import Response

    art = cargar_artefactos()   # si falta el modelo, el servicio no arranca y lo dice claro
    app = FastAPI(
        title="API de scoring de créditos",
        version=VERSION_API,
        description="Predice si un cliente pagará su crédito a tiempo y aplica el umbral de "
                    "decisión ajustado por valor de negocio. Admite registros sueltos, lotes "
                    "en JSON y archivos CSV.")

    def _error(e: ErrorDeEntrada):
        logger.warning("Solicitud rechazada: %s", e)
        return HTTPException(status_code=422, detail=str(e))

    def _salida(res: dict, formato: str):
        if formato == "csv":
            return Response(content=pd.DataFrame(res["predicciones"]).to_csv(index=False),
                            media_type="text/csv")
        return res

    @app.get("/health")
    def health():
        return {"estado": "ok", "modelo": art["cfg"]["modelo"], "version_api": VERSION_API}

    @app.get("/modelo")
    def info_modelo():
        return {"modelo": art["cfg"]["modelo"], "umbral": art["cfg"]["umbral"],
                "config_negocio": art["cfg"].get("config_negocio"),
                "columnas_esperadas": art["columnas"], "max_registros": MAX_REGISTROS,
                "version_api": VERSION_API,
                "interpretacion": "prediccion 0 = rechazar (no pagaría a tiempo), "
                                  "1 = aprobar; score_no_pago >= umbral => rechazar"}

    @app.post("/predict")
    def predict(cuerpo: dict[str, Any] = Body(..., examples=[EJEMPLO_ALTO_RIESGO, EJEMPLO_NORMAL]),
                formato: str = "json"):
        """Un préstamo (objeto JSON con las columnas del modelo) o un lote:
        {"data": [{...}, {...}]} (también se acepta la clave "registros")."""
        lote = cuerpo.get("data", cuerpo.get("registros"))
        try:
            if isinstance(lote, list):
                res = predecir_registros(lote, art)
                logger.info("predict (lote): %d registros", res["n"])
                return _salida(res, formato)
            res = predecir_registros([cuerpo], art)
        except ErrorDeEntrada as e:
            raise _error(e)
        return {**res["predicciones"][0], "modelo": res["modelo"], "umbral": res["umbral"],
                "advertencias": res["advertencias"]}

    @app.get("/evaluation")
    def evaluation():
        """Gráfico comparativo de los modelos (train vs test) generado por model_evaluation."""
        ruta = os.path.join(os.path.abspath(MODEL_DIR), "comparacion_modelos.png")
        if not os.path.exists(ruta):
            raise HTTPException(status_code=404, detail="No existe salidas/comparacion_modelos.png. "
                                "Ejecuta python src/model_evaluation.py para generarlo.")
        with open(ruta, "rb") as f:
            return Response(content=f.read(), media_type="image/png")

    @app.post("/predict_batch")
    def predict_batch(lote: dict[str, Any] = Body(..., examples=[
            {"registros": [EJEMPLO_ALTO_RIESGO, EJEMPLO_NORMAL]}]), formato: str = "json"):
        """Varios préstamos en una solicitud: {"registros": [{...}, {...}]}.
        Con ?formato=csv devuelve las predicciones en CSV."""
        try:
            res = predecir_registros(lote.get("registros"), art)
        except ErrorDeEntrada as e:
            raise _error(e)
        logger.info("predict_batch: %d registros", res["n"])
        return _salida(res, formato)

    # La carga de archivos necesita el paquete python-multipart
    if (importlib.util.find_spec("python_multipart") is not None
            or importlib.util.find_spec("multipart") is not None):
        @app.post("/predict_csv")
        async def predict_csv(archivo: UploadFile = File(...), formato: str = "json"):
            """Varios préstamos desde un CSV con las columnas del modelo (separador , o ;)."""
            contenido = await archivo.read()
            try:
                if not contenido.strip():
                    raise ErrorDeEntrada("El archivo está vacío.")
                df = pd.read_csv(io.BytesIO(contenido), sep=None, engine="python")
                if len(df) > MAX_REGISTROS:
                    raise ErrorDeEntrada(f"Máximo {MAX_REGISTROS} registros por solicitud "
                                         f"(el archivo tiene {len(df)}).")
                if df.empty:
                    raise ErrorDeEntrada("El archivo no tiene filas.")
                X, faltantes, ignoradas = preparar_dataframe(df, art["columnas"])
                res = armar_respuesta(predecir(X, art), art, faltantes, ignoradas)
            except ErrorDeEntrada as e:
                raise _error(e)
            except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError,
                    csv.Error) as e:
                raise HTTPException(status_code=422, detail=f"No se pudo leer el CSV: {e}")
            logger.info("predict_csv: %d registros (%s)", res["n"], archivo.filename)
            return _salida(res, formato)

    return app


try:
    app = crear_app()
except ImportError:   # FastAPI no está instalado: las funciones de predicción siguen disponibles
    app = None

if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
