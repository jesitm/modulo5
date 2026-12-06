# Módulo 5 · Predicción de pago a tiempo, umbral de negocio

Proyecto de *machine learning* supervisado para una entidad de crédito. El modelo estima si un cliente **pagará su préstamo a tiempo** y define, con una métrica de negocio, a partir de qué riesgo conviene **rechazar** un crédito. Además, un trabajo de **monitoreo** vigila si la población de clientes cambia (*data drift*) y puede afectar al modelo.

## Caso de negocio

Cuando una entidad otorga un crédito puede equivocarse de dos maneras, y cada error cuesta distinto:

| Decisión | Si el cliente **no paga a tiempo** | Si el cliente **paga a tiempo** |
|---|---|---|
| **Rechazar** (el modelo predice "no paga") | Se evita una pérdida | Se pierde el margen del crédito |
| **Aprobar** | Se asume la pérdida | Se gana el margen |

Un modelo que rechaza demasiado destruye valor, porque pierde buenos clientes. Uno que rechaza poco no protege de las pérdidas. Por eso el modelo no se evalúa solo con métricas estadísticas: el **umbral de decisión** se elige para maximizar un **valor de negocio**.

### Métrica de negocio

Frente a la referencia de aprobar a todos (valor 0):

- Rechazar a un cliente que no pagaba: `+ capital × pérdida` (pérdida evitada).
- Rechazar a un cliente que sí pagaba: `− capital × margen` (margen perdido).

> ⚠️ **Supuestos.** La base no trae márgenes ni pérdidas reales, y la cuota por el plazo no alcanza a cubrir el capital en el 91 % de los casos, así que no se pueden derivar de los datos. Se asumen **pérdida = 30 %** y **margen = 10 %** del capital. Están en `CONFIG_NEGOCIO` (`model_training.ipynb`) y todo el flujo se recalcula al cambiarlos. Conviene validarlos con el área de negocio.

## Datos

`Base_de_datos.xlsx`: 10.763 préstamos (de noviembre de 2024 a abril de 2026) y 23 columnas con datos del crédito, del cliente y de su historial en centrales de riesgo.

- **Target** `Pago_atiempo`: 1 = paga a tiempo, 0 = no paga. Está muy desbalanceado: ~95 % paga y ~5 % no.
- **Nulos:** `promedio_ingresos_datacredito` y `tendencia_ingresos` tienen ~27 %.
- Tras la limpieza quedan 10.760 filas: 8.608 para entrenar y 2.152 para evaluar (102 morosos).

## Estructura del proyecto

```
modulo5/
├── Base_de_datos.xlsx          # datos de entrada
├── requirements.txt            # dependencias
├── README.md
├── docs/                       # imágenes del README (resultados y app de monitoreo)
├── salidas/                    # gráficos, tablas y configuración del modelo (2do avance, versionados)
└── src/
    ├── cargar_datos.py         # lectura de la base
    ├── comprension_eda.ipynb   # análisis exploratorio y calidad de datos
    ├── ft_engineering.py       # limpieza, split y preprocesamiento (v1.0.1)
    ├── model_training.ipynb    # entrenamiento, umbral y selección (v1.1.2)
    ├── model_evaluation.py     # tablas y gráficos comparativos (v1.1.2)
    └── model_monitoring.py     # monitoreo, data drift y app Streamlit (v1.2.0)
```

## Versiones

Cada versión está marcada con un *tag* de Git que apunta al commit correspondiente.

| Tag | Contenido |
|---|---|
| `v1.0.0` | Estructura inicial del proyecto |
| `v1.0.1` | **Ingeniería de características** (`ft_engineering.py`, `cargar_datos.py`) |
| `v1.1.0` | Se agrega `model_evaluation.py` |
| `v1.1.1` | Actualización del EDA, `model_training`, `.gitignore` y requirements |
| `v1.1.2` | **Entrenamiento y evaluación de modelos** con umbral de negocio (2do avance) |
| `v1.1.3` | Salidas versionadas (`salidas/`), `.gitignore` y `requirements.txt` |
| `v1.1.4` | README y documentación del 2do avance |
| `v1.2.0` | **Monitoreo y data drift** (`model_monitoring.py`) y aplicación en Streamlit (3er avance) |

## Instalación

Requiere **Python 3.10 o superior**. Las dependencias del monitoreo (`streamlit`, `scipy`, `plotly`) están en `requirements.txt`.

```bash
python -m venv venv
source venv/bin/activate        # en Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Cómo ejecutarlo

Los pasos van en este orden, porque cada uno usa lo que genera el anterior:

| # | Qué | Comando |
|---|---|---|
| 1 | Análisis exploratorio | abrir `src/comprension_eda.ipynb` |
| 2 | Entrenar, ajustar el umbral y guardar el modelo | ejecutar `src/model_training.ipynb` (Run All) |
| 3 | Tabla resumen y gráficos | `python src/model_evaluation.py` |
| 4 | Monitoreo y data drift (aplicación) | `streamlit run src/model_monitoring.py` |
| 4b | Monitoreo por consola (guarda los logs) | `python src/model_monitoring.py` |


Los resultados se guardan en `salidas/`. El paso 2 genera el modelo ganador, el preprocesador y `config_modelo.json` (con el umbral), que necesita el monitoreo.

## Proceso

1. **EDA** (`comprension_eda.ipynb`): detecta problemas de calidad y relaciones con el target. Ejemplos: edades imposibles, tipos de crédito casi sin uso y tendencias de ingresos con valores inválidos.
2. **Ingeniería de características** (`ft_engineering.py`): limpieza según el EDA, división 80/20 estratificada y `ColumnTransformer` (numéricas con imputación por mediana, categóricas con imputación por moda más *OneHot*, ordinal con *OrdinalEncoder*). El preprocesador se ajusta **solo con train**, para no filtrar información del test.
3. **Entrenamiento** (`model_training.ipynb`): regresión logística, SVC lineal, árbol de decisión, random forest y XGBoost, todos con manejo del desbalance de clases.
4. **Ajuste del umbral:** para cada modelo se busca el umbral que maximiza el valor de negocio, con predicciones **fuera de muestra** (validación cruzada) sobre train. El conjunto de test se usa una sola vez, para medir el resultado.
5. **Selección:** se elige el modelo con mayor valor de negocio fuera de muestra, sin mirar test.
6. **Monitoreo** (`model_monitoring.py`): con el modelo y el umbral elegidos se pronostican los préstamos nuevos y se mide, por períodos, cuánto cambió la población frente a un histórico de referencia (ver la sección siguiente).

## Resultados

Sobre 2.152 clientes de test, con el **umbral ajustado**:

| Modelo | Rechaza | Recall (no paga) | Precisión | Valor de negocio | ROC AUC |
|---|---|---|---|---|---|
| **random_forest** (seleccionado) | 29 | 0,08 | 0,28 | **+3,7 M** | 0,69 |
| decision_tree | 10 | 0,04 | 0,40 | +2,5 M | 0,61 |
| xgboost | 39 | 0,07 | 0,18 | +0,4 M | 0,65 |
| svc | 0 | 0,00 | — | 0,0 M | 0,68 |
| logistic | 7 | 0,01 | 0,14 | −0,6 M | 0,68 |

Efecto del umbral sobre el valor de negocio en test (en millones):

| Modelo | Umbral por defecto | Umbral ajustado |
|---|---|---|
| random_forest | −50,9 | +3,7 |
| decision_tree | −125,9 | +2,5 |
| xgboost | −12,3 | +0,4 |
| logistic | −143,7 | −0,6 |
| svc | −144,9 | 0,0 |


### Tabla resumen y gráficos comparativos

La tabla resumen completa (métricas en test con el umbral ajustado, brecha de recall entre train y test, y umbral de cada modelo) está en [`salidas/tabla_resumen.csv`](salidas/tabla_resumen.csv). La comparación entre el umbral por defecto y el ajustado está en [`salidas/comparacion_umbral.csv`](salidas/comparacion_umbral.csv).

**Comparación de modelos, train vs test.** Una brecha grande entre train y test indica sobreajuste (se ve sobre todo en XGBoost y random forest):

![Comparación de modelos](salidas/comparacion_modelos.png)

**Curvas ROC en test** (clase positiva: no paga):

![Curvas ROC](salidas/curvas_roc.png)

**Matriz de confusión del modelo seleccionado** (random forest, umbral ajustado):

![Matriz de confusión](salidas/matriz_confusion.png)

**Valor de negocio según el umbral:**

![Valor de negocio según el umbral](salidas/valor_vs_umbral.png)

## Monitoreo y data drift

Un modelo entrenado con datos del pasado puede perder desempeño si cambian los clientes que llegan. `model_monitoring.py` compara periódicamente los préstamos nuevos con un período de referencia, calcula métricas de *data drift* y genera alertas y recomendaciones.

### Cómo funciona

1. **Pronósticos:** se predice cada préstamo con el modelo ganador (random forest) y su umbral ajustado. Datos y pronósticos quedan en una tabla (`salidas/monitoreo_predicciones.csv`).
2. **Referencia y ventanas:** los **primeros 6 meses** son el histórico (7.525 préstamos, del 26/11/2024 al 26/05/2025). Los períodos posteriores son las ventanas a monitorear, **mensuales** por defecto (también trimestrales o semanales). En cada ventana se toma una muestra de hasta 500 préstamos, con semilla fija.
3. **Métricas por variable** (las 20 que usa el modelo, con sus valores originales, antes del *OneHot*):

| Métrica | Se aplica a | Qué mide |
|---|---|---|
| Kolmogorov-Smirnov (KS) | numéricas | distancia máxima entre las dos distribuciones y su p-valor |
| PSI (Population Stability Index) | numéricas y categóricas | cambio de la proporción de clientes en cada tramo (deciles de la referencia) |
| Jensen-Shannon | numéricas y categóricas | divergencia entre las dos distribuciones (0 a 1) |
| Chi-cuadrado | categóricas | si cambió la frecuencia de las categorías (p-valor) |

4. **Semáforo por variable:**

| Estado | Regla |
|---|---|
| 🔴 Rojo | PSI ≥ 0,25 o Jensen-Shannon ≥ 0,20 |
| 🟡 Amarillo | PSI ≥ 0,10, Jensen-Shannon ≥ 0,10, p-valor (KS o chi-cuadrado) < 0,05, o cambio de 10 puntos en el % de nulos |
| 🟢 Verde | ninguna de las anteriores |

5. **Estado de la ventana:** rojo si el **15 % o más de las variables** (3 de 20) están en rojo, que es el umbral crítico; amarillo si hay al menos una variable en rojo o el 30 % está en amarillo; verde en el resto. Los umbrales están en `CONFIG_MONITOREO`, al inicio del archivo.
6. **Alertas y recomendaciones automáticas:** variables a revisar, sugerencia de reentrenar si se supera el umbral crítico, cambio de la tasa de rechazo (solo si es significativo, con una prueba binomial), cambio en el % de nulos, **cambio abrupto** (el PSI medio salta 0,05 o más entre ventanas), **tendencia creciente** (el PSI medio sube en ventanas consecutivas) y aviso de **muestra pequeña** (menos de 100 préstamos).

> Con 20 variables y p-valores de 0,05 se esperan algunas alarmas amarillas por azar. Por eso el estado rojo se define con PSI y Jensen-Shannon, y no con los p-valores.

### Aplicación en Streamlit

```bash
streamlit run src/model_monitoring.py
```

En la barra lateral se eligen los meses de referencia, la periodicidad y el tamaño de la muestra. Hay un casillero **Simular drift (demo)**, que deteriora los últimos 3 meses para ver cómo reaccionan las alertas, y un botón para guardar la ejecución en los logs (`salidas/monitoreo_*.csv`). Tiene cinco pestañas:

- **Resumen:** semáforo de la ventana, variables en rojo y amarillo, tasa de rechazo y morosidad frente a la referencia, indicador del % de variables en rojo y recomendaciones.
- **Drift por variable:** tabla con todas las métricas y barras de riesgo del PSI.
- **Distribuciones:** histograma histórico vs actual de cada variable.
- **Evolución:** mapa de calor del PSI por variable y ventana, PSI medio y tasa de rechazo en el tiempo, y detección de cambios abruptos y tendencias.
- **Logs:** datos con sus pronósticos y los logs guardados.

![Resumen de la ventana](docs/monitoreo_resumen.png)

![Métricas por variable](docs/monitoreo_metricas_variable.png)

![PSI por variable](docs/monitoreo_psi_variables.png)

![Distribución histórica vs actual de capital_prestado](docs/monitoreo_distribucion_capital.png)

### Resultados del monitoreo

Ventanas **mensuales** (referencia: 26/11/2024 a 26/05/2025). La de 2025-05 es parcial (solo los últimos días de mayo) y abril de 2026 se omite por tener solo 11 préstamos:

| Ventana | Muestra | Variables en rojo | En amarillo | PSI medio | Tasa de rechazo | Estado |
|---|---|---|---|---|---|---|
| 2025-05 | 185 | 1 | 7 | 0,063 | 3,2 % | 🟡 |
| 2025-06 | 500 | 2 | 5 | 0,069 | 2,0 % | 🟡 |
| 2025-07 | 500 | 2 | 5 | 0,062 | 1,8 % | 🟡 |
| 2025-08 | 500 | 3 | 6 | 0,084 | 1,8 % | 🔴 |
| 2025-09 | 361 | 2 | 4 | 0,079 | 1,7 % | 🟡 |
| 2025-10 | 231 | 2 | 6 | 0,071 | 2,2 % | 🟡 |
| 2025-11 | 166 | 1 | 8 | 0,060 | 1,8 % | 🟡 |
| 2025-12 | 174 | 1 | 9 | 0,070 | 4,6 % | 🟡 |
| 2026-01 | 127 | 2 | 4 | 0,053 | 4,7 % | 🟡 |
| 2026-02 | 76 | 3 | 6 | 0,093 | 5,3 % | 🔴 |
| 2026-03 | 40 | 2 | 9 | 0,098 | 2,5 % | 🟡 |

La tasa de rechazo de la referencia es 2,3 %. Con ventanas **trimestrales**, que tienen más datos:

| Ventana | Muestra | Variables en rojo | En amarillo | PSI medio | Tasa de rechazo | Estado |
|---|---|---|---|---|---|---|
| 2025Q2 | 500 | 2 | 7 | 0,076 | 1,8 % | 🟡 |
| 2025Q3 | 500 | 2 | 4 | 0,062 | 1,6 % | 🟡 |
| 2025Q4 | 500 | 2 | 6 | 0,079 | 3,0 % | 🟡 |
| 2026Q1 | 243 | 3 | 4 | 0,118 | 4,5 % | 🔴 |

![PSI por variable y ventana](docs/monitoreo_evolucion_heatmap.png)

![PSI medio y tasa de rechazo por ventana](docs/monitoreo_evolucion_rechazo.png)

### Hallazgos del monitoreo

1. **Hay drift real y no es un caso aislado.** Según el mapa de calor, `plazo_meses` tuvo un PSI alto de mayo a agosto de 2025 y luego se normalizó. `promedio_ingresos_datacredito` se mantiene alta desde junio de 2025 hasta febrero de 2026 y `total_otros_prestamos` entre agosto y diciembre de 2025. `capital_prestado` sube desde octubre de 2025 y en marzo de 2026 llega a un PSI de 0,353 (rojo): los créditos nuevos se concentran en montos más altos.
2. **Cambió la calidad del dato.** En `promedio_ingresos_datacredito` y `tendencia_ingresos`, que tienen nulos en las mismas filas, el % de nulos pasó de ~27 % en la referencia a 47,5 % en marzo de 2026. Conviene revisar cómo se captura ese dato.
3. **El modelo decide distinto.** La tasa de rechazo, que era ~2 % a mitad de 2025, subió a 4,6–5,3 % entre diciembre de 2025 y febrero de 2026 (referencia: 2,3 %) y volvió a 2,5 % en marzo. Son ventanas con pocos préstamos, por lo que la señal es una alerta y no una conclusión.
4. **La morosidad real no se deterioró en la última ventana:** 5,0 % en marzo de 2026 frente a 5,3 % en la referencia. El drift de las variables todavía no se refleja en la morosidad.
5. **El estado general es amarillo, con picos en rojo.** Dos ventanas mensuales quedan en rojo (agosto de 2025 y febrero de 2026), y el primer trimestre de 2026 también, con 3 variables en rojo, un PSI medio de 0,118 y la recomendación de reentrenar.
6. **Cada vez hay menos datos nuevos.** Se pasa de ~1.100 préstamos por mes hasta mayo de 2025 a 40 en marzo de 2026. En esas ventanas las métricas son poco confiables, y la app lo avisa. Por eso la lectura trimestral es la más sólida.

**Recomendación:** no se justifica reentrenar por la ventana mensual de marzo de 2026 (amarilla y con solo 40 préstamos), pero el trimestre 2026Q1 en rojo indica que hay que **reentrenar cuando se acumulen más datos recientes**, y revalidar el umbral y los supuestos de costos con el área de negocio. En este avance el modelo **no se reentrenó**: el monitoreo solo detecta y recomienda.

## Hallazgos principales

1. **`puntaje` se excluye por fuga de información.** Separa perfectamente a pagadores de no pagadores (los que no pagan tienen `puntaje` ≤ 62,7 y los que pagan ≥ 63,8). Un score así probablemente se calcula conociendo el resultado. Para volver a incluirlo: `ft_engineering(excluir_features=[])`.
2. **Los datos tienen poca señal.** Sin `puntaje`, el ROC AUC ronda 0,61–0,69 y los modelos más flexibles (random forest, XGBoost) memorizan train y generalizan peor.
3. **El umbral por defecto destruye valor.** Con 0,5, la regresión logística rechaza a 766 clientes y pierde 144 M frente a aprobar a todos. Con el umbral ajustado, el mejor punto se alcanza rechazando solo al ~1 % de los clientes más riesgosos.
4. **El mejor modelo cambia según el criterio.** Por recall y ROC AUC ganaba la regresión logística. Con el valor de negocio gana el **random forest**, y en las pruebas de sensibilidad (pérdida de 50 % y 80 %, margen de 20 %) siguió siendo el mejor entre los modelos de scikit-learn.
5. **El valor que aporta es modesto.** El random forest captura ~4 % del valor máximo posible y detecta 8 de los 102 morosos de test. Conviene usarlo como un **filtro selectivo** que señala casos de mayor riesgo para revisión, no como rechazo automático.

## Limitaciones y próximos pasos

- **Validar los supuestos de costos** (pérdida 30 %, margen 10 %) con el área de negocio. Todo el ajuste del umbral depende de ellos.
- **Pocos morosos en test** (102): las diferencias entre modelos están dentro del margen de error. Conviene confirmar con más datos o validación cruzada repetida.
- **`Pago_atiempo` no es lo mismo que un incumplimiento definitivo.** La pérdida asumida debería reflejar pagos tardíos, no solo impagos.
- **Calibrar las probabilidades** y evaluar un corte temporal con `fecha_prestamo` en lugar de una división aleatoria.
- **Monitoreo sobre datos que el modelo ya vio:** el modelo se entrenó con una división aleatoria de toda la base, por lo que la referencia incluye préstamos de entrenamiento. En producción, la referencia debería ser el conjunto de entrenamiento y las ventanas, datos nuevos.
- **Poco volumen reciente:** las ventanas de 2026 tienen entre 40 y 76 préstamos al mes. Hay que confirmar las alertas con más datos o con ventanas trimestrales.
- **Umbrales del semáforo convencionales** (PSI 0,10 y 0,25, Jensen-Shannon 0,10 y 0,20): son ajustables en `CONFIG_MONITOREO` y conviene calibrarlos con el área de negocio.
- **La morosidad real llega con retraso:** en producción, `Pago_atiempo` solo se conoce semanas o meses después del préstamo, así que el drift de las variables es la señal más temprana.
- **Reentrenamiento automático y alertas por correo** como próximo paso del flujo MLOps.

