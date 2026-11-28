# Memoria 3. Monitoreo de drift, pruebas automatizadas e integración continua

**Actividad:** Actividad 3 — Drift emulado en la inferencia, pipelines de detección de drift y pruebas  
**Asignatura:** MLOps  
**Programa:** Maestría en Ciencia de Datos  
**Docente:** Henry Mauricio Cala Castro  
**Integrantes:**

- Duván Arley Cruz Mendoza
- Natalia Mesa Pinto
- Paula Angélica Laiton Monroy

**Proyecto:** Imputación de la producción bruta industrial (`PRODBIND`) con datos anonimizados de la Encuesta Anual Manufacturera (EAM)  
**Repositorio:** https://github.com/DuvanCruzMendoza/mlops-proyecto  
**Fecha de ejecuciones documentadas:** 25 a 28 de noviembre de 2026  
**Commit de la demostración final:** [`58e6c09`](https://github.com/DuvanCruzMendoza/mlops-proyecto/commit/58e6c09) (código integrado de los tres desarrollos)  
**Commit de publicación de evidencias:** [`aba70d7`](https://github.com/DuvanCruzMendoza/mlops-proyecto/commit/aba70d7) (PR #6; solo agrega imágenes en `docs/img/a3/`)  
**Tecnologías:** Python, Poetry, Prefect, MLflow, Evidently 0.7.23, scikit-learn, SciPy, Pytest, FastAPI, Docker, Git, GitHub y GitHub Actions.

## Alcance de la actividad

En las actividades 1 y 2 construimos un modelo que imputa la producción bruta de los establecimientos de la EAM, lo registramos en MLflow con el alias `champion`, lo pusimos a predecir lotes cada día y lo expusimos en una API. En esta actividad buscamos responder la pregunta que sigue: **¿cómo sabemos cuándo los datos que llegan se alejan de los que usó el modelo para aprender?**

Para responderla hicimos cuatro cosas:

1. Cambiamos la inferencia para que puntúe lotes de 2024 (la partición de prueba) a los que aplicamos un **drift emulado** de intensidad configurable (niveles 0.0, 0.3 y 0.6).
2. Construimos dos **pipelines de Prefect** que comparan cada lote con los datos de entrenamiento: uno revisa las **variables de entrada** con Evidently y otro revisa la **variable objetivo** (`PRODBIND`).
3. Definimos umbrales configurables: si la fracción de variables con drift o el cambio en la tasa del objetivo los supera, el pipeline emite una **alerta**.
4. Cubrimos el código con **70 pruebas automáticas**, que se ejecutan sin levantar previamente MLflow ni Prefect, también en **GitHub Actions** en cada Pull Request.

A lo largo del documento distinguimos tres conceptos: el **nivel de drift emulado** (la intensidad de la perturbación que aplicamos), la **fracción de variables con drift** (lo que mide Evidently) y el **umbral operativo de alerta** (la regla que decide si se avisa). Un nivel 0.0 significa que no aplicamos perturbaciones artificiales, no que las distribuciones del lote sean idénticas a las del entrenamiento.

### Cumplimiento de los requisitos

| Requisito de la actividad | Cómo lo cumplimos | Evidencia |
|---|---|---|
| Pipelines de entrenamiento, inferencia y API propios | Conservamos los de la actividad 2 (HistGradientBoosting con rezagos, alias `champion`) | Figs. 3, 20 |
| Drift emulado en la inferencia, con nivel configurable y documentado | `inferencia.nivel_drift` en `configs/config.yaml`; la regla está en `scripts/emulacion_drift.py` (sección 2.3) | Figs. 5–9 |
| Copia del lote puntuado | `data/monitoreo/lotes/lote_nivel_X.csv`, con las 17 variables del modelo y la etiqueta real | Figs. 6, 9b |
| Reporte de drift de features por lote (Evidently) | `features.html` y `features.json` por nivel | Figs. 11–14b |
| Comparación del target y rechazo de lotes sin etiquetas | `drift_evento_flow.py`, con `target.json` por nivel | Figs. 15–17c |
| Umbral configurable y alerta | `monitoreo.umbral_features: 0.50` y `monitoreo.umbral_evento_pp: 10`; alerta como `WARNING` en Prefect | Figs. 13, 14, 17 |
| Tests de datos, modelo, inferencia, API y drift | 70 pruebas; las de lógica no dependen de MLflow ni Prefect y las de integración usan entornos temporales | Figs. 1, 5, 6, 10, 15, 18, 19, 24 |
| (Opcional) CI en GitHub | Workflow `tests` en `.github/workflows/ci.yml`, ejecutado en cada PR y en cada push a `main` | Figs. 21–23b |

**Criterios de éxito.** El escenario de control (nivel 0.0), al que no aplicamos perturbaciones artificiales, presentó drift en 6 de las 17 variables evaluadas, una fracción de 0,353, inferior al umbral operativo de 0,50; por tanto, no generó alerta (figuras 11 y 13). El escenario de drift emulado fuerte (nivel 0.6) presentó cambios en 16 de las 17 variables, una fracción de 0,941, y generó la alerta correspondiente (figuras 12 y 14). Los reportes de ambos escenarios son distintos y las 70 pruebas se superaron (figura 24). Con esto se verifican los criterios de éxito de la actividad, sin desconocer que existen cambios naturales entre los periodos de entrenamiento y prueba (sección 2.4).

**Organización de las evidencias.** Las imágenes están en `docs/img/a3/`, junto a esta memoria. Las figuras 1–4 corresponden a la base y a la respuesta a la retroalimentación, 5–9b al drift emulado, 10–14b al drift de features, 15–17c al drift del objetivo, 18–23b a las pruebas y el CI, y 24 a la integración final. Las figuras con letra complementan a la del mismo número. Los gráficos 1 y 2 (sección 5) resumen los resultados.

## Respuesta a la retroalimentación de la actividad 2

En la actividad anterior, el profesor nos señaló que el MAE en logaritmo es difícil de interpretar sin conocer la media y la mediana de los datos. Nos sugirió explorar MAPE, sMAPE, MedAPE y sMedAPE, y nos preguntó si los datos presentaban complicaciones: outliers, valores negativos o ceros. Atendimos ambos puntos.

### ¿Qué complicaciones tienen los datos?

Creamos `scripts/perfil_datos.py`, que cuenta nulos, ceros y negativos por variable en la base procesada (34.552 registros, las 11 variables numéricas que usa el modelo) y describe la distribución del objetivo (figura 2). Los resultados se refieren a esas variables y a esa base, no a las 386 columnas de los archivos originales.

| Hallazgo | Detalle | Cómo lo manejamos |
|---|---|---|
| **Sin nulos** | 0 nulos en las 11 variables analizadas | No fue necesario imputar estas variables |
| **Ceros frecuentes** | `REMUTEMP` 54,8 %, `PERAPREN` 42,5 %, `INVEBRTA` 32,1 %, `DEPRECIA` 9,8 %, `PERSOCU` 7,7 %, `SALARPER` 7,6 % | Usamos `log(1 + x)`, que admite el cero |
| **Negativos** | Solo `INVEBRTA` ("Inversión Bruta" en el diccionario del DANE): 1.187 registros | Pueden estar asociados a movimientos netos negativos de inversión; el diccionario de datos no lo explica. Como pueden tener significado económico, los conservamos y aplicamos un logaritmo con signo (`log_con_signo`) |
| **Objetivo con ceros** | Un único registro con `PRODBIND = 0` (ninguno negativo) | Lo descartamos, porque modelamos el objetivo en logaritmo |
| **Asimetría y valores extremos** | Media de `PRODBIND`: 54.450.598; mediana: 5.487.302 (la media es **9,9 veces** la mediana). P99: 709.274.999; máximo: 9.253.891.555, unas **1.686 veces** la mediana | Por eso el modelo trabaja en logaritmo y conviene complementar con métricas basadas en la mediana |

**Unidad de las variables monetarias.** El diccionario de datos del DANE para la EAM anonimizada identifica `PRODBIND` como "Producción Industrial", pero no indica si está en pesos o en miles de pesos. Por eso, en esta memoria reportamos los valores de `PRODBIND` y el MAE en su **escala original**, sin convertirlos a pesos. En cambio, el mismo diccionario define `EELEC` como "Energía Eléctrica en kw", es decir, una cantidad física y no un valor monetario.

![Figura 1. Pruebas tras el commit base.](img/a3/a3-e01-pytest-base.png)

*Figura 1. Suite de pruebas después del commit base de la actividad 3: 30 pruebas superadas.*

![Figura 2. Perfil de los datos de la EAM.](img/a3/a3-e03-perfil-datos.png)

*Figura 2. Nulos, ceros y negativos por variable, distribución de `PRODBIND` y registro descartado.*

### Métricas más interpretables

Ampliamos `calcular_metricas` (en `scripts/features.py`) para que, además del MAE y el RMSE en logaritmo, calcule el **MAPE**, el **sMAPE**, el **MedAPE** (mediana del error porcentual), el **sMedAPE**, el **MAE en escala original** (en el código, `mae_pesos`) y la proporción de establecimientos con error inferior al 20 %, tanto para el modelo como para la línea base (la producción del año anterior). Todas quedan registradas en cada run de MLflow (figuras 3 y 4).

| Métrica (evaluación sobre 2024) | HGB (ALL) | Línea base | Mejor resultado |
|---|---:|---:|---|
| MAE logarítmico | 0,2041 | 0,2620 | HGB |
| RMSE logarítmico | 0,3265 | 0,5278 | HGB |
| MAPE | 24,91 % | 81,04 % | HGB |
| sMAPE | 19,68 % | 23,41 % | HGB |
| MedAPE | 13,82 % | 12,95 % | Línea base |
| sMedAPE | 13,27 % | 12,98 % | Línea base |
| MAE en escala original de `PRODBIND` | 16.160.002 | 13.708.627 | Línea base |
| Establecimientos con error inferior al 20 % | 64,75 % | 65,61 % | Línea base |

Frente a la línea base, el HGB reduce el MAE logarítmico en 22,1 %, el RMSE logarítmico en 38,1 % y el MAPE en 69,3 %. En cambio, el MAE en escala original aumenta 17,9 %.

**Interpretación.** El HGB es mejor en MAE y RMSE logarítmicos, MAPE y sMAPE; la línea base conserva una ligera ventaja en las métricas medianas, en el MAE en escala original y en la proporción de establecimientos con error inferior al 20 %. Que el MAPE baje mucho más que el MedAPE indica que el modelo reduce sobre todo los errores porcentuales más grandes; el MedAPE, por ser una mediana, es poco sensible a esos valores extremos del error.

La selección del modelo depende, entonces, de la función de pérdida y del objetivo operativo. La evaluación en escala logarítmica favorece las discrepancias relativas, pero no garantiza minimizar el error absoluto en la escala original. La fuerte asimetría de `PRODBIND` sugiere que los establecimientos más grandes podrían pesar mucho en el MAE en escala original; comprobar si el modelo los subestima de forma sistemática requiere analizar los residuos por estratos de producción, lo que dejamos como trabajo futuro (sección 7). El HGB se mantiene como `champion` según el criterio de selección del proyecto (MAE logarítmico), aunque su ventaja no se extiende a todas las métricas.

**Por qué no cambió el champion.** El nuevo entrenamiento sirvió para registrar estas métricas adicionales, pero el HGB obtuvo el mismo MAE logarítmico que el `champion` vigente (0,2041). Como la regla de promoción de la actividad 2 exige un MAE estrictamente menor, no se registró una nueva versión ni cambió el alias. El run nuevo de las figuras 3 y 4 es, por tanto, un run de evaluación, distinto del modelo que sigue registrado como `champion`. Esto también confirma que el mecanismo de promoción sigue funcionando como se diseñó.

![Figura 3. Métricas del modelo en MLflow.](img/a3/a3-e04-metricas-mlflow.png)

*Figura 3. Run `hgb-all` con las nuevas métricas (MAPE, sMAPE, MedAPE, sMedAPE, MAE en escala original) y el tag `fase: entrenamiento`.*

![Figura 4. Métricas de la línea base en MLflow.](img/a3/a3-e04a-metricas-mlflow-complemento.png)

*Figura 4. Métricas de la línea base registradas en el mismo run, para compararlas con las del modelo.*

## 1. Objetivo

Nuestro objetivo fue convertir un modelo que se entrena y se usa en un modelo **monitoreado**: que cada lote puntuado deje rastro, que podamos medir si sus datos se alejan de los del entrenamiento y que el sistema avise cuando el cambio supera un umbral definido. Todo debía poder verificarse con pruebas automáticas que se ejecuten sin levantar previamente los servicios de MLflow y Prefect.

Esta actividad se apoya en las anteriores: usamos la misma base de datos (EAM 2020–2024), el mismo modelo `champion`, la misma pipeline de inferencia y la misma API. Lo nuevo es la capa de monitoreo y las pruebas que la sostienen.

## 2. Descripción del trabajo

### 2.1. Arquitectura, organización del trabajo y estructura del repositorio

El diagrama resume cómo se conectan las piezas del proyecto después de esta actividad:

```mermaid
flowchart LR
    subgraph Datos["Datos EAM 2020–2024"]
        RAW["Excel anonimizados (ANDA)"] --> CSV["CSV procesado<br/>34.552 registros"]
        CSV --> TRAIN["Entrenamiento<br/>2021–2023<br/>(2020 solo para rezagos)"]
        CSV --> TEST["Prueba<br/>2024"]
    end
    TRAIN --> FE["Flow entrenamiento-eam"] --> MLF[("MLflow<br/>alias champion")]
    TEST --> LOTE["Lote de 1.500<br/>semilla 42"] --> EMU["Drift emulado<br/>nivel_drift"]
    EMU --> FI["Flow inferencia-eam"]
    MLF --> FI
    FI --> COPIA["lote_nivel_X.csv<br/>17 variables + PRODBIND"]
    COPIA --> DF["Flow drift-features-eam<br/>(Evidently)"]
    COPIA --> DO["Flow drift-evento-eam"]
    TRAIN -. referencia .-> DF
    TRAIN -. referencia .-> DO
    DF --> REP["Reportes HTML/JSON<br/>y alertas en Prefect"]
    DO --> REP
    MLF --> API["API FastAPI<br/>/health, /predict"]
    QA["Pytest (70 pruebas)<br/>y GitHub Actions"] -. valida .-> FE & FI & DF & DO & API
```

Organizamos el trabajo para que **cada uno pudiera avanzar sin esperar a los demás**. Primero hicimos un commit base con todo lo que compartíamos: la dependencia de Evidently, las claves de configuración y una función común que construye la referencia de entrenamiento. Desde ese punto, cada uno trabajó solo en sus archivos, en su propia rama, y entregó por Pull Request.

| Pull Request | Responsable | Contenido |
|---|---|---|
| [#1](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/1) `actividad-3-base` | Duván | Evidently, configuración de monitoreo, `scripts/monitoreo.py` |
| [#3](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/3) `ci-pruebas` | Paula | Workflow de GitHub Actions |
| [#5](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/5) `actividad-3-duvan` | Duván | Drift de features, alerta, métricas nuevas, perfil de datos |
| [#2](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/2) `actividad-3-natalia` | Natalia | Drift emulado e inferencia monitoreada |
| [#4](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/4) `actividad-3-paula` | Paula | Drift del objetivo, API con modelo falso, tests de datos y modelo |
| [#6](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/6) `actividad-3-evidencias` | Paula | Evidencias de la integración final |

Cada uno probó su parte con datos sintéticos, de modo que nadie necesitó los lotes de otro para validar su código. Los lotes reales solo los usamos en la integración final, que ejecutamos en un único equipo para que todas las evidencias salieran del mismo MLflow y del mismo commit.

Archivos que agregamos o modificamos en esta actividad:

```text
mlops-proyecto/
├── .github/workflows/ci.yml          # pruebas en cada Pull Request (Paula)
├── api/main.py                       # carga del champion separada para poder simularla (Paula)
├── configs/config.yaml               # nivel_drift, lote de 1.500, umbrales de monitoreo (Duván)
├── flows/
│   ├── inferencia_flow.py            # drift emulado y copia del lote (Natalia)
│   ├── drift_features_flow.py        # flow drift-features-eam (Duván)
│   └── drift_evento_flow.py          # flow drift-evento-eam (Paula)
├── scripts/
│   ├── monitoreo.py                  # referencia de entrenamiento y rutas comunes (Duván)
│   ├── emulacion_drift.py            # regla de emulación (Natalia)
│   ├── drift_features.py             # lógica de Evidently y alerta (Duván)
│   ├── drift_evento.py               # lógica del drift del objetivo (Paula)
│   ├── validacion_datos.py           # esquema, rangos y nulos (Paula)
│   ├── perfil_datos.py               # respuesta a la retroalimentación (Duván)
│   ├── calibracion_drift.py          # calibración del lote y del umbral (anexo B)
│   └── features.py                   # MAPE, sMAPE, MedAPE, sMedAPE (Duván)
└── tests/                            # 70 pruebas (sección 2.6)
```

Con esta actividad el proyecto quedó con **cuatro flows de Prefect**: `entrenamiento-eam`, `inferencia-eam`, `drift-features-eam` y `drift-evento-eam`.

Las principales reglas de transformación, validación, emulación y detección de drift las implementamos en funciones de `scripts/`, independientes de Prefect y de MLflow. Los flows de `flows/` se encargan principalmente de leer la configuración, coordinar la ejecución de esas funciones, escribir los archivos resultantes y registrar los resultados en los servicios. Esta separación es la que permite probar cada regla con datos pequeños y sin servicios levantados.

### 2.2. Base común — Duván

En el commit base (PR #1) dejé listo lo que las demás partes necesitaban:

- **Agregué `evidently==0.7.23`** con Poetry, con versión fijada, como el resto de dependencias.
- **Centralicé las claves de configuración** en un solo lugar, para que nadie más tuviera que editar el archivo:

```yaml
inferencia:
  tamano_lote: 1500        # establecimientos por lote
  semilla: 42              # los tres niveles parten del mismo lote base
  nivel_drift: 0.0         # 0.0, 0.3 o 0.6
monitoreo:
  carpeta: data/monitoreo  # lotes y reportes (no se versionan)
  umbral_features: 0.50
  umbral_evento_pp: 10
```

- **Creé `scripts/monitoreo.py`**, con `construir_referencia(df, cfg)`. Esta función devuelve las filas de entrenamiento (2021–2023 con año anterior, **20.410 filas**) con las mismas 17 variables que ve el modelo y la producción real. La construí con las mismas funciones del entrenamiento, así que la inferencia y los dos flows de drift comparan contra la misma referencia.

Después del commit base, las 30 pruebas existentes seguían pasando (figura 1).

### 2.3. Drift emulado en la pipeline de inferencia — Natalia

**Qué cambié en la inferencia.** Cada ejecución toma ahora **1.500 establecimientos de 2024** (la partición de prueba de la división temporal) con la semilla 42, les aplica el drift emulado según `inferencia.nivel_drift`, predice con el `champion` y guarda dos archivos: las predicciones (`data/predicciones/predicciones_AAAA-MM-DD_nivel_X.csv`) y una **copia del lote puntuado** (`data/monitoreo/lotes/lote_nivel_X.csv`). La copia contiene las 1.500 filas con las 17 variables tal como las vio el modelo, la producción real (`PRODBIND`) y los identificadores `nordest` y `periodo`; es el archivo que leen los flows de drift. Además, agregué al run de MLflow el tag `nivel_drift`. El contenido de la copia (filas, variables, etiquetas y tag) lo verifica la prueba `test_inferencia_guarda_copia_del_lote_con_drift_y_etiquetas` (figura 6), en cada corrida el log de Prefect confirma la ruta y el número de filas guardadas, y la figura 9b muestra los tres lotes generados en la demostración final.

El nivel **no se escribe al ejecutar**: se lee de la configuración, como pide la actividad. Para cada corrida se cambia el valor en `config.yaml` y se ejecuta `poetry run python flows/inferencia_flow.py`.

**Qué representa el nivel.** Los niveles 0.0, 0.3 y 0.6 son la **intensidad de la perturbación** que definimos para el experimento. No son una probabilidad de drift ni la proporción esperada de variables afectadas: un nivel 0.3 no implica que el 30 % de las variables presente drift. En nuestro diseño, implica reemplazar el 30 % de las filas del lote y aumentar un 30 % dos variables de entrada.

**Cómo emulamos el drift.** Con un nivel *n* entre 0 y 1, `emular_drift` hace dos cambios:

1. **Cambio en la distribución del objetivo.** Reemplaza la fracción *n* del lote por establecimientos **reales** de 2024 cuya producción supera el P75 del entrenamiento (28.712.481 en escala original). Así aumenta la proporción de establecimientos grandes. Estas filas conservan sus etiquetas observadas de `PRODBIND` y las relaciones originales entre sus variables.
2. **Cambio en dos variables de entrada.** Multiplica `SALARPER` (salarios del personal permanente) y `EELEC` (energía eléctrica, en kW según el diccionario del DANE) por (1 + *n*): +30 % con 0.3 y +60 % con 0.6. Esta perturbación es artificial: modifica las entradas y deja fijas las etiquetas reales, para simular un cambio en las condiciones de entrada que no corresponde a un cambio en la producción.

Con 0.0 el lote queda intacto. El orden de los reemplazos depende solo de la semilla, así que el lote 0.6 contiene los mismos reemplazos del 0.3 más otros, y los niveles son comparables entre sí. La función nunca modifica sus entradas y falla con un mensaje claro si el nivel no está entre 0 y 1 o si no hay suficientes candidatos.

| Nivel | Filas reemplazadas por establecimientos grandes | `SALARPER` y `EELEC` | Escenario |
|---|---:|---|---|
| 0.0 | 0 | Sin cambio | Control sin drift emulado |
| 0.3 | 450 | × 1,3 | Drift emulado moderado |
| 0.6 | 900 | × 1,6 | Drift emulado fuerte |

**Pruebas.** `tests/test_emulacion_drift.py` tiene 11 pruebas: nivel 0 intacto, argumentos sin modificar, misma semilla con mismo resultado, aumento de la tasa sobre el P75 con etiquetas reales, escalado exacto de las dos variables, inclusión del 0.3 dentro del 0.6, cuatro niveles inválidos y candidatos insuficientes (figura 5). También amplié `tests/test_inferencia_flow.py` con la prueba que verifica la copia del lote (figura 6).

![Figura 5. Pruebas de la emulación de drift.](img/a3/a3-e06-tests-emulacion.png)

*Figura 5. 11 pruebas de `emular_drift`, sin MLflow ni Prefect.*

![Figura 6. Pruebas de la inferencia.](img/a3/a3-e07-tests-inferencia.png)

*Figura 6. 4 pruebas de la pipeline de inferencia, incluida la copia del lote con drift y etiquetas.*

Las tres corridas quedaron registradas en MLflow, cada una con su nivel:

![Figura 7. Inferencia con nivel 0.0.](img/a3/a3-e08-inferencia-drift-0.0.png)

*Figura 7. Run de inferencia con `nivel_drift: 0.0`.*

![Figura 8. Inferencia con nivel 0.3.](img/a3/a3-e09-inferencia-drift-0.3.png)

*Figura 8. Run de inferencia con `nivel_drift: 0.3`.*

![Figura 9. Inferencia con nivel 0.6.](img/a3/a3-e10-inferencia-drift-0.6.png)

*Figura 9. Run de inferencia con `nivel_drift: 0.6`: tags `fase: inferencia`, `modelo_version` y `nivel_drift`.*

![Figura 9b. Lotes guardados por nivel.](img/a3/a3-e26-lotes.png)

*Figura 9b. Carpeta `data/monitoreo/lotes` con los tres lotes de la demostración final: 1.500 filas y 20 columnas cada uno (17 variables del modelo, `PRODBIND`, `nordest` y `periodo`).*

### 2.4. Pipeline de drift de features — Duván

**Qué compara.** El flow `drift-features-eam` lee el lote de un nivel, construye la referencia de entrenamiento y pasa ambas tablas por el `DataDriftPreset` de Evidently, sobre las **17 variables de entrada del modelo**: 10 numéricas en logaritmo, el rezago de producción, 3 variaciones anuales y 3 categóricas (`dpto`, `ciiu2`, `ciiu4`).

**Cómo decide Evidently si una variable tiene drift.** En Evidently 0.7.23, cuando la referencia tiene más de 1.000 filas (la nuestra tiene 20.410), el método por defecto es la **distancia de Wasserstein normalizada** para las variables numéricas con más de 5 valores distintos y la **distancia de Jensen-Shannon** para las categóricas (y para numéricas con 5 valores distintos o menos). En ambos casos, una variable se marca con drift si su distancia es **mayor o igual a 0,1**. Lo verificamos en el código de la versión instalada (`evidently/legacy/calculations/stattests/registry.py`, `wasserstein_distance_norm.py` y `jensenshannon.py`).

Hay que distinguir dos umbrales:

| Umbral | Valor | Se aplica a | Regla |
|---|---|---|---|
| Individual de Evidently | 0,1 | La distancia de cada variable | Drift si distancia ≥ 0,1 |
| Operativo del proyecto | 0,50 (`monitoreo.umbral_features`) | La fracción de las 17 variables con drift | Alerta si fracción > 0,50 |

El encabezado del reporte HTML ("Dataset Drift is detected / NOT detected") usa la regla propia de Evidently, que marca el conjunto cuando la fracción es mayor o igual a 0,5. Nuestra alerta usa la comparación estricta (mayor que 0,50), de modo que un empate no alerta. En los tres niveles evaluados ambas reglas coinciden, porque ninguna fracción es exactamente 0,5.

**Alerta y archivos.** Si la fracción supera el umbral operativo, el flow escribe en Prefect un mensaje de nivel `WARNING` que empieza con `ALERTA DE DRIFT DE FEATURES` y lista las variables afectadas; si no, registra "Sin alerta". En `data/monitoreo/reportes/nivel_X/` quedan `features.html` (el reporte visual) y `features.json` (fracción, umbral, decisión y columnas).

**Pruebas.** En `tests/test_drift_features.py` escribí 5 pruebas con datos sintéticos: un lote estable no alerta y uno desplazado sí, una columna faltante produce un error que la nombra, y la regla del umbral se comprueba con 0,49, 0,50 y 0,51 (figura 10).

![Figura 10. Pruebas del drift de features.](img/a3/a3-e02-tests-drift-features.png)

*Figura 10. 5 pruebas de la lógica de Evidently y de la alerta.*

**Resultados con los lotes reales.** Los reportes de los niveles 0.0 y 0.6 son claramente distintos:

![Figura 11. Reporte de Evidently, nivel 0.0.](img/a3/a3-e18-reporte-00.png)

*Figura 11. Nivel 0.0: "Dataset Drift is NOT detected". 6 de 17 columnas con drift (fracción 0,353).*

![Figura 12. Reporte de Evidently, nivel 0.6.](img/a3/a3-e19-reporte-06.png)

*Figura 12. Nivel 0.6: "Dataset Drift is detected". 16 de 17 columnas con drift (fracción 0,941).*

![Figura 13. Prefect sin alerta en el nivel 0.0.](img/a3/a3-e20-sin-alerta-00.png)

*Figura 13. Run de `drift-features-eam` con nivel 0.0: "Sin alerta".*

![Figura 14. Prefect con alerta en el nivel 0.6.](img/a3/a3-e21-alerta-06.png)

*Figura 14. Run de `drift-features-eam` con nivel 0.6: `WARNING` con "ALERTA DE DRIFT DE FEATURES" y las 16 columnas.*

![Figura 14b. Prefect con alerta en el nivel 0.3.](img/a3/a3-e24-features-03.png)

*Figura 14b. Run de `drift-features-eam` con nivel 0.3: "ALERTA DE DRIFT DE FEATURES", 14 de 17 variables (fracción 0,82).*

**Drift natural en el escenario de control.** El lote 0.0 no tiene perturbaciones artificiales y aun así muestra 6 variables con drift: `l_prod_ant` (0,220), `dl_eelec` (0,174), `l_ACTIVFI` (0,118), `l_PRESSPER` (0,117), `l_SALARPER` (0,110) y `ciiu4` (0,102). Esto indica cambios intertemporales entre el entrenamiento (2021–2023) y 2024. En las variables monetarias (producción del año anterior, activos, prestaciones y salarios), estos cambios podrían estar asociados en parte con la inflación y la variación de precios, aunque también pueden intervenir cambios en la composición sectorial, en el tamaño de los establecimientos y en sus condiciones operativas. Las otras dos variables no son monetarias: `dl_eelec` es la variación anual del consumo de energía (en kW) y `ciiu4` es la clasificación de actividad económica. No hicimos un ejercicio de deflactación ni una descomposición por sectores, así que no podemos atribuir el cambio a una causa concreta; ese análisis queda como trabajo futuro (sección 7). Este drift natural fue lo que nos llevó a calibrar el tamaño del lote y el umbral (sección 3 y anexo B).

### 2.5. Pipeline de drift del objetivo — Paula

**Por qué definí un "evento".** La actividad pide comparar la tasa de la variable objetivo, pensando en problemas de clasificación (por ejemplo, la tasa de abandono). Nuestro objetivo sigue siendo una variable continua de regresión; para monitorearlo, definí como mecanismo complementario un evento: **un establecimiento "grande", cuya producción supera el P75 del entrenamiento**. El modelo no cambia: el evento solo se usa para el monitoreo.

Algunas precisiones sobre esta definición:

- El P75 se calcula sobre la partición de entrenamiento (28.712.481 en escala original) y permanece fijo al comparar todos los lotes. Es distinto del P75 calculado sobre la base completa.
- Por definición, la tasa de establecimientos grandes en el entrenamiento es 25,0 %.
- El umbral de 10 puntos porcentuales se aplica a la **diferencia absoluta** entre la tasa del lote y esa tasa de referencia.

**Qué calcula.** `drift_de_evento` (en `scripts/drift_evento.py`) compara la producción real del lote con la del entrenamiento y reporta la tasa de establecimientos grandes en ambos conjuntos y su diferencia en puntos porcentuales; el **estadístico KS**, que mide cuánto se separan las dos distribuciones completas; las **medianas** y los **P90**; y, como apoyo, el p-valor de una prueba chi-cuadrado sobre la tasa.

**Cuándo hay alerta.** Si la tasa del lote se aleja más de **10 puntos porcentuales** de la de referencia (`monitoreo.umbral_evento_pp`), el flow `drift-evento-eam` escribe `ALERTA DE DRIFT DEL OBJETIVO` como `WARNING`. El resultado se guarda en `target.json`.

**Lotes sin etiquetas.** En producción, la producción real de un establecimiento se conoce con meses de retraso. Por eso, antes de comparar, `validar_etiquetas` revisa que el lote traiga `PRODBIND` y que sea numérico, sin vacíos, finito y positivo. Si no, el flow se detiene con un mensaje explícito. Lo probé con un lote de 100 filas sin la columna `PRODBIND` (figura 16):

```text
ValueError: El lote no contiene la columna PRODBIND: las etiquetas reales aún no han llegado
```

**Alcance de esta señal.** Detectar un cambio en la distribución de `PRODBIND` no implica necesariamente que el modelo pierda capacidad predictiva. El drift de features y el drift del objetivo son señales de cambio en las distribuciones observadas. Para saber si afectan el desempeño hay que calcular las métricas de error sobre los lotes cuando lleguen las etiquetas reales y compararlas con las de referencia. Tampoco afirmamos haber detectado *concept drift*: eso exigiría evaluar la relación entre las entradas y el objetivo, no solo sus distribuciones marginales.

**Pruebas.** En `tests/test_drift_evento.py` escribí 7 pruebas: misma distribución (KS = 0 y diferencia = 0), lote con más establecimientos grandes (+25 pp, con alerta) y cinco casos de rechazo (sin columna, vacíos, infinitos, ceros y lote vacío) (figura 15).

![Figura 15. Pruebas del drift del objetivo.](img/a3/a3-e12-tests-drift-evento.png)

*Figura 15. 7 pruebas de la lógica del drift del objetivo y del rechazo de lotes sin etiquetas.*

![Figura 16. Rechazo de un lote sin etiquetas en la terminal.](img/a3/a3-e15-lote-sin-etiquetas.png)

![Figura 16b. Run fallido en Prefect.](img/a3/a3-e15-lote-sin-etiquetas-b.png)

*Figura 16 y 16b. El flow rechaza el lote sin `PRODBIND` con un mensaje claro (16); en Prefect, el run queda en estado `Failed` (16b).*

**Resultados con los lotes reales.**

![Figura 17. Drift del objetivo con nivel 0.6.](img/a3/a3-e22-drift-objetivo.png)

![Figura 17b. Drift del objetivo con nivel 0.0.](img/a3/a3-e22-drift-objetivo-b.png)

![Figura 17c. Drift del objetivo con nivel 0.3.](img/a3/a3-e25-objetivo-03.png)

*Figuras 17, 17b y 17c. Nivel 0.6: "ALERTA DE DRIFT DEL OBJETIVO" (25,0 % → 72,4 %, +47,4 pp, KS 0,47) (17). Nivel 0.0: "Sin drift del objetivo" (25,0 % → 29,3 %, +4,3 pp, KS 0,05) (17b). Nivel 0.3: "ALERTA DE DRIFT DEL OBJETIVO" (25,0 % → 51,7 %, +26,7 pp, KS 0,27) (17c).*

### 2.6. Pruebas automatizadas e integración continua — Paula

**Datos (esquema, rangos y nulos).** Reuní en `scripts/validacion_datos.py` las reglas que debe cumplir la base procesada: que estén las 16 columnas, que no haya nulos, que las variables de conteo, pagos y consumo no sean negativas (`INVEBRTA`, `ACTIVFI` y `DEPRECIA` sí pueden serlo), que `PRODBIND` sea positivo, que el personal ocupado no supere al personal total, que no haya establecimientos repetidos en un año y que los años sean los esperados. `tests/test_validacion_datos.py` comprueba que los datos válidos pasan, que cada uno de seis problemas inyectados se detecta y que **la EAM real cumple todas las reglas**.

**Modelo.** En `tests/test_modelo.py` entreno Ridge y HistGradientBoosting con datos sintéticos y verifico que predicen valores finitos con las columnas esperadas, que Ridge supera a la línea base cuando los datos tienen señal y que un modelo perfecto da error cero.

**API con un modelo falso.** La API cargaba el champion de MLflow dentro de su arranque, lo que obligaba a tener MLflow para probarla. Separé esa carga en la función `cargar_modelo_api(cfg)`. En las pruebas, `monkeypatch` la reemplaza por un **modelo falso** que declara sus columnas y siempre predice el mismo valor. Así pruebo, con `TestClient` y sin MLflow, `/health`, `/predict`, el rechazo de un personal negativo (422) y el mensaje cuando faltan los datos del año anterior (422). Mantuve las 4 pruebas de la actividad 2, que usan un MLflow temporal.

![Figura 18. Pruebas de la API.](img/a3/a3-e13-tests-api.png)

*Figura 18. 8 pruebas de la API: 4 con un MLflow temporal y 4 con el modelo falso.*

![Figura 19. Pruebas de datos y del modelo.](img/a3/a3-e14-tests-datos-modelo.png)

*Figura 19. 12 pruebas de validación de datos y del modelo, incluida la validación de la EAM real.*

La API sigue funcionando con el champion real:

![Figura 20. Respuesta de /health.](img/a3/a3-e16-api.png)

![Figura 20b. Respuesta de /predict.](img/a3/a3-e16-api-b.png)

*Figura 20 y 20b. Respuestas ejecutadas desde Swagger con el champion de MLflow: `GET /health` con código 200 y la versión del modelo cargado (20); `POST /predict` con el establecimiento de ejemplo, código 200, la producción estimada y la versión del modelo que la calculó (20b).*

**Resumen de las 70 pruebas.** El conteo por archivo coincide con lo que recolecta `pytest --collect-only` en el commit `58e6c09`.

| Tipo | Archivos | Pruebas |
|---|---|---:|
| Datos | `test_data.py`, `test_validacion_datos.py` | 14 |
| Modelo y variables | `test_features.py`, `test_modelo.py`, `test_entrenamiento_flow.py` | 19 |
| Inferencia | `test_inferencia_flow.py` | 4 |
| API | `test_api.py` | 8 |
| Drift | `test_emulacion_drift.py`, `test_drift_features.py`, `test_drift_evento.py`, `test_monitoreo.py` | 25 |
| **Total** | 11 archivos | **70** |

**Alcance de "sin servicios".** Las 70 pruebas se ejecutan sin levantar previamente MLflow ni Prefect. Las pruebas de la lógica de emulación, validación de datos y detección de drift no dependen de esas plataformas; algunas pruebas de integración (entrenamiento, inferencia y las 4 de la API heredadas de la actividad 2) usan un MLflow temporal en SQLite y un servidor temporal de Prefect, que se crean y eliminan solos durante la ejecución.

**Integración continua.** Configuré el workflow `.github/workflows/ci.yml`, que instala Python 3.12 y Poetry, instala las dependencias desde `poetry.lock` y ejecuta `pytest` en cada push a `main` y en cada Pull Request. Los Excel de la EAM no se versionan, así que en GitHub se omiten las 3 pruebas que los necesitan. Subí el CI en su propio PR antes que los demás, para que revisara automáticamente el trabajo de todo el equipo.

| Entorno | Aprobadas | Omitidas | Fallidas | Tiempo |
|---|---:|---:|---:|---|
| Local, con los Excel de la EAM (commit `58e6c09`) | 70 | 0 | 0 | 8 min 49 s |
| GitHub Actions, run #8 sobre `main` (commit `58e6c09`) | 67 | 3 | 0 | 2 min 03 s de pytest (job completo: 2 min 40 s) |

Las 3 pruebas omitidas son las dos de `test_data.py` y la de `test_validacion_datos.py` que leen los Excel reales. En GitHub, el check `tests / pytest` terminó en verde en los Pull Requests (figuras 21 a 23) y en el push a `main` con los tres desarrollos integrados (figura 23b), lo que muestra que el sistema integrado, y no solo cada desarrollo por separado, superó las validaciones automáticas.

![Figura 21. CI en el primer Pull Request.](img/a3/a3-e11-ci.png)

*Figura 21. PR #3: el check `tests / pytest` pasa en 2 minutos.*

![Figura 22. CI en el Pull Request de Duván.](img/a3/a3-e05-pr-duvan.png)

*Figura 22. PR de Duván validado por el CI.*

![Figura 23. CI en el Pull Request de Paula.](img/a3/a3-e17-pr-paula.png)

*Figura 23. PR #4 de Paula: "All checks have passed".*

![Figura 23b. Log del CI sobre main integrado.](img/a3/a3-e27-ci-main.png)

*Figura 23b. Run #8 del workflow `tests` sobre el commit `58e6c09`: "67 passed, 3 skipped" en el paso "Ejecutar pruebas".*

### 2.7. Integración y demostración final — Paula

La demostración integral se ejecutó de manera centralizada en mi equipo, sobre el commit **`58e6c09`**, con MLflow y Prefect levantados en Docker, para garantizar que el modelo, los datos, los servicios y las evidencias correspondieran a una misma versión. La secuencia completa de comandos está en el anexo A. En resumen:

1. Corrí la inferencia con los niveles 0.0, 0.3 y 0.6, cambiando solo `nivel_drift` en la configuración, y verifiqué que existieran los tres lotes.
2. Ejecuté los dos flows de drift para cada lote.
3. Revisé los reportes de Evidently y los logs de Prefect (figuras 11 a 14 y 17).
4. Corrí la suite completa con los datos reales: **70 pruebas aprobadas** en 8 minutos 49 segundos (figura 24).
5. Restablecí `nivel_drift: 0.0` y comprobé con `git status` que no quedaran cambios de configuración.

Duván y Natalia revisaron posteriormente los resultados de sus componentes, contrastando las evidencias, las métricas y el código integrado.

![Figura 24. Pruebas finales.](img/a3/a3-e23-pytest-final.png)

*Figura 24. `pytest` sobre el commit `58e6c09`: 70 pruebas aprobadas y 42 advertencias de dependencias (sección 6).*

## 3. Decisiones técnicas

**Lote de 1.500 establecimientos y umbral de 0,50, en lugar de 500 y 0,30.** El primer plan usaba lotes de 500 y un umbral de 0,30. Antes de fijarlo, hicimos una calibración exploratoria con el script `scripts/calibracion_drift.py`: 10 lotes de control (nivel 0.0, semillas 0 a 9) para cada tamaño. Con 500 filas, la fracción de variables con drift del control varió entre 0,176 y 0,647, y 5 de los 10 lotes habrían generado alerta con el umbral de 0,30. Con 1.500 filas varió entre 0,176 y 0,353, y ninguno habría alertado con 0,50. El detalle por semilla está en el anexo B.

El tamaño del lote y el umbral se eligieron con fines experimentales, para diferenciar los escenarios de control y de drift emulado con los datos disponibles. No los presentamos como valores óptimos ni universales: su comportamiento en nuevos periodos, sectores o condiciones de producción debe evaluarse con muestras adicionales y validaciones temporales independientes.

**Emulación con establecimientos reales.** Consideramos sumar un desplazamiento a las variables o cambiar etiquetas al azar, pero lo descartamos porque se perderían las etiquetas observadas y la relación original entre las variables de cada fila. Reemplazar filas por establecimientos reales de mayor tamaño mueve la distribución del objetivo con etiquetas verdaderas. El escalado de `SALARPER` y `EELEC` sí es una perturbación artificial de las entradas, aplicada a propósito para simular un cambio en las condiciones de entrada.

**Evento del objetivo definido como "sobre el P75".** Al ser un problema de regresión, no hay una tasa natural como la de abandono en churn. Elegimos el P75 del entrenamiento porque produce una tasa de referencia fácil de interpretar (25 %) y porque los establecimientos grandes son los que más pesan en los agregados de producción.

**Alerta del objetivo por la magnitud del cambio (10 pp), no por el p-valor.** Con tamaños de muestra elevados (20.410 filas de referencia y 1.500 de lote), las pruebas de hipótesis tienen una potencia alta y pueden detectar diferencias pequeñas que no son relevantes en la práctica. En el escenario de control obtuvimos un cambio de 4,3 puntos porcentuales con un p-valor de 0,0002. Por eso adoptamos un criterio de alerta basado en la magnitud absoluta del cambio, y mantenemos el p-valor y el estadístico KS como indicadores complementarios.

**Referencia calculada en el código, no exportada a archivos.** Al principio pensamos exportar la referencia de entrenamiento a CSV y JSON, vinculados al run de MLflow. Eso creaba una dependencia en cadena: Natalia y Paula habrían tenido que esperar los archivos de Duván. Calcularla con `construir_referencia` elimina la espera y garantiza que la inferencia y ambos flows usen la misma referencia.

**Rutas determinísticas por nivel.** Para esta actividad usamos rutas asociadas al nivel de drift (`lote_nivel_0.6.csv`, `reportes/nivel_0.6/`), lo que facilita comparar y reproducir los escenarios. La contrapartida es que una nueva ejecución con el mismo nivel sobrescribe los resultados anteriores. En un entorno productivo habría que incorporar identificadores únicos de lote, fecha de ejecución, versión del modelo y referencia de entrenamiento, para conservar la trazabilidad histórica.

**Lógica separada de los servicios y API con carga reemplazable.** Implementar las reglas en `scripts/` y dejar la orquestación en `flows/` nos permitió probarlas sin servicios levantados, como pide la actividad, y es lo que hace posible el CI en GitHub.

**Una rama y un Pull Request por integrante, con CI.** Cada uno tocó solo sus archivos, y la configuración se editó una sola vez, en el commit base. Los tres PR se fusionaron sin conflictos.

## 4. Evidencias

Las evidencias están en `docs/img/a3/` y se presentan dentro de cada sección. Las figuras con letra (9b, 14b, 16b, 17b, 17c, 20b y 23b) complementan a la figura del mismo número.

| Figuras | Contenido | Responsable |
|---|---|---|
| 1 | Pruebas tras el commit base | Duván |
| 2–4 | Perfil de datos y métricas nuevas en MLflow | Duván |
| 5–9 | Pruebas y corridas del drift emulado | Natalia |
| 9b | Lotes guardados en la demostración final | Paula |
| 10–14b | Pruebas, reportes de Evidently y alertas del drift de features (niveles 0.0, 0.3 y 0.6) | Duván (código) y Paula (ejecución final) |
| 15–17c | Pruebas, rechazo sin etiquetas y resultados del drift del objetivo (niveles 0.0, 0.3 y 0.6) | Paula |
| 18–20b | Pruebas de la API, de datos y del modelo; respuestas de la API con el champion | Paula |
| 21–23b | CI en GitHub Actions, en los PR y sobre `main` integrado | Paula y Duván |
| 24 | Suite completa en la demostración final | Paula |
| Gráficos 1 y 2 | Resumen de resultados por nivel (sección 5) | Paula |

**Referencias en GitHub:**

- Repositorio: https://github.com/DuvanCruzMendoza/mlops-proyecto
- Pull Requests: [#1](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/1), [#2](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/2), [#3](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/3), [#4](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/4), [#5](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/5) y [#6](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/6).
- Commit de la demostración final: [`58e6c09`](https://github.com/DuvanCruzMendoza/mlops-proyecto/commit/58e6c09). Commit de publicación de evidencias: [`aba70d7`](https://github.com/DuvanCruzMendoza/mlops-proyecto/commit/aba70d7).
- Ejecuciones del CI: https://github.com/DuvanCruzMendoza/mlops-proyecto/actions (workflow `tests`).

## 5. Resultados

**Drift por nivel de emulación:**

| Nivel de emulación | Variables con drift | Fracción | Alerta de features | Tasa del objetivo en el lote | Cambio frente a la referencia | KS | Alerta del objetivo |
|---|---:|---:|---|---:|---:|---:|---|
| 0.0 | 6 de 17 | 0,353 | No | 29,3 % | +4,3 pp | 0,05 | No |
| 0.3 | 14 de 17 | 0,824 | Sí | 51,7 % | +26,7 pp | 0,27 | Sí |
| 0.6 | 16 de 17 | 0,941 | Sí | 72,4 % | +47,4 pp | 0,47 | Sí |

*Nota: tasa de referencia del objetivo, 25,0 %. Alerta de features si la fracción es superior a 0,50. Alerta del objetivo si la diferencia absoluta es superior a 10 puntos porcentuales. Lotes de 1.500 establecimientos de 2024, semilla 42, commit `58e6c09`.*

![Gráfico 1. Fracción de variables con drift por nivel.](img/a3/a3-g01-fraccion-drift.png)

*Gráfico 1. Fracción de variables con drift por nivel de emulación, frente al umbral operativo de 0,50.*

![Gráfico 2. Tasa del evento objetivo por nivel.](img/a3/a3-g02-tasa-objetivo.png)

*Gráfico 2. Tasa de establecimientos sobre el P75 del entrenamiento por nivel, frente a la referencia de 25,0 % y la tolerancia de ±10 puntos porcentuales (15 % a 35 %).*

Lectura de los resultados:

- **Los dos detectores responden a la intensidad de la perturbación.** La fracción de variables con drift pasa de 0,353 a 0,824 y 0,941, y el cambio en la tasa del objetivo pasa de +4,3 a +26,7 y +47,4 puntos.
- **El escenario de control queda por debajo de ambos umbrales y los dos escenarios perturbados los superan.**
- **El nivel 0.3 también genera alerta.** Reemplazar el 30 % del lote por establecimientos grandes cambia a la vez el personal, los salarios, la energía y los activos de esas filas, así que afecta a casi todas las variables. Su comportamiento es consistente con la intensidad de la perturbación aplicada.
- **En el nivel 0.6, las variables con mayor distancia** son `l_prod_ant` (0,954), `l_EELEC` (0,886) y `l_PERTOTAL` (0,701). Solo una de las 17 variables queda por debajo del umbral individual de Evidently.

**Pruebas:** 70 aprobadas localmente con los datos reales y 67 aprobadas con 3 omitidas en GitHub Actions, sin fallos en ninguno de los dos entornos (sección 2.6).

**Métricas del modelo frente a la línea base:** ver la sección "Respuesta a la retroalimentación".

## 6. Problemas encontrados

**El escenario de control alertaba con el diseño inicial.** Fue el problema más importante, y lo identificamos al probar con los datos reales antes de repartir el trabajo. Lo resolvimos con la calibración descrita en la sección 3 y el anexo B.

**El p-valor marcaba drift del objetivo en el control.** Con miles de filas, la prueba chi-cuadrado daba un p-valor de 0,0002 para un cambio de 4,3 puntos. Cambiamos la decisión a un umbral sobre la magnitud del cambio.

**Dependencias entre nosotros.** El plan inicial encadenaba el trabajo: la emulación necesitaba la referencia exportada y el flow del objetivo necesitaba los lotes. Lo reorganizamos con el commit base y datos sintéticos en las pruebas.

**Cambios de configuración no guardados.** En la demostración final, dos de las tres corridas de inferencia se ejecutaron sin que el nuevo valor de `nivel_drift` quedara guardado, y solo se generó el lote 0.6. Lo detectamos al listar la carpeta de lotes, lo resolvimos con un comando que cambia el nivel y lo muestra antes de cada corrida, y repetimos los niveles 0.0 y 0.3.

**Bloqueo de `pytest.exe` por Device Guard.** En el equipo de Duván, Windows bloqueó el ejecutable `pytest.exe` mediante Device Guard porque no contaba con firma digital. Verificamos que Python 3.12.10, Pytest 9.1.1 y Evidently estuvieran instalados e importables, y ejecutamos las pruebas invocando Pytest como módulo de Python:

```powershell
poetry run python -m pytest tests/test_drift_features.py -v
```

El resultado fue de 5 pruebas aprobadas, 10 advertencias y código de salida 0. No modificamos las políticas de seguridad del equipo ni las dependencias del proyecto; el bloqueo del ejecutable original no se corrigió directamente.

**Detalles de terminal.** En uno de nuestros equipos, Poetry no estaba en la variable PATH y lo invocamos con su ruta completa. Pytest también mostró una advertencia de permisos sobre su carpeta de caché (`WinError 5`), que no impidió la ejecución de las pruebas.

**Mensajes de Prefect al cerrar las pruebas.** Al terminar la suite, tanto en local como en GitHub Actions, aparece un bloque `--- Logging error ---` con `ValueError: I/O operation on closed file`. Lo produce el servidor temporal de Prefect al intentar registrar su cierre (`Stopping temporary server`) cuando pytest ya cerró la salida de la consola. Aparece después del resumen de resultados y no cambia el estado de la ejecución.

**Aviso de GitHub Actions sobre Node.js 20.** El workflow muestra una anotación que indica que `actions/checkout@v4` y `actions/setup-python@v5` usan Node.js 20, que GitHub está retirando. No afectó la ejecución; al actualizar esas acciones a versiones que usen una versión de Node.js vigente, el aviso desaparecería.

**Advertencias de las dependencias.** Las 42 advertencias de la suite completa en local (202 en GitHub Actions) provienen de MLflow, SQLAlchemy y Litestar. No impidieron la ejecución exitosa de las pruebas con las versiones utilizadas, pero algunas señalan funcionalidades obsoletas que podrían requerir ajustes al actualizar esas librerías.

**Advertencia de MLflow sobre columnas enteras.** Al registrar el modelo, MLflow advierte que la firma contiene columnas de tipo entero, que no admiten valores faltantes. Los datos de entrenamiento y de prueba no tienen faltantes en esas columnas, por lo que la ejecución se completó sin errores; en un entorno productivo convendría fortalecer la validación de esquemas y el tratamiento de valores faltantes antes de la inferencia.

## 7. Conclusiones

La actividad amplió el sistema de imputación de la producción bruta con mecanismos de monitoreo de las distribuciones de entrada y de la variable objetivo. Cada lote puntuado conserva una copia de las variables utilizadas y de las etiquetas reales, lo que permite ejecutar pipelines independientes de detección de drift y generar reportes y alertas configurables.

Los mecanismos de monitoreo respondieron a la intensidad de las perturbaciones emuladas: la fracción de variables con drift pasó de 0,353 en el escenario de control a 0,824 y 0,941 en los niveles 0.3 y 0.6. Los dos escenarios perturbados superaron el umbral operativo de alerta y el escenario de control permaneció por debajo.

El análisis también mostró cambios naturales entre los periodos de entrenamiento y prueba. Esto evidencia la importancia de calibrar los umbrales de monitoreo con los datos reales, sin asumir que un escenario sin perturbaciones artificiales tiene distribuciones idénticas a las del entrenamiento.

Las métricas adicionales permitieron una evaluación más equilibrada del HGB frente a la línea base: el modelo mejora en MAE y RMSE logarítmicos, MAPE y sMAPE, mientras que la línea base conserva ventaja en las métricas medianas y en el MAE en escala original. La elección de los criterios de evaluación debe responder al objetivo operativo y a la forma de la distribución de los datos.

Por último, la separación entre la lógica y los servicios de infraestructura, las 70 pruebas automatizadas y GitHub Actions fortalecieron la reproducibilidad y la mantenibilidad del proyecto.

Como trabajo futuro proponemos:

- **Evaluar el efecto de la inflación** deflactando las variables monetarias, y analizar el drift por sectores y tamaños de establecimiento.
- **Analizar los errores y el sesgo por estratos de producción**, para determinar si existe una subestimación sistemática de los establecimientos más grandes.
- **Monitorear el desempeño predictivo** cuando lleguen las etiquetas reales, no solo las distribuciones.
- **Fortalecer la trazabilidad histórica** de los lotes y reportes con identificadores únicos.
- **Incorporar notificaciones automáticas** (por ejemplo, correo o Slack con las automatizaciones de Prefect). Una alerta debería activar primero una evaluación del desempeño y de las causas del cambio, no un reentrenamiento automático.

## 8. Uso de herramientas de inteligencia artificial y contribución individual

### Herramientas utilizadas

Usamos **Claude** (Anthropic) como apoyo durante la actividad:

- **Planeación:** revisamos con su ayuda la guía de trabajo inicial, detectamos con los datos reales que el control alertaba con el umbral propuesto y reorganizamos el trabajo por fases, sin dependencias entre nosotros.
- **Código:** a partir de esa reorganización, nos preparó el código de cada parte (base, Duván, Natalia y Paula), con sus pruebas, y el script de calibración. Lo probó con la EAM real antes de que lo integráramos, y verificó cada parte por separado encima del commit base.
- **Ejecución:** nos guio en los comandos de PowerShell, Git y GitHub, y nos ayudó a interpretar los errores de terminal.
- **Documentación:** nos ayudó a estructurar y redactar esta memoria a partir de las evidencias del repositorio.

Sus propuestas las contrastamos con las instrucciones de la actividad, el comportamiento del código, las pruebas automatizadas y los resultados de nuestros entornos. La revisión, ejecución, validación e integración de los componentes, y la elección de las decisiones técnicas finales, fueron responsabilidad nuestra. Las evidencias presentadas corresponden a ejecuciones que realizamos en nuestros equipos.

### Contribución individual

| Integrante | Aportes principales |
|---|---|
| **Duván Arley Cruz Mendoza** | Guía de trabajo inicial de la actividad. Commit base ([PR #1](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/1)): Evidently, configuración de monitoreo y referencia común. Pipeline de drift de features con Evidently y su alerta. Nuevas métricas (MAPE, sMAPE, MedAPE, sMedAPE) y perfil de los datos para responder a la retroalimentación ([PR #5](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/5)). Evidencias de las figuras 1–4, 10 y 22. |
| **Natalia Mesa Pinto** | Drift emulado en la pipeline de inferencia: regla de emulación, copia del lote, tag del nivel en MLflow y sus pruebas ([PR #2](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/2)). Corridas de inferencia con los niveles 0.0, 0.3 y 0.6. Evidencias de las figuras 5–9. |
| **Paula Angélica Laiton Monroy** | CI en GitHub Actions ([PR #3](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/3)). Pipeline de drift del objetivo con rechazo de lotes sin etiquetas; API con modelo falso; pruebas de datos y del modelo ([PR #4](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/4)). Fusión de los Pull Requests, ejecución de la demostración final en su equipo (commit `58e6c09`) y evidencias de las figuras 9b, 11–21, 23, 23b y 24 ([PR #6](https://github.com/DuvanCruzMendoza/mlops-proyecto/pull/6)). Consolidación de esta memoria. |

### Salidas de la IA que revisamos, corregimos o descartamos

- **Descartamos el primer diseño** (lote de 500, umbral de 0,30, referencia exportada a archivos, identificadores aleatorios) tras comprobar con los datos reales que generaba alertas en el escenario de control y dependencias entre nosotros.
- **Cambiamos la regla de alerta del objetivo** de un p-valor a un umbral en puntos porcentuales, después de ver que el p-valor marcaba drift en el control.
- **Revisamos la interpretación de las métricas de error**, para no presentar como demostrada una subestimación de los establecimientos grandes que las métricas agregadas no permiten comprobar.
- **Diferenciamos el drift natural del drift emulado** y evitamos atribuir el drift del control a una causa concreta sin un análisis que lo respalde.
- **Revisamos la unidad de las variables** en el diccionario de datos del DANE: no indica la unidad de `PRODBIND`, por lo que reportamos su escala original, y define `EELEC` en kW, por lo que no la tratamos como variable monetaria.
- **Verificamos los resultados en nuestros equipos**: los valores reportados (6 y 16 variables con drift, tasas de 29,3 % y 72,4 %, 70 pruebas) salen de nuestras ejecuciones y capturas.

## 9. Referencias

- DANE. *Encuesta Anual Manufacturera – EAM 2022. Diccionario de datos* (variables `PRODBIND`, `INVEBRTA`, `EELEC`, `SALARPER`). Archivo Nacional de Datos (ANDA). https://microdatos.dane.gov.co/index.php/catalog/836/data-dictionary/F1?file_name=EAM_2022
- DANE. *Metodología general Encuesta Anual Manufacturera – EAM* (DSO-EAM-MET-001). https://www.dane.gov.co/files/operaciones/EAM/met-EAM.pdf
- Evidently 0.7.23, código fuente de la versión instalada: selección del método por defecto (`legacy/calculations/stattests/registry.py`) y umbrales de Wasserstein y Jensen-Shannon (`wasserstein_distance_norm.py`, `jensenshannon.py`). https://github.com/evidentlyai/evidently
- Prefect. Documentación. https://docs.prefect.io
- MLflow. Documentación. https://mlflow.org/docs/latest
- Pytest. Documentación. https://docs.pytest.org
- GitHub Actions. Documentación. https://docs.github.com/actions
- Cala Castro, H. M. *Actividad 3* y *Plantilla de memoria*, repositorio del curso. https://github.com/henrycala/santoto-mlops-content/blob/main/docs/actividad-3.md

## Anexo A. Secuencia reproducible de la demostración

Desde la raíz del repositorio, en PowerShell:

```powershell
# 1. Servicios (desde el repositorio del curso)
cd $HOME\Documents\santoto-mlops-content\services
docker compose up -d

# 2. Proyecto en el commit de la demostración y dependencias desde poetry.lock
cd $HOME\Documents\mlops-proyecto
git switch main
git pull
poetry install

# 3. Variables de entorno (en cada terminal)
$env:PREFECT_API_URL = "http://localhost:4200/api"
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"

# 4. Champion: entrena; si no mejora al vigente, el alias no cambia
poetry run python flows/entrenamiento_flow.py

# 5 y 6. Inferencia en los tres niveles (cambia nivel_drift en config.yaml y lo muestra)
foreach ($n in "0.0", "0.3", "0.6") {
    poetry run python -c "import re, pathlib; p = pathlib.Path('configs/config.yaml'); t = p.read_text(encoding='utf-8'); p.write_text(re.sub(r'(nivel_drift:)\s*[0-9.]+', r'\g<1> $n', t, count=1), encoding='utf-8')"
    Select-String -Path configs\config.yaml -Pattern "nivel_drift"
    poetry run python flows/inferencia_flow.py
}

# 7. Verificación de los tres lotes
Get-ChildItem .\data\monitoreo\lotes

# 8. Flows de monitoreo
foreach ($n in "0.0", "0.3", "0.6") {
    poetry run python flows/drift_features_flow.py --nivel $n
    poetry run python flows/drift_evento_flow.py --nivel $n
}

# 9. Suite completa de pruebas
poetry run pytest -ra

# 10. Restablecer la configuración y comprobar que no queden cambios
poetry run python -c "import re, pathlib; p = pathlib.Path('configs/config.yaml'); t = p.read_text(encoding='utf-8'); p.write_text(re.sub(r'(nivel_drift:)\s*[0-9.]+', r'\g<1> 0.0', t, count=1), encoding='utf-8')"
git status --short
```

## Anexo B. Calibración exploratoria del tamaño de lote y del umbral

Generada con `poetry run python scripts/calibracion_drift.py`. Para cada tamaño de lote se tomaron 10 lotes de control de 2024 (nivel 0.0, sin perturbaciones; semillas 0 a 9) y se calculó con Evidently la fracción de las 17 variables con drift frente al entrenamiento. El detalle queda en `data/monitoreo/calibracion.csv`.

| Semilla | Lote de 500 | Lote de 1.500 |
|---:|---:|---:|
| 0 | 0,294 | 0,294 |
| 1 | 0,294 | 0,176 |
| 2 | 0,529 | 0,235 |
| 3 | 0,353 | 0,176 |
| 4 | 0,235 | 0,176 |
| 5 | 0,471 | 0,235 |
| 6 | 0,647 | 0,294 |
| 7 | 0,353 | 0,353 |
| 8 | 0,176 | 0,235 |
| 9 | 0,176 | 0,176 |
| **Mínimo** | 0,176 | 0,176 |
| **Mediana** | 0,324 | 0,235 |
| **Máximo** | 0,647 | 0,353 |

Lotes de control que habrían generado alerta (fracción superior al umbral):

| Umbral | Lote de 500 | Lote de 1.500 |
|---:|---:|---:|
| 0,30 | 5 de 10 | 1 de 10 |
| 0,40 | 3 de 10 | 0 de 10 |
| 0,50 | 2 de 10 | 0 de 10 |

Con 500 filas, la variabilidad entre lotes de control es alta: la fracción depende en buena medida de qué establecimientos entran en la muestra. Con 1.500 filas, la variabilidad se reduce y el umbral de 0,50 deja un margen amplio frente a los escenarios perturbados (0,824 y 0,941 con la semilla 42). Esta calibración es exploratoria: usa una sola partición temporal (2024) y diez semillas.
