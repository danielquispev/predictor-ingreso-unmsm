# ¿Te alcanza para San Marcos? Predictor de ingreso UNMSM 2027-II + agente de IA

![Póster del proyecto](video/poster_ingreso.png)

**Pruébalo:** https://danielquispev.github.io/predictor-ingreso-unmsm/ · el chat con el asesor de IA se abre en [Claude](https://claude.ai/artifact/XRUAzdYqJqBB5gVq7he7bg) con tu propia cuenta

Un postulante suele medir su avance por el puntaje del simulacro. Pero el puntaje que necesitas cambia con cada examen: la dificultad mueve todos los puntajes de un área alrededor de **±94 puntos**. Lo que no cambia es la **posición**: cuántos postulantes de tu área quedan por encima de ti.

Este proyecto predice, para cada escuela de San Marcos (sede Lima), **en qué posición de su área quedará el último ingresante** del examen 2027-II, y con eso calcula la **probabilidad de ingreso** de un postulante según su puntaje o su puesto. Encima del modelo hay un **agente de IA** con el que el postulante conversa: Claude decide qué consultar y explica, y cada número sale del modelo.

## Resultados (5 exámenes de prueba, 2025-I a 2027-I, que el modelo no vio)

El modelo es una regresión: predice el puesto del último ingresante de cada escuela. Se evalúa como regresión sobre los 347 cortes de prueba, y después la probabilidad que genera para 124 mil postulantes.

| Modelo | RMSE (log) | MAE (log) | Error mediano del corte | R² del cambio | Brier |
|---|---|---|---|---|---|
| Repetir el último corte | 0,563 | 0,435 | 34 % | 0,00 | 0,0342 |
| XGBoost | 0,470 | 0,344 | 25 % | 0,30 | 0,0248 |
| LightGBM | 0,468 | 0,344 | 24 % | 0,31 | 0,0240 |
| Random Forest | 0,463 | 0,337 | 24 % | 0,32 | 0,0238 |
| Elastic Net | 0,387 | 0,289 | 21 % | 0,53 | 0,0219 |
| **Regresión lineal reducida (modelo final)** | **0,378** | **0,291** | **23 %** | **0,55** | **0,0220** |

- **33 % menos RMSE** que repetir el último corte, y 36 % menos error en la probabilidad de cada postulante (Brier).
- El R² se mide sobre el cambio del corte de un examen a otro, que es lo difícil de predecir: el modelo explica el 55 % de ese cambio y repetir el último corte, nada.
- Error mediano del 23 %: si el corte real es el top 10 %, el modelo suele decir entre 7,7 % y 12,3 %.
- Intervalos: el del 80 % cubre el 76 % de los cortes y el del 95 % el 89 %. Las colas son algo más pesadas que la normal.
- Elastic Net empata con el modelo final: tiene algo menos de MAE y más RMSE, y el intervalo bootstrap de la diferencia cruza el cero. Por la regla de selección, fijada antes de comparar, gana el más simple: **2 variables** (cambio de vacantes y rebote del corte anterior).
- Los modelos de árboles pierden: con unas 350 filas de entrenamiento y una relación casi lineal (el doble de vacantes deja entrar casi el doble de la fracción del área), no hay nada no lineal que aprender.
- El modelo final espera un 6 % más de ingresantes que los reales: sus probabilidades pecan un poco de optimistas.

**Para 80 % de probabilidad en 2027-II** hay que quedar en el top 1,5 % del grupo de Medicina, 2,6 % para Ing. de Sistemas, 3,4 % para Derecho y 6,8 % para Psicología.

## Cómo se hizo

| Notebook | Contenido |
|---|---|
| [`01_datos.ipynb`](01_datos.ipynb) | Scraping de los resultados oficiales de 9 exámenes (2023-II a 2027-I): 201 517 postulantes, 570 cortes de escuela por proceso. Pisos de puntaje por proceso |
| [`02_supuestos_y_EDA.ipynb`](02_supuestos_y_EDA.ipynb) | Supuestos S1–S7, cada proceso como una cohorte, por qué la posición y no el puntaje |
| [`03_variables.ipynb`](03_variables.ipynb) | Target, feature engineering, correlaciones, VIF y estabilidad de las variables entre procesos (CSI) |
| [`04_modelado.ipynb`](04_modelado.ipynb) | 13 modelos con validación temporal (walk-forward), probabilidad por postulante, calibración, bootstrap, supuestos y estabilidad de coeficientes |
| [`05_prediccion_2027II.ipynb`](05_prediccion_2027II.ipynb) | Predicción para 2027-II y paso de posición a puntos |

**Target:** y = log(1 − percentil del último ingresante / 100) dentro de su grupo de examen; el modelo predice su cambio frente al proceso anterior. Los cortes que fijó el piso de puntaje (la escuela no llenó sus vacantes) se excluyen.

**Validación:** ventana creciente en el tiempo. Un k-fold aleatorio no sirve aquí: mezclaría exámenes futuros con pasados, y la dificultad es común a todo un examen.

## El agente

La versión pública es una página web (`web/`): la ficha calcula en el navegador y el asesor es Claude con las mismas herramientas, usando la cuenta de quien la abre. `agente/` tiene la versión en Streamlit con la API de Claude:

- `herramientas.py`: los cálculos, deterministas y probados contra el notebook 05 (buscar escuela, probabilidad por posición o puntaje, escuelas de tu grupo ordenadas por probabilidad, historial de cortes).
- `asesor.py`: el agente sobre la API de Claude, con un bucle de herramientas. Claude conversa y elige qué consultar; no puede inventar cifras.
- `visual.py`: lo que la app dibuja bajo cada respuesta (la regla con tu posición frente al corte, las escuelas a tu alcance, el historial).
- `app.py`: la interfaz. La ficha imita la cartilla óptica del examen.

Para correrla en local:

```bash
pip install -r agente/requirements.txt
ant auth login            # o define ANTHROPIC_API_KEY
streamlit run agente/app.py
```

Para desplegarla en Streamlit Community Cloud, el archivo principal es `agente/app.py` y los secretos van en Settings > Secrets (ver `.streamlit/secrets.toml.ejemplo`). La app limita las preguntas por conversación y por día, porque cada pregunta usa la API.

## Datos y privacidad

Los resultados de admisión son públicos, pero incluyen nombres. Aquí **no se guardan nombres ni códigos de postulante**: el código solo se usó para quitar duplicados al construir las tablas. El repositorio no incluye los datos crudos ni las tablas por postulante (`datos/` está en `.gitignore`); solo publica agregados por escuela en `resultados/`. El código de descarga está en `src/`.

## Limitaciones

- Las vacantes y el piso de 2027-II son supuestos (las del último proceso II de cada escuela y el piso de 2027-I) hasta que salga el reglamento.
- Solo sede Lima y modalidad examen general.
- Fuera de muestra, el intervalo del 95 % cubre el 89 %: las colas son algo más pesadas que la normal. Las probabilidades extremas se comunican como "muy probable", nunca como seguras.
- Un puntaje de simulacro de academia no se califica igual que el examen real; el resultado por puntaje es orientativo.

Proyecto independiente; no está afiliado a la UNMSM.

Daniel Quispe Villena · Estadística, UNMSM
