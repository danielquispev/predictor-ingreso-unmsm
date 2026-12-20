import nbformat as nbf
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]


def nuevo():
    nb = nbf.v4.new_notebook(); cells = []
    return nb, cells, (lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))), (lambda s: cells.append(nbf.v4.new_code_cell(s.strip())))


SETUP = """
import sys, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
sys.path.insert(0, 'src')
import construir as C, variables as V, modelos as M

warnings.filterwarnings('ignore')
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 100)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})
"""

# =============================================================== 03
nb, cells, md, code = nuevo()
md("""
# 03 · Variables (feature engineering)

**Objetivo (decidido en el notebook 02):**

$$y_{jt} = \\log\\left(1 - \\frac{\\text{percentil del mínimo}_{jt}}{100}\\right)$$

Es el log de la **fracción del grupo de examen que queda en o por encima del mínimo** de la escuela *j* en el proceso *t*. Por ejemplo, un mínimo en el percentil 95 da y = log(0,05).

Por qué esta escala:
1. Elimina la dificultad de la prueba, que mueve todos los puntajes de un área a la vez.
2. Iguala la variabilidad entre escuelas poco y muy exigentes, cosa que el percentil lineal no logra.
3. Tiene una lectura estructural: si una escuela duplica sus vacantes con la misma demanda, la fracción que ingresa también se duplica aproximadamente, así que y sube log(2).

**Regla contra la fuga de información:** las variables de la fila (*j*, *t*) usan solo procesos anteriores a *t*, más lo que se publica **antes** del examen (vacantes, piso y semestre de *t*). Los postulantes del proceso *t* no se usan, porque no se conocen por escuela hasta después del examen.
""")
code(SETUP + """
T = pd.read_parquet('datos/procesados/cortes.parquet')
D = M.preparar(V.panel(T))
print('Filas escuela × proceso:', len(D), '| con historia:', D.lag_y.notna().sum(), '| aptas (corte competitivo hoy y antes):', M.apto(D).sum())
""")

md("""
## Variables

| Variable | Definición | ¿Se conoce antes del examen? |
|---|---|---|
| `lag_y` | y del último proceso con datos de la escuela | Sí |
| `d_log_vac` | log(vacantes de *t* / vacantes del último proceso) | Sí (reglamento) |
| `cambio_I`, `cambio_II` | El último proceso fue de otro semestre y *t* es I (o II) | Sí |
| `brecha_sem` | y del último proceso del mismo semestre − `lag_y` | Sí |
| `lag_log_ratio` | log(postulantes por vacante) del último proceso | Sí |
| `lag_dy0` | Último cambio de y (para el efecto rebote; 0 si no hay) | Sí |
| `es_I` | *t* es un proceso I | Sí |

**El modelo predice el cambio** `dy = y − lag_y`, no el nivel. El nivel ya lo da `lag_y`; lo difícil es anticipar cuánto se mueve.
""")
code("""
A = D[M.apto(D)]
A[['dy'] + M.FEATS_LIN].describe().T.round(3)
""")
code("""
corr = A[['dy'] + M.FEATS_LIN].corr()['dy'].drop('dy').sort_values()
ax = corr.plot.barh(figsize=(6, 3), title='Correlación de cada variable con el cambio dy')
ax.axvline(0, color='grey', lw=.6)
plt.tight_layout(); plt.savefig('figuras/03_correlaciones.png')
corr.round(2)
""")

md("""
## Feature engineering

| Paso | Qué se hizo | Por qué |
|---|---|---|
| Target | percentil del mínimo → log(1 − percentil/100) | Quita la dificultad de la prueba e iguala varianzas (notebook 02, S2 y S7) |
| Predecir el cambio | dy = y − lag_y | El nivel ya lo da el último corte; lo difícil es el cambio |
| Rezagos | `lag_y` = último proceso **con corte competitivo**, aunque no sea el inmediato anterior; `lag_sem_y` = último del mismo semestre | 2024-II y 2026-II están incompletos y los pisos censuran escuelas |
| Diferencias en log | `d_log_vac` = log(vacantes nuevas / vacantes del último proceso) | Hace lineal la relación (elasticidad ≈ 1) |
| Indicadores | `cambio_I`, `cambio_II`, `es_I` | El semestre cambia la oferta |
| Demanda pasada | `lag_log_ratio` = log(postulantes/vacante) del último proceso | La demanda del proceso actual no se conoce antes del examen |
| Imputación | sin cambio previo → `lag_dy0` = 0; sin semestre previo → `brecha_sem` = 0; sin demanda previa → mediana; sin vacantes nuevas → `d_log_vac` = 0 | Valores neutros: "sin información = sin cambio" |
| Exclusiones | Filas censuradas por el piso: no entran ni como target ni como rezago | Su mínimo lo fijó la regla, no la competencia |
| Escalado | Solo en los modelos que lo necesitan (regresión con ridge, Elastic Net, SVR), dentro del entrenamiento de cada pliegue | Evita fuga de información de la media o la DE |
| Lo que **no** se usa | Postulantes del proceso *t* por escuela, puntajes en puntos, nombres | Se conocen después del examen, dependen de la dificultad o son datos personales |
""")
code("""
imp = pd.DataFrame({
    'lag_dy0 = 0 (sin cambio previo)': A.lag_dy.isna().mean(),
    'brecha_sem = 0 (sin proceso del mismo semestre)': A.lag_sem_y.isna().mean(),
    'd_log_vac = 0 (sin vacantes nuevas)': (A.vacantes.isna()).mean(),
}, index=['% de filas imputadas']).T
(100 * imp).round(1)
""")

md("""
## Correlaciones entre variables y multicolinealidad

Si dos variables dicen casi lo mismo, la regresión reparte el efecto entre ellas de forma inestable. Se revisa con la matriz de correlaciones y con el **VIF**: más de 5 es preocupante y más de 10 es grave.
""")
code("""
from statsmodels.stats.outliers_influence import variance_inflation_factor
AM = A.assign(grupo_cod=A.grupo_examen.map(M.GRUPOS), media_y=A.media_y.fillna(A.lag_y),
              lag_log_presentes=A.lag_log_presentes.fillna(0.0))
CANDIDATAS = M.FEATS_LIN + ['lag_y', 'es_I', 'log_vacantes', 'lag_log_presentes', 'media_y', 'grupo_cod']
cm = AM[CANDIDATAS].corr()
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(cm, cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(cm))); ax.set_xticklabels(cm.columns, rotation=60, ha='right', fontsize=8)
ax.set_yticks(range(len(cm))); ax.set_yticklabels(cm.columns, fontsize=8)
for i in range(len(cm)):
    for j in range(len(cm)):
        ax.text(j, i, f'{cm.iloc[i, j]:.1f}', ha='center', va='center', fontsize=6)
plt.colorbar(im, fraction=.04); ax.set_title('Correlación entre las variables de los modelos')
plt.tight_layout(); plt.savefig('figuras/03_matriz_correlacion.png')
pares = cm.where(np.triu(np.ones(cm.shape, bool), 1)).stack().sort_values(key=abs, ascending=False)
print('Pares más correlacionados:'); print(pares.head(6).round(2).to_string())
""")
code("""
def vif(cols):
    Xv = np.column_stack([np.ones(len(AM)), AM[cols].values])
    return pd.Series([variance_inflation_factor(Xv, i + 1) for i in range(len(cols))], index=cols)
import warnings; warnings.simplefilter('ignore')
pd.concat({'candidatas ML (todas)': vif([f for f in CANDIDATAS if f != 'grupo_cod']),
           'ML final': vif([f for f in M.FEATS_ML if f != 'grupo_cod']),
           'regresión completa (6)': vif(M.FEATS_LIN), 'reducida (2)': vif(['d_log_vac', 'lag_dy0'])}, axis=1).round(2).replace(np.inf, 999)
""")

md("""
## Estabilidad en el tiempo: CSI por variable y PSI del target

Como en riesgo, se compara la distribución de cada variable en **cada proceso** contra los **demás procesos del mismo semestre** (5 tramos con los quintiles de la referencia; las binarias se comparan por categoría). Se usa el mismo semestre porque las variables de calendario y las vacantes cambian a propósito entre I y II: ese cambio lo conoce el modelo y no es inestabilidad. Referencias usuales: < 0,10 estable, 0,10–0,25 cambio moderado, > 0,25 cambio fuerte.

**Ojo con el tamaño:** cada proceso tiene solo 20 a 76 escuelas, así que el CSI tiene ruido aun sin cambio real. Por eso se muestra también el valor que daría el puro azar, (k − 1)·(1/n + 1/N).
""")
code("""
def indice(ref, act, k=5):
    ref, act = pd.Series(ref).dropna(), pd.Series(act).dropna()
    if ref.nunique() <= 2:
        cats = sorted(ref.unique()); r = ref.value_counts(normalize=True).reindex(cats, fill_value=0)
        a = act.value_counts(normalize=True).reindex(cats, fill_value=0)
    else:
        cortes = np.unique(np.quantile(ref, np.linspace(0, 1, k + 1))); cortes[0], cortes[-1] = -np.inf, np.inf
        r = pd.cut(ref, cortes).value_counts(normalize=True, sort=False)
        a = pd.cut(act, cortes).value_counts(normalize=True, sort=False)
    r, a = r.clip(lower=1e-4), a.clip(lower=1e-4)
    return float(((a - r) * np.log(a / r)).sum())

VARS_CSI = ['y', 'dy'] + M.FEATS_LIN + ['lag_y', 'log_vacantes']
procs = [p for p in C.PROCESOS if p in set(A.proceso)]
sem = dict(zip(A.proceso, A.semestre))
ref_de = lambda p: A[(A.semestre == sem[p]) & (A.proceso != p)]
csi = pd.DataFrame({p: {v: indice(ref_de(p)[v], A.loc[A.proceso == p, v]) for v in VARS_CSI} for p in procs})
n_p = A.proceso.value_counts()
csi.loc['(azar esperado)'] = [4 * (1 / n_p[p] + 1 / len(ref_de(p))) for p in procs]
csi.loc['(n escuelas)'] = [n_p[p] for p in procs]
csi.round(2)
""")
code("""
fig, ax = plt.subplots(figsize=(9, 4))
z = csi.drop(['(azar esperado)', '(n escuelas)'])
im = ax.imshow(z.values, cmap='Reds', vmin=0, vmax=.5, aspect='auto')
ax.set_xticks(range(z.shape[1])); ax.set_xticklabels(z.columns); ax.set_yticks(range(z.shape[0])); ax.set_yticklabels(z.index)
for i in range(z.shape[0]):
    for j in range(z.shape[1]):
        ax.text(j, i, f'{z.values[i, j]:.2f}', ha='center', va='center', fontsize=7)
plt.colorbar(im, fraction=.03); ax.set_title('CSI de cada variable por proceso (referencia: los demás procesos del mismo semestre)')
plt.tight_layout(); plt.savefig('figuras/03_csi.png')
""")
md("""
**Lectura de correlaciones, VIF y CSI.**
- **Redundancias:** entre las variables candidatas había redundancias exactas, con VIF infinito. `es_I` es el espejo de `cambio_II` y `lag_log_presentes` sale de combinar la demanda con las vacantes. Además `media_y` y `lag_y` tienen correlación 0,95. Las tres se quitaron.
- **VIF de lo que queda:**
  - modelos de ML: entre 1,2 y 6,6 (el más alto es `lag_y`);
  - regresión completa: menor a 4,4;
  - **regresión reducida: 1,07**.
- **CSI contra los demás procesos del mismo semestre:**
  - **2024-I y 2024-II salen muy distintos** en `y`, `lag_y`, `brecha_sem` y `lag_dy0`, con CSI mayor a 1. El piso de 900 dejó como competitivas solo a las escuelas más exigentes, y eso cambia la mezcla. Es como una cosecha con otra política de admisión.
  - **Los procesos recientes son estables:**
    - 2025-II, 2026-I y 2026-II tienen casi todo por debajo de 0,35;
    - **2027-I, el out-of-time, tiene todo por debajo de 0,55**, cerca del ruido esperado (0,09) en la mayoría.
  - Los CSI altos de `d_log_vac` (2024-II y 2025-I) y de `cambio_I` (2026-I) vienen de los huecos de 2024-II y 2026-II: el "último proceso con dato" no siempre es el inmediato anterior.
- **Conclusión:** la mezcla cambia en 2024 por la regla del piso, no por inestabilidad del fenómeno. La relación que el modelo aprende es estable: los coeficientes casi no cambian entre ventanas (notebook 04, sección 4).
""")

md("""
## La relación estructural: elasticidad frente a las vacantes

Si no cambia nada más, duplicar las vacantes debería subir y en log(2), y la elasticidad sería 1. Si sale menor que 1, parte de las vacantes nuevas atrae a más postulantes.
""")
code("""
import statsmodels.api as sm
X = sm.add_constant(A[['d_log_vac']])
m = sm.OLS(A.dy, X).fit(cov_type='cluster', cov_kwds={'groups': A.cod})
print(m.summary().tables[1])
lo, hi = m.conf_int().loc['d_log_vac']
print(f'\\nElasticidad estimada: {m.params.d_log_vac:.2f}  (IC 95 %: {lo:.2f} a {hi:.2f}; errores agrupados por escuela)')
""")
code("""
fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(A.d_log_vac, A.dy, s=14, alpha=.6)
xs = np.linspace(A.d_log_vac.min(), A.d_log_vac.max(), 50)
ax.plot(xs, xs, '--', color='grey', label='elasticidad 1')
ax.plot(xs, m.params.const + m.params.d_log_vac * xs, color='C3', label=f'estimada {m.params.d_log_vac:.2f}')
ax.set_xlabel('Δ log(vacantes)'); ax.set_ylabel('Δ y'); ax.legend()
plt.tight_layout(); plt.savefig('figuras/03_elasticidad_vacantes.png')
""")
md("""
### ¿Qué queda del rebote y del efecto semestre después de las vacantes?

En el notebook 02 el mínimo "rebota" (sube y luego baja) y los procesos I son más exigentes que los II. Si las dos cosas vienen del ciclo de vacantes, deberían desaparecer al restar el efecto de las vacantes.
""")
code("""
from scipy import stats as st
A2 = A.assign(resid=A.dy - A.d_log_vac)
print(f'Variación del cambio dy: DE {A.dy.std():.3f} → DE después de restar las vacantes {A2.resid.std():.3f}'
      f'  ({1 - A2.resid.var() / A.dy.var():.0%} de la varianza explicada por las vacantes)')
# ciclo de vacantes: ¿las vacantes suben y bajan alternadamente?
v = A.dropna(subset=['d_log_vac']).sort_values(['cod', 'orden'])
v['prev'] = v.groupby('cod').d_log_vac.shift()
v = v.dropna(subset=['prev'])
r, pv = st.pearsonr(v.prev, v.d_log_vac)
print(f'Ciclo de vacantes: corr(Δvac anterior, Δvac actual) = {r:.2f} (p = {pv:.3f}, n = {len(v)})')
# rebote del residuo
w = A2.sort_values(['cod', 'orden']); w['prev'] = w.groupby('cod').resid.shift(); w = w.dropna(subset=['prev'])
r2, p2 = st.pearsonr(w.prev, w.resid)
print(f'Rebote después de las vacantes: corr = {r2:.2f} (p = {p2:.3f}, n = {len(w)}); el ruido puro daría −0,50')
# semestre
t, p3 = st.ttest_ind(A2.resid[A2.cambio_I == 1], A2.resid[A2.cambio_II == 1])
print(f'Efecto semestre después de las vacantes: residuo medio hacia I {A2.resid[A2.cambio_I == 1].mean():+.3f} '
      f'vs hacia II {A2.resid[A2.cambio_II == 1].mean():+.3f} (p = {p3:.3f})')
""")
md("""
**Lectura.** Este es el hallazgo central del proyecto.
- **Elasticidad:** 0,94 (IC 95 %: 0,83 a 1,06). No se distingue de 1: si una escuela duplica sus vacantes, la fracción del área que entra se duplica.
- **Ciclo de vacantes:** las vacantes suben y bajan de forma alternada (correlación −0,75), y solas explican el **57 %** de la varianza del cambio del corte.
- **Lo que queda después de restar las vacantes:**
  - el "rebote" baja a −0,52, que es exactamente lo que da el ruido de medir un mínimo (−0,50);
  - el efecto semestre desaparece (p = 0,58).

El rebote y el semestre no eran fenómenos propios: eran el ciclo de vacantes. El rebote que queda es una corrección por ruido y por eso se conserva en el modelo.
""")
code("""
D.to_parquet('datos/procesados/panel.parquet', index=False)
print('Guardado: datos/procesados/panel.parquet')
""")
nb["cells"] = cells; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, BASE / "03_variables.ipynb")

# =============================================================== 04
nb, cells, md, code = nuevo()
md("""
# 04 · Modelado: comparación de modelos con validación por proceso

**Esquema walk-forward:** para cada proceso de prueba *t*, los modelos se entrenan solo con procesos anteriores y predicen *t*. Así se simula exactamente el uso real: predecir el próximo examen con lo que se sabía antes.

| Modelo | Qué hace |
|---|---|
| Repetir el último mínimo | Lo que publican las academias: "el mínimo fue X" |
| Repetir el último del mismo semestre | Reconoce que el I y el II son distintos |
| Último + cambio de vacantes | Estructural, sin parámetros: elasticidad 1 frente a las vacantes |
| Regresión lineal | Aprende el efecto de cada variable sobre el cambio |
| Modelo mixto (jerárquico) | Lo anterior + una tendencia propia de cada escuela, encogida hacia 0 cuando hay poca historia (Bayes empírico) |
| Estructural + rebote y semestre | Elasticidad 1 fija y aprende solo el rebote y el cambio de semestre |
| Regresión lineal reducida | Solo el cambio de vacantes y el rebote (ver la revisión de signos) |
| Elastic Net | Regresión con penalización L1 + L2 sobre todas las variables de ML |
| SVR (kernel RBF) | Regresión de vectores de soporte, no lineal |
| Random Forest | Promedio de muchos árboles independientes (*bagging*) |
| XGBoost, LightGBM, CatBoost | *Boosting*: árboles pequeños en secuencia, cada uno corrige al anterior |

**Variables de los modelos de ML (9):** las 6 de la regresión más el nivel anterior `lag_y`, el tamaño de la escuela (`log_vacantes`) y el grupo de examen. Las redundantes se quitaron con el VIF del notebook 03.

**Hiperparámetros:** se eligen en una grilla pequeña con **validación temporal dentro del entrenamiento**: se ajusta con los procesos anteriores y se valida con el último que hay en train. Después se reajusta con todo el entrenamiento. El proceso de prueba nunca se usa para elegir nada.

**Dos evaluaciones:**
1. **Del corte:** el error al predecir el mínimo, en y y en puntos percentiles.
2. **De la probabilidad:** para **cada postulante** del proceso de prueba se calcula su probabilidad de ingreso y se compara con lo que pasó. Se mide con el Brier y la log-loss, y con la **calibración**: de los que el modelo dio 70 %, ¿ingresó alrededor del 70 %?

**Regla de elección, fijada antes de mirar los resultados.** El producto es una probabilidad, así que gana el modelo con **menor Brier** sobre los postulantes de los procesos de prueba, con o sin recalibración. Si dos quedan a menos de 0,0005, se considera empate y se elige el más simple. El error del corte y la calibración por proceso sirven para revisar, no para elegir.
""")
code(SETUP + """
T = pd.read_parquet('datos/procesados/cortes.parquet')
P = pd.read_parquet('datos/procesados/postulantes.parquet')
P = P[(P.sede == 'LIMA') & (P.cod != '') & ~P.puntaje_especial]
D = V.panel(T)
procesos = [p for p in C.PROCESOS if p in set(D.proceso)]
pred = M.walk_forward(D, procesos[1:], min_train=40)
procesos_prueba = pred.proceso.unique().tolist()
print('Procesos evaluados:', pred.proceso.unique().tolist())
""")

md("""
## 0. Diseño: target, partición y validación cruzada

| Elemento | Definición |
|---|---|
| **Unidad** | Escuela × proceso (sede Lima) |
| **Target** | y = log(1 − percentil del último ingresante en 1.ª opción / 100), dentro del grupo de examen. El modelo predice dy = y − lag_y |
| **Filas para entrenar** | Escuelas con corte **competitivo** en el proceso y en su rezago. Se excluyen las censuradas por el piso |
| **Validación cruzada** | **Walk-forward con ventana creciente** (validación cruzada temporal). Un *k-fold* aleatorio no sirve: mezclaría exámenes futuros en el entrenamiento y la dificultad de cada examen es común a todas sus escuelas |
| **Hiperparámetros (ML)** | Validación temporal **anidada**: dentro de cada pliegue se valida con el último proceso del entrenamiento |
| **Prueba** | Cada proceso de 2025-I a 2027-I, predicho solo con los anteriores. 2027-I es el *out-of-time* más reciente |
| **σ de cada modelo** | Desviación de sus errores en los pliegues **anteriores** (sin mirar el proceso que se evalúa) |
| **Evaluación final** | Brier y log-loss sobre **cada postulante** presente de los procesos de prueba |
""")
code("""
DP0 = M.preparar(D); ok0 = M.apto(DP0); o = dict(zip(DP0.proceso, DP0.orden))
pres = P[P.presente].groupby('proceso').size()
filas = []
for t in procesos_prueba:
    tr = DP0[ok0 & (DP0.orden < o[t])]
    te = DP0[(DP0.proceso == t) & DP0.lag_y.notna()]
    filas.append({'proceso de prueba': t, 'entrena con': f"{tr.proceso.iloc[0]} … {tr.proceso.iloc[-1] if False else sorted(tr.proceso.unique(), key=o.get)[-1]}",
                  'procesos en train': tr.proceso.nunique(), 'filas train': len(tr),
                  'escuelas a predecir': len(te), 'de ellas competitivas': int(M.apto(te).sum()), 'postulantes evaluados': int(pres.get(t, 0))})
pd.DataFrame(filas)
""")
code("""
# Cuántas variables usa cada modelo
info = []
for Mo in M.MODELOS:
    m = Mo()
    if hasattr(m, 'feats'):
        f = list(m.feats)
    else:
        f = {'Repetir el último mínimo': ['lag_y'], 'Repetir el último del mismo semestre': ['lag_sem_y'],
             'Último + cambio de vacantes': ['lag_y', 'd_log_vac']}[Mo.nombre]
    extra = {'Último + cambio de vacantes': ' (sin parámetros)', 'Estructural + rebote y semestre': ' + d_log_vac con coeficiente fijo 1',
             'Modelo mixto (jerárquico)': ' + intercepto aleatorio por escuela'}.get(Mo.nombre, '')
    grid = len(getattr(Mo, 'grid', [None])) if isinstance(m, M.ML) else 0
    info.append({'modelo': Mo.nombre, 'n_variables': len(f), 'variables': ', '.join(f) + extra,
                 'combinaciones de hiperparámetros probadas': grid or '—'})
pd.set_option('display.max_colwidth', 120)
pd.DataFrame(info).set_index('modelo')
""")

md("## 1. Error del corte")
code("""
ev = pred[pred.competitivo & pred.y.notna()].copy()
ev['err'] = ev.y - ev.y_hat
ev['err_pct'] = ev.pct_min_ingreso - V.de_logshare(ev.y_hat)
mae = lambda s: s.abs().mean()
por_proc = ev.pivot_table(index='modelo', columns='proceso', values='err_pct', aggfunc=mae).round(2)
total = ev.groupby('modelo').agg(n=('err', 'size'), MAE_y=('err', mae), MAE_percentil=('err_pct', mae),
                                 RMSE_y=('err', lambda e: np.sqrt((e ** 2).mean())))
tabla = total.join(por_proc).sort_values('MAE_y').round(3)
tabla
""")
code("""
base = tabla.loc['Repetir el último mínimo', 'MAE_y']
(100 * (1 - tabla.MAE_y / base)).round(1).rename('% menos error que repetir el último mínimo').to_frame()
""")
code("""
# ¿La diferencia con el método de las academias es sistemática? Prueba de Diebold-Mariano simple (pareada por escuela)
ref_err = ev[ev.modelo == 'Repetir el último mínimo'].set_index(['proceso', 'cod']).err.abs()
for mod in tabla.index:
    if mod == 'Repetir el último mínimo': continue
    e = ev[ev.modelo == mod].set_index(['proceso', 'cod']).err.abs()
    d = (ref_err - e).dropna()
    t, pv = stats.ttest_1samp(d, 0)
    print(f'{mod:40s} ganancia media |e| = {d.mean():+.3f}   p = {pv:.3f}   (gana en {(d > 0).mean():.0%} de las escuelas)')
""")

md("## 2. Probabilidad de ingreso por postulante")
code("""
E = M.evaluar_postulantes(pred, P)
met = M.metricas_prob(E).sort_values('brier')
met.round(4)
""")
md("""
### Recalibración

Si el modelo resulta sistemáticamente optimista o pesimista, se corrige con una **recalibración de Platt fuera de muestra**: para el proceso *t* se ajusta una logística sobre z = (ŷ − ys)/σ usando **solo los postulantes de los procesos de prueba anteriores**. Como el primer proceso de prueba no tiene pasado, la comparación se hace sobre los procesos restantes.
""")
code("""
E = M.recalibrar(E, procesos_prueba)
h = E.dropna(subset=['p_recal'])
from sklearn.metrics import brier_score_loss, log_loss
comp = h.groupby('modelo').apply(lambda g: pd.Series({
    'brier': brier_score_loss(g.ingreso, g.p), 'brier_recal': brier_score_loss(g.ingreso, g.p_recal),
    'log_loss': log_loss(g.ingreso, np.clip(g.p, 1e-6, 1 - 1e-6)), 'log_loss_recal': log_loss(g.ingreso, np.clip(g.p_recal, 1e-6, 1 - 1e-6)),
    'esperados': g.p.sum(), 'esperados_recal': g.p_recal.sum(), 'reales': g.ingreso.sum()}))
print('Procesos de esta comparación:', h.proceso.unique().tolist())
comp.sort_values('brier_recal').round(4)
""")
code("""
# Calibración: solo los postulantes con incertidumbre real (probabilidad entre 2 % y 98 %)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot([0, 1], [0, 1], '--', color='grey')
mejores = comp.sort_values('brier_recal').index[:2].tolist()
for mod, col, et in [(m, c, f'{m} ({"recalibrado" if c == "p_recal" else "sin recalibrar"})') for m in mejores for c in ['p', 'p_recal']] + [('Repetir el último mínimo', 'p', 'Repetir el último mínimo')]:
    g = h[(h.modelo == mod) & h[col].between(.02, .98)]
    if len(g) < 50: continue
    b = pd.cut(g[col], np.linspace(0, 1, 11))
    c = g.groupby(b).agg(p=(col, 'mean'), obs=('ingreso', 'mean'), n=(col, 'size')).dropna()
    ax.plot(c.p, c.obs, marker='o', label=et, ls='-' if col == 'p_recal' else ':')
ax.set_xlabel('probabilidad predicha'); ax.set_ylabel('fracción que ingresó'); ax.legend(fontsize=8)
ax.set_title('Calibración (postulantes cerca del corte)')
plt.tight_layout(); plt.savefig('figuras/04_calibracion.png')
""")
code("""
# Cobertura de los intervalos del corte: el 80 % debería contener al mínimo real 80 % de las veces
z = stats.norm.ppf(.9)
ev['dentro80'] = (ev.err.abs() <= z * ev.sigma)
ev.groupby('modelo').dentro80.mean().round(2).rename('cobertura del intervalo 80 %').to_frame()
""")
md("""
### Calibración por proceso (cada proceso es una cosecha)

¿El nivel acierta en cada proceso o solo en promedio? Se comparan los ingresos esperados (la suma de las probabilidades) con los reales, proceso por proceso. Se agrega la **recalibración de nivel**, como en riesgo: un solo desplazamiento elegido para que el proceso anterior cuadre.
""")
code("""
E = M.recalibrar_nivel(E, procesos_prueba)
cand = comp.sort_values('brier_recal').index[:3].tolist() + ['Repetir el último mínimo']
filas = []
for mod in cand:
    g = E[E.modelo == mod]
    for col, et in [('p', 'sin recalibrar'), ('p_recal', 'Platt'), ('p_nivel', 'nivel')]:
        x = g.dropna(subset=[col]).groupby('proceso').apply(lambda h: h[col].sum() / h.ingreso.sum() - 1)
        filas.append(x.rename(f'{mod} · {et}'))
cal_proc = (100 * pd.DataFrame(filas)).round(1)
print('Ingresos esperados vs reales, en % de desvío (0 = perfecto; + = el modelo promete de más):')
cal_proc
""")
code("""
h3 = E.dropna(subset=['p_recal', 'p_nivel'])
print('Brier en los procesos con las tres versiones:', h3.proceso.unique().tolist())
h3.groupby('modelo').apply(lambda g: pd.Series({c: brier_score_loss(g.ingreso, g[c]) for c in ['p', 'p_recal', 'p_nivel']})).sort_values('p').round(4)
""")

md("""
### ¿La ventaja es ruido?

Los postulantes de una misma escuela comparten el mismo corte, así que no son independientes. El intervalo de confianza se obtiene remuestreando **escuelas-proceso completas** (bootstrap por grupos), igual que se remuestreaba la cartera en riesgo.
""")
code("""
mejor = comp.sort_values('brier').index[0]
for rival in ['Repetir el último mínimo', 'Último + cambio de vacantes', 'Regresión lineal reducida', 'Elastic Net', 'Random Forest', 'XGBoost', 'LightGBM', 'CatBoost']:
    if rival == mejor: continue
    d0, (lo, hi) = M.bootstrap_escuelas(h, mejor, rival)
    print(f'Brier {mejor} − {rival}: {d0:+.4f}  (IC 95 %: {lo:+.4f} a {hi:+.4f})  →  ' + ('diferencia real' if hi < 0 else 'no se distingue del ruido'))
""")
md("""
## Elección del modelo

**Gana la regresión lineal reducida**, con solo el cambio de vacantes y el rebote. Lo dice la regla fijada antes de mirar los resultados:
- tiene el menor Brier en 5 procesos de prueba y 124 mil postulantes (0,0220);
- también es el menor en los 4 procesos con recalibración (0,0223).

| Comparación (bootstrap por escuela) | Diferencia de Brier | IC 95 % |
|---|---|---|
| contra repetir el último mínimo | −0,0136 | −0,0186 a −0,0092 → diferencia real |
| contra LightGBM | −0,0021 | −0,0041 a −0,0003 → diferencia real |
| contra "último + cambio de vacantes" | −0,0011 | −0,0031 a +0,0007 → empate estadístico |

**Lecturas:**
- **Frente a lo que hacen las academias** (repetir el último mínimo), el error del corte baja un **33 %** y el Brier un **36 %**.
- **El modelo de 0 parámetros** (solo ajusta por vacantes) queda casi igual. Lo que importa es usar las vacantes, no la sofisticación.
- **Machine learning:**
  - Se probaron **Elastic Net, SVR, Random Forest, XGBoost, LightGBM y CatBoost**, con 9 variables e hiperparámetros elegidos por validación temporal anidada.
  - **Elastic Net empata** con la regresión reducida: Brier 0,0219 contra 0,0220, con un IC de la diferencia que cruza el 0. Como usa 8 variables contra 2, por la regla gana la más simple.
  - **Los árboles quedan por detrás:** Brier de 0,0238 a 0,0248 y error del corte 20–23 % menor que el de las academias, contra 33 % de la regresión. Random Forest, XGBoost y CatBoost pierden con diferencia significativa; LightGBM casi.
  - **Los modelos de árboles también calibran peor:** su intervalo del 80 % cubre solo entre 65 % y 74 %.
  - **La razón:** hay unas 350 filas para entrenar y la relación es casi lineal (elasticidad ≈ 1). No queda estructura no lineal que aprender, y los árboles se ajustan al ruido.
  - **Modelo jerárquico:** la varianza entre escuelas sale 0, ninguna escuela tiene una tendencia propia.
- **Cuatro variables descartadas:** la revisión de signos mostró que los cambios de semestre, la brecha y la demanda anterior tienen signos inestables o contrarios a lo esperado. Ya estaban explicados por las vacantes. *Esta reducción se decidió mirando los coeficientes; es una sola decisión, pequeña y con teoría detrás, pero queda anotada.*
- **Calibración por proceso:**
  - Acierta el nivel en 2025-II, 2026-I y 2026-II (error de −4 % a +4 %).
  - **En 2027-I todos los modelos prometen un 20–25 % más de ingresos.** Ese examen fue atípico: más difícil y con picos de demanda, por ejemplo Economía Pública duplicó sus postulantes.
  - Recalibrar con el proceso anterior no corrige esto de forma estable, porque estos choques no se repiten. **No se recalibra.**
- **Cobertura del intervalo del 80 %:** 0,76, un poco estrecha. En la predicción final σ se estima con todos los errores fuera de muestra (0,378).
""")

md("## 3. El modelo elegido, entrenado con todo")
code("""
DP = M.preparar(D)
ok = M.apto(DP)
lin = M.Mixto().fit(DP[ok])
print(f'Filas de entrenamiento: {ok.sum()}')
print('Coeficientes (efectos fijos, escala original):')
print(lin.coeficientes().round(3).to_string())
print(f'\\nVarianza entre escuelas tau2 = {lin.tau2:.4f} | varianza residual s2 = {lin.s2:.4f}')
""")
md("""
### Revisión de sentido de las variables

Como en un scorecard, cada coeficiente debe tener el signo que se espera y una explicación razonable, no solo significancia estadística.
""")
code("""
esperado = {'d_log_vac': ('+', 'Más vacantes → entra una fracción mayor → el mínimo baja de posición'),
            'cambio_I': ('−', 'Pasar a un proceso I (más competido) → entra una fracción menor'),
            'cambio_II': ('+', 'Pasar a un proceso II → entra una fracción mayor'),
            'brecha_sem': ('+', 'El último del mismo semestre anticipa hacia dónde va'),
            'lag_log_ratio': ('?', 'Presión de demanda anterior: puede seguir o revertirse'),
            'lag_dy0': ('−', 'Rebote: tras subir, tiende a bajar')}
co = lin.coeficientes().drop('constante')
rev = pd.DataFrame({'coeficiente': co.round(3), 'signo_esperado': [esperado[k][0] for k in co.index],
                    'lectura': [esperado[k][1] for k in co.index]})
rev['coincide'] = [('?' if e == '?' else ('sí' if (c > 0) == (e == '+') else 'NO')) for c, e in zip(rev.coeficiente, rev.signo_esperado)]
rev
""")
code("""
re = pd.Series(lin.re).rename('tendencia propia').to_frame()
re['encogimiento'] = pd.Series(lin.encogimiento)
re = re.join(T.drop_duplicates('cod').set_index('cod').escuela)
re.sort_values('tendencia propia').iloc[np.r_[0:5, -5:0]].round(3)
""")
md("""
## 4. Supuestos de la regresión elegida (reducida)

| Supuesto | Prueba |
|---|---|
| Linealidad | Gráfico de residuos contra valores ajustados (y la elasticidad del notebook 03) |
| Normalidad de los errores | Shapiro-Wilk y Jarque-Bera, gráfico QQ. **Importa más que en una regresión común**, porque la probabilidad usa Φ |
| Homocedasticidad | Breusch-Pagan |
| Independencia | Autocorrelación del residuo dentro de cada escuela; errores estándar agrupados por escuela |
| Multicolinealidad | VIF |
| Observaciones influyentes | Distancia de Cook |
""")
code("""
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor, OLSInfluence
A = DP[ok].sort_values(['cod', 'orden'])
Xr = sm.add_constant(A[['d_log_vac', 'lag_dy0']])
ols_c = sm.OLS(A.dy, Xr).fit(cov_type='cluster', cov_kwds={'groups': A.cod})
ols = sm.OLS(A.dy, Xr).fit()
print(ols_c.summary().tables[1]); print(f'R² = {ols.rsquared:.3f}  (n = {len(A)}; errores estándar agrupados por escuela)')
r = ols.resid
sw, jb, bp = stats.shapiro(r), stats.jarque_bera(r), het_breuschpagan(r, Xr)
w = A.assign(r=r); w['prev'] = w.groupby('cod').r.shift(); w = w.dropna(subset=['prev'])
ac = stats.pearsonr(w.prev, w.r)
vifs = [variance_inflation_factor(Xr.values, i) for i in (1, 2)]
cook = OLSInfluence(ols).cooks_distance[0]
sup = pd.DataFrame([
    ['Normalidad', 'Shapiro-Wilk', f'p = {sw.pvalue:.3f}', f'curtosis en exceso = {stats.kurtosis(r):.2f}'],
    ['Normalidad', 'Jarque-Bera', f'p = {jb.pvalue:.3f}', f'asimetría = {stats.skew(r):.2f}'],
    ['Homocedasticidad', 'Breusch-Pagan', f'p = {bp[1]:.3f}', ''],
    ['Independencia', 'corr(residuo anterior, actual) en la misma escuela', f'r = {ac[0]:.2f} (p = {ac[1]:.3f})', 'se usan errores agrupados por escuela'],
    ['Multicolinealidad', 'VIF', f'{vifs[0]:.2f} y {vifs[1]:.2f}', 'umbral 5'],
    ['Influyentes', 'Cook > 4/n', f'{(cook > 4 / len(A)).sum()} de {len(A)}', f'máximo = {cook.max():.3f}'],
], columns=['supuesto', 'prueba', 'resultado', 'nota'])
sup
""")
code("""
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
axs[0].scatter(ols.fittedvalues, r, s=10, alpha=.6); axs[0].axhline(0, color='grey', lw=.6)
axs[0].set_xlabel('ajustado'); axs[0].set_ylabel('residuo'); axs[0].set_title('Residuos vs ajustados')
sm.qqplot(r, line='s', ax=axs[1], markersize=3); axs[1].set_title('QQ de los residuos (en muestra)')
# lo que de verdad usa la probabilidad: errores FUERA de muestra estandarizados con su σ
e = pred[(pred.modelo == 'Regresión lineal reducida') & pred.competitivo & pred.y.notna()]
zz = ((e.y - e.y_hat) / e.sigma).values
sm.qqplot(zz, line='45', ax=axs[2], markersize=3); axs[2].set_title('QQ de los errores fuera de muestra / σ')
plt.tight_layout(); plt.savefig('figuras/04_supuestos.png')
cob = {f'{int(c*100)} %': np.mean(np.abs(zz) <= stats.norm.ppf(.5 + c / 2)) for c in (.5, .8, .95)}
print('Cobertura real de los intervalos normales (fuera de muestra):', {k: round(v, 2) for k, v in cob.items()})
""")

md("""
### Estabilidad de los coeficientes en el tiempo

Se reajusta la regresión reducida con cada ventana de entrenamiento del walk-forward. Si los coeficientes saltan de un pliegue a otro, el modelo no es confiable para el futuro.
""")
code("""
est = []
for t in procesos_prueba:
    tr = DP[ok & (DP.orden < dict(zip(DP.proceso, DP.orden))[t])]
    f = sm.OLS(tr.dy, sm.add_constant(tr[['d_log_vac', 'lag_dy0']])).fit()
    est.append({'para predecir': t, 'filas': len(tr), **f.params.round(3).to_dict()})
est.append({'para predecir': '2027-II (final)', 'filas': ok.sum(), **ols.params.round(3).to_dict()})
pd.DataFrame(est).set_index('para predecir')
""")
md("""
**Lectura de los supuestos.**

| Supuesto | ¿Se cumple? |
|---|---|
| Linealidad | Sí: los residuos no muestran curvatura y la elasticidad es ≈ 1 |
| Normalidad (en muestra) | Sí: Shapiro p = 0,13, Jarque-Bera p = 0,90, sin asimetría ni colas pesadas |
| Homocedasticidad | Sí: Breusch-Pagan p = 0,79 |
| Independencia | **Parcial:** el residuo de una escuela se correlaciona con el siguiente (r = −0,30). Por eso los errores estándar se agrupan por escuela, y el rebote ya está en el modelo |
| Multicolinealidad | Sí: VIF = 1,07 |
| Influyentes | Sí: ninguna observación domina (Cook máximo = 0,06) |

**Lo que importa para la probabilidad son los errores fuera de muestra.** Sus intervalos normales cubren 46 % (debería ser 50 %), **76 % (80 %)** y **89 % (95 %)**. Las colas reales son algo más pesadas que la normal, sobre todo por 2027-I. Por eso, en la calculadora, las probabilidades muy altas o muy bajas deben leerse con cautela: un "97 %" se presenta como "muy probable", no como seguridad.

**Estabilidad en el tiempo:**
- El efecto de las vacantes se mantiene entre 0,81 y 1,00 en todas las ventanas.
- El rebote se estabiliza en −0,25 desde que hay más de 160 filas de entrenamiento.
- El modelo no cambia de forma al sumar procesos.
""")
nb["cells"] = cells; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, BASE / "04_modelado.ipynb")
print("ok")
