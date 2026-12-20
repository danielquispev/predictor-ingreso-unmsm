import nbformat as nbf
from pathlib import Path

RUTA = (Path(__file__).resolve().parents[2] / "02_supuestos_y_EDA.ipynb")
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 02 · Supuestos y análisis exploratorio

Antes de modelar, se ponen a prueba los supuestos de los que depende el modelo:

| # | Supuesto | Por qué importa |
|---|---|---|
| S1 | Dentro de un proceso, el ingreso es determinista: entra quien supera el mínimo | Justifica modelar el **mínimo** y no una logística por postulante |
| S2 | El mínimo es más estable en **percentil** que en **puntos** | Define la escala del objetivo |
| S3 | El cambio del mínimo se explica por la competencia (vacantes y postulantes) | Define las variables, y cuáles se conocen **antes** del examen |
| S4 | Efecto rebote: tras un mínimo alto, el siguiente baja | Variable candidata y posible hallazgo para el post |
| S5 | Los procesos I y II se comportan igual | ¿Hace falta una variable de semestre? |
| S6 | La incertidumbre es la misma en todas las escuelas | Si no, hace falta una σ por escuela (modelo jerárquico) |
| S7 | Los errores son aproximadamente normales | La probabilidad final usa Φ |
""")

code("""
import sys, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
sys.path.insert(0, 'src')
import construir as C

warnings.filterwarnings('ignore')
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 100)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})

T = pd.read_parquet('datos/procesados/cortes.parquet')
P = pd.read_parquet('datos/procesados/postulantes.parquet')
P = P[(P.sede == 'LIMA') & (P.cod != '') & ~P.puntaje_especial]
ORDEN = {p: i for i, p in enumerate(C.PROCESOS)}
disponibles = [p for p in C.PROCESOS if p in set(T.proceso)]
print('Procesos con datos:', disponibles)
comp = T[T.competitivo].copy()
print('Filas escuela × proceso competitivas:', len(comp), 'de', len(T))
""")

code("""
# Cobertura por proceso: el percentil solo es confiable si el área está completa
ref = C.referencia_areas()
esperadas = ref[~ref.cod.isin(C.PUNTAJE_ESPECIAL)].groupby('area').cod.nunique()
cob = (T.groupby(['proceso', 'area']).cod.nunique().unstack().reindex(disponibles) / esperadas).round(2)
cob
""")
code("""
# Para las comparaciones entre procesos se usan solo los pares (proceso, grupo) con cobertura >= 80 %
COB_MIN = 0.8
cob_larga = cob.stack().rename('cob').reset_index()
grupos_ok = set(map(tuple, cob_larga.loc[cob_larga.cob >= COB_MIN, ['proceso', 'area']].values))
comp['area_completa'] = [(p, a) in grupos_ok for p, a in zip(comp.proceso, comp.area)]
print('Filas competitivas en áreas con cobertura suficiente:', comp.area_completa.sum())
""")

md("""
## Cada proceso como una cosecha

Como en un análisis de cosechas de riesgo, antes de modelar se mira cada proceso por separado: cuántos rindieron, cuántas vacantes hubo y qué fracción ingresó. Si esa fracción cambia mucho entre procesos, el mínimo también va a cambiar, aunque los postulantes sean los mismos.
""")
code("""
cos = (T[T.competitivo].groupby(['proceso']).agg(escuelas=('cod', 'size'), presentes=('presentes', 'sum'),
                                                 vacantes=('vacantes_obs', 'sum')).reindex(disponibles))
cos['tasa_ingreso'] = cos.vacantes / cos.presentes
cos['semestre'] = cos.index.str.split('-').str[1]
print(cos.round(3).to_string())
tg = (T[T.competitivo].groupby(['proceso', 'grupo_examen']).apply(lambda g: g.vacantes_obs.sum() / g.presentes.sum())
        .unstack().reindex(disponibles))
ax = tg.plot(marker='o', figsize=(9, 4), title='Fracción que ingresa por proceso y grupo (escuelas competitivas)')
ax.set_ylabel('vacantes / presentes'); ax.set_xlabel('')
plt.tight_layout(); plt.savefig('figuras/02_cosechas_tasa_ingreso.png')
""")
md("""
**Lectura.** La fracción que ingresa cambia mucho entre procesos:
- **5–10 % en los procesos I**: de 5 % en 2024-I a 10 % en 2026-I.
- **7–15 % en los II**: de 7 % en 2024-II a 15 % en 2023-II.

Las bajas de 2024 se explican por el piso: muchas escuelas quedaron censuradas. Fuera de eso, el patrón es claro: **los procesos II ofrecen más vacantes para casi los mismos postulantes**. Igual que una cosecha con otra mezcla de clientes, cada proceso parte de un nivel distinto, y el modelo tiene que saberlo antes del examen: eso es lo que aportan las vacantes.
""")

md("""
## S1. ¿El ingreso es determinista dentro de un proceso?

Si lo es, en cada escuela competitiva el **puntaje más alto sin vacante** queda por debajo del **último ingresante**. Una sola "inversión" indicaría otra regla de selección (cuotas, bonificaciones, segunda opción mal leída...).
""")
code("""
inv = comp[comp.max_no_ingreso >= comp.min_ingreso]
print(f'Escuelas competitivas: {len(comp)} | inversiones: {len(inv)}')
inv[['proceso', 'escuela', 'min_ingreso', 'max_no_ingreso']]
""")
code("""
# Distancia entre el último que entró y el primero que se quedó afuera
gap = (comp.min_ingreso - comp.max_no_ingreso)
print(gap.describe().round(2).to_string())
""")
md("""
**Lectura.** En las 480 escuelas-proceso competitivas **no hay ni una inversión**: ningún no ingresante tiene más puntaje que el último ingresante de su escuela. El ingreso es determinista dado el puntaje, así que basta con predecir el **corte**. La probabilidad de un postulante sale de la incertidumbre sobre ese corte.
""")

md("""
## S2. ¿Es más estable el mínimo en puntos o en percentil?

Primero, la distribución de puntajes de cada área en cada proceso. Si la prueba sale más difícil, **toda el área** baja y los mínimos en puntos bajan con ella, aunque la competencia por cada escuela sea la misma.
""")
code("""
q = (P[P.presente].groupby(['grupo_examen', 'proceso']).puntaje
       .quantile([.5, .9]).unstack().round(0))
q.columns = ['mediana', 'p90']
q.unstack('proceso').reindex(columns=disponibles, level=1)
""")
code("""
fig, axs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
for ax, col in zip(axs, ['mediana', 'p90']):
    q[col].unstack('proceso').reindex(columns=disponibles).T.plot(marker='o', ax=ax, title=f'{col} del puntaje por grupo de examen')
    ax.set_xlabel('')
axs[1].legend(fontsize=8, ncol=2)
plt.tight_layout(); plt.savefig('figuras/02_distribucion_por_area.png')
""")

md("""
### Comparación justa: ambas escalas medidas en puntos

Para cada par de procesos consecutivos con datos:

1. **Repetir los puntos:** el mínimo del proceso anterior en puntos. Es lo que publican las academias.
2. **Repetir el percentil:** el percentil del mínimo anterior, convertido a puntos con la distribución **real** del proceso nuevo. Es un oráculo, porque esa distribución no se conoce antes del examen, pero aísla cuánto se mueve la posición.
3. **Puntos sin el choque común del área:** a cada error del punto 1 se le resta el error medio de su grupo de examen. Mide cuánto del error es de la escuela y cuánto de la dificultad de la prueba.
""")
code("""
pts_area = {k: np.sort(g.puntaje.values) for k, g in P[P.presente].groupby(['proceso', 'grupo_examen'])}
def a_puntos(proc, grupo, pct):
    return np.quantile(pts_area[(proc, grupo)], np.clip(pct, 0, 100) / 100)

def pares(df):
    filas = []
    for a, b in zip(disponibles[:-1], disponibles[1:]):
        x = df[df.proceso == a].set_index('cod'); y = df[df.proceso == b].set_index('cod')
        j = x.join(y, lsuffix='_a', rsuffix='_b', how='inner')
        j['par'] = f'{a} → {b}'; j['consecutivo'] = ORDEN[b] - ORDEN[a] == 1
        filas.append(j.reset_index())
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame()

J = pares(comp[comp.area_completa])
J['e_puntos'] = J.min_ingreso_b - J.min_ingreso_a
J['e_percentil'] = J.min_ingreso_b - [a_puntos(p.split(' → ')[1], g, x) for p, g, x in zip(J.par, J.grupo_examen_b, J.pct_min_ingreso_a)]
J['e_sin_choque'] = J.e_puntos - J.groupby(['par', 'grupo_examen_b']).e_puntos.transform('mean')
mae = lambda s: s.abs().mean()
tabla_s2 = J.groupby('par').agg(n=('cod', 'size'), consecutivo=('consecutivo', 'first'),
                                repetir_puntos=('e_puntos', mae), repetir_percentil=('e_percentil', mae),
                                sin_choque_del_area=('e_sin_choque', mae)).round(1)
tabla_s2
""")
code("""
# ¿Qué parte de la varianza del cambio en puntos es común al grupo de examen (dificultad de la prueba)?
v_total = J.e_puntos.var()
v_comun = J.groupby(['par', 'grupo_examen_b']).e_puntos.transform('mean').var()
print(f'Varianza del cambio en puntos explicada por el choque común del área: {v_comun / v_total:.0%}')
choques = J.groupby(['par', 'grupo_examen_b']).e_puntos.mean().unstack().round(0)
choques
""")
md("""
**Lectura.** Ninguna de las dos escalas es estable por sí sola:
- **Repetir el puntaje anterior** falla mucho cuando la prueba cambia de dificultad: 114 y 131 puntos de error medio en dos de los pares.
- **Repetir el percentil anterior** falla cuando cambia la competencia: 103 puntos en 2026-II → 2027-I.
- **El 59 % de la variación del corte en puntos es un choque común a toda el área**, es decir, la dificultad de la prueba. Sin ese choque el error baja a unos 50 puntos.

**Decisión:** modelar el corte en **posición dentro del área**, que no depende de la dificultad, y tratar la dificultad como una incertidumbre aparte al pasar a puntos.
""")

md("""
## S3. ¿Qué mueve el percentil del mínimo?

Hipótesis estructural: si una escuela recibe más postulantes por vacante, su mínimo sube de posición. Pero **no todo se conoce antes del examen**:

| Variable | ¿Se conoce antes del examen? |
|---|---|
| Vacantes del proceso nuevo | **Sí**: salen en el reglamento |
| Postulantes del proceso nuevo | **No**: se conocen al cierre de inscripciones y por escuela casi nunca se publican |
| Todo lo del proceso anterior | **Sí** |

Usar los postulantes del proceso nuevo sería **fuga de información**. Se mide igual, para saber cuánto se pierde.
""")
code("""
J['d_pct'] = J.pct_min_ingreso_b - J.pct_min_ingreso_a
J['d_log_vac'] = np.log(J.vacantes_obs_b / J.vacantes_obs_a)
J['d_log_post'] = np.log(J.presentes_b / J.presentes_a)
J['d_log_ratio'] = np.log(J.postulantes_por_vacante_b / J.postulantes_por_vacante_a)
corr = J[['d_pct', 'd_log_vac', 'd_log_post', 'd_log_ratio']].corr().loc['d_pct'].round(2)
corr
""")
code("""
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
axs[0].scatter(J.d_log_vac, J.d_pct, s=14, alpha=.7); axs[0].set_xlabel('Δ log(vacantes)  [se conoce antes]'); axs[0].set_ylabel('Δ percentil del mínimo')
axs[1].scatter(J.d_log_post, J.d_pct, s=14, alpha=.7, color='C1'); axs[1].set_xlabel('Δ log(postulantes)  [NO se conoce antes]')
for a in axs: a.axhline(0, color='grey', lw=.6); a.axvline(0, color='grey', lw=.6)
plt.tight_layout(); plt.savefig('figuras/02_que_mueve_el_percentil.png')
""")
md("""
**Lectura.**
- **Qué lo mueve:** el cambio del percentil del mínimo sigue sobre todo a la **relación postulantes/vacante** (r = 0,83).
- **Las dos partes:** las vacantes (r = −0,62) y los postulantes (r = +0,64) pesan parecido.
- **Lo que se puede usar:** las vacantes se publican en el reglamento antes del examen; los postulantes por escuela no se conocen hasta después. El modelo solo puede usar las vacantes, y los cambios de demanda quedan como error.
""")

md("""
## S4. Efecto rebote

Si una escuela tuvo un mínimo inusualmente alto, ¿en el proceso siguiente bajó? Se mide con la correlación entre cambios consecutivos de una misma escuela, Δₜ frente a Δₜ₋₁. Sin efecto, esa correlación es cercana a 0; con rebote, es negativa.

**Ojo:** aunque el mínimo fuera un ruido puro alrededor de un nivel fijo, la correlación saldría −0,5 por la sola regresión a la media. Por eso se compara contra −0,5, no contra 0.
""")
code("""
def cambios_consecutivos(df, col):
    w = df.pivot_table(index='cod', columns='proceso', values=col).reindex(columns=C.PROCESOS)
    d = w.diff(axis=1)
    filas = []
    for i in range(2, len(C.PROCESOS)):
        prev, act = d.iloc[:, i - 1], d.iloc[:, i]
        ok = prev.notna() & act.notna()
        filas += [(C.PROCESOS[i], a, b) for a, b in zip(prev[ok], act[ok])]
    return pd.DataFrame(filas, columns=['proceso', 'delta_prev', 'delta'])

R = cambios_consecutivos(comp[comp.area_completa], 'pct_min_ingreso')
if len(R) >= 10:
    r, pv = stats.pearsonr(R.delta_prev, R.delta)
    print(f'n = {len(R)} | corr(Δt-1, Δt) = {r:.2f} (p = {pv:.3f}) | referencia de ruido puro = -0.50')
else:
    print(f'Solo {len(R)} pares de cambios consecutivos: hacen falta 3 procesos seguidos de la misma escuela.')
""")
md("""
**Lectura.** El cambio del mínimo tiene una autocorrelación de −0,83, más fuerte que el −0,50 que daría el ruido puro: tras subir, tiende a bajar. El notebook 03 muestra que este "rebote" viene casi todo del **ciclo de vacantes**.
""")

md("""
## S5. ¿Los procesos I y II se comportan igual?

El proceso I se rinde entre septiembre y octubre, cuando muchos postulantes todavía están en el colegio. El II se rinde en marzo, con egresados y quienes ya postularon en el I.
""")
code("""
comp['semestre'] = comp.proceso.str.split('-').str[1]
s5 = comp[comp.area_completa].groupby(['semestre', 'grupo_examen']).agg(
    pct_min_medio=('pct_min_ingreso', 'mean'), post_por_vac=('postulantes_por_vacante', 'median'), n=('cod', 'size')).round(1)
s5.unstack('semestre')
""")
code("""
# Mismo análisis, emparejado por escuela (elimina la composición)
w = comp[comp.area_completa].pivot_table(index='cod', columns='semestre', values='pct_min_ingreso', aggfunc='mean').dropna()
if len(w) > 5:
    t, pv = stats.ttest_rel(w['I'], w['II'])
    print(f'Escuelas con datos en ambos semestres: {len(w)} | diferencia media I - II = {(w["I"] - w["II"]).mean():.1f} puntos percentiles (p = {pv:.3f})')
""")
md("""
**Lectura.** En los procesos **I** el mínimo queda en promedio **7,9 puntos de percentil más arriba** que en los II (76 escuelas, p < 0,001), y hay más postulantes por vacante en todas las áreas. Es la otra cara de la tabla de cosechas: el proceso II ofrece más vacantes.
""")

md("""
## S6. ¿La incertidumbre es igual en todas las escuelas?

Con pocas vacantes, unos cuantos postulantes fuertes mueven el mínimo: se espera más volatilidad en las escuelas chicas.
""")
code("""
J['abs_d_pct'] = J.d_pct.abs()
J['tam'] = pd.qcut(J.vacantes_obs_b, 3, labels=['pocas vacantes', 'medio', 'muchas vacantes'])
s6 = J.groupby('tam').agg(n=('cod', 'size'), vacantes_mediana=('vacantes_obs_b', 'median'),
                          mae_percentil=('abs_d_pct', 'mean'), mae_puntos_sin_choque=('e_sin_choque', mae)).round(1)
print(s6.to_string())
rho, pv = stats.spearmanr(J.vacantes_obs_b, J.abs_d_pct)
print(f'\\nSpearman(vacantes, |Δ percentil|) = {rho:.2f} (p = {pv:.3f})')
lev = stats.levene(*[g.d_pct.values for _, g in J.groupby('tam')])
print(f'Levene (igualdad de varianzas entre tamaños): p = {lev.pvalue:.3f}')
""")
md("""
**Lectura.** Las escuelas con pocas vacantes no son claramente más inestables:
- La relación con el tamaño es débil (Spearman −0,15).
- La igualdad de varianzas no se rechaza (Levene p = 0,22).

Por eso **una sola σ** para todas las escuelas, en la escala que se elige en S7, es razonable.
""")

md("""
## S7. ¿Son normales los cambios?

La probabilidad final usa Φ, así que conviene que los errores sean aproximadamente normales. El percentil está acotado en 100 y las escuelas más exigentes (Medicina, ~99) no pueden subir mucho. Se comparan tres escalas: el percentil lineal, el **logit** del percentil y el **log de la fracción que ingresa**, log(1 − percentil/100).
""")
code("""
logit = lambda p: np.log(np.clip(p, .5, 99.5) / (100 - np.clip(p, .5, 99.5)))
J['d_logit'] = logit(J.pct_min_ingreso_b) - logit(J.pct_min_ingreso_a)
logshare = lambda p: np.log(np.clip(1 - p / 100, 1e-3, 1))
J['d_logshare'] = logshare(J.pct_min_ingreso_b) - logshare(J.pct_min_ingreso_a)
fig, axs = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, col, tit in zip(axs, ['d_pct', 'd_logit', 'd_logshare', 'e_sin_choque'], ['Δ percentil', 'Δ logit(percentil)', 'Δ log(fracción que ingresa)', 'Δ puntos sin choque del área']):
    stats.probplot(J[col].dropna(), plot=ax); ax.set_title(tit)
    sw = stats.shapiro(J[col].dropna())
    ax.text(.02, .92, f'Shapiro p = {sw.pvalue:.3f}', transform=ax.transAxes, fontsize=9)
plt.tight_layout(); plt.savefig('figuras/02_normalidad.png')
""")
code("""
# ¿Qué escala iguala la variabilidad entre escuelas poco y muy exigentes?
J['nivel'] = pd.qcut(J.pct_min_ingreso_a, 3, labels=['bajo', 'medio', 'alto'])
var_nivel = J.groupby('nivel')[['d_pct', 'd_logit', 'd_logshare']].std()
print('Desviación estándar del cambio según el nivel de exigencia de la escuela:')
print(var_nivel.round(2).to_string())
print('\\nCociente máx/mín (1 = varianza igual):')
print((var_nivel.max() / var_nivel.min()).round(2).to_string())
""")
md("""
**Lectura.** En percentil simple, las escuelas poco exigentes se mueven **5,7 veces más** que las muy exigentes. En logit, 2,4 veces. En **y = log(1 − percentil/100)**, solo 1,3 veces. Esa escala iguala la incertidumbre entre niveles de exigencia y tiene una lectura directa: duplicar las vacantes suma log 2. **Es el target.**
""")

md("""
## Resumen y decisiones para el modelado

| Supuesto | Resultado | Decisión |
|---|---|---|
| S1 ingreso determinista | 0 inversiones en 480 escuelas-proceso | Predecir el corte; la probabilidad sale de su incertidumbre |
| S2 puntos o percentil | El 59 % del cambio en puntos es la dificultad del área | Modelar en posición; la dificultad va aparte |
| S3 qué lo mueve | La relación postulantes/vacante (r = 0,83) | Usar el cambio de vacantes, que se conoce antes |
| S4 rebote | −0,83 | Lo explica el ciclo de vacantes (notebook 03) |
| S5 semestres | Los I son 7,9 puntos de percentil más exigentes | Lo explican las vacantes (notebook 03) |
| S6 incertidumbre por tamaño | Sin diferencia clara | Una sola σ |
| S7 escala | log share iguala varianzas (1,3 frente a 5,7) | Target y = log(1 − percentil/100) |
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, RUTA)
print("ok")
