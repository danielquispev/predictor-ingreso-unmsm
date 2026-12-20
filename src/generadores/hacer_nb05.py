import nbformat as nbf
from pathlib import Path

RUTA = (Path(__file__).resolve().parents[2] / "05_prediccion_2027II.ipynb")
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 05 · Predicción para el examen 2027-II

**Modelo** (elegido en el notebook 04): regresión lineal **reducida** (cambio de vacantes y rebote) sobre el cambio de y = log(1 − percentil del mínimo/100), entrenada con todos los procesos hasta 2027-I. σ es la desviación de sus errores **fuera de muestra**.

**Supuestos de este escenario.** Hay que actualizarlos cuando salga el reglamento 2027-II, alrededor de enero:
1. **Vacantes 2027-II:** las del último proceso II de cada escuela (2026-II o, si no hay dato, 2025-II). Los procesos II suelen ofrecer más vacantes que los I.
2. **Piso 2027-II:** el mismo de 2027-I (900 en las áreas A y C, 700 en B, D y E).
3. **Escuelas censuradas en 2027-I:** si una escuela no llenó sus vacantes en 2027-I, su mínimo lo fijó el piso. Para ella se toma como punto de partida su último proceso **competitivo**.

**Dos formas de responder al postulante:**
- **Por posición (preciso):** "si quedas en el X % superior de tu área, tu probabilidad es P".
- **Por puntaje (aproximado):** hay que sumar la incertidumbre de qué tan difícil sale la prueba, que mueve todos los puntajes de un área alrededor de ±140 puntos.
""")
code("""
import sys, warnings, json
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
sys.path.insert(0, 'src')
import construir as C, variables as V, modelos as M

warnings.filterwarnings('ignore')
pd.set_option('display.width', 200); pd.set_option('display.max_rows', 120)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})
from pathlib import Path; Path('resultados').mkdir(exist_ok=True)

T = pd.read_parquet('datos/procesados/cortes.parquet')
P = pd.read_parquet('datos/procesados/postulantes.parquet')
P = P[(P.sede == 'LIMA') & (P.cod != '') & ~P.puntaje_especial]
OBJ = '2027-II'
PISO_OBJ = {'A': 900, 'A-MED': 900, 'C': 900, 'B': 700, 'D': 700, 'E': 700}
""")

md("## 1. σ fuera de muestra y modelo final")
code("""
D = V.panel(T)
procesos = [p for p in C.PROCESOS if p in set(D.proceso)]
pred = M.walk_forward(D, procesos[1:], min_train=40)
e = pred[(pred.modelo == 'Regresión lineal reducida') & pred.competitivo & pred.y.notna()]
SIGMA = float(np.std(e.y - e.y_hat, ddof=1))
print(f'σ fuera de muestra (regresión lineal reducida): {SIGMA:.3f}  (n = {len(e)} escuelas-proceso)')

DP = M.preparar(D)
modelo = M.LinealReducido().fit(DP[M.apto(DP)])
modelo.coeficientes().round(3)
""")

md("## 2. Filas del escenario 2027-II")
code("""
# Historia sin las filas censuradas (su mínimo lo fijó el piso, no la competencia)
H = T[T.competitivo].copy()
ult_II = (T[T.proceso.str.endswith('-II')].assign(o=T.proceso.map(V.ORDEN)).sort_values('o')
            .groupby('cod').tail(1).set_index('cod'))
vig = T[T.proceso == '2027-I'][['cod', 'escuela', 'area', 'grupo_examen', 'sede', 'puntaje_especial']]
nuevo = vig.copy()
nuevo['proceso'] = OBJ
nuevo['vacantes_obs'] = nuevo.cod.map(V.vacantes_oficiales(ult_II.reset_index()).set_axis(ult_II.index))
nuevo['fuente_vacantes'] = nuevo.cod.map(ult_II.proceso)
# Escuelas sin un proceso II previo (creadas hace poco): se usan sus vacantes del cuadro 2027-I
vac27 = C.referencia_areas().set_index('cod').vac_lima.astype(float)
sin = nuevo.vacantes_obs.isna()
nuevo.loc[sin, 'vacantes_obs'] = nuevo.loc[sin, 'cod'].map(vac27)
nuevo.loc[sin, 'fuente_vacantes'] = '2027-I (cuadro oficial)'
for c in ['competitivo']: nuevo[c] = True
nuevo['piso'] = nuevo.grupo_examen.map(PISO_OBJ)
print('Escuelas 2027-I:', len(vig), '| sin vacantes supuestas:', nuevo.vacantes_obs.isna().sum())
nuevo.fuente_vacantes.value_counts()
""")
code("""
C.PROCESOS = C.PROCESOS + [OBJ] if OBJ not in C.PROCESOS else C.PROCESOS
V.ORDEN[OBJ] = len(C.PROCESOS) - 1
base = pd.concat([H, nuevo[nuevo.vacantes_obs.notna()]], ignore_index=True)
for c in ['presentes', 'min_ingreso', 'pct_min_ingreso']:
    base.loc[base.proceso == OBJ, c] = np.nan
base.loc[base.proceso == OBJ, 'presentes'] = 1  # no se usa: solo evita log(0) en la fila nueva
Dn = M.preparar(V.panel(base))
X = Dn[(Dn.proceso == OBJ) & Dn.lag_y.notna()].copy()
X['y_hat'] = modelo.predict(X)
z = stats.norm.ppf(.9)
X['pct_esperado'] = V.de_logshare(X.y_hat)
X['pct_lo80'] = V.de_logshare(X.y_hat + z * SIGMA)
X['pct_hi80'] = V.de_logshare(X.y_hat - z * SIGMA)
# percentil que hace falta para 50 % y 80 % de probabilidad
X['top_para_50'] = 100 - X.pct_esperado
X['top_para_80'] = 100 * np.exp(X.y_hat - stats.norm.ppf(.8) * SIGMA)
res = X[['cod', 'escuela', 'area', 'grupo_examen', 'pct_esperado', 'pct_lo80', 'pct_hi80', 'top_para_50', 'top_para_80']]
res = res.merge(nuevo[['cod', 'fuente_vacantes', 'vacantes_obs']].rename(columns={'vacantes_obs': 'vacantes_supuestas'}), on='cod')
res.sort_values('top_para_80').round(1).head(15)
""")

md("""
## 3. De posición a puntos

El percentil que hace falta se traduce a puntos con las distribuciones de los exámenes anteriores del mismo grupo. Como cada examen sale con distinta dificultad, se muestra el **rango** de lo que ese percentil valió en los últimos exámenes, además de la probabilidad que incorpora esa incertidumbre.
""")
code("""
ref = C.referencia_areas(); esp = ref[~ref.cod.isin(C.PUNTAJE_ESPECIAL)].groupby('area').cod.nunique()
cob = T.groupby(['proceso', 'area']).cod.nunique().unstack() / esp
RECIENTES = [p for p in ['2025-I', '2025-II', '2026-I', '2026-II', '2027-I'] if p in cob.index]
dist = {}
for g in ['A', 'A-MED', 'B', 'C', 'D', 'E']:
    a = 'A' if g == 'A-MED' else g
    ok = [p for p in RECIENTES if cob.loc[p, a] >= .8]
    dist[g] = {p: np.sort(P[(P.proceso == p) & (P.grupo_examen == g) & P.presente].puntaje.values) for p in ok}
print({g: list(d) for g, d in dist.items()})

def puntos_de_top(g, top):
    return {p: float(np.quantile(v, 1 - top / 100)) for p, v in dist[g].items()}

res['pts_80_min'] = [min(puntos_de_top(g, t).values()) for g, t in zip(res.grupo_examen, res.top_para_80)]
res['pts_80_max'] = [max(puntos_de_top(g, t).values()) for g, t in zip(res.grupo_examen, res.top_para_80)]
res['piso'] = res.grupo_examen.map(PISO_OBJ)
res[['escuela', 'top_para_80', 'pts_80_min', 'pts_80_max', 'piso']].sort_values('top_para_80').round(0).head(15)
""")
code("""
# Variabilidad de la dificultad: cambio entre exámenes del puntaje que ocupa el percentil 85 del grupo
q85 = pd.DataFrame({g: {p: np.quantile(v, .85) for p, v in d.items()} for g, d in dist.items()})
q85 = q85.reindex([p for p in C.PROCESOS if p in q85.index])
cambios = q85.apply(lambda c: c.dropna().diff())   # cambio entre exámenes consecutivos con dato en esa área
TAU = float(np.nanstd(cambios.values, ddof=1))
print(f'Desviación del cambio de dificultad entre exámenes (puntaje del percentil 85): {TAU:.0f} puntos')
q85.round(0)
""")
code("""
def prob_por_puntaje(s, fila, g, tau=TAU, n=21):
    s = np.atleast_1d(np.asarray(s, float))
    nodos, w = np.polynomial.hermite_e.hermegauss(n); w = w / w.sum()
    refd = np.sort(np.concatenate(list(dist[g].values())))
    p = np.zeros_like(s)
    for zz, wi in zip(nodos, w):
        F = np.searchsorted(refd, s - tau * zz, side='left') / len(refd)
        p += wi * stats.norm.cdf((fila.y_hat - np.log(np.clip(1 - F, 1e-4, 1))) / SIGMA)
    return np.where(s < PISO_OBJ[g], 0.0, p)

def prob_por_top(top, fila):
    return stats.norm.cdf((fila.y_hat - np.log(np.asarray(top) / 100)) / SIGMA)
""")

md("## 4. Curvas de probabilidad")
code("""
ejemplos = ['ESTADÍSTICA', 'MEDICINA HUMANA', 'DERECHO', 'INGENIERÍA DE SISTEMAS', 'ECONOMÍA', 'PSICOLOGÍA', 'ADMINISTRACIÓN', 'CONTABILIDAD']
Xi = X.set_index('escuela')
ejemplos = [e for e in ejemplos if e in Xi.index]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
tops = np.linspace(0.3, 60, 400)
for e in ejemplos:
    f = Xi.loc[e]
    axs[0].plot(tops, prob_por_top(tops, f), label=e.title())
    s = np.arange(600, 1700, 2)
    axs[1].plot(s, prob_por_puntaje(s, f, f.grupo_examen), label=e.title())
axs[0].set_xlabel('tu posición: % superior de tu área (menor = mejor)'); axs[0].set_ylabel('probabilidad de ingreso')
axs[0].set_xscale('log'); axs[0].set_xticks([0.5, 1, 2, 5, 10, 20, 50]); axs[0].set_xticklabels(['0,5', '1', '2', '5', '10', '20', '50'])
axs[0].invert_xaxis(); axs[0].set_title('Por posición (preciso)')
axs[1].set_xlabel('puntaje'); axs[1].set_title('Por puntaje (incluye la incertidumbre de la dificultad)')
axs[1].legend(fontsize=7)
for a in axs: a.axhline(.8, color='grey', lw=.5, ls='--'); a.axhline(.5, color='grey', lw=.5, ls=':')
plt.tight_layout(); plt.savefig('figuras/05_curvas_2027II.png')
""")
code("""
fig, ax = plt.subplots(figsize=(8, 15))
r = res.sort_values('top_para_80', ascending=False).reset_index(drop=True)
colores = {'A': 'C3', 'B': 'C2', 'C': 'C1', 'D': 'C0', 'E': 'C4'}
ax.hlines(r.index, 100 - r.pct_hi80, 100 - r.pct_lo80, color='lightgrey', lw=4)
ax.scatter(r.top_para_80, r.index, c=r.area.map(colores), s=22, zorder=3)
ax.set_yticks(r.index); ax.set_yticklabels(r.escuela.str.title(), fontsize=7)
ax.set_xscale('log'); ax.set_xticks([1, 2, 5, 10, 20, 50]); ax.set_xticklabels(['1 %', '2 %', '5 %', '10 %', '20 %', '50 %'])
ax.invert_xaxis()
ax.set_xlabel('Necesitas estar en este % superior de tu área para 80 % de probabilidad\\n(gris: rango del 80 % donde caería el mínimo)')
ax.set_title('San Marcos 2027-II: qué tan arriba hay que quedar en cada escuela')
plt.tight_layout(); plt.savefig('figuras/05_mapa_escuelas_2027II.png')
""")

md("## 5. Guardar para la calculadora")
code("""
salida = res.merge(X[['cod', 'y_hat']], on='cod')
salida['sigma'] = SIGMA
salida.round(4).to_csv('resultados/prediccion_2027II.csv', index=False, encoding='utf-8-sig')
calc = {
    'proceso': OBJ, 'sigma': SIGMA, 'tau_dificultad': TAU, 'pisos': PISO_OBJ,
    'escuelas': salida[['cod', 'escuela', 'area', 'grupo_examen', 'y_hat']].round(4).to_dict('records'),
    # distribución de referencia por grupo (percentiles 0..100) para pasar de puntaje a posición
    'referencia': {g: np.quantile(np.concatenate(list(d.values())), np.linspace(0, 1, 201)).round(2).tolist() for g, d in dist.items()},
}
Path('resultados/calculadora_2027II.json').write_text(json.dumps(calc, ensure_ascii=False), encoding='utf-8')
print('Guardado: resultados/prediccion_2027II.csv y resultados/calculadora_2027II.json |', len(salida), 'escuelas')
""")
md("""
## Resumen

- **Para 80 % de probabilidad** hay que quedar:
  - en el **1,5 % superior** del área A para Medicina Humana;
  - en el **2–3 %** para Ing. Biomédica, Ing. de Sistemas, Veterinaria, Odontología o Derecho;
  - en el **5–7 %** para Software, Arquitectura, Comunicación Social o Psicología.
- **En puntos** ese mismo lugar valió, en los últimos exámenes, entre 1.340 y 1.445 para Medicina y entre 1.130 y 1.345 para Sistemas. El rango es amplio porque la dificultad de la prueba mueve el percentil 85 de un área unos **±94 puntos** entre exámenes.
- **El mensaje:** tu puntaje solo no dice cuánto te falta; tu **posición** en tu área sí. La calculadora pide el puntaje de un simulacro y lo convierte en posición usando todos los exámenes anteriores. Incluye la incertidumbre de la dificultad.
- **Pendiente:** cuando salga el reglamento 2027-II (alrededor de enero de 2027), cambiar las vacantes supuestas y el piso, y volver a ejecutar este notebook.
""")

nb["cells"] = C; nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, RUTA); print("ok")
