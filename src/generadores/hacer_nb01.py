import nbformat as nbf
from pathlib import Path

RUTA = (Path(__file__).resolve().parents[2] / "01_datos.ipynb")
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# 01 · Datos: resultados del examen de admisión UNMSM (2023-II a 2027-I)

**Objetivo del proyecto:** estimar la probabilidad de alcanzar vacante en cada escuela de San Marcos según el puntaje del postulante.

**Objetivo de este notebook:** construir, desde los resultados publicados, la tabla **escuela × proceso** con el **mínimo de ingreso**, es decir, el puntaje del último postulante que alcanzó vacante. Ese mínimo es la variable que después se va a predecir.

## Fuentes

| Fuente | Procesos | Qué trae |
|---|---|---|
| Web de la OCA (`admision.unmsm.edu.pe/Website20271`) | 2027-I | Solo mantiene publicado el último proceso |
| Internet Archive (Wayback Machine) | 2023-II, 2024-I, 2024-II, 2026-I, 2026-II | Copias de las páginas de resultados; la cobertura depende de lo que se archivó |
| Excel propios (repos de GitHub `danielquispev`) | 2025-I, 2025-II | Resultados completos que descargué para los dashboards de 2025 |
| Reglamento 2027-I (copia pública de una academia) | 2027-I | Cuadro de vacantes por escuela y área, y puntaje mínimo por área |

Cada página de escuela lista a **todos** sus postulantes (con y sin vacante): puntaje, mérito y observación (`ALCANZÓ VACANTE`, `AUSENTE`, `ALCANZÓ VACANTE SEGUNDA OPCIÓN`...).

**Privacidad:** los nombres nunca se extraen y el código de postulante solo se usa para quitar duplicados; no se guarda en los datos procesados.

La descarga está en `src/descargar_todo.py` (se ejecuta aparte porque el Archive limita la tasa y tarda horas) y el parseo en `src/oca.py` y `src/construir.py`.
""")

code("""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, 'src')
import construir as C

warnings.filterwarnings('ignore')
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 120)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False})
Path('figuras').mkdir(exist_ok=True); Path('datos/procesados').mkdir(parents=True, exist_ok=True)
""")

md("## 1. Tabla de postulantes")
code("""
P = C.postulantes(con_codigo=False)
resumen = (P.groupby('proceso')
             .agg(inscritos=('estado', 'size'), presentes=('presente', 'sum'),
                  escuelas=('cod', 'nunique'),
                  ingreso_1ra=('estado', lambda s: (s == 'ingreso_1ra').sum()),
                  ingreso_2da=('estado', lambda s: (s == 'ingreso_2da').sum()),
                  ausentes=('estado', lambda s: (s == 'ausente').sum()))
             .reindex(C.PROCESOS))
resumen
""")
code("""
# Fuente que aportó cada fila (cuando hay varias, gana la de mayor prioridad)
P.groupby(['proceso', 'fuente']).size().rename('postulantes').to_frame()
""")

md("""
## 2. Alcance

- **Sede Lima.** Las sedes (S.J.L., Huaral, Chilca, Villa Rica, Oyón...) tienen otro puntaje mínimo y muy pocos postulantes.
- **Fuera:** Educación Física y Danza, porque su puntaje final mezcla pruebas de aptitud y no es comparable con el resto.
- **Medicina Humana** se trata como un grupo de examen propio (`A-MED`): desde 2025-II rinde una prueba separada del resto del área A.
""")
code("""
alcance = P[(P.sede == 'LIMA') & (P.cod != '') & ~P.puntaje_especial]
print(f"Postulantes dentro del alcance: {len(alcance):,} de {len(P):,} ({len(alcance)/len(P):.1%})")
alcance.groupby(['proceso', 'grupo_examen']).size().unstack().reindex(C.PROCESOS)
""")

md("""
## 3. Cobertura: ¿qué escuelas tenemos de cada proceso?

El Archive no guardó todas las páginas. Se compara contra el índice de escuelas de cada proceso y contra el cuadro de vacantes de 2027-I. Si a un área le faltan escuelas, el **percentil** del área queda sesgado, porque se calcula con los postulantes de todas sus escuelas.
""")
code("""
ref = C.referencia_areas()
lima = ref.cod.tolist()
obs = alcance.groupby(['proceso', 'area']).cod.nunique().unstack().reindex(C.PROCESOS)
esperadas = ref[~ref.cod.isin(C.PUNTAJE_ESPECIAL)].groupby('area').cod.nunique()
print('Escuelas de Lima por área en el cuadro 2027-I:', esperadas.to_dict())
obs
""")
code("""
# Postulantes presentes por grupo de examen: un hueco grande delata páginas que faltan
pres = alcance[alcance.presente].groupby(['proceso', 'grupo_examen']).size().unstack().reindex(C.PROCESOS)
ax = pres.plot(marker='o', figsize=(9, 4), title='Postulantes presentes por grupo de examen (sede Lima)')
ax.set_ylabel('postulantes'); ax.set_xlabel('');
plt.tight_layout(); plt.savefig('figuras/01_presentes_por_grupo.png')
""")

md("""
## 4. Reglas de cada proceso: puntaje mínimo (piso)

El reglamento 2027-I fija un piso de **900 puntos** para las áreas A y C, **700** para B, D y E, y **600** para las sedes (art. 9 y 28). Según la prensa, de 2025-I a 2026-II no hubo piso, y antes hubo uno de 900 que dejó más de 1.300 vacantes sin cubrir en 2024-II.

Esto importa porque, si hay piso, una escuela puede quedarse con vacantes sin cubrir: su "mínimo de ingreso" lo fija el piso, no la competencia. **Se verifica con los datos:** si en un proceso hubo piso, ningún postulante presente con puntaje por debajo de él alcanzó vacante, y aparecen escuelas con postulantes sin vacante pese a que quedaban cupos.
""")
code("""
ing = alcance[alcance.estado == 'ingreso_1ra']
piso_emp = (ing.groupby(['proceso', 'area']).puntaje.min().unstack().reindex(C.PROCESOS).round(1))
print('Puntaje más bajo con el que alguien alcanzó vacante, por proceso y área:')
piso_emp
""")
code("""
# ¿Cuántos ingresantes quedaron justo encima de 700 / 900? Con piso se amontonan cerca del corte.
def cerca(s, v, ancho=25):
    return ((s >= v) & (s < v + ancho)).sum()
tab = ing.groupby('proceso').puntaje.agg(menos_de_700=lambda s: (s < 700).sum(),
                                          entre_700_y_725=lambda s: cerca(s, 700),
                                          menos_de_900=lambda s: (s < 900).sum(),
                                          entre_900_y_925=lambda s: cerca(s, 900)).reindex(C.PROCESOS)
tab
""")
md("""
**Lectura.** Hubo **tres regímenes**:
- **Sin piso** (2023-II y de 2025-I a 2026-II): hubo ingresantes con 152 a 570 puntos.
- **Piso de 900 en todas las áreas** (2024-I y 2024-II): nadie ingresó con menos de 900,6.
- **Piso diferenciado** (2027-I): 900 en las áreas A y C y 700 en B, D y E.

El piso importa porque, cuando existe, una escuela puede **no llenar sus vacantes**. En ese caso su mínimo lo fija la regla, no la competencia.
""")
code("""
# Pisos por proceso y área, según el reglamento y lo verificado arriba
PISOS_POR_PROCESO = {
    '2024-I': dict(A=900, B=900, C=900, D=900, E=900),    # mínimo ingresante 901,5 en las cinco áreas
    '2024-II': dict(A=900, B=900, C=900, D=900, E=900),   # mínimo ingresante 900,6; prensa: >1.300 vacantes sin cubrir
    '2027-I': dict(A=900, C=900, B=700, D=700, E=700, SEDE=600),
}
PISOS = {(p, a): v for p, d in PISOS_POR_PROCESO.items() for a, v in d.items()}
PISOS
""")

md("""
## 5. Segunda opción

En algunos procesos el postulante pudo marcar una segunda escuela. Si no alcanza en la primera, puede ingresar a la segunda con las vacantes que sobraron. En la página de su primera escuela aparece como `ALCANZÓ VACANTE SEGUNDA OPCIÓN`, con el destino en la columna de detalle.

**Decisión:** el objetivo es el mínimo de ingreso en **primera opción**, que es la pregunta del postulante ("¿entro a la escuela que elijo?"). Los ingresos por segunda opción se cuentan aparte como vacantes que la primera opción no llenó.
""")
code("""
(P[P.estado == 'ingreso_2da'].groupby('proceso').size()
   .reindex(C.PROCESOS, fill_value=0).rename('ingresos por 2da opción').to_frame().T)
""")

md("## 6. Tabla escuela × proceso y el mínimo de ingreso")
code("""
T = C.cortes(P, PISOS)
T = T[(T.sede == 'LIMA') & (T.cod != '') & ~T.puntaje_especial].copy()
cols = ['proceso', 'cod', 'escuela', 'area', 'presentes', 'ingresantes_1ra', 'ingresantes_2da_entrantes',
        'min_ingreso', 'max_no_ingreso', 'pct_min_ingreso', 'piso', 'competitivo']
T[cols].head(12)
""")

md("""
### Validación contra el cuadro oficial de vacantes 2027-I

Si el corte es competitivo, el número de ingresantes debe coincidir con las vacantes (o superarlas por empates en el último puesto, que el art. 29 permite). Si la escuela no llenó sus vacantes, el corte está **censurado** por el piso.
""")
code("""
v = T[T.proceso == '2027-I'].merge(ref[['cod', 'vac_lima']], on='cod', how='left')
v['diferencia'] = v.ingresantes_1ra - v.vac_lima
print('Escuelas competitivas:', v.competitivo.sum(), '| censuradas por el piso:', (~v.competitivo).sum())
print('\\nCompetitivas: ingresantes - vacantes')
print(v[v.competitivo].diferencia.value_counts().sort_index().to_string())
print('\\nCensuradas (no llenaron vacantes):')
v.loc[~v.competitivo, ['escuela', 'area', 'presentes', 'ingresantes_1ra', 'vac_lima', 'min_ingreso', 'piso']]
""")

md("""
## 7. El mínimo en puntos frente al mínimo en percentil

El puntaje depende de qué tan difícil salió la prueba de cada área y proceso. El **percentil del mínimo dentro de su grupo de examen** (qué parte de los postulantes del área quedó por debajo del último ingresante) debería ser más estable. Esta es la decisión central del modelo y se pone a prueba en el notebook 02.
""")
code("""
comp = T[T.competitivo]
piv_pts = comp.pivot_table(index='escuela', columns='proceso', values='min_ingreso').reindex(columns=C.PROCESOS)
piv_pct = comp.pivot_table(index='escuela', columns='proceso', values='pct_min_ingreso').reindex(columns=C.PROCESOS)
ejemplos = ['ESTADÍSTICA', 'MEDICINA HUMANA', 'DERECHO', 'INGENIERÍA DE SISTEMAS', 'ECONOMÍA', 'PSICOLOGÍA']
ejemplos = [e for e in ejemplos if e in piv_pts.index]
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
piv_pts.loc[ejemplos].T.plot(marker='o', ax=axs[0], title='Mínimo de ingreso (puntos)', legend=False)
piv_pct.loc[ejemplos].T.plot(marker='o', ax=axs[1], title='Mínimo de ingreso (percentil en su grupo)')
axs[1].legend(fontsize=7, loc='lower left')
for a in axs: a.set_xlabel('')
plt.tight_layout(); plt.savefig('figuras/01_puntos_vs_percentil.png')
""")

md("## 8. Guardar")
code("""
T.to_parquet('datos/procesados/cortes.parquet', index=False)
cols_post = ['proceso', 'cod', 'escuela', 'sede', 'area', 'grupo_examen', 'puntaje', 'estado', 'presente', 'puntaje_especial']
C.percentil_en_grupo(P)[cols_post + ['percentil']].to_parquet('datos/procesados/postulantes.parquet', index=False)
panel = T.groupby('proceso').agg(escuelas=('cod', 'size'), competitivas=('competitivo', 'sum')).reindex(C.PROCESOS)
print('Filas escuela × proceso:', len(T), '| escuelas distintas:', T.cod.nunique())
panel
""")
md("""
## Resumen

- **Datos:**
  - 8 procesos (de 2023-II a 2027-I) y **201.517 postulantes**. Quedan **197.480** dentro del alcance: sede Lima, sin traslados ni modalidades especiales.
  - Se usan solo el puntaje, la escuela y el estado. Los nombres no se extraen y el código del postulante solo sirve para quitar duplicados.
- **Validación:** en 2027-I, de las 70 escuelas competitivas, 65 tienen tantos ingresantes como vacantes oficiales. Las otras 5 tienen 1 o 2 más, por empates.
- **Corte de cada escuela:** se usa el puntaje del último ingresante en primera opción (*min_ingreso*).
  - Una escuela es **competitiva** si alguien quedó fuera con un puntaje igual o mayor al piso.
  - Si no, está **censurada**: su mínimo lo fijó la regla y no la competencia, y no se usa para aprender.
  - Con los pisos de 900 de 2024 se censuraron cerca de la mitad de las escuelas (39 de 71 en 2024-I).
- **Cobertura:** 2024-II y 2026-II están incompletos, porque el Internet Archive no guardó todas las escuelas. Se usan las que hay.
- **Resultado:** 570 filas escuela × proceso, de las cuales **480 son competitivas**.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, RUTA)
print("ok", RUTA)
