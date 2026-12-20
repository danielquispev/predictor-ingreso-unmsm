"""Construye las tablas del proyecto a partir de las páginas descargadas.

- postulantes(): una fila por postulante y proceso (sin nombres ni código de postulante en la salida).
- cortes(): una fila por escuela y proceso, con el mínimo de ingreso y sus banderas.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

import oca

RAIZ = Path(__file__).resolve().parents[1]
CRUDO = RAIZ / "datos" / "crudo"
REF = RAIZ / "datos" / "referencia"

# Orden cronológico de los procesos. El "I" se rinde en septiembre-octubre del año anterior
# y el "II" en marzo del mismo año.
PROCESOS = ["2023-II", "2024-I", "2024-II", "2025-I", "2025-II", "2026-I", "2026-II", "2027-I"]

# Fuentes de cada proceso, en orden de prioridad (si un postulante aparece en dos, gana la primera).
FUENTES = {
    "2023-II": ["oca:WebsiteExa_20232", "oca:WebsiteExa_25_26_01", "wb:WebsiteExa_20232", "wb:WebsiteExa_25_26", "wb:WebsiteExa_25_26_01"],
    "2024-I": ["wb:Website20241"],
    "2024-II": ["wb:Website20242"],
    "2025-I": ["xlsx:2025-1.xlsx", "wb:Website20251"],
    "2025-II": [
        "xlsx:2025-2_dia1y2.xlsx", "xlsx:2025-2_dia3y4.xlsx", "xlsx:2025-2_areaA_sinmed.xlsx",
        "wb:Website20252General", "wb:Website20252GeneralA", "wb:Website20252",
    ],
    "2026-I": ["wb:Website20261", "wb:Website20261_0405", "wb:Website20261_Sab04", "oca:Website20261_111025", "wb:Website20261_111025"],
    "2026-II": ["wb:Website20262"],
    "2027-I": ["oca:Website20271", "wb:Website20271", "wb:Website20261017", "wb:Website20261018",
               "wb:Website20261024", "wb:Website20261025"],
}

# Escuelas cuyo puntaje final mezcla pruebas de aptitud: no comparables con el resto.
PUNTAJE_ESPECIAL = {"062", "038"}  # Educación Física, Danza
COD_MEDICINA = "011"


# ---------------------------------------------------------------- utilidades
def normalizar(nombre: str) -> str:
    s = unicodedata.normalize("NFKD", str(nombre)).encode("ascii", "ignore").decode()
    s = re.sub(r"\s+", " ", s.upper()).strip()
    s = s.replace("TEC. MED.", "TECNOLOGIA MEDICA").replace("LAB.", "LABORATORIO")
    s = re.sub(r"\s*-\s*LIMA$", "", s)
    s = s.replace("LENGUAS,", "LENGUA,")
    s = s.replace("ARTIFCIAL", "ARTIFICIAL")
    return s


def sede_de(nombre: str) -> str:
    m = re.search(r"\s-\s*([A-Z. ]+)$", normalizar(nombre))
    return m.group(1).strip() if m else "LIMA"


def cod_reglamento_a_oca(c: str) -> str:
    """'01.4.3' -> '0143'; '03.10' -> '0310'."""
    return c.replace(".", "")


def referencia_areas() -> pd.DataFrame:
    ref = pd.read_csv(REF / "vacantes_2027I.csv", dtype={"codigo_reglamento": str})
    ref["cod"] = ref.codigo_reglamento.map(cod_reglamento_a_oca)
    return ref


# Área por facultad (dos primeros dígitos), para escuelas que no están en el cuadro 2027-I.
AREA_FACULTAD = {
    "01": "A", "04": "A", "05": "A", "08": "A", "18": "A",
    "10": "B", "14": "B",
    "16": "C", "17": "C", "19": "C", "20": "C",
    "09": "D", "11": "D", "12": "D",
    "02": "E", "03": "E", "06": "E", "15": "E",
}
AREA_EXCEPCION = {"071": "B", "072": "C", "073": "C", "074": "C", "131": "B", "132": "C", "133": "B", "134": "B"}


def area_de(cod: str, ref: pd.DataFrame | None = None) -> str | None:
    base = cod[:3]
    if ref is not None:
        r = ref.loc[ref.cod == cod, "area"]
        if len(r):
            return r.iloc[0]
    if base in AREA_EXCEPCION:
        return AREA_EXCEPCION[base]
    return AREA_FACULTAD.get(cod[:2])


# ---------------------------------------------------------------- lectura por fuente
def _carpeta(fuente: str) -> Path:
    tipo, nombre = fuente.split(":", 1)
    return CRUDO / ("oca" if tipo == "oca" else "wayback") / nombre


def indice(fuente: str) -> dict[str, str]:
    """cod -> nombre de escuela según la página índice de la modalidad A."""
    base = _carpeta(fuente)
    for f in (base / "A" / "A.html", base / "A.html"):
        if f.exists():
            return {c: n for c, n in oca.parsear_indice(oca._texto(f.read_bytes()))}
    return {}


def _leer_html(fuente: str) -> pd.DataFrame:
    base = _carpeta(fuente) / "A"
    idx = indice(fuente)
    filas = []
    for f in sorted(base.glob("*/*.html")):
        cod = f.parent.name
        if not re.fullmatch(r"\d{3,4}", cod):
            continue
        for r in oca.parsear_resultados(oca._texto(f.read_bytes())):
            r["cod"] = cod
            r["escuela_pagina"] = idx.get(cod) or r["escuela"]
            filas.append(r)
    return pd.DataFrame(filas)


def _leer_xlsx(fuente: str, catalogo: dict[str, str]) -> pd.DataFrame:
    f = CRUDO / "github" / fuente.split(":", 1)[1]
    d = pd.read_excel(f)
    d = d.drop(columns=[c for c in d.columns if "NOMBRE" in c.upper()])
    d.columns = ["codigo", "escuela", "puntaje", "merito", "observacion"]
    d["codigo"] = d.codigo.astype(str)
    d["observacion"] = d.observacion.astype(str).str.replace("\xa0", "").str.strip().str.upper()
    d["detalle"] = ""
    d["escuela"] = d.escuela.astype(str).str.upper()
    d["cod"] = d.escuela.map(lambda n: catalogo.get(normalizar(n)))
    d["escuela_pagina"] = d.escuela
    d["merito"] = pd.to_numeric(d.merito, errors="coerce")
    d["puntaje"] = pd.to_numeric(d.puntaje, errors="coerce")
    return d.drop_duplicates()


def catalogo_nombres() -> dict[str, str]:
    """nombre normalizado -> cod, juntando los índices de todos los procesos y el reglamento."""
    cat = {}
    for fuentes in FUENTES.values():
        for fu in fuentes:
            if not fu.startswith("xlsx"):
                for c, n in indice(fu).items():
                    cat.setdefault(normalizar(n), c)
    for _, r in referencia_areas().iterrows():
        cat.setdefault(normalizar(r.escuela), r.cod)
    # nombres del Excel que difieren de los índices
    extra = {
        "TECNOLOGIA MEDICA LABORATORIO CLINICO Y ANATOMIA PATOLOGICA": "0141",
        "TECNOLOGIA MEDICA TERAPIA FISICA Y REHABILITACION": "0142",
        "TECNOLOGIA MEDICA RADIOLOGIA": "0143",
        "TECNOLOGIA MEDICA TERAPIA OCUPACIONAL": "0144",
        "NUTRICION": "015",
    }
    for k, v in extra.items():
        cat.setdefault(k, v)
    return cat


# ---------------------------------------------------------------- tablas
def estado(obs: str, puntaje) -> str:
    o = (obs or "").upper()
    if "AUSENTE" in o:
        return "ausente"
    if "ANULAD" in o:
        return "anulado"
    if "ARTICULO" in o or "ARTÍCULO" in o:
        # 2026-II, art. 5: escolares de 1.° a 4.° de secundaria rinden el examen pero no pueden
        # ocupar vacante. No compiten por ella.
        return "no_elegible"
    if "SEGUNDA" in o:
        return "ingreso_2da"
    if "ALCANZ" in o:
        return "ingreso_1ra"
    return "no_ingreso" if pd.notna(puntaje) else "sin_puntaje"


def postulantes(procesos: list[str] | None = None, con_codigo: bool = False) -> pd.DataFrame:
    """Una fila por postulante y proceso. Sin nombres; el código de postulante solo si se pide."""
    ref = referencia_areas()
    cat = catalogo_nombres()
    partes = []
    for p in procesos or PROCESOS:
        trozos = []
        for prioridad, fu in enumerate(FUENTES[p]):
            d = _leer_xlsx(fu, cat) if fu.startswith("xlsx") else _leer_html(fu)
            if d.empty:
                continue
            d["fuente"] = fu
            d["prioridad"] = prioridad
            trozos.append(d)
        if not trozos:
            continue
        d = pd.concat(trozos, ignore_index=True)
        d = d.sort_values("prioridad").drop_duplicates(["codigo"], keep="first")
        d["proceso"] = p
        partes.append(d)
    d = pd.concat(partes, ignore_index=True)

    d["estado"] = [estado(o, s) for o, s in zip(d.observacion, d.puntaje)]
    d["sede"] = d.escuela_pagina.map(sede_de)
    d["cod"] = d.cod.fillna("")
    d["area"] = [area_de(c, ref) if c else None for c in d.cod]
    d["grupo_examen"] = np.where(d.cod == COD_MEDICINA, "A-MED", d.area)
    d["puntaje_especial"] = d.cod.isin(PUNTAJE_ESPECIAL)
    # escuela de destino de la segunda opción
    d["cod_destino_2da"] = [cat.get(normalizar(x)) if x else None for x in d.detalle.fillna("")]
    d["presente"] = d.estado.isin(["ingreso_1ra", "ingreso_2da", "no_ingreso"]) & d.puntaje.notna()
    cols = ["proceso", "cod", "escuela_pagina", "sede", "area", "grupo_examen", "puntaje", "merito",
            "estado", "presente", "cod_destino_2da", "puntaje_especial", "fuente"]
    if con_codigo:
        cols.insert(1, "codigo")
    return d[cols].rename(columns={"escuela_pagina": "escuela"})


def percentil_en_grupo(post: pd.DataFrame) -> pd.DataFrame:
    """Percentil (0-100) de cada puntaje dentro de su proceso y grupo de examen,
    calculado sobre los postulantes presentes de puntaje comparable."""
    base = post[post.presente & ~post.puntaje_especial & post.grupo_examen.notna()]
    out = post.copy()
    out["percentil"] = np.nan
    for (p, g), sub in base.groupby(["proceso", "grupo_examen"]):
        orden = np.sort(sub.puntaje.values)
        m = (out.proceso == p) & (out.grupo_examen == g) & out.puntaje.notna()
        out.loc[m, "percentil"] = 100 * np.searchsorted(orden, out.loc[m, "puntaje"].values, side="left") / len(orden)
    return out


def cortes(post: pd.DataFrame, pisos: dict | None = None) -> pd.DataFrame:
    """Una fila por escuela y proceso con el mínimo de ingreso en primera opción.

    competitivo = hubo al menos un postulante presente que NO alcanzó vacante con puntaje >= piso:
    entonces las vacantes se llenaron y el mínimo lo fijó la competencia. Si no, el corte está
    censurado: todos los que pasaban el piso ingresaron.
    """
    pisos = pisos or {}
    post = percentil_en_grupo(post)
    g = post.groupby(["proceso", "cod"])
    t = g.agg(
        escuela=("escuela", "first"), sede=("sede", "first"), area=("area", "first"),
        grupo_examen=("grupo_examen", "first"), puntaje_especial=("puntaje_especial", "first"),
        inscritos=("estado", "size"), presentes=("presente", "sum"),
        ingresantes_1ra=("estado", lambda s: (s == "ingreso_1ra").sum()),
        ingresantes_2da_fuera=("estado", lambda s: (s == "ingreso_2da").sum()),
        puntaje_max=("puntaje", "max"),
    ).reset_index()

    ing = post[post.estado == "ingreso_1ra"].groupby(["proceso", "cod"])
    t = t.merge(ing.puntaje.min().rename("min_ingreso").reset_index(), how="left")
    t = t.merge(ing.percentil.min().rename("pct_min_ingreso").reset_index(), how="left")
    no = post[post.presente & (post.estado != "ingreso_1ra")].groupby(["proceso", "cod"])
    t = t.merge(no.puntaje.max().rename("max_no_ingreso").reset_index(), how="left")
    # segunda opción: los que entraron a esta escuela desde otra
    e2 = post[post.estado == "ingreso_2da"].groupby(["proceso", "cod_destino_2da"])
    e2 = e2.puntaje.agg(["size", "min"]).reset_index().rename(
        columns={"cod_destino_2da": "cod", "size": "ingresantes_2da_entrantes", "min": "min_ingreso_2da"})
    t = t.merge(e2, how="left", on=["proceso", "cod"])
    t["ingresantes_2da_entrantes"] = t.ingresantes_2da_entrantes.fillna(0).astype(int)

    t["piso"] = [pisos.get((p, "SEDE" if s != "LIMA" else a)) for p, a, s in zip(t.proceso, t.area, t.sede)]
    t["piso"] = t.piso.astype(float)
    piso0 = t.piso.fillna(-np.inf)
    t["competitivo"] = t.max_no_ingreso.ge(piso0) & t.min_ingreso.notna()
    t["vacantes_obs"] = t.ingresantes_1ra + t.ingresantes_2da_entrantes
    t["postulantes_por_vacante"] = t.presentes / t.vacantes_obs.replace(0, np.nan)
    t["orden_proceso"] = t.proceso.map({p: i for i, p in enumerate(PROCESOS)})
    return t.sort_values(["cod", "orden_proceso"]).reset_index(drop=True)
