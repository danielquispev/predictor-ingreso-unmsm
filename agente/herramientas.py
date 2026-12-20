"""Herramientas del asesor: cálculos deterministas sobre el modelo del notebook 05.

El agente de IA no calcula nada por su cuenta: llama a estas funciones y explica lo que devuelven.
Todas devuelven diccionarios listos para pasar a JSON. No usan datos personales: solo agregados por escuela.
"""
from __future__ import annotations

import difflib
import json
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
GRUPOS = ["A", "A-MED", "B", "C", "D", "E"]
NOMBRE_AREA = {
    "A": "Ciencias de la Salud", "B": "Ciencias Básicas", "C": "Ingenierías",
    "D": "Ciencias Económicas y de la Gestión", "E": "Humanidades y Ciencias Jurídicas y Sociales",
}


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return " ".join(s.upper().replace(".", " ").split())


@lru_cache(maxsize=1)
def _datos():
    pred = pd.read_csv(RAIZ / "resultados" / "prediccion_2027II.csv", dtype={"cod": str}, encoding="utf-8-sig")
    calc = json.loads((RAIZ / "resultados" / "calculadora_2027II.json").read_text(encoding="utf-8"))
    # Agregados por escuela (sede Lima), exportados de datos/procesados/cortes.parquet: la app no necesita datos crudos
    cortes = pd.read_csv(RAIZ / "resultados" / "historial_cortes.csv", dtype={"cod": str}, encoding="utf-8-sig")
    pred["clave"] = pred.escuela.map(_norm)
    ref = {g: np.asarray(q, float) for g, q in calc["referencia"].items()}
    return pred.set_index("cod"), calc, ref, cortes


def _r(x, n=1):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


# ---------- conversión puntaje <-> posición ----------

def _F(grupo: str, s):
    """Fracción de presentes del grupo por debajo del puntaje s (distribución de exámenes recientes)."""
    _, _, ref, _ = _datos()
    q = ref[grupo]
    return np.interp(s, q, np.linspace(0, 1, len(q)), left=0.0, right=1.0)


def _top_de_puntaje(grupo: str, s: float) -> float:
    return 100 * (1 - float(_F(grupo, s)))


def _prob_top(y_hat: float, sigma: float, top: float) -> float:
    return float(stats.norm.cdf((y_hat - np.log(np.clip(top, 1e-3, 100) / 100)) / sigma))


def _prob_puntaje(y_hat: float, sigma: float, tau: float, grupo: str, piso: float, s: float, n: int = 21) -> float:
    """Promedia sobre la dificultad del examen: un examen más fácil sube todos los puntajes unos tau puntos."""
    if s < piso:
        return 0.0
    nodos, w = np.polynomial.hermite_e.hermegauss(n)
    w = w / w.sum()
    F = _F(grupo, s - tau * nodos)
    ys = np.log(np.clip(1 - F, 1e-4, 1))
    return float(np.sum(w * stats.norm.cdf((y_hat - ys) / sigma)))


def _escuela(cod_o_nombre: str):
    pred, *_ = _datos()
    c = str(cod_o_nombre).strip()
    if c in pred.index:
        return pred.loc[c], None
    m = buscar_escuela(c)["coincidencias"]
    if len(m) == 1:
        return pred.loc[m[0]["cod"]], None
    return None, m


def _nivel(p: float) -> str:
    if p >= 0.9: return "muy probable"
    if p >= 0.7: return "probable"
    if p >= 0.4: return "incierto"
    if p >= 0.15: return "poco probable"
    return "muy poco probable"


# ---------- herramientas ----------

def buscar_escuela(nombre: str) -> dict:
    """Escuelas cuyo nombre coincide (sin tildes, admite parte del nombre o errores leves)."""
    pred, *_ = _datos()
    q = _norm(nombre)
    sub = pred[pred.clave.str.contains(q, regex=False)]
    if sub.empty:
        cerca = difflib.get_close_matches(q, pred.clave.tolist(), n=5, cutoff=0.6)
        sub = pred[pred.clave.isin(cerca)]
    if sub.empty:  # por palabras: "sistemas" -> "INGENIERIA DE SISTEMAS"
        pal = [p for p in q.split() if len(p) > 3]
        sub = pred[pred.clave.apply(lambda k: all(any(difflib.SequenceMatcher(None, p, t).ratio() > 0.8 for t in k.split()) for p in pal))] if pal else sub
    return {"consulta": nombre, "coincidencias": [
        {"cod": cod, "escuela": f.escuela, "area": f.area, "grupo_examen": f.grupo_examen} for cod, f in sub.iterrows()]}


def probabilidad_ingreso(escuela: str, posicion_top: float | None = None, puntaje: float | None = None) -> dict:
    """Probabilidad de ingreso a una escuela en 2027-II por posición (top X %) o por puntaje."""
    f, cands = _escuela(escuela)
    if f is None:
        return {"error": "escuela ambigua o no encontrada", "candidatas": cands}
    _, calc, _, _ = _datos()
    sigma, tau, g = float(f.sigma), float(calc["tau_dificultad"]), f.grupo_examen
    piso = float(calc["pisos"][g])
    out = {
        "cod": f.name, "escuela": f.escuela, "area": f.area, "area_nombre": NOMBRE_AREA.get(f.area),
        "grupo_examen": g, "proceso": calc["proceso"],
        "corte_esperado": {
            "posicion_top_pct": _r(100 - f.pct_esperado, 2),
            "rango80_posicion_top_pct": [_r(100 - f.pct_hi80, 2), _r(100 - f.pct_lo80, 2)],
        },
        "posicion_necesaria": {"para_50pct": _r(f.top_para_50, 2), "para_80pct": _r(f.top_para_80, 2)},
        "puntos_para_80pct_en_examenes_recientes": [_r(f.pts_80_min, 0), _r(f.pts_80_max, 0)],
        "piso_minimo_puntos": piso,
        "supuestos": {"vacantes_supuestas": _r(f.vacantes_supuestas, 0), "fuente_vacantes": f.fuente_vacantes,
                      "nota": "vacantes y piso de 2027-II supuestos hasta que salga el reglamento oficial"},
    }
    if posicion_top is not None:
        p = _prob_top(f.y_hat, sigma, float(posicion_top))
        out["con_tu_posicion"] = {"posicion_top_pct": float(posicion_top), "probabilidad": round(p, 3), "nivel": _nivel(p)}
    if puntaje is not None:
        s = float(puntaje)
        p = _prob_puntaje(f.y_hat, sigma, tau, g, piso, s)
        z = stats.norm.ppf(0.9)
        out["con_tu_puntaje"] = {
            "puntaje": s, "probabilidad": round(p, 3), "nivel": _nivel(p),
            "debajo_del_piso": s < piso,
            "posicion_estimada_top_pct": _r(_top_de_puntaje(g, s), 2),
            "rango80_posicion_top_pct": [_r(_top_de_puntaje(g, s + z * tau), 2), _r(_top_de_puntaje(g, s - z * tau), 2)],
            "nota": "por puntaje es aproximado: depende de qué tan difícil salga el examen",
        }
    return out


def escuelas_por_posicion(grupo_examen: str, posicion_top: float | None = None, puntaje: float | None = None,
                          probabilidad_minima: float = 0.0) -> dict:
    """Todas las escuelas de un grupo de examen ordenadas por tu probabilidad de ingreso."""
    g = str(grupo_examen).upper().strip()
    if g not in GRUPOS:
        return {"error": f"grupo_examen debe ser uno de {GRUPOS}"}
    if posicion_top is None and puntaje is None:
        return {"error": "indica posicion_top o puntaje"}
    pred, calc, _, _ = _datos()
    sub = pred[pred.grupo_examen == g]
    tau, piso = float(calc["tau_dificultad"]), float(calc["pisos"][g])
    filas = []
    for cod, f in sub.iterrows():
        p = (_prob_top(f.y_hat, f.sigma, float(posicion_top)) if posicion_top is not None
             else _prob_puntaje(f.y_hat, f.sigma, tau, g, piso, float(puntaje)))
        if p >= probabilidad_minima:
            filas.append({"cod": cod, "escuela": f.escuela, "probabilidad": round(p, 3), "nivel": _nivel(p),
                          "posicion_para_80pct": _r(f.top_para_80, 2)})
    filas.sort(key=lambda d: -d["probabilidad"])
    res = {"grupo_examen": g, "area_nombre": NOMBRE_AREA.get(g.split("-")[0]), "n_escuelas": len(filas), "escuelas": filas}
    if posicion_top is not None:
        res["posicion_top_pct"] = float(posicion_top)
    if puntaje is not None:
        res["puntaje"] = float(puntaje)
        res["posicion_estimada_top_pct"] = _r(_top_de_puntaje(g, float(puntaje)), 2)
    if g == "A":
        res["nota"] = "Medicina Humana rinde un examen aparte (grupo A-MED); no está en esta lista."
    return res


def historial_escuela(escuela: str) -> dict:
    """Cortes reales de los últimos procesos (solo agregados de la escuela)."""
    f, cands = _escuela(escuela)
    if f is None:
        return {"error": "escuela ambigua o no encontrada", "candidatas": cands}
    *_, cortes = _datos()
    h = cortes[cortes.cod == f.name].sort_values("orden_proceso")
    filas = [{
        "proceso": r.proceso, "presentes": int(r.presentes), "ingresantes_1ra_opcion": int(r.ingresantes_1ra),
        "vacantes": _r(r.vacantes_obs, 0), "postulantes_por_vacante": _r(r.postulantes_por_vacante, 1),
        "puntaje_minimo_ingreso": _r(r.min_ingreso, 1),
        "posicion_del_ultimo_ingresante_top_pct": _r(100 - r.pct_min_ingreso, 2) if pd.notna(r.pct_min_ingreso) else None,
        "lleno_vacantes_por_competencia": bool(r.competitivo),
    } for r in h.itertuples()]
    return {"cod": f.name, "escuela": f.escuela, "grupo_examen": f.grupo_examen, "procesos": filas,
            "nota": "si lleno_vacantes_por_competencia es falso, el mínimo lo fijó el piso y no la competencia"}
