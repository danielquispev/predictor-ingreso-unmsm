"""Calculadora de probabilidad de ingreso para un proceso futuro.

Modelo elegido (notebook 04): último mínimo competitivo + cambio de vacantes (elasticidad 1).
    y_hat_j = y_j,ult + log(vacantes_j,obj / vacantes_j,ult)
con y = log(1 - percentil del mínimo / 100), y error ~ N(0, sigma) con sigma estimada fuera de muestra.

En puntos: el puntaje de la próxima prueba no tiene una equivalencia fija con el percentil, porque
depende de qué tan difícil salga. Se promedia sobre las distribuciones de los exámenes anteriores
del mismo grupo (cada examen pasado es un escenario de dificultad igualmente probable):
    P(ingresa | puntaje s) = 1[s >= piso] * media_h Phi((y_hat - log(1 - F_h(s))) / sigma)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import variables as V


def ultimo_competitivo(T: pd.DataFrame, antes_de: int) -> pd.DataFrame:
    """Para cada escuela, su último proceso con corte competitivo anterior al orden dado.
    (Si el último proceso estuvo censurado por el piso, su mínimo lo fijó la regla y no sirve.)"""
    d = T.copy()
    d["orden"] = d.proceso.map(V.ORDEN)
    d["vacantes"] = V.vacantes_oficiales(d)
    d = d[d.competitivo & (d.orden < antes_de)].sort_values("orden")
    u = d.groupby("cod").tail(1).set_index("cod")
    u["y_ult"] = V.a_logshare(u.pct_min_ingreso)
    return u[["escuela", "area", "grupo_examen", "proceso", "vacantes", "pct_min_ingreso", "min_ingreso", "y_ult"]]


def predecir_cortes(T: pd.DataFrame, orden_obj: int, vacantes_obj: pd.Series, sigma: float) -> pd.DataFrame:
    u = ultimo_competitivo(T, orden_obj)
    u = u.join(vacantes_obj.rename("vacantes_obj"), how="inner")
    u["y_hat"] = u.y_ult + np.log(u.vacantes_obj / u.vacantes)
    u["sigma"] = sigma
    z = stats.norm.ppf(0.9)
    u["pct_hat"] = V.de_logshare(u.y_hat)
    # intervalo 80 % del percentil del mínimo (y más alto = fracción mayor = percentil menor)
    u["pct_lo80"] = V.de_logshare(u.y_hat + z * sigma)
    u["pct_hi80"] = V.de_logshare(u.y_hat - z * sigma)
    return u


def distribuciones(P: pd.DataFrame, procesos: list[str]) -> dict:
    """grupo -> lista de arreglos ordenados de puntajes (uno por examen pasado)."""
    base = P[P.presente & ~P.puntaje_especial & P.grupo_examen.notna() & P.proceso.isin(procesos)]
    out = {}
    for (g, p), sub in base.groupby(["grupo_examen", "proceso"]):
        out.setdefault(g, []).append(np.sort(sub.puntaje.values))
    return out


def prob_puntos(puntajes, cortes_fila, dist_grupo: list, piso: float | None) -> np.ndarray:
    """Probabilidad de ingreso para uno o varios puntajes en una escuela."""
    s = np.atleast_1d(np.asarray(puntajes, dtype=float))
    ps = []
    for orden in dist_grupo:
        F = np.searchsorted(orden, s, side="left") / len(orden)
        ys = np.log(np.clip(1 - F, 1e-4, 1))
        ps.append(stats.norm.cdf((cortes_fila.y_hat - ys) / cortes_fila.sigma))
    p = np.mean(ps, axis=0)
    if piso is not None and np.isfinite(piso):
        p = np.where(s < piso, 0.0, p)
    return p


def puntaje_para(prob: float, cortes_fila, dist_grupo, piso, rango=(300, 2000)) -> float:
    """Puntaje mínimo con el que la probabilidad de ingreso alcanza `prob`."""
    grid = np.arange(rango[0], rango[1], 0.5)
    p = prob_puntos(grid, cortes_fila, dist_grupo, piso)
    i = np.argmax(p >= prob)
    return float(grid[i]) if p[i] >= prob else np.nan
