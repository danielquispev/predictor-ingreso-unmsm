"""Variables para predecir el mínimo de ingreso de una escuela en el proceso t.

Regla de oro: toda variable de la fila (escuela j, proceso t) se calcula SOLO con procesos
anteriores a t, salvo lo que se publica antes del examen (vacantes de t, piso de t, semestre de t).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import construir as C

ORDEN = {p: i for i, p in enumerate(C.PROCESOS)}


def a_logshare(pct):
    """Percentil del mínimo -> log de la fracción del área que queda en o por encima del mínimo.
    pct = 95 -> log(0,05). Es la escala natural: si una escuela recibe el doble de postulantes por
    vacante, su fracción de ingreso se divide aproximadamente entre dos."""
    s = np.clip(1 - np.asarray(pct, dtype=float) / 100, 1e-3, 1)
    return np.log(s)


def de_logshare(y):
    return 100 * (1 - np.exp(y))


def vacantes_oficiales(T: pd.DataFrame) -> pd.Series:
    """Vacantes por fila. Si hay cuadro oficial (2027-I), se usa ese; si no, los ingresantes
    observados, que coinciden con las vacantes cuando la escuela llenó sus cupos."""
    ref = C.referencia_areas().set_index("cod").vac_lima
    v = T.vacantes_obs.astype(float).copy()
    m = T.proceso.eq("2027-I") & T.cod.isin(ref.index)
    v[m] = T.loc[m, "cod"].map(ref).astype(float)
    return v


def panel(T: pd.DataFrame) -> pd.DataFrame:
    """Una fila por (escuela, proceso) con el objetivo y las variables rezagadas."""
    d = T.copy()
    d["orden"] = d.proceso.map(ORDEN)
    d["semestre"] = d.proceso.str.split("-").str[1]
    d["vacantes"] = vacantes_oficiales(d)
    d["y"] = a_logshare(d.pct_min_ingreso)
    d["log_ratio"] = np.log(d.presentes / d.vacantes)
    d = d.sort_values(["cod", "orden"]).reset_index(drop=True)

    filas = []
    for cod, g in d.groupby("cod"):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            r = g.iloc[i]
            hist = g.iloc[:i]
            f = {"cod": cod, "proceso": r.proceso, "orden": r.orden}
            if len(hist):
                u = hist.iloc[-1]
                f.update(
                    lag_y=u.y, lag_pct=u.pct_min_ingreso, lag_pts=u.min_ingreso,
                    lag_competitivo=bool(u.competitivo), lag_distancia=r.orden - u.orden,
                    lag_log_ratio=u.log_ratio, lag_log_presentes=np.log(u.presentes),
                    d_log_vac=np.log(r.vacantes / u.vacantes) if u.vacantes > 0 else np.nan,
                    media_y=hist.y.mean(), n_hist=len(hist),
                    cambio_semestre=r.semestre != u.semestre,
                )
                mismo = hist[hist.semestre == r.semestre]
                if len(mismo):
                    f["lag_sem_y"] = mismo.iloc[-1].y
                    f["lag_sem_pct"] = mismo.iloc[-1].pct_min_ingreso
                if len(hist) >= 2:
                    f["lag_dy"] = hist.y.iloc[-1] - hist.y.iloc[-2]  # para el efecto rebote
            filas.append(f)
    L = pd.DataFrame(filas)
    cols = ["cod", "proceso", "escuela", "area", "grupo_examen", "semestre", "orden", "vacantes", "piso",
            "competitivo", "presentes", "min_ingreso", "pct_min_ingreso", "y", "log_ratio"]
    out = d[cols].merge(L, on=["cod", "proceso", "orden"], how="left")
    out["es_I"] = (out.semestre == "I").astype(int)
    out["log_vacantes"] = np.log(out.vacantes)
    return out
