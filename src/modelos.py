"""Modelos para el mínimo de ingreso y evaluación walk-forward por proceso.

Objetivo: y = log(1 - percentil del mínimo / 100), es decir, el log de la fracción del grupo de
examen que queda en o por encima del mínimo. Todos los modelos predicen el cambio respecto al
último proceso observado, y_t - lag_y.

La probabilidad de ingreso de un postulante cuya posición en el área es ys = log(1 - p/100) es
    P(ingresa) = 1[puntaje >= piso] * Phi((y_hat - ys) / sigma)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

FEATS_LIN = ["d_log_vac", "cambio_I", "cambio_II", "brecha_sem", "lag_log_ratio", "lag_dy0"]


def preparar(D: pd.DataFrame) -> pd.DataFrame:
    D = D.copy()
    D["dy"] = D.y - D.lag_y
    D["d_log_vac"] = D.d_log_vac.fillna(0.0)
    # cambio de semestre con signo: pasar de II a I (más competencia) o de I a II
    cs = D.cambio_semestre.fillna(False).astype(bool)
    D["cambio_I"] = (cs & (D.semestre == "I")).astype(int)
    D["cambio_II"] = (cs & (D.semestre == "II")).astype(int)
    # cuánto difiere el último proceso del mismo semestre del último proceso a secas
    D["brecha_sem"] = (D.lag_sem_y - D.lag_y).fillna(0.0)
    D["lag_dy0"] = D.lag_dy.fillna(0.0)
    D["lag_log_ratio"] = D.lag_log_ratio.fillna(D.lag_log_ratio.median())
    return D


def apto(D: pd.DataFrame) -> pd.Series:
    """Filas usables para entrenar o evaluar el corte: con historia y corte competitivo."""
    return D.lag_y.notna() & D.competitivo.astype(bool) & D.lag_competitivo.fillna(False).astype(bool)


# ---------------------------------------------------------------- modelos
def con_variacion(X, feats):
    """Quita las variables constantes en el entrenamiento (con pocos procesos, algunas valen siempre 0)."""
    return [f for f in feats if X[f].nunique() > 1]


class RepetirUltimo:
    nombre = "Repetir el último mínimo"
    def fit(self, X): return self
    def predict(self, X): return X.lag_y.values


class RepetirSemestre:
    nombre = "Repetir el último del mismo semestre"
    def fit(self, X): return self
    def predict(self, X): return X.lag_sem_y.fillna(X.lag_y).values


class Estructural:
    """Sin parámetros: si las vacantes crecen un x %, la fracción que ingresa crece un x %."""
    nombre = "Último + cambio de vacantes"
    def fit(self, X): return self
    def predict(self, X): return (X.lag_y + X.d_log_vac).values


class Lineal:
    """Mínimos cuadrados sobre el cambio dy, con una penalización ridge mínima para que no falle
    cuando hay pocas filas y variables casi colineales."""
    nombre = "Regresión lineal"
    def __init__(self, feats=FEATS_LIN, ridge=1e-3): self.feats, self.ridge = list(feats), ridge
    def _X(self, X):
        Z = (X[self.feats].values - self.mu) / self.sd
        return np.column_stack([np.ones(len(X)), Z])
    def fit(self, X):
        self.feats = con_variacion(X, self.feats)
        self.mu, self.sd = X[self.feats].mean().values, X[self.feats].std().replace(0, 1).values
        A = self._X(X); pen = self.ridge * len(X) * np.eye(A.shape[1]); pen[0, 0] = 0
        self.beta = np.linalg.solve(A.T @ A + pen, A.T @ X.dy.values)
        return self
    def cambio(self, X): return self._X(X) @ self.beta
    def predict(self, X): return X.lag_y.values + self.cambio(X)
    def coeficientes(self):
        """Coeficientes en la escala original de cada variable."""
        b = self.beta[1:] / self.sd
        return pd.Series(np.r_[self.beta[0] - (b * self.mu).sum(), b], index=["constante"] + self.feats)


class Mixto(Lineal):
    """Modelo jerárquico (efectos aleatorios por escuela, estimados por Bayes empírico):
        dy_jt = x_jt'beta + u_j + e_jt,   u_j ~ N(0, tau2),   e_jt ~ N(0, s2)
    u_j es la tendencia propia de la escuela. Se estima como el residuo medio de la escuela,
    encogido hacia 0 según cuánta historia tiene: u_j = n_j tau2 / (n_j tau2 + s2) * media_j."""
    nombre = "Modelo mixto (jerárquico)"
    def fit(self, X):
        super().fit(X)
        r = X.dy.values - self.cambio(X)
        g = pd.DataFrame({"cod": X.cod.values, "r": r}).groupby("cod").r
        n, media = g.size(), g.mean()
        s2 = g.var(ddof=1).dropna()
        s2 = float(np.average(s2, weights=n[s2.index] - 1)) if len(s2) else float(np.var(r))
        # método de momentos: Var(media_j) = tau2 + s2 / n_j
        tau2 = max(float(np.mean(media ** 2 - s2 / n)), 0.0)
        self.tau2, self.s2 = tau2, s2
        self.encogimiento = n * tau2 / (n * tau2 + s2) if tau2 > 0 else n * 0.0
        self.re = (self.encogimiento * media).to_dict()
        return self
    def predict(self, X):
        return super().predict(X) + X.cod.map(self.re).fillna(0.0).values


class EstructuralAjustado(Lineal):
    """Estructural + correcciones: fija la elasticidad frente a las vacantes en 1 (lo que dice la
    teoría y confirma el notebook 03) y aprende solo el rebote y el cambio de semestre sobre lo
    que queda: dy - d_log_vac = b0 + b1 rebote + b2 cambio_I + b3 cambio_II + e."""
    nombre = "Estructural + rebote y semestre"
    def __init__(self, feats=("lag_dy0", "cambio_I", "cambio_II"), ridge=1e-3):
        super().__init__(list(feats), ridge)
    def fit(self, X):
        X = X.assign(dy=X.dy - X.d_log_vac)
        return super().fit(X)
    def predict(self, X):
        return X.lag_y.values + X.d_log_vac.values + self.cambio(X)


# Sin es_I (espejo de cambio_II), lag_log_presentes (combinación exacta de lag_log_ratio y las vacantes)
# ni media_y (corr 0,95 con lag_y): redundancias detectadas con el VIF del notebook 03.
FEATS_ML = FEATS_LIN + ["lag_y", "log_vacantes", "grupo_cod"]
GRUPOS = {"A": 0, "A-MED": 1, "B": 2, "C": 3, "D": 4, "E": 5}


class ML:
    """Modelos de machine learning sobre el cambio dy, con las mismas variables que la regresión
    más el nivel anterior, el tamaño de la escuela, su historia y el grupo de examen.
    Hiperparámetros: se eligen en una grilla pequeña con validación TEMPORAL dentro del
    entrenamiento (se ajusta con los procesos anteriores y se valida con el último que hay en
    train) y luego se reajusta con todo el entrenamiento. Así nada ve el proceso de prueba."""
    nombre, grid, feats = "", [{}], FEATS_ML
    def _X(self, X):
        Z = X.assign(grupo_cod=X.grupo_examen.map(GRUPOS),
                     media_y=X.media_y.fillna(X.lag_y), lag_log_presentes=X.lag_log_presentes.fillna(0.0))
        return Z[self.feats].astype(float).values
    def _nuevo(self, **p): raise NotImplementedError
    def fit(self, X):
        ult = X.orden.max()
        a, v = X[X.orden < ult], X[X.orden == ult]
        self.param = self.grid[0]
        if len(a) >= 30 and len(v) >= 10 and len(self.grid) > 1:
            err = [np.mean(np.abs(self._nuevo(**g).fit(self._X(a), a.dy).predict(self._X(v)) - v.dy)) for g in self.grid]
            self.param = self.grid[int(np.argmin(err))]
        self.m = self._nuevo(**self.param).fit(self._X(X), X.dy)
        return self
    def predict(self, X): return X.lag_y.values + self.m.predict(self._X(X))


def _grilla(**ejes):
    import itertools
    k = list(ejes)
    return [dict(zip(k, v)) for v in itertools.product(*ejes.values())]


class ElasticNetML(ML):
    nombre = "Elastic Net"
    grid = _grilla(alpha=[0.003, 0.01, 0.03, 0.1], l1_ratio=[0.2, 0.8])
    feats = [f for f in FEATS_ML if f != "grupo_cod"]
    def _nuevo(self, **p):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import ElasticNet
        return make_pipeline(StandardScaler(), ElasticNet(max_iter=20000, **p))


class SVRML(ML):
    nombre = "SVR (kernel RBF)"
    grid = _grilla(C=[0.1, 0.3, 1.0, 3.0], epsilon=[0.05, 0.2])
    feats = [f for f in FEATS_ML if f != "grupo_cod"]
    def _nuevo(self, **p):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVR
        return make_pipeline(StandardScaler(), SVR(kernel="rbf", **p))


class RandomForestML(ML):
    nombre = "Random Forest"
    grid = _grilla(max_depth=[3, 6, None], min_samples_leaf=[5, 15])
    def _nuevo(self, **p):
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=400, max_features=0.5, random_state=0, n_jobs=-1, **p)


class XGBoostML(ML):
    nombre = "XGBoost"
    grid = _grilla(max_depth=[2, 3, 4], n_estimators=[100, 300])
    def _nuevo(self, **p):
        from xgboost import XGBRegressor
        return XGBRegressor(learning_rate=0.03, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                            min_child_weight=5, random_state=0, n_jobs=4, **p)


class GBM(ML):
    nombre = "LightGBM"
    grid = _grilla(num_leaves=[4, 8], min_child_samples=[10, 25], n_estimators=[100, 300])
    def _nuevo(self, **p):
        import lightgbm as lgb
        return lgb.LGBMRegressor(learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                 reg_lambda=5.0, verbose=-1, random_state=0, **p)


class CatBoostML(ML):
    nombre = "CatBoost"
    grid = _grilla(depth=[3, 4, 6], iterations=[200, 500])
    def _nuevo(self, **p):
        from catboost import CatBoostRegressor
        return CatBoostRegressor(learning_rate=0.05, l2_leaf_reg=5, loss_function="RMSE", random_seed=0,
                                 verbose=0, thread_count=4, allow_writing_files=False, **p)


class LinealReducido(Lineal):
    """Solo las dos variables con signo y explicación coherentes (vacantes y rebote), como cuando un
    scorecard descarta variables que la estadística elige pero el negocio no explica."""
    nombre = "Regresión lineal reducida"
    def __init__(self, feats=("d_log_vac", "lag_dy0"), ridge=1e-3): super().__init__(list(feats), ridge)


MODELOS = [RepetirUltimo, RepetirSemestre, Estructural, EstructuralAjustado, Lineal, LinealReducido, Mixto,
           ElasticNetML, SVRML, RandomForestML, XGBoostML, GBM, CatBoostML]


# ---------------------------------------------------------------- evaluación
def walk_forward(D: pd.DataFrame, procesos_prueba: list[str], min_train: int = 30) -> pd.DataFrame:
    """Para cada proceso de prueba t, entrena con filas de procesos anteriores y predice t.
    sigma de cada modelo = desviación de sus residuos fuera de muestra en los pliegues ANTERIORES
    (en el primer pliegue, la de entrenamiento inflada)."""
    D = preparar(D)
    ok = apto(D)
    salida, resid_hist = [], {M.nombre: [] for M in MODELOS}
    orden = dict(zip(D.proceso, D.orden))
    for t in procesos_prueba:
        tr = D[ok & (D.orden < orden[t])]
        te = D[(D.proceso == t) & D.lag_y.notna()]
        if len(tr) < min_train or te.empty:
            continue
        for M in MODELOS:
            m = M().fit(tr)
            pred = m.predict(te)
            r_tr = tr.y.values - m.predict(tr)
            hist = resid_hist[M.nombre]
            sigma = np.std(hist, ddof=1) if len(hist) >= 20 else np.std(r_tr, ddof=1) * 1.25
            out = te[["cod", "proceso", "escuela", "grupo_examen", "competitivo", "y", "pct_min_ingreso", "piso"]].copy()
            out["modelo"], out["y_hat"], out["sigma"] = M.nombre, pred, sigma
            salida.append(out)
            ev = apto(te).values
            hist.extend(list(te.y.values[ev] - pred[ev]))
    return pd.concat(salida, ignore_index=True)


def prob_ingreso(ys, y_hat, sigma, puntaje=None, piso=None):
    p = stats.norm.cdf((np.asarray(y_hat) - np.asarray(ys)) / np.asarray(sigma))
    if piso is not None and puntaje is not None:
        piso = np.asarray(piso, dtype=float)
        p = np.where(np.isfinite(piso) & (np.asarray(puntaje) < np.nan_to_num(piso, nan=-np.inf)), 0.0, p)
    return p


def evaluar_postulantes(pred: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    """Une las predicciones de corte con cada postulante presente del proceso de prueba y calcula
    su probabilidad de ingreso; el resultado observado es si alcanzó vacante en primera opción."""
    import variables as V
    Pp = P[P.presente].copy()
    Pp["ys"] = V.a_logshare(Pp.percentil)
    Pp["ingreso"] = (Pp.estado == "ingreso_1ra").astype(int)
    E = Pp.merge(pred, on=["proceso", "cod"], how="inner", suffixes=("", "_pred"))
    E["p"] = prob_ingreso(E.ys, E.y_hat, E.sigma, E.puntaje, E.piso)
    return E


def metricas_prob(E: pd.DataFrame) -> pd.DataFrame:
    from sklearn.metrics import brier_score_loss, log_loss
    filas = []
    for (mod), g in E.groupby("modelo"):
        p = np.clip(g.p, 1e-6, 1 - 1e-6)
        # solo la zona donde hay incertidumbre real: postulantes cerca del corte
        cerca = g[(g.p > 0.02) & (g.p < 0.98)]
        filas.append({"modelo": mod, "postulantes": len(g), "brier": brier_score_loss(g.ingreso, p),
                      "log_loss": log_loss(g.ingreso, p),
                      "cerca_del_corte": len(cerca),
                      "ingreso_esperado": g.p.sum(), "ingreso_real": g.ingreso.sum()})
    return pd.DataFrame(filas).set_index("modelo")


# ---------------------------------------------------------------- recalibración
def recalibrar(E: pd.DataFrame, procesos: list[str]) -> pd.DataFrame:
    """Recalibración de Platt fuera de muestra: para el proceso t se ajusta
    P(ingresa) = logistica(a + b z), con z = (y_hat - ys) / sigma, usando SOLO los postulantes de los
    procesos de prueba anteriores a t. El piso se aplica después (debajo del piso, P = 0)."""
    from sklearn.linear_model import LogisticRegression
    import variables as V
    E = E.copy()
    E["z"] = (E.y_hat - E.ys) / E.sigma
    E["bajo_piso"] = E.piso.notna() & (E.puntaje < E.piso)
    E["p_recal"] = np.nan
    for mod, g in E.groupby("modelo"):
        for t in procesos:
            tr = g[(g.proceso.map(V.ORDEN) < V.ORDEN[t]) & ~g.bajo_piso & (g.z.abs() < 4)]
            te = g.index[g.proceso == t]
            if tr.empty or len(te) == 0:
                continue
            lr = LogisticRegression(C=1e6).fit(tr[["z"]], tr.ingreso)
            p = lr.predict_proba(E.loc[te, ["z"]])[:, 1]
            E.loc[te, "p_recal"] = np.where(E.loc[te, "bajo_piso"], 0.0, p)
    return E


def ajustar_platt(E: pd.DataFrame):
    """Recalibración final con todos los postulantes de prueba (para la calculadora)."""
    from sklearn.linear_model import LogisticRegression
    g = E[~(E.piso.notna() & (E.puntaje < E.piso))]
    z = ((g.y_hat - g.ys) / g.sigma).values
    ok = np.abs(z) < 4
    lr = LogisticRegression(C=1e6).fit(z[ok].reshape(-1, 1), g.ingreso.values[ok])
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])


def recalibrar_nivel(E: pd.DataFrame, procesos: list[str]) -> pd.DataFrame:
    """Recalibración de nivel (como en riesgo, a la última cosecha): para el proceso t se busca el
    desplazamiento d de z que hace que los ingresos esperados igualen a los reales en el proceso de
    prueba ANTERIOR, y se aplica a t. Un solo parámetro, frente a los dos de Platt."""
    from scipy.optimize import brentq
    import variables as V
    E = E.copy()
    if "z" not in E:
        E["z"] = (E.y_hat - E.ys) / E.sigma
        E["bajo_piso"] = E.piso.notna() & (E.puntaje < E.piso)
    E["p_nivel"] = np.nan
    for mod, g in E.groupby("modelo"):
        for a, t in zip(procesos[:-1], procesos[1:]):
            prev = g[(g.proceso == a) & ~g.bajo_piso]
            if prev.empty:
                continue
            f = lambda d: stats.norm.cdf(prev.z + d).sum() - prev.ingreso.sum()
            d = brentq(f, -5, 5)
            te = g.index[g.proceso == t]
            E.loc[te, "p_nivel"] = np.where(E.loc[te, "bajo_piso"], 0.0, stats.norm.cdf(E.loc[te, "z"] + d))
    return E


def bootstrap_escuelas(E: pd.DataFrame, mod_a: str, mod_b: str, col="p", n=500, seed=0):
    """IC 95 % de la diferencia de Brier (a - b) remuestreando ESCUELAS-PROCESO completas:
    los postulantes de una misma escuela comparten el mismo corte, así que no son independientes."""
    rng = np.random.default_rng(seed)
    A = E[E.modelo == mod_a].set_index(["proceso", "cod"])
    B = E[E.modelo == mod_b].set_index(["proceso", "cod"])
    sa = ((A[col] - A.ingreso) ** 2).groupby(level=[0, 1]).agg(["sum", "size"])
    sb = ((B[col] - B.ingreso) ** 2).groupby(level=[0, 1]).agg(["sum", "size"])
    k = sa.index.intersection(sb.index)
    sa, sb = sa.loc[k], sb.loc[k]
    difs = []
    for _ in range(n):
        i = rng.integers(0, len(k), len(k))
        difs.append(sa["sum"].values[i].sum() / sa["size"].values[i].sum() - sb["sum"].values[i].sum() / sb["size"].values[i].sum())
    d0 = sa["sum"].sum() / sa["size"].sum() - sb["sum"].sum() / sb["size"].sum()
    return d0, np.percentile(difs, [2.5, 97.5])
