"""Piezas visuales que la app dibuja debajo de cada respuesta del asesor, a partir de lo que devolvieron las herramientas.

La pieza central es la "regla": todos los postulantes de tu grupo ordenados del mejor al último (escala log),
con el corte esperado de la escuela (banda guinda rayada) y tu posición (burbuja azul, con su rango si viene de un puntaje).
Colores validados para daltonismo (scripts/validate_palette.js del skill dataviz): guinda #9B2C45 y azul #2F79C0.
"""
from __future__ import annotations

import html
import math

import altair as alt
import pandas as pd

GUINDA = "#9B2C45"
AZUL = "#2F79C0"
GRAFITO = "#23232A"
GRIS = "#62636B"
LINEA = "#D9D6D0"

LO, HI = 0.3, 100.0          # dominio de la regla, en "top %"


def _x(top: float, ancho: int) -> float:
    x0, x1 = 24, ancho - 24
    top = min(max(float(top), LO), HI)
    return x0 + (x1 - x0) * (math.log(top) - math.log(LO)) / (math.log(HI) - math.log(LO))


def _pct(v: float) -> str:
    if v is None:
        return "–"
    d = 1 if v < 10 else 0
    return f"{v + 1e-9:.{d}f}".replace(".", ",") + " %"  # 3,55 -> 3,6 (no 3,5 por el binario)


def _ancla(x: float, ancho: int) -> str:
    return "start" if x < 0.17 * ancho else "end" if x > 0.83 * ancho else "middle"


def _nombre(s: str) -> str:
    s = s.capitalize()
    for a, b in [("artifícial", "artificial"), ("mecatronica", "mecatrónica"), ("ingenieria", "ingeniería"), ("tecnologias", "tecnologías")]:
        s = s.replace(a, b)
    return s


def _svg(c, c_lo, c_hi, tu, por_puntaje, W, clase) -> str:
    """La regla en un ancho dado: 640 para pantallas anchas, 400 (menos marcas, rótulos cortos) para celular."""
    corto = W < 500
    X0, X1 = 24, W - 24
    xc, xl, xh = _x(c, W), _x(c_lo, W), _x(c_hi, W)
    partes = [
        f'<svg viewBox="0 0 {W} 178" role="img" class="{clase}" aria-label="Regla de posiciones: corte esperado en el top {_pct(c)}">',
        f'<defs><pattern id="raya{W}" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        f'<rect width="6" height="6" fill="{GUINDA}" fill-opacity=".10"/><line x1="0" y1="0" x2="0" y2="6" stroke="{GUINDA}" stroke-width="2.2" stroke-opacity=".55"/></pattern></defs>',
        f'<rect x="{X0}" y="52" width="{max(xc - X0, 0):.1f}" height="44" fill="{GUINDA}" fill-opacity=".06"/>',
        f'<text x="{X0 + 4}" y="68" class="r-zona">ingresan</text>' if xc - X0 > 80 else "",
        f'<line x1="{X0}" y1="96" x2="{X1}" y2="96" stroke="{GRAFITO}" stroke-width="1.5"/>',
    ]
    for t in ([1, 5, 20, 100] if corto else [0.5, 1, 2, 5, 10, 20, 50, 100]):
        x = _x(t, W)
        partes.append(f'<line x1="{x:.1f}" y1="92" x2="{x:.1f}" y2="100" stroke="{GRAFITO}" stroke-width="1"/>')
        partes.append(f'<text x="{x:.1f}" y="172" text-anchor="{_ancla(x, W) if t in (0.5, 100) else "middle"}" class="r-tick">{_pct(t).replace(",0", "")}</text>')
    partes += [
        f'<rect x="{xl:.1f}" y="52" width="{max(xh - xl, 3):.1f}" height="44" fill="url(#raya{W})" rx="2">'
        f'<title>El corte caería entre el top {_pct(c_lo)} y el top {_pct(c_hi)} (80 % de probabilidad)</title></rect>',
        f'<line x1="{xc:.1f}" y1="46" x2="{xc:.1f}" y2="96" stroke="{GUINDA}" stroke-width="2.5"/>',
        f'<text x="{xc:.1f}" y="38" text-anchor="{_ancla(xc, W)}" class="r-corte">{"Corte" if corto else "Corte esperado"}: top {_pct(c)}</text>',
    ]
    if tu:
        p = tu["posicion_estimada_top_pct"] if por_puntaje else tu["posicion_top_pct"]
        xp = _x(p, W)
        etiqueta = f"Tú: top {_pct(p)}"
        if por_puntaje:
            a, b = tu["rango80_posicion_top_pct"]
            partes.append(f'<rect x="{_x(a, W):.1f}" y="111" width="{max(_x(b, W) - _x(a, W), 3):.1f}" height="6" rx="3" fill="{AZUL}" fill-opacity=".35">'
                          f'<title>Con la dificultad de cada examen, tu posición quedaría entre el top {_pct(a)} y el top {_pct(b)}</title></rect>')
            if not corto:
                etiqueta += f" (entre {_pct(a)} y {_pct(b)})"
        partes += [
            f'<line x1="{xp:.1f}" y1="96" x2="{xp:.1f}" y2="114" stroke="{AZUL}" stroke-width="2"/>',
            f'<circle cx="{xp:.1f}" cy="114" r="9" fill="{AZUL}" stroke="#fff" stroke-width="2.5" class="r-tu"><title>{etiqueta}</title></circle>',
            f'<text x="{xp:.1f}" y="146" text-anchor="{_ancla(xp, W)}" class="r-tu-txt">{etiqueta}</text>',
        ]
    partes.append("</svg>")
    return "".join(partes)


def regla_html(r: dict) -> str:
    """Resultado de probabilidad_ingreso -> titular + regla en SVG."""
    if "error" in r:
        return ""
    corte = r["corte_esperado"]
    c, (c_lo, c_hi) = corte["posicion_top_pct"], corte["rango80_posicion_top_pct"]
    tu = r.get("con_tu_puntaje") or r.get("con_tu_posicion")
    por_puntaje = "con_tu_puntaje" in r

    svgs = "".join(_svg(c, c_lo, c_hi, tu, por_puntaje, ancho, clase) for ancho, clase in [(640, "regla ancha"), (400, "regla corta")])

    escuela = html.escape(_nombre(r["escuela"]))
    if tu:
        base = f"con {tu['puntaje']:.0f} puntos" if por_puntaje else f"en el top {_pct(tu['posicion_top_pct'])} de tu grupo"
        if por_puntaje and tu.get("debajo_del_piso"):
            base += f" (debajo del mínimo de {r['piso_minimo_puntos']:.0f})"
        cabeza = (f'<div class="r-cabeza"><span class="r-prob">{round(tu["probabilidad"] * 100):d}&nbsp;%</span>'
                  f'<span class="r-nivel">{html.escape(tu["nivel"])}</span>'
                  f'<span class="r-sub">de ingresar a {escuela} {html.escape(base)}</span></div>')
    else:
        n = r["posicion_necesaria"]
        lo, hi = r["puntos_para_80pct_en_examenes_recientes"]
        cabeza = (f'<div class="r-cabeza"><span class="r-prob">top&nbsp;{_pct(n["para_80pct"])}</span>'
                  f'<span class="r-nivel">para 80 % de probabilidad</span>'
                  f'<span class="r-sub">en {escuela}; en exámenes recientes eso valió entre {lo:.0f} y {hi:.0f} puntos</span></div>')
    nota = ""
    if por_puntaje and tu:
        a, b = tu["rango80_posicion_top_pct"]
        nota = (f'<p class="r-nota">Por puntaje es aproximado: según qué tan difícil salga el examen, quedarías entre el top {_pct(a)} '
                f'y el top {_pct(b)} (barra azul).</p>')
    return f'<figure class="pieza">{cabeza}{svgs}{nota}</figure>'


def alcance_html(r: dict) -> str:
    """Resultado de escuelas_por_posicion -> las escuelas más exigentes donde aún tienes ≥ 70 %."""
    if "error" in r or not r.get("escuelas"):
        return ""
    alto = [e for e in r["escuelas"] if e["probabilidad"] >= 0.7]
    if alto:
        filas = sorted(alto, key=lambda e: e["posicion_para_80pct"] or 100)[:6]
        titulo = "Lo más exigente a tu alcance"
        sub = f"{len(alto)} escuelas de tu grupo con 70 % o más; aquí las 6 que piden mejor posición"
    else:
        filas = r["escuelas"][:5]
        titulo = "Tus mejores opciones en tu grupo"
        sub = "Ninguna escuela llega a 70 %; estas son las de mayor probabilidad"
    li = "".join(
        f'<li><span class="a-nom">{html.escape(_nombre(e["escuela"]))}</span>'
        f'<span class="a-barra" title="{round(e["probabilidad"] * 100)} % de probabilidad"><i style="width:{e["probabilidad"] * 100:.0f}%"></i></span>'
        f'<span class="a-val">{round(e["probabilidad"] * 100):d} %</span></li>' for e in filas)
    return f'<figure class="pieza"><p class="p-tit">{titulo}</p><p class="p-sub">{sub}</p><ul class="alcance">{li}</ul></figure>'


def historial_chart(r: dict):
    """Resultado de historial_escuela -> posición del último ingresante por proceso (arriba = más exigente)."""
    if "error" in r:
        return None, None, None
    df = pd.DataFrame(r["procesos"])
    df = df[df.posicion_del_ultimo_ingresante_top_pct.notna()].copy()
    if df.empty:
        return None, None, None
    df["tipo"] = df.lleno_vacantes_por_competencia.map({True: "por competencia", False: "fijado por el piso"})
    base = alt.Chart(df).encode(
        x=alt.X("proceso:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelColor=GRIS, tickColor=LINEA, domainColor=LINEA)),
        y=alt.Y("posicion_del_ultimo_ingresante_top_pct:Q", scale=alt.Scale(reverse=True, zero=False),
                title="Último ingresante (top %)", axis=alt.Axis(labelColor=GRIS, titleColor=GRIS, gridColor="#EEECE8", domain=False, tickCount=5)),
        tooltip=[alt.Tooltip("proceso:N", title="Proceso"),
                 alt.Tooltip("posicion_del_ultimo_ingresante_top_pct:Q", title="Último ingresante, top %", format=".1f"),
                 alt.Tooltip("puntaje_minimo_ingreso:Q", title="Puntaje mínimo", format=".0f"),
                 alt.Tooltip("vacantes:Q", title="Vacantes", format=".0f"),
                 alt.Tooltip("tipo:N", title="Corte")],
    )
    linea = base.mark_line(color=GUINDA, strokeWidth=2)
    puntos = base.mark_point(size=110, filled=True, color=GUINDA, stroke="#fff", strokeWidth=2, opacity=1).encode(
        shape=alt.Shape("tipo:N", title=None, scale=alt.Scale(domain=["por competencia", "fijado por el piso"], range=["circle", "triangle-down"]),
                        legend=alt.Legend(orient="bottom", labelColor=GRIS, symbolSize=110, symbolFillColor=GUINDA, symbolStrokeColor=GUINDA, labelFontSize=13)))
    ch = alt.layer(linea, puntos).properties(height=260).configure_view(stroke=None).configure_axis(
        labelFont="Public Sans", titleFont="Public Sans", labelFontSize=12, titleFontSize=12)
    tabla = df[["proceso", "vacantes", "postulantes_por_vacante", "puntaje_minimo_ingreso",
                "posicion_del_ultimo_ingresante_top_pct", "tipo"]].rename(columns={
        "proceso": "Proceso", "vacantes": "Vacantes", "postulantes_por_vacante": "Postulantes por vacante",
        "puntaje_minimo_ingreso": "Puntaje mínimo", "posicion_del_ultimo_ingresante_top_pct": "Último ingresante (top %)", "tipo": "Corte"})
    titulo = f"{_nombre(r['escuela'])}: qué tan arriba quedó el último ingresante"
    return ch, tabla, titulo
