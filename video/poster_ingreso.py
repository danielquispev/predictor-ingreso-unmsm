"""Póster dinámico (1920x1080, 15 s) para LinkedIn: predictor de ingreso UNMSM + agente de IA.
Mismo estilo que el póster de minería (Newsreader + IBM Plex, acento dorado, panel en diagonal).
A la derecha, un celular con capturas reales de la app (modo móvil): la pantalla de inicio, el toque en una pregunta
de ejemplo y la respuesta con las piezas que dibuja la app (regla y escuelas a tu alcance), calculadas por el modelo.

Uso:
    python video/poster_ingreso.py               -> video/poster_ingreso.mp4 + video/poster_ingreso.png
    python video/poster_ingreso.py --preview 3 9 -> fotogramas sueltos en video/_prev_*.png
"""
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT = Path(__file__).resolve().parent
RAIZ = OUT.parent
FUENTES = OUT / "fuentes"


W, H, S = 1920, 1080, 2
FPS = 30
FIN = 15.0

FONDO_A, FONDO_B = (34, 27, 22), (15, 12, 10)
CREMA = (244, 238, 228)
GRIS = (176, 166, 154)
GRIS2 = (122, 113, 104)
LINEA = (66, 57, 49)
CAJA = (40, 33, 28)
BARRA = (92, 80, 69)
ORO = (222, 166, 38)
TINTA = (38, 30, 25)
TINTA2 = (84, 74, 66)
PANEL_A, PANEL_B = (236, 228, 214), (222, 212, 196)
UI_TXT = (49, 51, 63)        # texto de Streamlit
UI_GRIS = (128, 132, 149)
UI_BORDE = (226, 228, 233)

# ---------- tipografías ----------
_cache = {}
def serif(t, w=420, it=False):
    k = ("s", t, w, it)
    if k not in _cache:
        f = ImageFont.truetype(str(FUENTES / ("Newsreader-Italic[opsz,wght].ttf" if it else "Newsreader[opsz,wght].ttf")), int(t * S))
        f.set_variation_by_axes([w, min(max(t, 6), 72)])
        _cache[k] = f
    return _cache[k]

def sans(t, w=400):
    k = ("p", t, w)
    if k not in _cache:
        f = ImageFont.truetype(str(FUENTES / "IBMPlexSans[wdth,wght].ttf"), int(t * S))
        f.set_variation_by_axes([w, 100])
        _cache[k] = f
    return _cache[k]

def mono(t, med=False):
    k = ("m", t, med)
    if k not in _cache:
        _cache[k] = ImageFont.truetype(str(FUENTES / ("IBMPlexMono-Medium.ttf" if med else "IBMPlexMono-Regular.ttf")), int(t * S))
    return _cache[k]

# ---------- easing y dibujo ----------
def clamp(x):
    return min(max(x, 0.0), 1.0)

def suave(x):
    return 1 - (1 - clamp(x)) ** 4

def io(x):
    x = clamp(x)
    return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2

def sube(t, t0, dur=0.8):
    p = suave((t - t0) / dur)
    return p, 18 * (1 - p)

D = None
def col(c, a=1.0):
    return (*c, int(255 * clamp(a)))

IMG = None
def T(x, y, s, f, c, a=1.0, anchor="la", sp=0):
    """Texto con opacidad: Pillow 12 ignora el alfa del relleno en el texto, así que se dibuja como máscara."""
    a = clamp(a)
    if a <= 0.003:
        return
    pos, sp = (x * S, y * S), int(sp * S)
    if a >= 0.997:
        D.multiline_text(pos, s, font=f, fill=c, anchor=anchor, spacing=sp)
        return
    x0, y0, x1, y1 = [int(v) for v in D.multiline_textbbox(pos, s, font=f, anchor=anchor, spacing=sp)]
    x0, y0 = x0 - 2, y0 - 2
    m = Image.new("L", (x1 - x0 + 4, y1 - y0 + 4), 0)
    ImageDraw.Draw(m).multiline_text((pos[0] - x0, pos[1] - y0), s, font=f, fill=int(255 * a), anchor=anchor, spacing=sp)
    IMG.paste(Image.new("RGB", m.size, c), (x0, y0), m)

def TW(s, f):
    return D.textlength(s, font=f) / S

def TRK(x, y, s, f, c, a=1.0, track=2.4):
    for ch in s:
        T(x, y, ch, f, c, a)
        x += TW(ch, f) + track
    return x

def RICO(x, y, segs, a=1.0):
    for s, f, c in segs:
        T(x, y, s, f, c, a, anchor="ls")
        x += TW(s, f)
    return x

def LN(x0, y0, x1, y1, c, a=1.0, w=1.0):
    D.line([(x0 * S, y0 * S), (x1 * S, y1 * S)], fill=col(c, a), width=max(1, int(w * S)))

def RC(x0, y0, x1, y1, c=None, a=1.0, r=0, borde=None, bw=1.0):
    D.rounded_rectangle([x0 * S, y0 * S, x1 * S, y1 * S], radius=int(r * S), fill=col(c, a) if c else None,
                        outline=col(borde, a) if borde else None, width=max(1, int(bw * S)) if borde else 0)

def CIR(cx, cy, r, c=None, a=1.0, borde=None, bw=1.0):
    D.ellipse([(cx - r) * S, (cy - r) * S, (cx + r) * S, (cy + r) * S], fill=col(c, a) if c else None,
              outline=col(borde, a) if borde else None, width=max(1, int(bw * S)) if borde else 0)

def coma(v, d=1):
    return f"{v:.{d}f}".replace(".", ",")

def miles(n):
    return f"{n:,.0f}".replace(",", " ")

# ---------- fondo, panel y captura ----------
def degradado(a, b, sx=0.5, sy=0.5):
    yy, xx = np.mgrid[0:H * S, 0:W * S].astype(np.float32)
    g = np.clip(xx / (W * S) * sx + yy / (H * S) * sy, 0, 1)[..., None]
    arr = np.array(a, np.float32) * (1 - g) + np.array(b, np.float32) * g
    return Image.fromarray(arr.astype(np.uint8), "RGB")

FONDO = degradado(FONDO_A, FONDO_B)
PANEL = degradado(PANEL_A, PANEL_B, 0.2, 0.8)

DX_TOP, DX_BOT = 1240, 1060
def diag_x(y, off=0.0):
    return DX_TOP - (DX_TOP - DX_BOT) * y / H + off

# Celular con capturas reales de la app (390 px de ancho, modo móvil)
PX0, PY0, PW, PH = 1428, 112, 420, 936      # marco
BIS = 13                                     # bisel
SW, SH = PW - 2 * BIS, PH - 2 * BIS          # pantalla
KM = SW / 390
INICIO = Image.open(OUT / "movil_inicio.png").convert("RGB")
RESP = Image.open(OUT / "movil_respuesta.png").convert("RGB")
# Página web del asesor a 375 px CSS (captura a 2x)
_web = Image.open(OUT / "movil_web.png").convert("RGB")
_pad = Image.new("RGB", (_web.width, _web.width * 48 // 375), (107, 30, 46))  # franja guinda bajo la barra de estado
_tmp = Image.new("RGB", (_web.width, _web.height + _pad.height)); _tmp.paste(_pad, (0, 0)); _tmp.paste(_web, (0, _pad.height)); _web = _tmp
WEB_CSS = _web.width / 2
WEB_S = _web.resize((int(SW * S), int(_web.height * SW * S / _web.width)), Image.LANCZOS)
_esc = Image.open(OUT / "escudo" / "escudo.png").convert("RGBA")
# Marca de agua: el dibujo del escudo (sus trazos, no la silueta) en dorado tenue, cruzando la diagonal
_h = 860 * S
_sello = _esc.resize((round(_esc.width * _h / _esc.height), _h), Image.LANCZOS)
_tinta = np.asarray(_sello.convert("L"), np.float32)
_alfa = np.asarray(_sello.getchannel("A"), np.float32) / 255
_m = _alfa * (8 + 0.24 * (255 - _tinta))          # trazos oscuros = más marca
MARCA = Image.new("L", (W * S, H * S), 0)
MARCA.paste(Image.fromarray(np.clip(_m, 0, 255).astype(np.uint8), "L"), (905 * S, 120 * S))
_esc = {}
def escalada(im, clave):
    if clave not in _esc:
        _esc[clave] = im.resize((int(SW * S), int(im.height * KM * S)), Image.LANCZOS)
    return _esc[clave]
EJEMPLO_Y = 588 + 37                          # centro del primer ejemplo en la captura de inicio

# ---------- contenido (cifras de los notebooks 01, 04 y 05) ----------
BRIER = [("Repetir el último corte", 0.563), ("XGBoost", 0.470), ("LightGBM", 0.468),
         ("Random Forest", 0.463), ("Regresión reducida", 0.378)]
GANA = "Regresión reducida"


def rotulo(x, y, s, a):
    TRK(x, y, s, sans(13, 600), ORO, a, 2.4)

def avatar(x, y, c, a, r=8):
    RC(x, y, x + 26, y + 26, c, a, r * 0.6)
    CIR(x + 13, y + 10, 4.2, (255, 255, 255), a)
    D.pieslice([(x + 6) * S, (y + 15) * S, (x + 20) * S, (y + 29) * S], 180, 360, fill=col((255, 255, 255), a))

def fotograma(t):
    global D, IMG
    img = FONDO.copy()
    IMG = img
    D = ImageDraw.Draw(img, "RGBA")
    X, XR = 110, 1040

    # ===== panel claro con barrido diagonal =====
    p = io((t - 0.05) / 1.2)
    if p > 0:
        off = (1 - p) * 900
        m = Image.new("L", (W * S, H * S), 0)
        ImageDraw.Draw(m).polygon([(diag_x(0, off) * S, 0), (W * S, 0), (W * S, H * S), (diag_x(H, off) * S, H * S)], fill=255)
        img.paste(PANEL, (0, 0), m)
        D.line([(diag_x(0, off) * S, 0), (diag_x(H, off) * S, H * S)], fill=col(ORO), width=5 * S)
    pm = io((t - 0.6) / 1.4)
    if pm > 0:
        img.paste(Image.new("RGB", img.size, col(ORO)), (0, 0), MARCA.point(lambda v: int(v * pm)))

    a, dy = sube(t, 0.9)
    T(1840, 46 + dy, "Daniel Quispe Villena", sans(19, 600), TINTA, a, anchor="ra")
    T(1840, 74 + dy, "Estadística · UNMSM", sans(15), TINTA2, a, anchor="ra")

    # ===== celular con la app =====
    a, dy = sube(t, 0.9, 1.1)
    if a > 0:
        dy = dy * 4
        sombra = Image.new("L", (W * S, H * S), 0)
        ImageDraw.Draw(sombra).rounded_rectangle([(PX0 + 8) * S, (PY0 + 18 + dy) * S, (PX0 + PW + 8) * S, (PY0 + PH + 22 + dy) * S],
                                                 radius=52 * S, fill=int(110 * a))
        sombra = sombra.filter(ImageFilter.GaussianBlur(22 * S))
        img.paste(Image.new("RGB", img.size, (60, 45, 35)), (0, 0), sombra)
        D = ImageDraw.Draw(img, "RGBA")
        RC(PX0, PY0 + dy, PX0 + PW, PY0 + PH + dy, (24, 22, 22), a, 54)
        # pantalla: la página del asesor recorrida de arriba abajo (ficha -> resultado -> alternativas)
        y_off = (378 * io((t - 2.0) / 1.4) + 490 * io((t - 3.7) / 1.2) + 510 * io((t - 8.4) / 1.6))
        im = WEB_S
        k = SW * S / WEB_CSS
        recorte = im.crop((0, int(y_off * k), int(SW * S), int(y_off * k + SH * S)))
        m = Image.new("L", recorte.size, 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, recorte.size[0] - 1, recorte.size[1] - 1], radius=42 * S, fill=255)
        if a < 1:
            m = m.point(lambda v: int(v * a))
        img.paste(recorte, (int((PX0 + BIS) * S), int((PY0 + BIS + dy) * S)), m)
        D = ImageDraw.Draw(img, "RGBA")
        # barra de estado del celular
        RC(PX0 + BIS + 2, PY0 + BIS + dy, PX0 + PW - BIS - 2, PY0 + BIS + 44 + dy, (244, 245, 247), a, 40)
        RC(PX0 + BIS, PY0 + BIS + 24 + dy, PX0 + PW - BIS, PY0 + BIS + 44 + dy, (244, 245, 247), a)
        T(PX0 + BIS + 40, PY0 + BIS + 21 + dy, "9:41", sans(15, 600), (24, 22, 22), a, anchor="lm")
        for i in range(4):
            RC(PX0 + PW - BIS - 70 + 6 * i, PY0 + BIS + 25 - 3 * i + dy, PX0 + PW - BIS - 66 + 6 * i, PY0 + BIS + 28 + dy, (24, 22, 22), a, 1)
        RC(PX0 + PW - BIS - 40, PY0 + BIS + 15 + dy, PX0 + PW - BIS - 16, PY0 + BIS + 28 + dy, None, a, 3, (24, 22, 22), 1.2)
        RC(PX0 + PW - BIS - 38, PY0 + BIS + 17 + dy, PX0 + PW - BIS - 22, PY0 + BIS + 26 + dy, (24, 22, 22), a, 2)
        RC(PX0 + PW / 2 - 52, PY0 + BIS + 8 + dy, PX0 + PW / 2 + 52, PY0 + BIS + 32 + dy, (24, 22, 22), a, 12)   # isla

    # ===== notas junto al celular =====
    notas = [(1.8, 236, "1 · Tu puntaje", "pasa a ser tu puesto\nen tu área"),
             (3.0, 386, "2 · El corte", "el modelo predice el\npuesto del último que entra"),
             (4.4, 536, "3 · Tu probabilidad", "qué tan probable es que\nquedes por encima: 22 %"),
             (6.6, 686, "Para 80 %", "Medicina: top 1,5 %\nSistemas: top 2,6 %\nDerecho: top 3,4 %"),
             (9.4, 866, "Alternativas", "lo más exigente\na tu alcance")]
    for t0, y, tit, desc in notas:
        ai, dyi = sube(t, t0, 0.7)
        T(1404, y + dyi, tit, serif(29, 450, True), TINTA, ai, anchor="ra")
        T(1404, y + 40 + dyi, desc, sans(18), TINTA2, ai, anchor="ra", sp=5)
        yl = y + 40 + 24 * (desc.count("\n") + 1) + 14 + dyi
        LN(1404 - 44 * ai, yl, 1404, yl, ORO, ai, 3)

    # ===== encabezado =====
    a, dy = sube(t, 0.2)
    TRK(X, 62 + dy, "DATA SCIENCE  ·  ADMISIÓN SAN MARCOS", sans(17, 600), ORO, a, 2.6)
    a, dy = sube(t, 0.35)
    RICO(X, 172 + dy, [("Tu puntaje no dice cuánto", serif(68, 400), CREMA)], a)
    a, dy = sube(t, 0.45)
    RICO(X, 252 + dy, [("te falta; ", serif(68, 400), CREMA), ("tu posición, sí.", serif(68, 400, True), ORO)], a)
    a, dy = sube(t, 0.6)
    T(X, 290 + dy, "Pones tu puntaje y un agente de IA te dice tu probabilidad\nde ingresar a San Marcos 2027-II, escuela por escuela.", sans(24), GRIS, a, sp=8)

    # ===== tres cifras =====
    cifras = [("201 517", "postulantes de\n9 exámenes"), ("13", "modelos\ncomparados"), ("−33 %", "de error frente a\nrepetir el último corte")]
    for i, (n, d) in enumerate(cifras):
        ai, dyi = sube(t, 1.4 + 0.2 * i, 0.8)
        x = X + 330 * i
        RICO(x, 470 + dyi, [(n, serif(64, 420), ORO if i == 2 else CREMA)], ai)
        T(x, 486 + dyi, d, sans(20), GRIS, ai, sp=5)

    # ===== comparación (3 barras) =====
    a, dy = sube(t, 2.9)
    T(X, 592 + dy, "Error al predecir el corte de cada escuela", sans(24, 600), CREMA, a)
    T(X, 626 + dy, "RMSE en 5 exámenes que el modelo no vio · menor es mejor", sans(18), GRIS2, a)
    barras = [("Repetir el último corte", 0.563, False), ("SVR", 0.511, False), ("XGBoost", 0.470, False),
              ("LightGBM", 0.468, False), ("CatBoost", 0.466, False), ("Random Forest", 0.463, False),
              ("Elastic Net", 0.387, False), ("Regresión lineal", 0.378, True)]
    for i, (nom, v, gana) in enumerate(barras):
        t0 = 3.1 + 0.07 * i
        ai, _ = sube(t, t0, 0.6)
        y = 666 + 30 * i
        T(X, y + 11, nom, sans(19, 600 if gana else 400), CREMA if gana else GRIS, ai, anchor="lm")
        largo = 400 * v / 0.563 * suave((t - t0) / 0.9)
        RC(X + 250, y + 1, X + 250 + max(largo, 5), y + 21, ORO if gana else BARRA, ai, 3)
        T(X + 250 + largo + 12, y + 11, coma(v, 3), serif(22, 450), ORO if gana else GRIS, ai, anchor="lm")

    a, _ = sube(t, 4.4)
    RICO(X, 950, [("El modelo: ", sans(20, 600), CREMA), ("regresión lineal con 2 variables, el cambio de vacantes y el rebote del corte.", sans(20), GRIS)], a)
    a, _ = sube(t, 4.8)
    RICO(X, 988, [("Por qué la posición: ", sans(20, 600), CREMA), ("la dificultad del examen mueve ±94 puntos a toda un área.", sans(20), GRIS)], a)
    a, _ = sube(t, 5.4)
    T(X, 1040, "Datos públicos de admisión UNMSM 2023-II a 2027-I, solo agregados por escuela  ·  Python · scikit-learn · Claude",
      sans(14), GRIS2, a)

    return img.resize((W, H), Image.LANCZOS)

def render(ruta):
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-maxrate", "10M", "-bufsize", "20M",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(ruta)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for i in range(int(round(FIN * FPS))):
        proc.stdin.write(fotograma(i / FPS).tobytes())
    proc.stdin.close(); proc.wait()
    print("ok ->", ruta)

if __name__ == "__main__":
    if "--preview" in sys.argv:
        for v in sys.argv[sys.argv.index("--preview") + 1:]:
            fotograma(float(v)).save(OUT / f"_prev_{v}.png")
        print("previews")
    else:
        render(OUT / "poster_ingreso.mp4")
        fotograma(FIN - 0.1).save(OUT / "poster_ingreso.png")
