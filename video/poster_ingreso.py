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
        # pantalla: inicio (con desplazamiento) -> respuesta
        if t < 4.4:
            off = 300 * io((t - 2.0) / 1.4)
            im, y_off = escalada(INICIO, "i"), off
        else:
            off = 120 * io((t - 8.4) / 1.6)
            im, y_off = escalada(RESP, "r"), off
        recorte = im.crop((0, int(y_off * KM * S), int(SW * S), int((y_off * KM + SH) * S)))
        # cambio de pantalla: la de inicio se funde al fondo de la app y aparece la respuesta
        fondo_app = Image.new("RGB", recorte.size, (244, 245, 247))
        if 4.15 <= t < 4.4:
            recorte = Image.blend(recorte, fondo_app, clamp((t - 4.15) / 0.25))
        elif 4.4 <= t < 4.75:
            recorte = Image.blend(fondo_app, recorte, clamp((t - 4.4) / 0.35))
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
        # toque sobre el primer ejemplo
        if 3.5 <= t < 4.6:
            pt = clamp((t - 3.6) / 0.7)
            cx = PX0 + BIS + 190 * KM
            cy = PY0 + BIS + (EJEMPLO_Y - 300) * KM
            CIR(cx, cy, 14 + 26 * pt, (47, 121, 192), 0.35 * (1 - pt))
            CIR(cx, cy, 13, (47, 121, 192), 0.55 if t < 4.3 else 0.55 * (1 - clamp((t - 4.3) / 0.3)))

    # ===== notas junto al celular =====
    notas = [(5.2, 300, "La regla", "tu posición frente al corte\nesperado de la escuela"),
             (9.4, 700, "Alternativas reales", "lo más exigente que\naún está a tu alcance")]
    for t0, y, tit, desc in notas:
        ai, dyi = sube(t, t0, 0.7)
        T(1395, y + dyi, tit, serif(25, 450, True), TINTA, ai, anchor="ra")
        T(1395, y + 34 + dyi, desc, sans(14.5), TINTA2, ai, anchor="ra", sp=4)
        LN(1395 - 46 * ai, y + 92 + dyi, 1395, y + 92 + dyi, ORO, ai, 2.5)

    # ===== encabezado =====
    a, dy = sube(t, 0.2)
    TRK(X, 58 + dy, "DATA SCIENCE  ·  ADMISIÓN SAN MARCOS  ·  AGENTE DE IA", sans(14, 600), ORO, a, 2.6)
    a, dy = sube(t, 0.35)
    RICO(X, 150 + dy, [("Tu puntaje no dice cuánto te falta;", serif(54, 400), CREMA)], a)
    a, dy = sube(t, 0.45)
    RICO(X, 212 + dy, [("tu posición, sí.", serif(54, 400, True), ORO)], a)
    a, dy = sube(t, 0.6)
    T(X, 236 + dy, "Un agente de IA que estima tu probabilidad de ingresar a San Marcos 2027-II\ncon un modelo entrenado en los resultados de 9 exámenes.",
      sans(18), GRIS, a, sp=4)
    a, _ = sube(t, 0.8)
    LN(X, 304, X + (XR - X) * a, 304, LINEA, 1)

    # ===== 01 · target =====
    a, dy = sube(t, 1.5)
    rotulo(X, 324 + dy, "01  ·  EL TARGET", a)
    RC(X, 352 + dy, 540, 398 + dy, CAJA, a, 6, LINEA)
    RC(X, 352 + dy, X + 4, 398 + dy, ORO, a)
    T(X + 20, 375 + dy, "y = log(1 − percentil del corte)", mono(17, True), CREMA, a, anchor="lm")
    puntos = [("Por posición: ", "la dificultad mueve ±94 pts."),
              ("Sin censura: ", "fuera los cortes fijados por el piso."),
              ("Modela el cambio: ", "frente al proceso anterior.")]
    for i, (b, r_) in enumerate(puntos):
        ai, dyi = sube(t, 1.7 + 0.12 * i, 0.6)
        y = 422 + 40 * i + dyi
        CIR(X + 4, y + 10, 3.2, ORO, ai)
        T(X + 18, y, b, sans(15, 600), CREMA, ai)
        T(X + 18 + TW(b, sans(15, 600)), y, r_, sans(15), GRIS, ai)

    # ===== 02 · lo que se hizo =====
    X2 = 590
    a, dy = sube(t, 2.1)
    rotulo(X2, 324 + dy, "02  ·  LO QUE SE HIZO", a)
    N, U = serif(29, 450), sans(16, 500)
    pasos = [([("201 517", N, CREMA), (" postulantes", U, GRIS)], "Scraping: ", "9 exámenes, 2023-II a 2027-I"),
             ([("570", N, CREMA), (" cortes", U, GRIS)], "Escuela × proceso: ", "sin nombres, solo agregados"),
             ([("13", N, CREMA), (" modelos comparados", U, GRIS)], "Reglas, regresión, ", "RF, XGBoost, LightGBM…"),
             ([("5", N, CREMA), (" exámenes de prueba", U, GRIS)], "Validación en el tiempo: ", "nunca ve el futuro")]
    for i, (num, tit, desc) in enumerate(pasos):
        ai, dyi = sube(t, 2.3 + 0.15 * i, 0.7)
        y = 350 + 54 * i + dyi
        RICO(X2, y + 26, num, ai)
        T(X2, y + 33, tit, sans(14, 600), CREMA, ai)
        T(X2 + TW(tit, sans(14, 600)), y + 33, desc, sans(14), GRIS, ai)

    a, _ = sube(t, 3.0)
    LN(X, 572, X + (XR - X) * a, 572, LINEA, 1)

    # ===== 03 · comparación =====
    a, dy = sube(t, 3.1)
    rotulo(X, 592 + dy, "03  ·  COMPARACIÓN", a)
    T(X, 613 + dy, "error al predecir el corte (RMSE, escala log) en 347 cortes\nfuera de muestra · menor es mejor", sans(13), GRIS2, a, sp=2)
    for i, (nom, v) in enumerate(BRIER):
        t0 = 3.25 + 0.08 * i
        ai, _ = sube(t, t0, 0.6)
        y = 664 + 42 * i
        gana = nom == GANA
        T(X, y + 11, nom, sans(14, 600 if gana else 400), CREMA if gana else GRIS, ai, anchor="lm")
        largo = 180 * v / 0.58 * suave((t - t0) / 0.9)
        RC(X + 172, y + 1, X + 172 + max(largo, 5), y + 21, ORO if gana else BARRA, ai, 3)
        T(X + 172 + largo + 9, y + 11, coma(v, 3), mono(13, gana), ORO if gana else GRIS, ai, anchor="lm")

    # ===== 04 · cuánto hay que quedar =====
    a, dy = sube(t, 3.7)
    rotulo(X2, 592 + dy, "04  ·  PARA 80 % DE PROBABILIDAD", a)
    tiles = [("MEDICINA", "1,5 %", "1341 – 1444 pts", True), ("ING. DE SISTEMAS", "2,6 %", "1131 – 1346 pts", False),
             ("DERECHO", "3,4 %", "1149 – 1342 pts", False), ("PSICOLOGÍA", "6,8 %", "994 – 1143 pts", False)]
    for i, (lab, val, desc, dest) in enumerate(tiles):
        ai, dyi = sube(t, 3.85 + 0.12 * i, 0.7)
        x = X2 + 228 * (i % 2)
        y = 620 + 116 * (i // 2) + dyi
        RC(x, y, x + 214, y + 104, CAJA, ai, 8, LINEA)
        TRK(x + 16, y + 12, lab, sans(12, 600), GRIS, ai, 2)
        RICO(x + 14, y + 72, [("top ", sans(15, 500), GRIS), (val, serif(42, 450), ORO if dest else CREMA)], ai)
        T(x + 16, y + 80, desc, sans(12.5), GRIS, ai)

    a, _ = sube(t, 4.5)
    LN(X, 870, X + (XR - X) * a, 870, LINEA, 1)

    # ===== hallazgos =====
    hall = [([("−33 %", serif(40, 420), ORO)], "error al predecir el corte (RMSE)\nfrente a repetir el último"),
            ([("±94", serif(40, 420), CREMA), (" pts", sans(18, 500), GRIS)], "lo que la dificultad del examen\nmueve a todo un área"),
            ([("2", serif(40, 420), ORO), (" variables", sans(18, 500), GRIS)], "vacantes y rebote: le ganaron\na los modelos de ML")]
    for i, (num, desc) in enumerate(hall):
        ai, dyi = sube(t, 4.6 + 0.2 * i, 0.8)
        x = X + 320 * i
        RICO(x, 928 + dyi, num, ai)
        T(x, 940 + dyi, desc, sans(14), GRIS, ai, sp=3)

    a, _ = sube(t, 5.4)
    T(X, 1046, "Datos públicos: resultados de admisión UNMSM 2023-II a 2027-I (solo agregados)  ·  Python · scikit-learn · Claude",
      sans(12), GRIS2, a)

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
