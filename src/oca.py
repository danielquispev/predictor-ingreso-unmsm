"""Scraping de los resultados del examen de admisión de la UNMSM (OCA).

Fuentes:
- Web de la OCA: solo mantiene publicado el último proceso (https://admision.unmsm.edu.pe/WebsiteAAAAN/).
- Internet Archive (Wayback Machine): copias de los procesos anteriores.

Cada página de escuela trae a TODOS los postulantes de esa escuela (con y sin vacante), con su
puntaje, su mérito y la observación ("ALCANZÓ VACANTE", "AUSENTE", ...).

Privacidad: los nombres nunca se extraen. Solo se guardan el código de postulante, la escuela,
el puntaje, el mérito y la observación. El HTML crudo (que sí trae nombres) se queda en
datos/crudo y no se publica.
"""
from __future__ import annotations

import base64
import gzip
import html as htmlmod
import re
import time
from pathlib import Path

import requests

BASE = "https://admision.unmsm.edu.pe"
WAYBACK = "https://web.archive.org/web/{ts}id_/{url}"
CDX = "https://web.archive.org/cdx/search/cdx"
UA = {"User-Agent": "Mozilla/5.0 (proyecto academico de estadistica)"}

RAIZ = Path(__file__).resolve().parents[1]
CRUDO = RAIZ / "datos" / "crudo"


# ---------------------------------------------------------------- descarga
def _get(url: str, intentos: int = 5, pausa: float = 10.0) -> bytes:
    """GET con reintentos. El Wayback limita la tasa (503 o conexión rechazada): ante eso
    se espera cada vez más (10 s, 20 s, 30 s, ...)."""
    for i in range(intentos):
        try:
            r = requests.get(url, headers=UA, timeout=90)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                raise FileNotFoundError(url)
        except requests.RequestException:
            pass
        time.sleep(pausa * (i + 1))
    raise RuntimeError(f"No se pudo descargar {url}")


def _texto(b: bytes) -> str:
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            continue
    return b.decode("utf-8", "replace")


def cdx_lista(refrescar: bool = False) -> list[tuple[str, str, str]]:
    """Todas las URL archivadas bajo admision.unmsm.edu.pe/Website* (url, timestamp, status)."""
    f = CRUDO / "cdx.txt"
    if refrescar or not f.exists():
        params = {
            "url": "admision.unmsm.edu.pe/Website",
            "matchType": "prefix",
            "fl": "original,timestamp,statuscode",
            "collapse": "urlkey",
            "limit": "50000",
        }
        r = requests.get(CDX, params=params, headers=UA, timeout=300)
        r.raise_for_status()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(r.text, encoding="utf-8")
    filas = []
    for linea in f.read_text(encoding="utf-8").splitlines():
        p = linea.split()
        if len(p) == 3:
            filas.append(tuple(p))
    return filas


def ruta_relativa(url: str) -> str:
    return re.sub(r"https?://(www\.)?admision\.unmsm\.edu\.pe(:80)?/", "", url)


def descargar(url: str, ts: str | None = None) -> str:
    """Descarga (con caché en disco) una página de la OCA; si ts se da, desde el Wayback."""
    rel = ruta_relativa(url)
    destino = CRUDO / ("wayback" if ts else "oca") / rel
    if destino.exists():
        return _texto(destino.read_bytes())
    b = _get(WAYBACK.format(ts=ts, url=url) if ts else url)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(b)
    time.sleep(2.0 if ts else 0.5)
    return _texto(b)


# ---------------------------------------------------------------- parseo
def _limpiar(s: str) -> str:
    s = re.sub(r"<[^>]+>", " ", s)
    s = htmlmod.unescape(s).replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip()


def _b64(s: str) -> str:
    try:
        return base64.b64decode(s).decode("utf-8")
    except Exception:  # noqa: BLE001
        return ""


def titulo(html: str) -> str:
    m = re.search(r"<title>(.*?)</title>", html, flags=re.S | re.I)
    return _limpiar(m.group(1)) if m else ""


def parsear_resultados(html: str) -> list[dict]:
    """Filas de una página de resultados de una escuela. No extrae nombres.

    Formato nuevo (2026-I en adelante): <td data-score> y nombres en base64.
    Formato antiguo (hasta 2025-II): 7 columnas de texto plano.
    """
    filas = []
    cuerpo = html.split("<tbody", 1)[-1]
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", cuerpo, flags=re.S | re.I):
        tds = re.findall(r"<td([^>]*)>(.*?)</td>", tr, flags=re.S | re.I)
        if len(tds) < 5:
            continue
        codigo = _limpiar(tds[0][1])
        if not re.fullmatch(r"\d{4,8}", codigo):
            continue
        attrs = " ".join(a for a, _ in tds)
        if "data-score" in attrs:  # formato nuevo
            m_e = re.search(r'data-auth="([^"]*)"', tds[2][1])
            escuela = _b64(m_e.group(1)) if m_e else _limpiar(tds[2][1])
            m_p = re.search(r'data-score="([^"]*)"', tds[3][0])
            m_m = re.search(r'data-merit="([^"]*)"', tds[4][0])
            puntaje, merito = (m_p.group(1) if m_p else ""), (m_m.group(1) if m_m else "")
            obs = _limpiar(tds[5][1]) if len(tds) > 5 else ""
            detalle = ""
        else:  # formato antiguo: codigo, nombre, escuela, puntaje, merito, obs, detalle
            escuela = _limpiar(tds[2][1])
            puntaje = _limpiar(tds[3][1])
            merito = _limpiar(tds[4][1])
            obs = _limpiar(tds[5][1]) if len(tds) > 5 else ""
            detalle = _limpiar(tds[6][1]) if len(tds) > 6 else ""
        filas.append(
            {
                "codigo": codigo,
                "escuela": escuela.strip().upper(),
                "puntaje": float(puntaje) if re.fullmatch(r"-?\d+(\.\d+)?", puntaje or "") else None,
                "merito": int(merito) if (merito or "").isdigit() else None,
                "observacion": obs.upper(),
                "detalle": detalle.upper(),
            }
        )
    return filas


def parsear_indice(html: str) -> list[tuple[str, str]]:
    """(código de escuela, nombre) desde la página índice de una modalidad."""
    out = []
    for href, txt in re.findall(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html, flags=re.S | re.I):
        m = re.match(r"(?:\./)?(?:[A-Z]/)?(\d{3,4})/(?:\d+|results)\.html", href)
        if m:
            out.append((m.group(1), _limpiar(txt).upper()))
    return out
