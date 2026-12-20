"""Carpetas de procesos antiguos que la OCA todavía mantiene publicadas (verificado el 19-dic-2026).
Se descargan completas desde la OCA, que es rápida y trae todas las escuelas del índice."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import oca

VIVAS = {"WebsiteExa_20232": "A.html", "WebsiteExa_25_26_01": "A.html", "Website20261_111025": "A/A.html"}
for carpeta, idx in VIVAS.items():
    html = oca.descargar(f"{oca.BASE}/{carpeta}/{idx}")
    esc = oca.parsear_indice(html)
    pref = "A/" if idx == "A.html" else "A/"
    n = 0
    for href in __import__("re").findall(r'href="([^"]+)"', html):
        m = __import__("re").match(r"(?:\./)?(?:A/)?(\d{3,4})/(\d+|results)\.html", href)
        if m:
            try:
                oca.descargar(f"{oca.BASE}/{carpeta}/A/{m.group(1)}/{m.group(2)}.html"); n += 1
            except Exception as e:
                print("fallo", carpeta, href, e)
    print(carpeta, "escuelas en el índice:", len(esc), "| páginas descargadas:", n, flush=True)
