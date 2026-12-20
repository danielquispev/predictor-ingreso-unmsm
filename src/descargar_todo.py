"""Descarga las páginas de resultados de la modalidad A (EBR/EBA, examen general).

1. Proceso vigente (2027-I) desde la web de la OCA.
2. Procesos anteriores desde el Internet Archive (Wayback Machine), del más reciente al más
   antiguo. Se omiten 2025-I y 2025-II, que ya están completos en los Excel propios (datos/crudo/github).

El Archive limita la tasa (responde 503 o tarda 15-30 s), así que esto puede tomar horas.
Es reanudable: lo ya descargado queda en caché y no se vuelve a pedir.
"""
import re, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import oca

ORDEN = ["Website20262",  # 2026-I quedó completo con la OCA + Website20261 + _0405
         "Website20242", "Website20241"]  # 2023-II y 2026-I (11-oct) siguen vivos en la OCA: src/descargar_oca_vivas.py
pat = re.compile(r"^(" + "|".join(ORDEN) + r")/(A\.html|A/A\.html|A/\d{3,4}/(\d+|results)\.html)$")

fallos = []
idx = oca.descargar(f"{oca.BASE}/Website20271/A/A.html")
for cod, nom in oca.parsear_indice(idx):
    try:
        oca.descargar(f"{oca.BASE}/Website20271/A/{cod}/results.html")
    except Exception as e:
        fallos.append((cod, str(e)))
print("2027-I listo", flush=True)

objetivos = {}
for url, ts, st in oca.cdx_lista():
    m = pat.match(oca.ruta_relativa(url))
    if st == "200" and m:
        objetivos[oca.ruta_relativa(url)] = (url, ts, ORDEN.index(m.group(1)))
lista = sorted(objetivos.items(), key=lambda kv: (kv[1][2], not kv[0].endswith("A.html"), kv[0]))
faltan = [x for x in lista if not (oca.CRUDO / "wayback" / x[0]).exists()]
print("archivadas:", len(lista), "faltan:", len(faltan), flush=True)
for i, (rel, (url, ts, _)) in enumerate(faltan):
    try:
        oca.descargar(url, ts)
    except Exception as e:
        fallos.append((rel, str(e)))
    if i % 20 == 0:
        print(i, rel, flush=True)
print("fallos:", len(fallos)); print(json.dumps(fallos, ensure_ascii=False, indent=1))
