"""Cliente falso SOLO para revisar el diseño sin gastar la API (ASESOR_PRUEBA=1 streamlit run agente/app.py).
Llama a las herramientas reales con los datos de la pregunta; el texto de la respuesta es un marcador, no del asesor."""
import re
from types import SimpleNamespace as N

import herramientas as H

MARCADOR = "_(Modo de prueba del diseño: aquí va la respuesta del asesor. Las piezas de abajo son cálculos reales del modelo.)_"


class ClientePrueba:
    def __init__(self):
        self.beta = N(messages=N(create=self.create))

    def create(self, **kw):
        ult = kw["messages"][-1]["content"]
        if isinstance(ult, list):  # ya se devolvieron resultados de herramientas
            return N(stop_reason="end_turn", content=[N(type="text", text=MARCADOR)])
        q = ult
        cod = re.search(r"código (\d{3})", q)
        pts = re.search(r"(\d{3,4}) puntos|Saqué (\d{3,4})", q)
        top = re.search(r"top (\d+(?:[.,]\d+)?)", q)
        esc = cod.group(1) if cod else ("201" if "Sistemas" in q else "011" if "Medicina" in q else "181" if "Psicolog" in q else "201")
        args = {"escuela": esc}
        if pts:
            args["puntaje"] = float(pts.group(1) or pts.group(2))
        elif top:
            args["posicion_top"] = float(top.group(1).replace(",", "."))
        llamadas = [N(type="tool_use", id="p1", name="probabilidad_ingreso", input=args)]
        g = H.probabilidad_ingreso(esc).get("grupo_examen", "C")
        if "puntaje" in args or "posicion_top" in args:
            llamadas.append(N(type="tool_use", id="p2", name="escuelas_por_posicion", input={"grupo_examen": g, **{k: v for k, v in args.items() if k != "escuela"}}))
        if "cambiado" in q or "historial" in q:
            llamadas = [N(type="tool_use", id="p3", name="historial_escuela", input={"escuela": esc})]
        return N(stop_reason="tool_use", content=llamadas)
