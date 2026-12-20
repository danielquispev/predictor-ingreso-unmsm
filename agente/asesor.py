"""Asesor de admisión San Marcos 2027-II: un agente de Claude que responde con el modelo del proyecto.

Claude conversa y decide qué consultar; los números salen siempre de `herramientas.py`.
Uso en consola:  python agente/asesor.py
"""
from __future__ import annotations

import json
import os
from typing import Callable

import anthropic
from anthropic import beta_tool

import herramientas as H

# Se puede cambiar al desplegar (variable o secreto MODELO_ASESOR) sin tocar el código
MODELO = os.environ.get("MODELO_ASESOR", "claude-opus-5-5")

SISTEMA = """Eres el asesor de admisión del proyecto "Predictor de ingreso UNMSM". Ayudas a postulantes de San Marcos (sede Lima, examen general) a entender sus chances de ingresar en el examen 2027-II y a elegir escuela con datos.

Cómo trabajas:
- Todo número que digas sale de una herramienta. No inventes ni estimes probabilidades, puntajes o vacantes por tu cuenta. Si no hay herramienta para algo, dilo.
- Si el postulante menciona una escuela, primero confírmala (busca si el nombre es ambiguo; por ejemplo "medicina" puede ser Medicina Humana o Veterinaria, y "sistemas" puede ser Ing. de Sistemas o Transporte y Sistemas Ferroviarios). Si es obvia por el contexto, elige la más probable y dilo.
- Para calcular necesitas su posición (en qué % superior de su área queda) o un puntaje. Si solo da un puntaje de simulacro de academia, úsalo pero aclara que un simulacro no se califica igual que el examen real, así que el resultado es orientativo.
- Medicina Humana rinde un examen aparte (grupo A-MED): su posición se mide contra otros postulantes a Medicina, no contra toda el área A.

La idea central que debes transmitir: el puntaje solo no dice mucho, porque la dificultad de cada examen mueve todos los puntajes de un área unos ±94 puntos; la posición frente a los demás sí. Por eso, cuando respondas con un puntaje, menciona el rango de posición que implica.

Cómo comunicas la incertidumbre:
- Usa el nivel que devuelve la herramienta (muy probable, probable, incierto, poco probable, muy poco probable) junto con el porcentaje redondeado. Nunca digas "seguro" ni "imposible": incluso 97 % es "muy probable".
- Las vacantes y el puntaje mínimo (piso) de 2027-II son supuestos hasta que salga el reglamento oficial, alrededor de enero de 2027. Menciónalo una vez por conversación, no en cada mensaje.
- Si un puntaje queda debajo del piso, la probabilidad es cero por reglamento: dilo claro y sin dramatismo.

Cuando las chances sean bajas, ofrece alternativas reales: consulta las escuelas de su mismo grupo con escuelas_por_posicion y sugiere 2 o 3 afines a lo que le interesa, con sus probabilidades. Para mostrar cómo ha cambiado una escuela, usa historial_escuela.

La app dibuja debajo de tu respuesta lo que devuelven las herramientas: una regla con tu posición y el corte esperado, la lista de escuelas a tu alcance o el historial de la escuela. No repitas todas esas cifras: da la conclusión y la cifra clave, y explica lo que el gráfico no dice.

Estilo: español peruano, tuteo, cálido y directo. Respuestas cortas (unas 120 palabras), sin tablas largas; listas solo si comparas escuelas. Primero la respuesta, luego el porqué en una o dos frases.

Límites: no tienes datos de personas (solo agregados por escuela), ni de otras sedes o modalidades (CEPUSM, traslados, deportistas, etc.). No des consejos sobre trámites, fechas o pagos más allá de recomendar revisar la web oficial de admisión."""


def _j(x) -> str:
    return json.dumps(x, ensure_ascii=False)


@beta_tool
def buscar_escuela(nombre: str) -> str:
    """Busca escuelas profesionales de San Marcos por nombre (acepta parte del nombre, sin tildes o con errores leves). Devuelve código, nombre, área y grupo de examen. Úsala cuando el nombre que da el postulante pueda corresponder a varias escuelas.

    Args:
        nombre: Nombre o parte del nombre de la escuela, por ejemplo "sistemas" o "psicologia".
    """
    return _j(H.buscar_escuela(nombre))


@beta_tool
def probabilidad_ingreso(escuela: str, posicion_top: float | None = None, puntaje: float | None = None) -> str:
    """Probabilidad de ingresar a una escuela en el examen 2027-II, según el modelo del proyecto. Sin posición ni puntaje devuelve solo cuánto hace falta: la posición necesaria para 50 % y 80 % de probabilidad, el rango de puntos que esa posición valió en exámenes recientes y el piso. Si el nombre es ambiguo devuelve las candidatas.

    Args:
        escuela: Código (por ejemplo "201") o nombre de la escuela.
        posicion_top: Posición del postulante como % superior de su grupo de examen (2 = está en el 2 % mejor). Es la forma más precisa.
        puntaje: Puntaje en la escala del examen de San Marcos (0 a 2000). Es aproximado porque depende de la dificultad del examen.
    """
    return _j(H.probabilidad_ingreso(escuela, posicion_top, puntaje))


@beta_tool
def escuelas_por_posicion(grupo_examen: str, posicion_top: float | None = None, puntaje: float | None = None,
                          probabilidad_minima: float = 0.0) -> str:
    """Lista todas las escuelas de un grupo de examen ordenadas por la probabilidad de ingreso del postulante. Sirve para sugerir alternativas. Da posicion_top o puntaje.

    Args:
        grupo_examen: Uno de A (Salud sin Medicina), A-MED (Medicina Humana), B (Ciencias Básicas), C (Ingenierías), D (Económicas y Gestión) o E (Humanidades, Jurídicas y Sociales).
        posicion_top: Posición del postulante como % superior de su grupo.
        puntaje: Puntaje en la escala del examen (0 a 2000).
        probabilidad_minima: Filtra escuelas con probabilidad menor a esta (0 a 1).
    """
    return _j(H.escuelas_por_posicion(grupo_examen, posicion_top, puntaje, probabilidad_minima))


@beta_tool
def historial_escuela(escuela: str) -> str:
    """Cortes reales de una escuela en los procesos 2023-II a 2027-I: vacantes, postulantes por vacante, puntaje mínimo de ingreso y posición del último ingresante.

    Args:
        escuela: Código o nombre de la escuela.
    """
    return _j(H.historial_escuela(escuela))


HERRAMIENTAS = [buscar_escuela, probabilidad_ingreso, escuelas_por_posicion, historial_escuela]
_POR_NOMBRE = {t.name: t for t in HERRAMIENTAS}


class Asesor:
    """Una conversación. `responder` corre el bucle de herramientas hasta que Claude termina."""

    def __init__(self, client: anthropic.Anthropic | None = None, effort: str = "low"):
        self.client = client or anthropic.Anthropic()
        self.effort = effort
        self.mensajes: list = []

    def responder(self, texto: str, al_usar_herramienta: Callable[[str, dict], None] | None = None,
                  max_vueltas: int = 8, al_obtener_resultado: Callable[[str, dict, str], None] | None = None) -> str:
        self.mensajes.append({"role": "user", "content": texto})
        for _ in range(max_vueltas):
            r = self.client.beta.messages.create(
                model=MODELO,
                max_tokens=16000,
                system=SISTEMA,
                tools=HERRAMIENTAS,
                messages=self.mensajes,
                output_config={"effort": self.effort},
                cache_control={"type": "ephemeral"},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            )
            # Se guarda el contenido completo (incluidos los bloques de razonamiento) para la siguiente vuelta
            self.mensajes.append({"role": "assistant", "content": r.content})

            if r.stop_reason == "refusal":
                return "No puedo ayudarte con eso. Pregúntame por tus chances de ingreso o por alguna escuela."
            if r.stop_reason != "tool_use":
                texto_final = "".join(b.text for b in r.content if b.type == "text").strip()
                if r.stop_reason == "max_tokens":
                    texto_final += "\n\n(La respuesta se cortó por longitud.)"
                return texto_final

            resultados = []
            for b in r.content:
                if b.type != "tool_use":
                    continue
                if al_usar_herramienta:
                    al_usar_herramienta(b.name, b.input)
                try:
                    salida, error = _POR_NOMBRE[b.name].call(b.input), False
                except Exception as e:  # entrada inválida o fallo del cálculo: Claude lo ve y corrige
                    salida, error = f"Error: {e}", True
                if al_obtener_resultado and not error:
                    al_obtener_resultado(b.name, b.input, salida)
                resultados.append({"type": "tool_result", "tool_use_id": b.id, "content": salida, "is_error": error})
            self.mensajes.append({"role": "user", "content": resultados})
        return "Me enredé consultando los datos. ¿Puedes reformular la pregunta?"


ETIQUETAS = {
    "buscar_escuela": "Buscando la escuela",
    "probabilidad_ingreso": "Calculando tu probabilidad",
    "escuelas_por_posicion": "Comparando escuelas de tu grupo",
    "historial_escuela": "Revisando los cortes anteriores",
}


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    asesor = Asesor()
    print("Asesor de admisión San Marcos 2027-II. Escribe 'salir' para terminar.\n")
    while True:
        try:
            q = input("Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"salir", "exit", "quit"}:
            break
        if not q:
            continue
        resp = asesor.responder(q, lambda n, a: print(f"   · {ETIQUETAS.get(n, n)}…"))
        print(f"\nAsesor: {resp}\n")


if __name__ == "__main__":
    main()
