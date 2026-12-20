"""Asesor de ingreso San Marcos 2027-II.  Ejecutar:  streamlit run agente/app.py

Diseño: la ficha imita la cartilla óptica del examen (burbujas para el área, marcas de sincronización al borde);
cada respuesta del asesor trae la "regla" con tu posición frente al corte esperado de la escuela.
"""
import json
import os
import sys
import threading
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import anthropic
import streamlit as st

# En Streamlit Cloud la clave y los límites vienen de los secretos de la app (nunca del repositorio)
try:
    for k in ("ANTHROPIC_API_KEY", "MODELO_ASESOR", "MAX_PREGUNTAS", "MAX_DIARIO"):
        if k in st.secrets:
            os.environ[k] = str(st.secrets[k])
except Exception:  # sin secrets.toml en local: se usan las credenciales de la máquina
    pass

import herramientas as H
import visual as V
from asesor import ETIQUETAS, Asesor

MAX_PREGUNTAS = int(os.environ.get("MAX_PREGUNTAS", "12"))   # por conversación
MAX_DIARIO = int(os.environ.get("MAX_DIARIO", "400"))        # para toda la app: cada pregunta gasta créditos de la API

st.set_page_config(page_title="¿Te alcanza para San Marcos? · Asesor 2027-II", page_icon="✏️", layout="wide",
                   initial_sidebar_state="collapsed")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@62..125,400..800&family=Public+Sans:ital,wght@0,400;0,600;0,700;1,400&display=swap');
:root{
  --papel:#FFFFFF; --fondo:#F4F5F7; --grafito:#23232A; --gris:#62636B; --linea:#D9D6D0;
  --guinda:#6B1E2E; --guinda-dato:#9B2C45; --azul:#2F79C0; --salmon:#F2C4C0; --salmon-tinta:#C9605A;
}
html, body, [data-testid="stAppViewContainer"], .stMarkdown, p, li, label, input, textarea, button{
  font-family:'Public Sans', system-ui, sans-serif !important;
}
[data-testid="stAppViewContainer"]{background:var(--fondo);}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stMainBlockContainer"]{max-width:1180px; padding-top:2.2rem; padding-bottom:7rem;}
[data-testid="stSidebarCollapsedControl"]{display:none;}

/* ---------- cabecera ---------- */
.cab{display:flex; gap:2.5rem; justify-content:space-between; align-items:flex-end;
     border-bottom:2px solid var(--grafito); padding-bottom:1.1rem; margin-bottom:1.6rem;}
.cab h1{font-family:'Archivo',sans-serif !important; font-stretch:72%; font-weight:780; letter-spacing:-.01em;
        font-size:clamp(2.4rem,5.2vw,4.1rem); line-height:.95; color:var(--grafito); margin:0 0 .7rem; padding:0;}
.cab .baj{font-size:1.06rem !important; line-height:1.5; color:var(--gris); max-width:60ch; margin:0;}
.cab aside{font-size:.86rem !important; line-height:1.45; color:var(--gris); max-width:30ch; text-align:right;}
.cab aside b{display:block; font-family:'Archivo',sans-serif !important; font-stretch:80%; font-size:1.25rem; color:var(--guinda); font-weight:700;}
@media (max-width:760px){ .cab{flex-direction:column; align-items:flex-start;} .cab aside{text-align:left;} }

/* ---------- ficha tipo cartilla ---------- */
.st-key-ficha{background:var(--papel); border:1px solid var(--linea); border-radius:4px;
  padding:1.3rem 1.3rem 1.2rem 2.2rem; position:relative;}
.st-key-ficha::before{content:""; position:absolute; left:.75rem; top:1.2rem; bottom:1.2rem; width:9px;
  background:repeating-linear-gradient(to bottom, var(--grafito) 0 5px, transparent 5px 19px);}
.ficha-tit{font-family:'Archivo',sans-serif !important; font-stretch:78%; font-weight:750; font-size:1.65rem !important; line-height:1.1; color:var(--grafito); margin:0;}
.ficha-sub{color:var(--gris); font-size:.93rem; margin:.15rem 0 .2rem;}
.st-key-ficha label p{font-weight:700; color:var(--grafito);}
/* burbujas del área */
.st-key-area [data-testid="stButtonGroup"] > div{gap:.55rem;}
.st-key-area button{width:2.75rem; height:2.75rem; min-height:0; border-radius:50% !important; padding:0 !important;
  border:2px solid var(--salmon-tinta) !important; background:var(--papel) !important; color:var(--salmon-tinta) !important;
  font-family:'Archivo',sans-serif !important; font-weight:700; font-size:1.05rem; transition:background .15s, color .15s;}
.st-key-area button[aria-checked="true"]{
  background:var(--grafito) !important; border-color:var(--grafito) !important; color:#fff !important;}
.st-key-area button p{font-family:'Archivo',sans-serif !important; font-weight:700;}
.area-nom{color:var(--gris); font-size:.9rem; margin:-.35rem 0 .3rem;}
[data-testid="stBaseButton-primary"]{background:var(--guinda) !important; border-color:var(--guinda) !important;
  font-weight:700; border-radius:4px; padding:.65rem 1rem;}
[data-testid="stBaseButton-primary"]:hover{background:#561725 !important;}
button:focus-visible{outline:3px solid var(--azul) !important; outline-offset:2px;}
.como{font-size:.9rem; color:var(--gris); line-height:1.5;}

/* ---------- conversación ---------- */
[data-testid="stChatMessage"]{background:transparent; padding:.6rem 0;}
[data-testid="stChatMessageContent"] p{font-size:1.02rem; line-height:1.6; color:var(--grafito); max-width:68ch;}
.vacio h3{font-family:'Archivo',sans-serif !important; font-stretch:78%; font-weight:720; font-size:1.6rem; color:var(--grafito); margin:.4rem 0 .2rem; padding:0;}
.vacio p{color:var(--gris); margin:0 0 .6rem;}
.st-key-ejemplos button > div{justify-content:flex-start; width:100%;}
.st-key-ejemplos button p{text-align:left; font-size:.98rem;}
.st-key-ejemplos button{justify-content:flex-start; text-align:left; background:var(--papel); border:1px solid var(--linea);
  border-left:3px solid var(--guinda); border-radius:3px; color:var(--grafito); padding:.7rem .9rem;}
.st-key-ejemplos button:hover{border-color:var(--guinda); color:var(--guinda);}
[data-testid="stChatInput"] textarea{font-size:1rem;}
[data-testid="stBottomBlockContainer"]{max-width:1052px; padding-left:1rem; padding-right:1rem;}
[data-testid="stChatInput"]{border-radius:4px; border-color:var(--linea);}
.st-key-ficha [data-testid="stMarkdownContainer"] .ficha-sub{font-size:.93rem !important; line-height:1.45;}
.area-nom{font-size:.9rem !important;}

/* ---------- piezas visuales ---------- */
.pieza{background:var(--papel); border:1px solid var(--linea); border-radius:4px; padding:1rem 1.1rem .7rem; margin:.6rem 0 .2rem;}
.r-cabeza{display:flex; flex-wrap:wrap; align-items:baseline; gap:.25rem .8rem;}
.r-prob{font-family:'Archivo',sans-serif !important; font-stretch:70%; font-weight:780; font-size:3.1rem; line-height:1; color:var(--guinda);
  font-variant-numeric:tabular-nums;}
.r-nivel{font-family:'Archivo',sans-serif !important; font-stretch:85%; font-weight:650; font-size:1.25rem; color:var(--grafito);}
.r-sub{flex-basis:100%; color:var(--gris); font-size:.98rem;}
.regla{width:100%; height:auto; margin-top:.4rem; overflow:visible;}
.regla.corta{display:none;}
@media (max-width:640px){ .regla.ancha{display:none;} .regla.corta{display:block;} }
.regla text{font-family:'Public Sans',sans-serif;}
.r-tick{font-size:16px; fill:var(--gris);}
.r-zona{font-size:16px; fill:var(--guinda-dato); font-style:italic;}
.r-corte{font-size:18px; font-weight:700; fill:var(--guinda-dato);}
.r-tu-txt{font-size:18px; font-weight:700; fill:var(--azul);}
.r-tu{transform-box:fill-box; transform-origin:center; animation:marca .45s cubic-bezier(.2,.8,.2,1.3) both;}
@keyframes marca{from{transform:scale(0);} to{transform:scale(1);}}
@media (prefers-reduced-motion:reduce){ .r-tu{animation:none;} .st-key-area button{transition:none;} }
.r-nota{font-size:.85rem !important; line-height:1.45; color:var(--gris); margin:.2rem 0 0;}
.p-tit{font-family:'Archivo',sans-serif !important; font-stretch:82%; font-weight:700; font-size:1.2rem; color:var(--grafito); margin:0;}
.p-sub{color:var(--gris); font-size:.9rem !important; line-height:1.45; margin:.1rem 0 .7rem;}
.alcance{list-style:none; padding:0; margin:0;}
.alcance li{display:grid; grid-template-columns:minmax(0,15rem) 1fr 3.2rem; gap:.8rem; align-items:center; padding:.32rem 0;
  border-top:1px solid #EEECE8; font-size:.95rem;}
.a-nom{color:var(--grafito);}
.a-barra{height:8px; background:#EEF2F7; border-radius:4px; overflow:hidden;}
.a-barra i{display:block; height:100%; background:var(--azul); border-radius:4px;}
.a-val{text-align:right; font-variant-numeric:tabular-nums; font-weight:700; color:var(--grafito);}
@media (max-width:560px){ .alcance li{grid-template-columns:1fr 3rem;} .a-barra{display:none;} }
.pie{font-size:.82rem !important; line-height:1.45; color:var(--gris); margin-top:1.2rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def _contador():
    return {"dia": date.today(), "n": 0, "lock": threading.Lock()}


def _cupo_diario() -> bool:
    c = _contador()
    with c["lock"]:
        if c["dia"] != date.today():
            c["dia"], c["n"] = date.today(), 0
        if c["n"] >= MAX_DIARIO:
            return False
        c["n"] += 1
        return True


@st.cache_data
def _escuelas():
    pred, *_ = H._datos()
    return pred.reset_index()[["cod", "escuela", "area", "grupo_examen"]]


if "asesor" not in st.session_state:
    if os.environ.get("ASESOR_PRUEBA"):  # solo para revisar el diseño en local, sin API
        from prueba_local import ClientePrueba
        st.session_state.asesor = Asesor(client=ClientePrueba())
    else:
        st.session_state.asesor = Asesor()
    st.session_state.chat = []      # [{"rol", "texto", "piezas": [(herramienta, json)]}]

# ---------- cabecera ----------
st.markdown("""
<header class="cab">
  <div>
    <h1>¿Te alcanza para San Marcos?</h1>
    <p class="baj">Cuéntale al asesor a qué escuela postulas y tu puntaje de simulacro o tu puesto. Te dice tu probabilidad de
    ingresar en el examen 2027-II con un modelo entrenado en los resultados de 9 exámenes reales.</p>
  </div>
  <aside><b>Examen 2027-II</b>Proyecto independiente, no es de la UNMSM. Las vacantes de 2027-II se suponen hasta que salga el reglamento.</aside>
</header>
""", unsafe_allow_html=True)

def _poner(texto):
    st.session_state.pendiente = texto


def preguntar_ficha():
    ss = st.session_state
    area, cod = ss.get("area_sel") or "C", ss.get("escuela_sel")
    if not cod:
        return
    nombre = V._nombre(_escuelas().set_index("cod").escuela[cod])
    if (ss.get("modo") or "Un puntaje") == "Un puntaje":
        dato = f"saqué {ss.get('valor_pts', 1150):.0f} puntos en mi último simulacro"
    else:
        dato = f"quedo en el top {ss.get('valor_top', 5.0):.1f} % de mi área".replace(".", ",")
    _poner(f"Postulo a {nombre} (código {cod}, área {area}) y {dato}. ¿Me alcanza?")


# La pregunta se lee antes de dibujar la conversación (los botones usan callbacks, que corren antes del script)
hechas = sum(m["rol"] == "user" for m in st.session_state.chat)
agotado = hechas >= MAX_PREGUNTAS
pregunta = st.chat_input("Escribe tu pregunta: escuela, puntaje o puesto", disabled=agotado)
pregunta = pregunta or st.session_state.pop("pendiente", None)

izq, der = st.columns([1.65, 1], gap="large")

# ---------- ficha ----------
AREAS = {"A": "Ciencias de la Salud", "B": "Ciencias Básicas", "C": "Ingenierías",
         "D": "Ciencias Económicas y de la Gestión", "E": "Humanidades y Ciencias Jurídicas y Sociales"}
with der:
    with st.container(key="ficha"):
        st.markdown('<p class="ficha-tit">Tu ficha</p><p class="ficha-sub">Llénala y el asesor te responde con tus números.</p>',
                    unsafe_allow_html=True)
        with st.container(key="area"):
            area = st.pills("Marca tu área", list(AREAS), default="C", key="area_sel") or "C"
        st.markdown(f'<p class="area-nom">{AREAS[area]}</p>', unsafe_allow_html=True)
        esc = _escuelas()
        esc = esc[esc.area == area].sort_values("escuela")
        nombres = esc.set_index("cod").escuela.map(V._nombre)
        st.selectbox("Escuela", esc.cod.tolist(), format_func=lambda c: nombres[c], key="escuela_sel",
                     index=int((esc.cod == "201").argmax()) if area == "C" else 0)
        modo = st.segmented_control("Lo que tengo", ["Un puntaje", "Mi puesto"], default="Un puntaje", key="modo") or "Un puntaje"
        if modo == "Un puntaje":
            st.number_input("Puntaje de tu último simulacro (escala 0 a 2000)", 0, 2000, 1150, step=10, key="valor_pts")
        else:
            st.number_input("En qué % superior de tu área quedas", 0.1, 100.0, 5.0, step=0.5, format="%.1f", key="valor_top",
                            help="Por ejemplo, 3 si quedas entre el 3 % mejor de los postulantes de tu área.")
        st.button("Preguntar al asesor", type="primary", use_container_width=True, on_click=preguntar_ficha)
    with st.expander("Cómo calcula el asesor"):
        st.markdown("""<div class="como">
<p>El asesor es un agente de IA (Claude) que no inventa cifras: cada número sale de un modelo estadístico entrenado con
201 517 postulantes de 9 exámenes (2023-II a 2027-I).</p>
<p>El modelo predice en qué posición de tu área quedará el último ingresante de cada escuela, a partir del corte anterior
y del cambio de vacantes. Ganó a 12 alternativas, entre ellas Random Forest, XGBoost y LightGBM, en 5 exámenes que no vio.</p>
<p>Un puntaje se convierte en posición con los exámenes recientes. Como la dificultad mueve los puntajes de toda el área
unos 94 puntos, el resultado por puntaje es un rango.</p></div>""", unsafe_allow_html=True)
    st.markdown('<p class="pie">Hecho por Daniel Quispe Villena, Estadística UNMSM. Datos públicos de admisión, solo agregados por escuela.</p>',
                unsafe_allow_html=True)


# ---------- conversación ----------
def dibujar_piezas(piezas):
    for nombre, salida in piezas:
        r = json.loads(salida)
        if nombre == "probabilidad_ingreso":
            st.markdown(V.regla_html(r), unsafe_allow_html=True)
        elif nombre == "escuelas_por_posicion":
            st.markdown(V.alcance_html(r), unsafe_allow_html=True)
        elif nombre == "historial_escuela":
            ch, tabla, titulo = V.historial_chart(r)
            if ch is not None:
                with st.container(border=True):
                    st.markdown(f'<p class="p-tit">{titulo}</p><p class="p-sub">Cuanto más arriba, más exigente fue entrar. '
                                'Pasa el cursor por los puntos para ver vacantes y puntaje mínimo.</p>', unsafe_allow_html=True)
                    st.altair_chart(ch, use_container_width=True)
                    with st.expander("Ver los datos"):
                        st.dataframe(tabla, hide_index=True, use_container_width=True)


AV = {"user": ":material/edit:", "assistant": ":material/school:"}
with izq:
    if not st.session_state.chat and not pregunta:
        st.markdown('<div class="vacio"><h3>Pregunta como le preguntarías a un amigo que ya ingresó</h3>'
                    '<p>O llena tu ficha. Algunas preguntas para empezar:</p></div>', unsafe_allow_html=True)
        with st.container(key="ejemplos"):
            for ej in ["Saqué 1150 en mi simulacro y postulo a Ingeniería de Sistemas. ¿Me alcanza?",
                       "Quiero Medicina y en los simulacros quedo en el 3 % superior. ¿Qué tan probable es?",
                       "Estoy en el top 10 % del área D. ¿A qué escuelas tengo buenas chances?",
                       "¿Cómo ha cambiado el corte de Psicología en los últimos años?"]:
                st.button(ej, use_container_width=True, on_click=_poner, args=(ej,))
    for m in st.session_state.chat:
        with st.chat_message(m["rol"], avatar=AV[m["rol"]]):
            st.markdown(m["texto"])
            dibujar_piezas(m.get("piezas", []))

with izq:
    if agotado:
        st.info(f"Esta conversación llegó a {MAX_PREGUNTAS} preguntas. Recarga la página para empezar otra.")
    if pregunta and not agotado:
        st.session_state.chat.append({"rol": "user", "texto": pregunta})
        with st.chat_message("user", avatar=AV["user"]):
            st.markdown(pregunta)
        with st.chat_message("assistant", avatar=AV["assistant"]):
            if not _cupo_diario():
                st.warning("El asesor llegó a su límite de preguntas de hoy. Vuelve mañana.")
                st.session_state.chat.pop()
                st.stop()
            piezas = []
            n0 = len(st.session_state.asesor.mensajes)
            def deshacer():  # una pregunta fallida no queda a medias en la conversación
                del st.session_state.asesor.mensajes[n0:]
                st.session_state.chat.pop()
            with st.status("Revisando tus datos…", expanded=False) as estado:
                try:
                    resp = st.session_state.asesor.responder(
                        pregunta,
                        lambda n, a: estado.update(label=f"{ETIQUETAS.get(n, n)}…"),
                        al_obtener_resultado=lambda n, a, s: piezas.append((n, s)))
                    estado.update(label="Listo", state="complete")
                except TypeError:  # el SDK no encontró credenciales
                    deshacer()
                    estado.update(label="El asesor no está conectado", state="error")
                    st.error("Falta la clave de la API de Claude. En local: ejecuta `ant auth login` o define ANTHROPIC_API_KEY. "
                             "En Streamlit Cloud: agrégala en Settings > Secrets.")
                    st.stop()
                except anthropic.RateLimitError:
                    deshacer()
                    estado.update(label="Demasiadas preguntas a la vez", state="error")
                    st.warning("Hay muchas preguntas en este momento. Espera un minuto y vuelve a enviar la tuya.")
                    st.stop()
                except anthropic.APIStatusError as e:
                    deshacer()
                    estado.update(label="El asesor no pudo responder", state="error")
                    st.error(f"La API de Claude respondió con el error {e.status_code}. Vuelve a intentarlo en unos minutos.")
                    st.stop()
                except anthropic.APIConnectionError:
                    deshacer()
                    estado.update(label="Sin conexión con el asesor", state="error")
                    st.error("No hubo conexión con la API de Claude. Revisa tu internet y vuelve a enviar la pregunta.")
                    st.stop()
            st.markdown(resp)
            dibujar_piezas(piezas)
        st.session_state.chat.append({"rol": "assistant", "texto": resp, "piezas": piezas})
