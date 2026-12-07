"""Menú de Grupos para Gradio.

Uso independiente:   python -m argos.ui_grupos --port 7861
Dentro de gradio_linux.py (junto a las pestañas actuales):
    from argos.ui_grupos import construir_menu_grupos
    with gr.Tabs():
        ...pestañas actuales...
        with gr.Tab("👥 Grupos"):
            construir_menu_grupos()
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import gradio as gr
from gradio_image_annotation import image_annotator
from PIL import Image

from . import servicios, tasks, yolo
from .db import init_db, session_scope
from .models import (Anotacion, ImagenEntrenamiento, Lote, ModeloYolo, VersionDocumento)

ADMIN = os.environ.get("ARGOS_ADMIN", "1") == "1"  # permite crear grupos y documentos comunes


# ───────────────────────── helpers ─────────────────────────
def _opciones_grupos():
    with session_scope() as s:
        return [(f"{g.nombre} ({g.clave})", g.id) for g in servicios.listar_grupos(s)]


def _opciones_versiones(grupo_id, solo_editables=False):
    if not grupo_id:
        return []
    with session_scope() as s:
        vs = servicios.versiones_visibles(s, grupo_id)
        return [(("🌐 " if v.tipo.es_comun else "📁 ") + v.etiqueta, v.id) for v in vs
                if not solo_editables or ADMIN or v.tipo.grupo_id == grupo_id]


def _tabla_versiones(grupo_id):
    if not grupo_id:
        return []
    with session_scope() as s:
        filas = []
        for v in servicios.versiones_visibles(s, grupo_id):
            m = v.modelo_activo
            filas.append([v.id, "común" if v.tipo.es_comun else "propio", v.tipo.nombre, v.version,
                          len(v.clases), len(v.imagenes), len(v.zonas),
                          f"#{m.id}" if m else "—"])
        return filas


_CSS_LOTES = """<style>
.argos-oculto{display:none!important}
.argos-lotes{width:100%;border-collapse:collapse;font-size:14px}
.argos-lotes th,.argos-lotes td{padding:8px 10px;border-bottom:1px solid var(--border-color-primary);text-align:left}
.argos-lotes th{font-weight:600}
.argos-menu{position:relative;display:inline-block}
.argos-menu summary{list-style:none;cursor:pointer;padding:2px 10px;border-radius:6px;font-size:18px;line-height:1}
.argos-menu summary::-webkit-details-marker{display:none}
.argos-menu summary:hover{background:var(--background-fill-secondary)}
.argos-menu .argos-items{position:absolute;right:0;z-index:50;min-width:200px;padding:4px;border-radius:8px;
  background:var(--background-fill-primary);border:1px solid var(--border-color-primary);box-shadow:0 6px 18px rgba(0,0,0,.35)}
.argos-menu button{display:block;width:100%;text-align:left;padding:8px 10px;border:0;background:none;
  color:var(--body-text-color);cursor:pointer;border-radius:6px;font-size:14px}
.argos-menu button:hover{background:var(--background-fill-secondary)}
.argos-menu button.peligro{color:#ef4444}
</style>"""

# Pide al servidor una acción sobre un lote: escribe "accion:id" en un textbox oculto y pulsa un botón oculto.
_JS_ACCION = ("(function(a,i){{const t=document.querySelector('#argos-accion textarea');"
              "t.value=a+':'+i;t.dispatchEvent(new Event('input',{{bubbles:true}}));"
              "setTimeout(()=>document.querySelector('#argos-accion-btn').click(),150);}})('{a}',{i})")


def _item(etiqueta, accion, lote_id, confirmar=None, clase=""):
    js = _JS_ACCION.format(a=accion, i=lote_id)
    if confirmar:
        js = f"if(confirm('{confirmar}')){{{js}}}"
    return (f'<button class="{clase}" onclick="this.closest(\'details\').open=false;{js}">'
            f'{etiqueta}</button>')


def _tabla_lotes(grupo_id):
    if not grupo_id:
        return _CSS_LOTES
    with session_scope() as s:
        filas = []
        for l in servicios.lotes_del_grupo(s, grupo_id):
            en_proceso = l.estado.value in ("en_cola", "procesando")
            items = [_item("⬇ Descargar JSON", "descargar", l.id)]
            if l.fallidos and not en_proceso:
                items.append(_item("↻ Reintentar fallidos", "reintentar", l.id))
            if en_proceso:
                items.append(_item("■ Cancelar", "cancelar", l.id))
            else:
                items.append(_item("🗑 Borrar de la BD", "borrar", l.id, clase="peligro",
                                   confirmar=f"¿Borrar el lote #{l.id} con todos sus documentos y JSON? "
                                             "No se puede deshacer."))
            nombre = l.nombre.replace("<", "&lt;")
            filas.append(
                f"<tr><td>{l.id}</td><td>{nombre}</td><td>{l.estado.value}</td>"
                f"<td>{l.procesados}/{l.total}</td><td>{l.fallidos}</td>"
                f"<td>{l.creado_en:%Y-%m-%d %H:%M}</td>"
                f"<td>{l.terminado_en.strftime('%Y-%m-%d %H:%M') if l.terminado_en else ''}</td>"
                f'<td><details class="argos-menu"><summary title="Acciones">⋯</summary>'
                f'<div class="argos-items">{"".join(items)}</div></details></td></tr>')
    cuerpo = "".join(filas) or '<tr><td colspan="8">Este grupo aún no tiene lotes.</td></tr>'
    return (_CSS_LOTES + '<table class="argos-lotes"><thead><tr><th>id</th><th>nombre</th><th>estado</th>'
            '<th>avance</th><th>fallidos</th><th>creado</th><th>terminado</th><th></th></tr></thead>'
            f"<tbody>{cuerpo}</tbody></table>")


def _tabla_modelos(version_id):
    if not version_id:
        return []
    with session_scope() as s:
        v = s.get(VersionDocumento, version_id)
        return [[m.id, m.estado.value, m.modelo_base, m.epocas,
                 (m.metricas or {}).get("metrics/mAP50-95(B)", ""),
                 "✔" if v.modelo_activo_id == m.id else "", m.error or ""]
                for m in sorted(v.modelos, key=lambda x: -x.id)]


def _opciones_prompts(grupo_id, solo_propios=False):
    if not grupo_id:
        return []
    with session_scope() as s:
        return [(p.etiqueta, p.id) for p in servicios.prompts_visibles(s, grupo_id)
                if not solo_propios or ADMIN or p.grupo_id == grupo_id]


def _tabla_prompts(grupo_id):
    if not grupo_id:
        return []
    with session_scope() as s:
        return [[p.id, "común" if p.grupo_id is None else "del grupo", p.nombre, p.descripcion or "",
                 len(p.contenido), p.actualizado_en.strftime("%Y-%m-%d %H:%M")]
                for p in servicios.prompts_visibles(s, grupo_id)]


def _avisos(grupo_id):
    if not grupo_id:
        return "Selecciona un grupo.", "🔔 0"
    with session_scope() as s:
        ns = servicios.notificaciones(s, grupo_id)
        n = servicios.no_leidas(s, grupo_id)
        md = "\n\n".join(f"{'🆕 ' if not x.leida else ''}**{x.titulo}** · "
                         f"{x.creada_en:%Y-%m-%d %H:%M}\n\n{x.mensaje}"
                         + (f"  _(lote #{x.lote_id})_" if x.lote_id else "") for x in ns)
        return md or "Sin avisos.", f"🔔 {n}"


# ───────────────────────── UI ─────────────────────────
def construir_menu_grupos():
    init_db()
    with gr.Row():
        grupo = gr.Dropdown(label="Grupo", choices=_opciones_grupos(), scale=4)
        campana = gr.Button("🔔 0", scale=1)
        refrescar = gr.Button("↻", scale=0, min_width=40)

    with gr.Tabs():
        # ─── Administración de grupos ───
        with gr.Tab("Grupos", visible=ADMIN):
            with gr.Row():
                g_clave = gr.Textbox(label="Clave")
                g_nombre = gr.Textbox(label="Nombre")
                g_email = gr.Textbox(label="Correo de aviso (opcional)")
                g_hook = gr.Textbox(label="Webhook de aviso (opcional)")
            g_btn = gr.Button("Crear grupo", variant="primary")
            g_msg = gr.Markdown()

            def crear_grupo(c, n, e, w):
                if not c or not n:
                    return "⚠ Clave y nombre son obligatorios.", gr.update()
                try:
                    with session_scope() as s:
                        servicios.crear_grupo(s, c, n, e, w)
                except Exception as ex:
                    return f"⚠ {ex}", gr.update()
                return f"✔ Grupo **{n}** creado.", gr.update(choices=_opciones_grupos())
            g_btn.click(crear_grupo, [g_clave, g_nombre, g_email, g_hook], [g_msg, grupo])

        # ─── Tipos de documento y versiones ───
        with gr.Tab("Documentos"):
            gr.Markdown("🌐 = documento común a todos los grupos (INE, recibos…) · 📁 = propio del grupo")
            t_tabla = gr.Dataframe(headers=["id", "alcance", "tipo", "versión", "clases",
                                            "imágenes YOLO", "zonas", "modelo activo"],
                                   interactive=False)
            with gr.Accordion("Nuevo tipo / versión", open=False):
                with gr.Row():
                    t_clave = gr.Textbox(label="Clave del tipo (ej. ine, contrato_arrendamiento)")
                    t_nombre = gr.Textbox(label="Nombre visible")
                    t_version = gr.Textbox(label="Versión (ej. G, 2024)", value="1")
                    t_paginas = gr.Number(label="Páginas", value=1, precision=0)
                t_comun = gr.Checkbox(label="Común a todos los grupos", value=False, visible=ADMIN)
                t_clases = gr.Textbox(label="Clases YOLO (una por línea, en orden de índice)", lines=4)
                t_prompt = gr.Textbox(label="Prompt de negocio por defecto (opcional)", lines=3)
                t_btn = gr.Button("Guardar", variant="primary")
                t_msg = gr.Markdown()

            def guardar_tipo(gid, clave, nombre, version, paginas, comun, clases, prompt):
                if not gid and not comun:
                    return "⚠ Selecciona un grupo o marca «común».", gr.update()
                from sqlalchemy import select
                from .models import TipoDocumento
                owner = None if comun else gid
                try:
                    with session_scope() as s:
                        clave_n = clave.strip().lower().replace(" ", "_")
                        t = s.scalar(select(TipoDocumento).where(
                            TipoDocumento.clave == clave_n,
                            TipoDocumento.grupo_id.is_(None) if owner is None
                            else TipoDocumento.grupo_id == owner))
                        t = t or servicios.crear_tipo(s, clave_n, nombre or clave, owner, prompt or None)
                        servicios.crear_version(s, t, version, int(paginas or 1),
                                                clases=[c.strip() for c in clases.splitlines() if c.strip()])
                except Exception as ex:
                    return f"⚠ {ex}", gr.update()
                return f"✔ {nombre or clave} v{version} guardado.", _tabla_versiones(gid)
            t_btn.click(guardar_tipo, [grupo, t_clave, t_nombre, t_version, t_paginas, t_comun,
                                       t_clases, t_prompt], [t_msg, t_tabla])

        # ─── YOLO por versión ───
        with gr.Tab("YOLO"):
            y_version = gr.Dropdown(label="Versión de documento")
            with gr.Tabs():
                with gr.Tab("Anotar"):
                    y_archivo = gr.File(label="Página (imagen o PDF)", file_types=["image", ".pdf"])
                    y_pagina = gr.Number(label="Página del PDF", value=1, precision=0)
                    y_anot = image_annotator(label="Dibuja las cajas y elige la clase",
                                             label_list=[], height=700)
                    y_guardar = gr.Button("Guardar anotaciones en BD", variant="primary")
                    y_msg = gr.Markdown()
                with gr.Tab("Importar existente"):
                    y_zip = gr.File(label="Dataset YOLO (.zip con images/, labels/, data.yaml)",
                                    file_types=[".zip"])
                    y_pesos = gr.File(label="o pesos ya entrenados (best.pt)", file_types=[".pt"])
                    y_imp = gr.Button("Importar")
                    y_imp_msg = gr.Markdown()
                with gr.Tab("Entrenar"):
                    with gr.Row():
                        y_base = gr.Textbox(label="Modelo base", value="yolo26n.pt")
                        y_epocas = gr.Number(label="Épocas", value=100, precision=0)
                        y_img = gr.Number(label="imgsz", value=1024, precision=0)
                    y_train = gr.Button("Encolar entrenamiento", variant="primary")
                    y_modelos = gr.Dataframe(headers=["id", "estado", "base", "épocas", "mAP50-95",
                                                      "activo", "error"], interactive=False)
                    with gr.Row():
                        y_mid = gr.Number(label="Id de modelo", precision=0)
                        y_act = gr.Button("Usar este modelo para la versión")
                    y_train_msg = gr.Markdown()

            def cargar_pagina(vid, f, pag):
                if f is None:
                    return gr.update()
                if not vid:
                    gr.Warning("Elige primero la versión de documento: de ahí salen las clases.")
                    return gr.update()
                from .pipeline import cargar_paginas
                pags = cargar_paginas(f if isinstance(f, str) else f.name)
                img = pags[max(0, min(int(pag or 1), len(pags)) - 1)]
                tmp = Path(tempfile.mkdtemp()) / "pagina.png"
                img.save(tmp)
                with session_scope() as s:
                    clases = [c.nombre for c in s.get(VersionDocumento, vid).clases]
                if not clases:
                    gr.Warning("Esta versión no tiene clases; agrégalas en la pestaña Documentos.")
                return gr.update(value={"image": str(tmp), "boxes": []}, label_list=clases)
            y_archivo.change(cargar_pagina, [y_version, y_archivo, y_pagina], y_anot)
            y_pagina.change(cargar_pagina, [y_version, y_archivo, y_pagina], y_anot)

            def guardar_anotaciones(gid, vid, data):
                if not (gid and vid and data and data.get("image") is not None):
                    return "⚠ Selecciona grupo, versión y una página."
                with session_scope() as s:
                    if not (ADMIN or servicios.puede_editar_version(s, gid, vid)):
                        return "⚠ Este grupo no puede anotar esa versión."
                    v = s.get(VersionDocumento, vid)
                    clases = {c.nombre: c for c in v.clases}
                    img = data["image"]
                    img = Image.fromarray(img) if not isinstance(img, (str, Image.Image)) else (
                        Image.open(img) if isinstance(img, str) else img)
                    destino = yolo.DATA_DIR / "dataset" / f"v{vid}"
                    destino.mkdir(parents=True, exist_ok=True)
                    ie = ImagenEntrenamiento(version=v, grupo_id=gid, ruta="", ancho=img.width,
                                             alto=img.height)
                    s.add(ie)
                    s.flush()
                    ie.ruta = str(destino / f"img{ie.id}.png")
                    img.convert("RGB").save(ie.ruta)
                    faltan = 0
                    for b in data.get("boxes", []):
                        c = clases.get(b.get("label"))
                        if c is None:
                            faltan += 1
                            continue
                        ie.anotaciones.append(Anotacion(clase=c, x1=b["xmin"], y1=b["ymin"],
                                                        x2=b["xmax"], y2=b["ymax"]))
                    n, total = len(ie.anotaciones), len(v.imagenes)
                return (f"✔ {n} cajas guardadas (imagen #{ie.id}; la versión tiene {total} imágenes)."
                        + (f" ⚠ {faltan} cajas sin clase válida se omitieron." if faltan else ""))
            y_guardar.click(guardar_anotaciones, [grupo, y_version, y_anot], y_msg)

            def importar(gid, vid, z, pt):
                if not (gid and vid):
                    return "⚠ Selecciona grupo y versión."
                msgs = []
                with session_scope() as s:
                    v = s.get(VersionDocumento, vid)
                    if z is not None:
                        import zipfile
                        d = tempfile.mkdtemp()
                        zipfile.ZipFile(z if isinstance(z, str) else z.name).extractall(d)
                        raiz = next((p.parent for p in Path(d).rglob("images") if p.is_dir()), Path(d))
                        msgs.append(f"✔ {yolo.importar_dataset_yolo(s, v, str(raiz), gid)} imágenes importadas.")
                    if pt is not None:
                        dst = yolo.DATA_DIR / "pesos" / f"version{vid}_importado_{Path(pt if isinstance(pt, str) else pt.name).name}"
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        import shutil
                        shutil.copy2(pt if isinstance(pt, str) else pt.name, dst)
                        m = yolo.registrar_pesos(s, v, str(dst), gid)
                        msgs.append(f"✔ Pesos registrados como modelo #{m.id} y activados.")
                return "\n\n".join(msgs) or "Nada que importar."
            y_imp.click(importar, [grupo, y_version, y_zip, y_pesos], y_imp_msg)

            def entrenar(gid, vid, base, ep, imgsz):
                try:
                    with session_scope() as s:
                        if ADMIN and not servicios.puede_editar_version(s, gid, vid):
                            # admin puede entrenar comunes: se registra sin restricción
                            m = ModeloYolo(version_id=vid, grupo_id=gid, epocas=int(ep),
                                           modelo_base=base, tam_imagen=int(imgsz))
                            s.add(m); s.flush()
                            m.job_id = tasks.encolar(tasks.entrenar_modelo, m.id, cola="argos-yolo")
                        else:
                            m = servicios.solicitar_entrenamiento(s, gid, vid, int(ep), base, int(imgsz))
                        mid = m.id
                except Exception as ex:
                    return f"⚠ {ex}", gr.update()
                return f"✔ Entrenamiento #{mid} en cola. Se avisará al grupo al terminar.", _tabla_modelos(vid)
            y_train.click(entrenar, [grupo, y_version, y_base, y_epocas, y_img], [y_train_msg, y_modelos])

            def activar(vid, mid):
                with session_scope() as s:
                    m = s.get(ModeloYolo, int(mid or 0))
                    if not m or m.version_id != vid or not m.ruta_pesos:
                        return "⚠ Modelo inválido para esta versión.", gr.update()
                    s.get(VersionDocumento, vid).modelo_activo = m
                return f"✔ Modelo #{int(mid)} activo.", _tabla_modelos(vid)
            y_act.click(activar, [y_version, y_mid], [y_train_msg, y_modelos])
            y_version.change(_tabla_modelos, y_version, y_modelos)
            # si la página se subió antes de elegir la versión, recargar con las clases de la versión
            y_version.change(cargar_pagina, [y_version, y_archivo, y_pagina], y_anot)

        # ─── Prompts del grupo ───
        with gr.Tab("Prompts"):
            gr.Markdown("Prompts de negocio del grupo (📁) y comunes a todos (🌐). En Lotes se elige uno de esta lista.")
            p_tabla = gr.Dataframe(headers=["id", "alcance", "nombre", "descripción", "caracteres",
                                            "actualizado"], interactive=False)
            with gr.Row():
                p_sel = gr.Dropdown(label="Editar un prompt existente (opcional)", scale=3)
                p_nuevo = gr.Button("Nuevo", scale=1)
            with gr.Row():
                p_nombre = gr.Textbox(label="Nombre", scale=2)
                p_desc = gr.Textbox(label="Descripción (opcional)", scale=3)
                p_comun = gr.Checkbox(label="Común a todos los grupos", value=False, visible=ADMIN, scale=1)
            p_archivo = gr.File(label="Cargar desde archivo (.txt / .md)", file_types=[".txt", ".md"])
            p_texto = gr.Textbox(label="Contenido del prompt", lines=14)
            with gr.Row():
                p_guardar = gr.Button("Guardar prompt", variant="primary")
                p_borrar = gr.Button("Desactivar", variant="stop")
            p_msg = gr.Markdown()

            def leer_archivo(f):
                if f is None:
                    return gr.update(), gr.update()
                ruta = Path(f if isinstance(f, str) else f.name)
                return ruta.read_text(encoding="utf-8", errors="replace"), ruta.stem
            p_archivo.upload(leer_archivo, p_archivo, [p_texto, p_nombre])

            def cargar_prompt(gid, pid):
                if not (gid and pid):
                    return gr.update(), gr.update(), gr.update(), gr.update()
                with session_scope() as s:
                    p = servicios.prompt_de_grupo(s, gid, pid)
                    return p.nombre, p.descripcion or "", p.contenido, p.grupo_id is None
            p_sel.change(cargar_prompt, [grupo, p_sel], [p_nombre, p_desc, p_texto, p_comun])
            p_nuevo.click(lambda: (None, "", "", "", False, None),
                          None, [p_sel, p_nombre, p_desc, p_texto, p_comun, p_archivo])

            def guardar_prompt(gid, nombre, desc, texto, comun):
                if not gid and not comun:
                    return "⚠ Selecciona un grupo.", gr.update(), gr.update(), gr.update()
                try:
                    with session_scope() as s:
                        p = servicios.guardar_prompt(s, None if comun else gid, nombre, texto, desc)
                        pid = p.id
                except Exception as ex:
                    return f"⚠ {ex}", gr.update(), gr.update(), gr.update()
                ops = _opciones_prompts(gid)
                return (f"✔ Prompt **{nombre.strip()}** guardado.", _tabla_prompts(gid),
                        gr.update(choices=_opciones_prompts(gid, True), value=pid),
                        gr.update(choices=ops))
            # l_prompt_sel se define en Lotes; se conecta más abajo

            def borrar_prompt(gid, pid):
                try:
                    with session_scope() as s:
                        servicios.desactivar_prompt(s, gid, int(pid or 0), admin=ADMIN)
                except Exception as ex:
                    return f"⚠ {ex}", gr.update(), gr.update(), gr.update()
                return ("✔ Prompt desactivado.", _tabla_prompts(gid),
                        gr.update(choices=_opciones_prompts(gid, True), value=None),
                        gr.update(choices=_opciones_prompts(gid)))

        # ─── Lotes ───
        with gr.Tab("Lotes"):
            with gr.Row():
                l_nombre = gr.Textbox(label="Nombre del lote")
                l_version = gr.Dropdown(label="Versión de documento")
                l_post = gr.Dropdown(label="Post-procesador", value="default",
                                     choices=["default", "none", "gemma", "openai"])
            with gr.Row():
                l_dir = gr.File(label="Subir una carpeta completa", file_count="directory")
                l_archivos = gr.File(label="…o elegir varios archivos", file_count="multiple",
                                     file_types=[".pdf", "image"])
            l_prompt_sel = gr.Dropdown(label="Prompt de negocio (prompts del grupo y comunes)")
            l_prompt = gr.Textbox(label="Vista previa (puedes ajustarlo solo para este lote)", lines=8)

            def ver_prompt(gid, pid):
                if not (gid and pid):
                    return ""
                with session_scope() as s:
                    return servicios.prompt_de_grupo(s, gid, pid).contenido
            l_prompt_sel.change(ver_prompt, [grupo, l_prompt_sel], l_prompt)
            l_enviar = gr.Button("Enviar a procesar", variant="primary")
            l_msg = gr.Markdown()
            l_tabla = gr.HTML(_CSS_LOTES)
            # componentes ocultos que usa el menú ⋯ de cada renglón
            l_accion = gr.Textbox(elem_id="argos-accion", elem_classes="argos-oculto", show_label=False)
            l_accion_btn = gr.Button("accion", elem_id="argos-accion-btn", elem_classes="argos-oculto")
            l_zip = gr.File(elem_id="argos-zip", elem_classes="argos-oculto", interactive=False)

            def enviar(gid, nombre, vid, post, archivos, carpeta_subida, pid, prompt):
                def _ruta(a):
                    return a if isinstance(a, str) else a.name
                subidos = [_ruta(a) for a in (archivos or [])] + [
                    _ruta(a) for a in (carpeta_subida or [])
                    if Path(_ruta(a)).suffix.lower() in servicios.EXT_VALIDAS]
                rutas = list(subidos)
                faltan = [n for n, ok in (("el **grupo** (arriba)", gid),
                                          ("la **versión de documento** (junto al nombre del lote)", vid),
                                          ("una **carpeta o archivos** (PDF / imágenes)", rutas)) if not ok]
                if faltan:
                    msg = "Falta elegir " + ", ".join(faltan) + "."
                    gr.Warning(msg.replace("**", ""))
                    return "⚠ " + msg, gr.update()
                opciones = {"prompt_negocio": (prompt or "").strip() or None}
                if pid:
                    with session_scope() as s:
                        p = servicios.prompt_de_grupo(s, gid, pid)
                        opciones.update(prompt_id=p.id, prompt_nombre=p.nombre)
                if post != "default":
                    opciones["postprocesador"] = post
                try:
                    with session_scope() as s:
                        lote = servicios.crear_lote(
                            s, gid, nombre or f"Lote {len(rutas)} docs", opciones)
                        docs = servicios.agregar_documentos(s, lote, vid, rutas)
                        servicios.enviar_lote(s, lote)
                        lid, n = lote.id, len(docs)
                except Exception as ex:
                    gr.Warning(str(ex))
                    return f"⚠ {ex}", gr.update()
                gr.Info(f"Lote #{lid} enviado con {n} documentos.")
                return (f"✔ Lote #{lid} con {n} documentos en cola. Puedes seguir trabajando; "
                        f"te avisaremos aquí (🔔) cuando termine."), _tabla_lotes(gid)
            l_enviar.click(enviar, [grupo, l_nombre, l_version, l_post, l_archivos, l_dir, l_prompt_sel, l_prompt],
                           [l_msg, l_tabla])

            def accion_lote(gid, orden):
                try:
                    que, lid = (orden or ":").split(":")
                    lid = int(lid)
                except ValueError:
                    return gr.update(), gr.update(), None
                try:
                    with session_scope() as s:
                        lote = s.get(Lote, lid)
                        if not lote or lote.grupo_id != gid:
                            raise PermissionError(f"El lote #{lid} no pertenece al grupo seleccionado.")
                        if que == "descargar":
                            datos = servicios.zip_resultados(s, lote)
                            ruta = Path(tempfile.mkdtemp()) / f"lote_{lote.id}_{lote.nombre.replace(' ', '_')}.zip"
                            ruta.write_bytes(datos)
                            return f"⬇ Descargando JSON del lote #{lid}.", gr.update(), str(ruta)
                        if que == "borrar":
                            nombre = servicios.borrar_lote(s, gid, lid)
                            msg = f"🗑 Lote #{lid} «{nombre}» borrado de la BD."
                        elif que == "reintentar":
                            servicios.reintentar_fallidos(s, lote)
                            msg = f"↻ Lote #{lid}: reintentando documentos fallidos."
                        elif que == "cancelar":
                            servicios.cancelar_lote(s, lote)
                            msg = f"■ Lote #{lid}: cancelación solicitada."
                        else:
                            return gr.update(), gr.update(), None
                except Exception as ex:
                    gr.Warning(str(ex))
                    return f"⚠ {ex}", _tabla_lotes(gid), None
                gr.Info(msg)
                return msg, _tabla_lotes(gid), None
            l_accion_btn.click(accion_lote, [grupo, l_accion], [l_msg, l_tabla, l_zip]).then(
                None, None, None,
                js="() => { const a = document.querySelector('#argos-zip a[href]'); if (a) a.click(); }")

        p_guardar.click(guardar_prompt, [grupo, p_nombre, p_desc, p_texto, p_comun],
                        [p_msg, p_tabla, p_sel, l_prompt_sel])
        p_borrar.click(borrar_prompt, [grupo, p_sel], [p_msg, p_tabla, p_sel, l_prompt_sel])

        # ─── Avisos ───
        with gr.Tab("Avisos") as tab_avisos:
            a_md = gr.Markdown()
            a_leer = gr.Button("Marcar todo como leído")

            def leer(gid):
                if gid:
                    with session_scope() as s:
                        servicios.marcar_leidas(s, gid)
                return _avisos(gid)
            a_leer.click(leer, grupo, [a_md, campana])

    # ─── refrescos ───
    def al_cambiar_grupo(gid):
        try:
            return _cambiar_grupo(gid)
        except Exception as ex:  # que el error se vea en pantalla y en consola
            import logging
            logging.getLogger("argos.ui").exception("al cargar el grupo %s", gid)
            gr.Warning(f"Error al cargar el grupo: {ex}")
            return tuple(gr.update() for _ in salidas)

    def _cambiar_grupo(gid):
        md, badge = _avisos(gid)
        prompts = _opciones_prompts(gid)
        return (gr.update(choices=_opciones_versiones(gid), value=None),
                gr.update(choices=_opciones_versiones(gid, solo_editables=True), value=None),
                _tabla_versiones(gid), _tabla_lotes(gid), md, badge,
                # al entrar al grupo se precarga su primer prompt (los del grupo van primero)
                gr.update(choices=prompts, value=prompts[0][1] if prompts else None),
                gr.update(choices=_opciones_prompts(gid, True), value=None), _tabla_prompts(gid))
    salidas = [l_version, y_version, t_tabla, l_tabla, a_md, campana, l_prompt_sel, p_sel, p_tabla]
    grupo.change(al_cambiar_grupo, grupo, salidas)
    refrescar.click(lambda: gr.update(choices=_opciones_grupos()), None, grupo)
    # al abrir/recargar la página: lista de grupos fresca y, si ya hay grupo elegido, recargar sus datos
    def al_abrir(gid):
        return (gr.update(choices=_opciones_grupos()),) + tuple(al_cambiar_grupo(gid) if gid
                                                                else (gr.update() for _ in salidas))
    _app = gr.context.Context.root_block
    if _app is not None:
        _app.load(al_abrir, grupo, [grupo] + salidas)

    # sondeo cada 10 s: avance de lotes y campana de avisos
    def sondeo(gid):
        md, badge = _avisos(gid)
        return _tabla_lotes(gid), md, badge
    gr.Timer(10).tick(sondeo, grupo, [l_tabla, a_md, campana])
    campana.click(lambda gid: _avisos(gid), grupo, [a_md, campana])


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7861)
    a = p.parse_args()
    with gr.Blocks(title="Argos 2.0", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Argos 2.0")
        construir_menu_grupos()
    demo.queue().launch(server_name="0.0.0.0", server_port=a.port)


if __name__ == "__main__":
    main()
