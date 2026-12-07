"""Procesa un Documento: páginas -> zonas (YOLO de la versión, si no plantilla, si no página
completa) -> recorte con padding -> GLM-OCR -> post-procesador -> BD."""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from sqlalchemy.orm import Session

from . import ocr_engine, yolo
from .models import Deteccion, Documento, EstadoDocumento, ResultadoPagina

PADDING = int(os.environ.get("ARGOS_CROP_PADDING", "15"))
YOLO_CONF = float(os.environ.get("ARGOS_YOLO_CONF", "0.25"))


def cargar_paginas(ruta: str) -> list[Image.Image]:
    if Path(ruta).suffix.lower() == ".pdf":
        from pdf2image import convert_from_path
        return convert_from_path(ruta)
    return [Image.open(ruta).convert("RGB")]


def _zonas(documento: Documento, img: Image.Image, pagina: int) -> tuple[str, list[dict]]:
    version = documento.version
    modelo = version.modelo_activo
    if modelo is not None and modelo.ruta_pesos:
        documento.modelo_usado_id = modelo.id
        dets = yolo.detectar(modelo.ruta_pesos, img, conf=YOLO_CONF)
        if dets:
            return "yolo", dets
    zonas = [z for z in version.zonas if z.pagina == pagina] or [z for z in version.zonas if z.pagina == 1]
    if zonas:
        zonas.sort(key=lambda z: z.orden)
        nombres = {c.id: c.nombre for c in version.clases}
        return "plantilla", [{"clase": nombres.get(z.clase_id, f"zona_{z.orden}"), "confianza": None,
                              "box": [z.x1, z.y1, z.x2, z.y2]} for z in zonas]
    # Sin modelo entrenado: se usan las cajas anotadas de la imagen de referencia más reciente,
    # escaladas al tamaño de la página (sirve para documentos de formato fijo como la INE).
    ref = next((i for i in sorted(version.imagenes, key=lambda i: -i.id) if i.anotaciones), None)
    if ref is not None:
        fx, fy = img.width / ref.ancho, img.height / ref.alto
        return "anotacion", [{"clase": a.clase.nombre, "confianza": None,
                              "box": [a.x1 * fx, a.y1 * fy, a.x2 * fx, a.y2 * fy]}
                             for a in sorted(ref.anotaciones, key=lambda a: (a.y1, a.x1))]
    return "pagina_completa", [{"clase": "pagina", "confianza": None,
                                "box": [0, 0, img.width, img.height]}]


def procesar_documento(s: Session, documento: Documento, opciones: dict) -> None:
    t0 = time.time()
    documento.estado = EstadoDocumento.PROCESANDO
    documento.paginas.clear()
    s.flush()
    ocr_prompt = opciones.get("ocr_prompt", "")
    prompt_negocio = (opciones.get("prompt_negocio")
                      or documento.version.tipo.prompt_negocio or "")
    postproc = opciones.get("postprocesador")  # None => ARGOS_POSTPROC
    clases = {c.nombre: c.id for c in documento.version.clases}

    salida = {"archivo": documento.nombre_original,
              "tipo": documento.version.tipo.clave,
              "version": documento.version.version,
              "paginas": []}
    for n, img in enumerate(cargar_paginas(documento.ruta), start=1):
        origen, dets = _zonas(documento, img, n)
        rp = ResultadoPagina(pagina=n, origen_zonas=origen)
        documento.paginas.append(rp)
        textos, campos = [], {}
        for d in dets:
            x1, y1, x2, y2 = map(int, d["box"])
            crop = img.crop((max(0, x1 - PADDING), max(0, y1 - PADDING),
                             min(img.width, x2 + PADDING), min(img.height, y2 + PADDING)))
            if crop.width < 4 or crop.height < 4:
                continue
            texto = ocr_engine.ocr(crop, ocr_prompt)
            textos.append(texto)
            if origen in ("yolo", "anotacion") or not d["clase"].startswith("zona_"):
                if d["clase"] != "pagina":
                    campos.setdefault(d["clase"], []).append(texto)
            rp.detecciones.append(Deteccion(
                clase_id=clases.get(d["clase"]), clase_nombre=d["clase"],
                confianza=d.get("confianza"), x1=x1, y1=y1, x2=x2, y2=y2, texto=texto))
        crudo = "\n".join(textos)
        if campos:
            # cada texto ya viene etiquetado con su clase (YOLO o anotación); así va al LLM
            crudo = "\n".join(f"{k}: {' | '.join(v)}" for k, v in campos.items())
        rp.texto_ocr_crudo = crudo
        if campos and (postproc or ocr_engine.POSTPROC) == "none":
            # sin LLM: el JSON es directamente {clase: texto OCR}
            rp.json_final = {k: " ".join(v) for k, v in campos.items()}
        else:
            rp.json_final = ocr_engine.postprocesar(crudo, prompt_negocio, postproc)
        salida["paginas"].append({"pagina": n, "origen_zonas": origen,
                                  "campos": {k: " ".join(v) for k, v in campos.items()} or None,
                                  "json_final": rp.json_final})
    documento.json_resultado = salida
    documento.estado = EstadoDocumento.OK
    documento.error = None
    documento.segundos = round(time.time() - t0, 2)
    documento.procesado_en = datetime.now(timezone.utc)
