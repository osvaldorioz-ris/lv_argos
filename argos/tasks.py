"""Trabajos del flujo alterno (worker RQ). La UI solo encola; el worker (GPU) procesa.

Arranque del worker (un solo proceso para no cargar GLM-OCR/YOLO dos veces en la RTX):
    ARGOS_DB_URL=... rq worker argos-yolo argos-ocr --url redis://localhost:6379/0
Sin Redis (desarrollo): ARGOS_COLA=hilo ejecuta en un hilo dentro del proceso de la UI.
"""
from __future__ import annotations

import logging
import os
import threading
import traceback
from datetime import datetime, timezone

from .db import session_scope
from .models import Documento, EstadoDocumento, EstadoLote, EstadoModelo, Lote, ModeloYolo

log = logging.getLogger("argos.tasks")
REDIS_URL = os.environ.get("ARGOS_REDIS_URL", "redis://localhost:6379/0")
MODO_COLA = os.environ.get("ARGOS_COLA", "rq")   # rq | hilo | sincrono


def _ahora():
    return datetime.now(timezone.utc)


# ───────────────────────── encolado ─────────────────────────
def encolar(func, *args, cola: str = "argos-ocr") -> str | None:
    if MODO_COLA == "sincrono":
        func(*args)
        return None
    if MODO_COLA == "hilo":
        t = threading.Thread(target=func, args=args, daemon=True)
        t.start()
        return f"hilo-{t.ident}"
    from redis import Redis
    from rq import Queue
    q = Queue(cola, connection=Redis.from_url(REDIS_URL), default_timeout=6 * 3600)
    return q.enqueue(func, *args).id


# ───────────────────────── lotes ─────────────────────────
def procesar_lote(lote_id: int, solo_fallidos: bool = False) -> None:
    from . import notificar, pipeline
    with session_scope() as s:
        lote = s.get(Lote, lote_id)
        lote.estado = EstadoLote.PROCESANDO
        lote.iniciado_en = lote.iniciado_en or _ahora()
        ids = [d.id for d in lote.documentos
               if not solo_fallidos or d.estado == EstadoDocumento.ERROR]
        opciones = lote.opciones or {}

    for doc_id in ids:
        with session_scope() as s:
            if s.get(Lote, lote_id).cancelar:
                break
            doc = s.get(Documento, doc_id)
            try:
                with s.begin_nested():
                    pipeline.procesar_documento(s, doc, opciones)
            except Exception as e:
                log.exception("documento %s falló", doc_id)
                doc.estado = EstadoDocumento.ERROR
                doc.error = f"{e}\n{traceback.format_exc(limit=3)}"
            lote = s.get(Lote, lote_id)
            lote.procesados = sum(d.estado in (EstadoDocumento.OK, EstadoDocumento.ERROR)
                                  for d in lote.documentos)
            lote.fallidos = sum(d.estado == EstadoDocumento.ERROR for d in lote.documentos)

    with session_scope() as s:
        lote = s.get(Lote, lote_id)
        ok = sum(d.estado == EstadoDocumento.OK for d in lote.documentos)
        if lote.cancelar:
            lote.estado = EstadoLote.CANCELADO
        elif lote.fallidos:
            lote.estado = EstadoLote.CON_ERRORES
        else:
            lote.estado = EstadoLote.COMPLETADO
        lote.terminado_en = _ahora()
        notificar.avisar(
            s, lote.grupo,
            titulo=f"Lote «{lote.nombre}» {lote.estado.value.replace('_', ' ')}",
            mensaje=(f"{ok} de {lote.total} documentos procesados correctamente"
                     + (f", {lote.fallidos} con error" if lote.fallidos else "")
                     + ". Los JSON están listos para descargar en Argos (Grupos › Lotes)."),
            lote_id=lote.id)


# ───────────────────────── YOLO ─────────────────────────
def entrenar_modelo(modelo_id: int, activar: bool = True) -> None:
    from . import notificar, yolo
    with session_scope() as s:
        m = s.get(ModeloYolo, modelo_id)
        m.estado = EstadoModelo.ENTRENANDO
    with session_scope() as s:
        m = s.get(ModeloYolo, modelo_id)
        try:
            yolo.entrenar(s, m)
            m.estado = EstadoModelo.LISTO
            if activar:
                m.version.modelo_activo = m
        except Exception as e:
            log.exception("entrenamiento %s falló", modelo_id)
            m.estado = EstadoModelo.ERROR
            m.error = str(e)
        m.terminado_en = _ahora()
        if m.grupo_id:
            from .models import Grupo
            notificar.avisar(s, s.get(Grupo, m.grupo_id),
                             titulo=f"Modelo YOLO {m.version.etiqueta}: {m.estado.value}",
                             mensaje=(f"mAP50-95: {m.metricas.get('metrics/mAP50-95(B)', 's/d')}"
                                      if m.metricas else (m.error or "")),
                             modelo_id=m.id)
