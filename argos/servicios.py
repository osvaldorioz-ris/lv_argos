"""Operaciones de negocio que usa la UI (y que podría usar una API REST)."""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import zipfile
from pathlib import Path

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from . import tasks
from .models import (Documento, EstadoDocumento, EstadoLote, EstadoModelo, Grupo, Lote,
                     ModeloYolo, Notificacion, PromptNegocio, TipoDocumento, VersionDocumento,
                     ZonaPlantilla)

DATA_DIR = Path(os.environ.get("ARGOS_DATA_DIR", "./argos_data"))
EXT_VALIDAS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}


# ───────────────────────── grupos ─────────────────────────
def crear_grupo(s: Session, clave: str, nombre: str, email: str | None = None,
                webhook: str | None = None) -> Grupo:
    g = Grupo(clave=clave.strip().lower(), nombre=nombre.strip(),
              email_notificacion=email or None, webhook_notificacion=webhook or None)
    s.add(g)
    s.flush()
    return g


def listar_grupos(s: Session) -> list[Grupo]:
    return list(s.scalars(select(Grupo).where(Grupo.activo).order_by(Grupo.nombre)))


# ─────────────────── tipos y versiones ───────────────────
def crear_tipo(s: Session, clave: str, nombre: str, grupo_id: int | None,
               prompt_negocio: str | None = None) -> TipoDocumento:
    """grupo_id=None => tipo COMÚN (visible para todos los grupos)."""
    t = TipoDocumento(clave=clave.strip().lower().replace(" ", "_"), nombre=nombre.strip(),
                      grupo_id=grupo_id, prompt_negocio=prompt_negocio)
    s.add(t)
    s.flush()
    return t


def crear_version(s: Session, tipo: TipoDocumento, version: str, num_paginas: int = 1,
                  descripcion: str | None = None, clases: list[str] | None = None) -> VersionDocumento:
    from .yolo import asegurar_clases
    v = VersionDocumento(tipo=tipo, version=version.strip(), num_paginas=num_paginas,
                         descripcion=descripcion)
    s.add(v)
    s.flush()
    if clases:
        asegurar_clases(s, v, clases)
    return v


def versiones_visibles(s: Session, grupo_id: int) -> list[VersionDocumento]:
    """Versiones activas de los tipos comunes + los tipos propios del grupo."""
    q = (select(VersionDocumento).join(TipoDocumento)
         .where(VersionDocumento.activa,
                or_(TipoDocumento.grupo_id.is_(None), TipoDocumento.grupo_id == grupo_id))
         .options(selectinload(VersionDocumento.tipo))
         .order_by(TipoDocumento.grupo_id.is_not(None), TipoDocumento.nombre, VersionDocumento.version))
    return list(s.scalars(q))


def puede_usar_version(s: Session, grupo_id: int, version_id: int) -> bool:
    v = s.get(VersionDocumento, version_id)
    return v is not None and v.tipo.grupo_id in (None, grupo_id)


def puede_editar_version(s: Session, grupo_id: int, version_id: int) -> bool:
    """Los tipos comunes los administra el rol admin; un grupo solo edita los suyos.
    (Ajustable: si se quiere que cualquier grupo anote comunes, regresar puede_usar_version)."""
    v = s.get(VersionDocumento, version_id)
    return v is not None and v.tipo.grupo_id == grupo_id


def guardar_zonas(s: Session, version_id: int, pagina: int, cajas: list[list[int]]) -> int:
    """Reemplaza las zonas de plantilla de una página (antes: templates.json)."""
    s.query(ZonaPlantilla).filter_by(version_id=version_id, pagina=pagina).delete()
    for i, (x1, y1, x2, y2) in enumerate(cajas):
        s.add(ZonaPlantilla(version_id=version_id, pagina=pagina, orden=i,
                            x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2)))
    return len(cajas)


def solicitar_entrenamiento(s: Session, grupo_id: int, version_id: int, epocas: int = 100,
                            modelo_base: str = "yolo26n.pt", tam_imagen: int = 1024) -> ModeloYolo:
    if not puede_editar_version(s, grupo_id, version_id):
        raise PermissionError("Este grupo no puede entrenar esa versión.")
    m = ModeloYolo(version_id=version_id, grupo_id=grupo_id, epocas=epocas,
                   modelo_base=modelo_base, tam_imagen=tam_imagen, estado=EstadoModelo.EN_COLA)
    s.add(m)
    s.flush()
    m.job_id = tasks.encolar(tasks.entrenar_modelo, m.id, cola="argos-yolo")
    return m


# ───────────────────────── lotes ─────────────────────────
def _sha256(ruta: str) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def archivos_de_carpeta(carpeta: str, subcarpetas: bool = False) -> list[str]:
    """Archivos válidos de una carpeta del equipo donde corre Argos (como scan_folder de gradio_linux.py)."""
    p = Path(os.path.expanduser(carpeta.strip()))
    if not p.is_dir():
        raise ValueError(f"Carpeta no encontrada: {p}")
    it = p.rglob("*") if subcarpetas else p.iterdir()
    return sorted(str(f) for f in it if f.is_file() and f.suffix.lower() in EXT_VALIDAS)


def crear_lote(s: Session, grupo_id: int, nombre: str, opciones: dict | None = None) -> Lote:
    l = Lote(grupo_id=grupo_id, nombre=nombre.strip() or "Lote", opciones=opciones or {})
    s.add(l)
    s.flush()
    return l


def agregar_documentos(s: Session, lote: Lote, version_id: int, rutas: list[str]) -> list[Documento]:
    if lote.estado != EstadoLote.BORRADOR:
        raise ValueError("Solo se agregan documentos a un lote en borrador.")
    if not puede_usar_version(s, lote.grupo_id, version_id):
        raise PermissionError("Versión de documento no disponible para este grupo.")
    destino = DATA_DIR / "grupos" / str(lote.grupo_id) / "lotes" / str(lote.id)
    destino.mkdir(parents=True, exist_ok=True)
    docs = []
    base = len(lote.documentos)
    for r in rutas:
        p = Path(r)
        if p.suffix.lower() not in EXT_VALIDAS:
            continue
        final = destino / f"{base + len(docs) + 1:05d}_{p.name}"
        shutil.copy2(p, final)
        d = Documento(lote=lote, grupo_id=lote.grupo_id, version_id=version_id,
                      nombre_original=p.name, ruta=str(final), sha256=_sha256(str(final)))
        s.add(d)
        docs.append(d)
    s.flush()
    lote.total = len(lote.documentos)
    return docs


def enviar_lote(s: Session, lote: Lote) -> str | None:
    if not lote.documentos:
        raise ValueError("El lote no tiene documentos.")
    lote.estado = EstadoLote.EN_COLA
    lote.total = len(lote.documentos)
    lote.cancelar = False
    s.flush()
    s.commit()  # el worker debe ver el lote antes de tomarlo
    lote.job_id = tasks.encolar(tasks.procesar_lote, lote.id)
    return lote.job_id


def reintentar_fallidos(s: Session, lote: Lote) -> str | None:
    lote.estado = EstadoLote.EN_COLA
    lote.cancelar = False
    s.commit()
    lote.job_id = tasks.encolar(tasks.procesar_lote, lote.id, True)
    return lote.job_id


def borrar_lote(s: Session, grupo_id: int, lote_id: int) -> str:
    """Borra el lote con sus documentos, resultados, detecciones, avisos y archivos subidos."""
    lote = s.get(Lote, lote_id)
    if lote is None or lote.grupo_id != grupo_id:
        raise PermissionError("Lote no encontrado en este grupo.")
    if lote.estado in (EstadoLote.EN_COLA, EstadoLote.PROCESANDO):
        raise ValueError("El lote se está procesando; cancélalo y espera a que se detenga para borrarlo.")
    nombre = lote.nombre
    s.query(Notificacion).filter_by(lote_id=lote_id).delete()
    s.delete(lote)
    s.flush()
    shutil.rmtree(DATA_DIR / "grupos" / str(grupo_id) / "lotes" / str(lote_id), ignore_errors=True)
    return nombre


def cancelar_lote(s: Session, lote: Lote) -> None:
    lote.cancelar = True


def lotes_del_grupo(s: Session, grupo_id: int, limite: int = 50) -> list[Lote]:
    return list(s.scalars(select(Lote).where(Lote.grupo_id == grupo_id)
                          .order_by(Lote.id.desc()).limit(limite)))


def zip_resultados(s: Session, lote: Lote) -> bytes:
    """ZIP con un JSON por documento + _resumen.json, armado desde la BD."""
    buf = io.BytesIO()
    resumen = []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for d in lote.documentos:
            resumen.append({"documento_id": d.id, "archivo": d.nombre_original,
                            "tipo": d.version.tipo.clave, "version": d.version.version,
                            "estado": d.estado.value, "error": d.error, "segundos": d.segundos})
            if d.json_resultado is not None:
                z.writestr(f"{d.id:05d}_{Path(d.nombre_original).stem}.json",
                           json.dumps(d.json_resultado, ensure_ascii=False, indent=2))
        z.writestr("_resumen.json", json.dumps({"lote": lote.nombre, "estado": lote.estado.value,
                                                "documentos": resumen}, ensure_ascii=False, indent=2))
    return buf.getvalue()


# ───────────────────────── notificaciones ─────────────────────────
def notificaciones(s: Session, grupo_id: int, solo_no_leidas: bool = False) -> list[Notificacion]:
    q = select(Notificacion).where(Notificacion.grupo_id == grupo_id)
    if solo_no_leidas:
        q = q.where(Notificacion.leida.is_(False))
    return list(s.scalars(q.order_by(Notificacion.id.desc()).limit(50)))


def no_leidas(s: Session, grupo_id: int) -> int:
    return s.scalar(select(func.count()).select_from(Notificacion)
                    .where(Notificacion.grupo_id == grupo_id, Notificacion.leida.is_(False)))


def marcar_leidas(s: Session, grupo_id: int) -> None:
    s.query(Notificacion).filter_by(grupo_id=grupo_id, leida=False).update({"leida": True})


# ───────────────────────── prompts por grupo ─────────────────────────
def prompts_visibles(s: Session, grupo_id: int) -> list[PromptNegocio]:
    """Prompts activos del grupo primero, luego los comunes (grupo_id NULL)."""
    q = (select(PromptNegocio)
         .where(PromptNegocio.activo,
                or_(PromptNegocio.grupo_id == grupo_id, PromptNegocio.grupo_id.is_(None)))
         .order_by(PromptNegocio.grupo_id.is_(None), PromptNegocio.nombre))
    return list(s.scalars(q))


def guardar_prompt(s: Session, grupo_id: int | None, nombre: str, contenido: str,
                   descripcion: str | None = None) -> PromptNegocio:
    """Crea o actualiza (por nombre dentro del grupo) un prompt."""
    nombre, contenido = nombre.strip(), contenido.strip()
    if not nombre or not contenido:
        raise ValueError("El prompt necesita nombre y contenido.")
    p = s.scalar(select(PromptNegocio).where(
        PromptNegocio.nombre == nombre,
        PromptNegocio.grupo_id.is_(None) if grupo_id is None else PromptNegocio.grupo_id == grupo_id))
    if p is None:
        p = PromptNegocio(grupo_id=grupo_id, nombre=nombre)
        s.add(p)
    p.contenido, p.descripcion, p.activo = contenido, descripcion or p.descripcion, True
    s.flush()
    return p


def prompt_de_grupo(s: Session, grupo_id: int, prompt_id: int) -> PromptNegocio:
    p = s.get(PromptNegocio, prompt_id)
    if p is None or not p.activo or p.grupo_id not in (None, grupo_id):
        raise PermissionError("Prompt no disponible para este grupo.")
    return p


def desactivar_prompt(s: Session, grupo_id: int, prompt_id: int, admin: bool = False) -> None:
    p = s.get(PromptNegocio, prompt_id)
    if p is None or (p.grupo_id != grupo_id and not (admin and p.grupo_id is None)):
        raise PermissionError("Este grupo no puede borrar ese prompt.")
    p.activo = False
