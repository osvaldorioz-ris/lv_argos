"""Modelo de datos de Argos 2.0.

Grupo ──< TipoDocumento (grupo_id NULL = documento COMÚN: INE, recibo de luz, agua, teléfono…)
              └──< VersionDocumento (INE-E, INE-G, CFE-2024…)
                     ├──< ClaseCampo          (clases YOLO: nombre, curp, domicilio…)
                     ├──< ZonaPlantilla       (coordenadas de plantilla, antes templates.json)
                     ├──< ImagenEntrenamiento ──< Anotacion (bounding boxes del dataset YOLO)
                     └──< ModeloYolo          (cada entrenamiento = un best.pt registrado)
Grupo ──< Lote ──< Documento ──< ResultadoPagina ──< Deteccion
                      └── json_resultado (JSON final del documento)
Grupo ──< Notificacion  (aviso de lote terminado / entrenamiento terminado)
"""
from __future__ import annotations

import enum
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (JSON, Boolean, DateTime, Enum, Float, ForeignKey, Integer,
                        String, Text, UniqueConstraint, Index, text)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# JSONB en PostgreSQL (indexable), JSON en otros motores
JsonType = JSON().with_variant(JSONB(), "postgresql")


def ahora() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class EstadoLote(str, enum.Enum):
    BORRADOR = "borrador"          # el grupo está subiendo documentos
    EN_COLA = "en_cola"
    PROCESANDO = "procesando"
    COMPLETADO = "completado"
    CON_ERRORES = "con_errores"    # terminó, pero algún documento falló
    CANCELADO = "cancelado"


class EstadoDocumento(str, enum.Enum):
    PENDIENTE = "pendiente"
    PROCESANDO = "procesando"
    OK = "ok"
    ERROR = "error"


class EstadoModelo(str, enum.Enum):
    EN_COLA = "en_cola"
    ENTRENANDO = "entrenando"
    LISTO = "listo"
    ERROR = "error"


# ─────────────────────────── Grupos ───────────────────────────
class Grupo(Base):
    __tablename__ = "grupo"
    id: Mapped[int] = mapped_column(primary_key=True)
    clave: Mapped[str] = mapped_column(String(50), unique=True)
    nombre: Mapped[str] = mapped_column(String(200))
    email_notificacion: Mapped[Optional[str]] = mapped_column(String(255))
    webhook_notificacion: Mapped[Optional[str]] = mapped_column(String(500))
    activo: Mapped[bool] = mapped_column(Boolean, default=True)
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=ahora)

    tipos_propios: Mapped[list["TipoDocumento"]] = relationship(back_populates="grupo")
    lotes: Mapped[list["Lote"]] = relationship(back_populates="grupo")
    notificaciones: Mapped[list["Notificacion"]] = relationship(back_populates="grupo")


# ─────────────────── Tipos de documento y versiones ───────────────────
class TipoDocumento(Base):
    """Tipo lógico (INE, recibo de luz…). grupo_id NULL => común a todos los grupos."""
    __tablename__ = "tipo_documento"
    __table_args__ = (
        UniqueConstraint("grupo_id", "clave", name="uq_tipo_grupo_clave"),
        # NULL no choca en UNIQUE: índice parcial para que no se repita un tipo común
        Index("uq_tipo_comun_clave", "clave", unique=True,
              postgresql_where=text("grupo_id IS NULL"), sqlite_where=text("grupo_id IS NULL")),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    clave: Mapped[str] = mapped_column(String(50))          # "ine", "recibo_luz"
    nombre: Mapped[str] = mapped_column(String(200))
    grupo_id: Mapped[Optional[int]] = mapped_column(ForeignKey("grupo.id", ondelete="CASCADE"))
    descripcion: Mapped[Optional[str]] = mapped_column(Text)
    prompt_negocio: Mapped[Optional[str]] = mapped_column(Text)   # prompt LLM por defecto del tipo
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=ahora)

    grupo: Mapped[Optional[Grupo]] = relationship(back_populates="tipos_propios")
    versiones: Mapped[list["VersionDocumento"]] = relationship(
        back_populates="tipo", cascade="all, delete-orphan", order_by="VersionDocumento.id")

    @property
    def es_comun(self) -> bool:
        return self.grupo_id is None


class VersionDocumento(Base):
    """Versión/formato concreto de un tipo: INE modelo E, INE modelo G, recibo CFE 2024…"""
    __tablename__ = "version_documento"
    __table_args__ = (UniqueConstraint("tipo_id", "version", name="uq_version_tipo"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    tipo_id: Mapped[int] = mapped_column(ForeignKey("tipo_documento.id", ondelete="CASCADE"))
    version: Mapped[str] = mapped_column(String(50))         # "E", "G", "2024"
    descripcion: Mapped[Optional[str]] = mapped_column(Text)
    num_paginas: Mapped[int] = mapped_column(Integer, default=1)
    vigente_desde: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    activa: Mapped[bool] = mapped_column(Boolean, default=True)
    # modelo YOLO en uso para esta versión (el último entrenamiento "listo" que se promovió)
    modelo_activo_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("modelo_yolo.id", use_alter=True, name="fk_version_modelo_activo",
                   ondelete="SET NULL"))
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=ahora)

    tipo: Mapped[TipoDocumento] = relationship(back_populates="versiones")
    clases: Mapped[list["ClaseCampo"]] = relationship(
        back_populates="version", cascade="all, delete-orphan", order_by="ClaseCampo.indice")
    zonas: Mapped[list["ZonaPlantilla"]] = relationship(
        back_populates="version", cascade="all, delete-orphan")
    imagenes: Mapped[list["ImagenEntrenamiento"]] = relationship(
        back_populates="version", cascade="all, delete-orphan")
    modelos: Mapped[list["ModeloYolo"]] = relationship(
        back_populates="version", foreign_keys="ModeloYolo.version_id",
        cascade="all, delete-orphan")
    modelo_activo: Mapped[Optional["ModeloYolo"]] = relationship(
        foreign_keys=[modelo_activo_id], post_update=True)

    @property
    def etiqueta(self) -> str:
        return f"{self.tipo.nombre} · v{self.version}"


class ClaseCampo(Base):
    """Clase YOLO = campo a extraer (nombre, CURP, clave de elector…). indice = id de clase en YOLO."""
    __tablename__ = "clase_campo"
    __table_args__ = (UniqueConstraint("version_id", "indice", name="uq_clase_indice"),
                      UniqueConstraint("version_id", "nombre", name="uq_clase_nombre"))
    id: Mapped[int] = mapped_column(primary_key=True)
    version_id: Mapped[int] = mapped_column(ForeignKey("version_documento.id", ondelete="CASCADE"))
    indice: Mapped[int] = mapped_column(Integer)
    nombre: Mapped[str] = mapped_column(String(100))
    descripcion: Mapped[Optional[str]] = mapped_column(Text)

    version: Mapped[VersionDocumento] = relationship(back_populates="clases")


class ZonaPlantilla(Base):
    """Zonas de plantilla dibujadas a mano (reemplaza templates.json). Respaldo si no hay YOLO."""
    __tablename__ = "zona_plantilla"
    id: Mapped[int] = mapped_column(primary_key=True)
    version_id: Mapped[int] = mapped_column(ForeignKey("version_documento.id", ondelete="CASCADE"))
    pagina: Mapped[int] = mapped_column(Integer, default=1)
    orden: Mapped[int] = mapped_column(Integer, default=0)
    clase_id: Mapped[Optional[int]] = mapped_column(ForeignKey("clase_campo.id", ondelete="SET NULL"))
    x1: Mapped[int] = mapped_column(Integer)
    y1: Mapped[int] = mapped_column(Integer)
    x2: Mapped[int] = mapped_column(Integer)
    y2: Mapped[int] = mapped_column(Integer)

    version: Mapped[VersionDocumento] = relationship(back_populates="zonas")


class ImagenEntrenamiento(Base):
    """Imagen (página) del dataset YOLO de una versión. La sube un grupo; si el tipo es común,
    sus anotaciones benefician a todos los grupos."""
    __tablename__ = "imagen_entrenamiento"
    id: Mapped[int] = mapped_column(primary_key=True)
    version_id: Mapped[int] = mapped_column(ForeignKey("version_documento.id", ondelete="CASCADE"))
    grupo_id: Mapped[Optional[int]] = mapped_column(ForeignKey("grupo.id", ondelete="SET NULL"))
    ruta: Mapped[str] = mapped_column(String(500))
    pagina: Mapped[int] = mapped_column(Integer, default=1)
    ancho: Mapped[int] = mapped_column(Integer)
    alto: Mapped[int] = mapped_column(Integer)
    particion: Mapped[str] = mapped_column(String(10), default="train")  # train | val
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=ahora)

    version: Mapped[VersionDocumento] = relationship(back_populates="imagenes")
    anotaciones: Mapped[list["Anotacion"]] = relationship(
        back_populates="imagen", cascade="all, delete-orphan")


class Anotacion(Base):
    """Bounding box de entrenamiento en píxeles absolutos (x1,y1,x2,y2).
    El formato YOLO normalizado (cx,cy,w,h) se genera al exportar el dataset."""
    __tablename__ = "anotacion"
    id: Mapped[int] = mapped_column(primary_key=True)
    imagen_id: Mapped[int] = mapped_column(ForeignKey("imagen_entrenamiento.id", ondelete="CASCADE"))
    clase_id: Mapped[int] = mapped_column(ForeignKey("clase_campo.id", ondelete="CASCADE"))
    x1: Mapped[float] = mapped_column(Float)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)

    imagen: Mapped[ImagenEntrenamiento] = relationship(back_populates="anotaciones")
    clase: Mapped[ClaseCampo] = relationship()


class ModeloYolo(Base):
    """Un entrenamiento YOLO de una versión de documento (pesos best.pt + métricas)."""
    __tablename__ = "modelo_yolo"
    id: Mapped[int] = mapped_column(primary_key=True)
    version_id: Mapped[int] = mapped_column(ForeignKey("version_documento.id", ondelete="CASCADE"))
    grupo_id: Mapped[Optional[int]] = mapped_column(ForeignKey("grupo.id", ondelete="SET NULL"))
    estado: Mapped[EstadoModelo] = mapped_column(Enum(EstadoModelo, native_enum=False, length=20),
                                                 default=EstadoModelo.EN_COLA)
    modelo_base: Mapped[str] = mapped_column(String(100), default="yolo26n.pt")
    epocas: Mapped[int] = mapped_column(Integer, default=100)
    tam_imagen: Mapped[int] = mapped_column(Integer, default=1024)
    ruta_pesos: Mapped[Optional[str]] = mapped_column(String(500))
    clases_snapshot: Mapped[Optional[list]] = mapped_column(JsonType)  # clases con las que se entrenó
    metricas: Mapped[Optional[dict]] = mapped_column(JsonType)         # mAP50, mAP50-95…
    error: Mapped[Optional[str]] = mapped_column(Text)
    job_id: Mapped[Optional[str]] = mapped_column(String(100))
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=ahora)
    terminado_en: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))

    version: Mapped[VersionDocumento] = relationship(back_populates="modelos",
                                                     foreign_keys=[version_id])


# ─────────────────────────── Lotes ───────────────────────────
class Lote(Base):
    __tablename__ = "lote"
    id: Mapped[int] = mapped_column(primary_key=True)
    grupo_id: Mapped[int] = mapped_column(ForeignKey("grupo.id", ondelete="CASCADE"), index=True)
    nombre: Mapped[str] = mapped_column(String(200))
    estado: Mapped[EstadoLote] = mapped_column(Enum(EstadoLote, native_enum=False, length=20),
                                               default=EstadoLote.BORRADOR, index=True)
    opciones: Mapped[Optional[dict]] = mapped_column(JsonType)  # ocr_prompt, prompt_negocio, postprocesador…
    total: Mapped[int] = mapped_column(Integer, default=0)
    procesados: Mapped[int] = mapped_column(Integer, default=0)
    fallidos: Mapped[int] = mapped_column(Integer, default=0)
    job_id: Mapped[Optional[str]] = mapped_column(String(100))
    cancelar: Mapped[bool] = mapped_column(Boolean, default=False)
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=ahora)
    iniciado_en: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))
    terminado_en: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))

    grupo: Mapped[Grupo] = relationship(back_populates="lotes")
    documentos: Mapped[list["Documento"]] = relationship(
        back_populates="lote", cascade="all, delete-orphan", order_by="Documento.id")


class Documento(Base):
    """Archivo a escanear dentro de un lote, con su versión de documento y su JSON resultante."""
    __tablename__ = "documento"
    id: Mapped[int] = mapped_column(primary_key=True)
    lote_id: Mapped[int] = mapped_column(ForeignKey("lote.id", ondelete="CASCADE"), index=True)
    grupo_id: Mapped[int] = mapped_column(ForeignKey("grupo.id", ondelete="CASCADE"), index=True)
    version_id: Mapped[int] = mapped_column(ForeignKey("version_documento.id"))
    nombre_original: Mapped[str] = mapped_column(String(300))
    ruta: Mapped[str] = mapped_column(String(500))
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    estado: Mapped[EstadoDocumento] = mapped_column(
        Enum(EstadoDocumento, native_enum=False, length=20), default=EstadoDocumento.PENDIENTE)
    modelo_usado_id: Mapped[Optional[int]] = mapped_column(ForeignKey("modelo_yolo.id", ondelete="SET NULL"))
    json_resultado: Mapped[Optional[dict]] = mapped_column(JsonType)
    error: Mapped[Optional[str]] = mapped_column(Text)
    segundos: Mapped[Optional[float]] = mapped_column(Float)
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=ahora)
    procesado_en: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True))

    lote: Mapped[Lote] = relationship(back_populates="documentos")
    version: Mapped[VersionDocumento] = relationship()
    paginas: Mapped[list["ResultadoPagina"]] = relationship(
        back_populates="documento", cascade="all, delete-orphan", order_by="ResultadoPagina.pagina")


class ResultadoPagina(Base):
    __tablename__ = "resultado_pagina"
    __table_args__ = (UniqueConstraint("documento_id", "pagina", name="uq_resultado_pagina"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    documento_id: Mapped[int] = mapped_column(ForeignKey("documento.id", ondelete="CASCADE"))
    pagina: Mapped[int] = mapped_column(Integer)
    texto_ocr_crudo: Mapped[Optional[str]] = mapped_column(Text)
    json_final: Mapped[Optional[dict]] = mapped_column(JsonType)
    origen_zonas: Mapped[str] = mapped_column(String(20), default="yolo")  # yolo | plantilla | pagina_completa

    documento: Mapped[Documento] = relationship(back_populates="paginas")
    detecciones: Mapped[list["Deteccion"]] = relationship(
        back_populates="pagina_rel", cascade="all, delete-orphan")


class Deteccion(Base):
    """Caja detectada por YOLO en inferencia (antes iba al _debug.json)."""
    __tablename__ = "deteccion"
    id: Mapped[int] = mapped_column(primary_key=True)
    resultado_pagina_id: Mapped[int] = mapped_column(ForeignKey("resultado_pagina.id", ondelete="CASCADE"))
    clase_id: Mapped[Optional[int]] = mapped_column(ForeignKey("clase_campo.id", ondelete="SET NULL"))
    clase_nombre: Mapped[str] = mapped_column(String(100))
    confianza: Mapped[Optional[float]] = mapped_column(Float)
    x1: Mapped[float] = mapped_column(Float)
    y1: Mapped[float] = mapped_column(Float)
    x2: Mapped[float] = mapped_column(Float)
    y2: Mapped[float] = mapped_column(Float)
    texto: Mapped[Optional[str]] = mapped_column(Text)

    pagina_rel: Mapped[ResultadoPagina] = relationship(back_populates="detecciones")


class PromptNegocio(Base):
    """Prompt de negocio (post-procesador LLM) de un grupo. grupo_id NULL = disponible para todos."""
    __tablename__ = "prompt_negocio"
    __table_args__ = (
        UniqueConstraint("grupo_id", "nombre", name="uq_prompt_grupo_nombre"),
        Index("uq_prompt_comun_nombre", "nombre", unique=True,
              postgresql_where=text("grupo_id IS NULL"), sqlite_where=text("grupo_id IS NULL")),
    )
    id: Mapped[int] = mapped_column(primary_key=True)
    grupo_id: Mapped[Optional[int]] = mapped_column(ForeignKey("grupo.id", ondelete="CASCADE"), index=True)
    nombre: Mapped[str] = mapped_column(String(200))
    descripcion: Mapped[Optional[str]] = mapped_column(Text)
    contenido: Mapped[str] = mapped_column(Text)
    activo: Mapped[bool] = mapped_column(Boolean, default=True)
    creado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=ahora)
    actualizado_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=ahora, onupdate=ahora)

    @property
    def etiqueta(self) -> str:
        return ("🌐 " if self.grupo_id is None else "📁 ") + self.nombre


class Notificacion(Base):
    __tablename__ = "notificacion"
    __table_args__ = (Index("ix_notif_grupo_leida", "grupo_id", "leida"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    grupo_id: Mapped[int] = mapped_column(ForeignKey("grupo.id", ondelete="CASCADE"))
    lote_id: Mapped[Optional[int]] = mapped_column(ForeignKey("lote.id", ondelete="CASCADE"))
    modelo_id: Mapped[Optional[int]] = mapped_column(ForeignKey("modelo_yolo.id", ondelete="CASCADE"))
    titulo: Mapped[str] = mapped_column(String(200))
    mensaje: Mapped[str] = mapped_column(Text)
    leida: Mapped[bool] = mapped_column(Boolean, default=False)
    email_enviado: Mapped[bool] = mapped_column(Boolean, default=False)
    creada_en: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=ahora)

    grupo: Mapped[Grupo] = relationship(back_populates="notificaciones")
