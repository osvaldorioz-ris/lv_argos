"""Conexión a BD. Se lee de variables de entorno o del archivo .env (el mismo de gradio_linux.py).

Opción A, por partes (recomendada: la contraseña se escapa sola):
    ARGOS_DB_HOST=psql-servidor.postgres.database.azure.com
    ARGOS_DB_PORT=5432
    ARGOS_DB_NAME=coda
    ARGOS_DB_USER=codaadmin
    ARGOS_DB_PASSWORD=...
    ARGOS_DB_SSLMODE=require        # Azure exige SSL
Opción B, URL completa (tiene prioridad):
    ARGOS_DB_URL=postgresql+psycopg://usuario:clave@host:5432/bd?sslmode=require
Sin nada configurado usa sqlite:///argos.db (desarrollo).

Esquema (solo PostgreSQL): las tablas viven en el esquema ARGOS_DB_SCHEMA (default "argos"),
no en public. init_db() lo crea si no existe.
"""
import os
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote_plus

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker



def _cargar_env() -> None:
    """Carga .env del directorio actual o de la raíz del proyecto, sin pisar variables ya definidas."""
    for ruta in (Path.cwd() / ".env", Path(__file__).resolve().parent.parent / ".env"):
        if ruta.is_file():
            for linea in ruta.read_text(encoding="utf-8").splitlines():
                linea = linea.strip()
                if linea and not linea.startswith("#") and "=" in linea:
                    k, v = linea.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
            break


def _url() -> str:
    if os.environ.get("ARGOS_DB_URL"):
        return os.environ["ARGOS_DB_URL"]
    host = os.environ.get("ARGOS_DB_HOST")
    if not host:
        return "sqlite:///argos.db"
    return (f"postgresql+psycopg://{quote_plus(os.environ.get('ARGOS_DB_USER', 'postgres'))}"
            f":{quote_plus(os.environ.get('ARGOS_DB_PASSWORD', ''))}@{host}"
            f":{os.environ.get('ARGOS_DB_PORT', '5432')}/{os.environ.get('ARGOS_DB_NAME', 'postgres')}"
            f"?sslmode={os.environ.get('ARGOS_DB_SSLMODE', 'require')}")


_cargar_env()
DB_URL = _url()

ES_POSTGRES = DB_URL.startswith("postgresql")
SCHEMA = os.environ.get("ARGOS_DB_SCHEMA", "argos") if ES_POSTGRES else None

engine = create_engine(DB_URL, pool_pre_ping=True, future=True)
if SCHEMA:
    # Los modelos no fijan esquema; aquí se traduce "sin esquema" → argos en DDL y en consultas.
    engine = engine.execution_options(schema_translate_map={None: SCHEMA})

if DB_URL.startswith("sqlite"):
    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _):
        dbapi_conn.execute("PRAGMA foreign_keys=ON")

SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)


@contextmanager
def session_scope():
    s = SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def init_db() -> None:
    """Crea todas las tablas que no existan (para producción, usar Alembic)."""
    from . import models  # noqa: F401  registra los modelos
    if SCHEMA:
        from sqlalchemy import text
        with engine.begin() as c:
            c.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{SCHEMA}"'))
        try:  # si aún hay tablas de Argos en public, se mudan solas al primer arranque
            movidas = mover_desde_public()
            if movidas:
                print(f"Tablas movidas de public a {SCHEMA}: {', '.join(movidas)}")
        except RuntimeError as e:
            print(f"⚠ No se movieron tablas de public: {e}")
    models.Base.metadata.create_all(engine)


def mover_desde_public() -> list[str]:
    """Mueve las tablas de Argos que estén en public al esquema SCHEMA (conserva datos,
    índices y secuencias). Si en SCHEMA ya existen tablas vacías con el mismo nombre
    (p. ej. creadas por un init previo, solo con catálogos sembrados), se eliminan antes;
    si en SCHEMA ya hay datos de usuario (grupos, lotes, prompts…), aborta sin tocar nada."""
    if not SCHEMA:
        raise RuntimeError("Solo aplica a PostgreSQL.")
    if SCHEMA == "public":
        return []
    from sqlalchemy import inspect, text
    from . import models
    nombres = [t.name for t in models.Base.metadata.sorted_tables]
    insp = inspect(engine)
    en_public = set(insp.get_table_names(schema="public")) & set(nombres)
    if not en_public:
        return []
    en_destino = set(insp.get_table_names(schema=SCHEMA)) & set(nombres)
    movidas = []
    with engine.begin() as c:
        c.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{SCHEMA}"'))
        datos_usuario = {"grupo", "lote", "documento", "prompt_negocio", "imagen_entrenamiento",
                         "modelo_yolo", "notificacion"}
        for n in en_destino & datos_usuario:
            if c.execute(text(f'SELECT count(*) FROM "{SCHEMA}"."{n}"')).scalar():
                raise RuntimeError(f'"{SCHEMA}.{n}" ya tiene datos; revisa antes de mover.')
        for n in reversed(nombres):  # hijas primero
            if n in en_destino:
                c.execute(text(f'DROP TABLE "{SCHEMA}"."{n}" CASCADE'))
        for n in nombres:
            if n in en_public:
                c.execute(text(f'ALTER TABLE public."{n}" SET SCHEMA "{SCHEMA}"'))
                movidas.append(n)
    return movidas
