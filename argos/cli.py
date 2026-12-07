"""Utilidades de línea de comandos.

  python -m argos.cli mover-esquema                # (una vez) mueve tablas de public a argos
  python -m argos.cli estado                       # BD, esquema y registros por tabla
  python -m argos.cli init                         # crea tablas y siembra documentos comunes
  python -m argos.cli comunes                      # siembra documentos comunes (INE, recibos…)
  python -m argos.cli grupo CLAVE "Nombre" [--email x@y] [--webhook URL]
  python -m argos.cli migrar-templates templates.json [--grupo CLAVE] [--tipo ine] [--version G]
  python -m argos.cli importar-dataset ine G .   # carpeta con yolo_images/ + yolo_labels/
  python -m argos.cli registrar-pesos ine E weights/best.pt
  python -m argos.cli prompt "INE domicilio" prompt_ine.txt --grupo credito   # sin --grupo = común
  python -m argos.cli lote credito ine G /ruta/carpeta [--subcarpetas] [--prompt "INE domicilio"]
"""
import argparse
import json

from sqlalchemy import select

from . import servicios, yolo
from .db import init_db, session_scope
from .models import Grupo, TipoDocumento, VersionDocumento

# mismas clases y mismo orden que YOLO_CLASSES en gradio_coordenadas_wyolo2.py
CLASES_INE = ["foto", "nombre", "curp", "clave_elector", "domicilio", "vigencia", "firma",
              "codigo_qr", "sexo", "fecha_nacimiento", "ocr_zone", "logo", "otros"]

COMUNES = [
    ("ine", "INE / Credencial para votar", ["E", "G", "H"]),
    ("recibo_luz", "Recibo de luz (CFE)", ["1"]),
    ("recibo_agua", "Recibo de agua", ["1"]),
    ("recibo_telefono", "Recibo de teléfono", ["1"]),
    ("constancia_fiscal", "Constancia de Situación Fiscal", ["1"]),
    # sin YOLO ni zonas: OCR de la página completa + prompt (cartas, contratos, cualquier PDF)
    ("generico", "Documento genérico (página completa)", ["1"]),
]


def _version(s, clave_tipo: str, version: str, grupo: str | None = None) -> VersionDocumento:
    gid = s.scalar(select(Grupo.id).where(Grupo.clave == grupo)) if grupo else None
    t = s.scalar(select(TipoDocumento).where(
        TipoDocumento.clave == clave_tipo,
        TipoDocumento.grupo_id.is_(None) if gid is None else TipoDocumento.grupo_id == gid))
    if t is None:
        raise SystemExit(f"No existe el tipo '{clave_tipo}'")
    v = next((v for v in t.versiones if v.version == version), None)
    return v or servicios.crear_version(s, t, version)


def main(argv=None):
    p = argparse.ArgumentParser(prog="argos")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    sub.add_parser("comunes")
    sub.add_parser("mover-esquema", help="mueve las tablas de public al esquema argos (con sus datos)")
    sub.add_parser("estado", help="muestra a qué BD se conecta y cuántos registros hay por tabla")
    g = sub.add_parser("grupo"); g.add_argument("clave"); g.add_argument("nombre")
    g.add_argument("--email"); g.add_argument("--webhook")
    m = sub.add_parser("migrar-templates"); m.add_argument("archivo"); m.add_argument("--grupo")
    m.add_argument("--tipo", help="tipo destino para TODAS las plantillas (ej. ine)")
    m.add_argument("--version", help="versión destino (default: la primera del tipo)")
    d = sub.add_parser("importar-dataset"); d.add_argument("tipo"); d.add_argument("version")
    d.add_argument("carpeta"); d.add_argument("--grupo")
    w = sub.add_parser("registrar-pesos"); w.add_argument("tipo"); w.add_argument("version")
    w.add_argument("pesos"); w.add_argument("--grupo")
    pr = sub.add_parser("prompt", help="carga un prompt (.txt) a un grupo; --comun para todos")
    pr.add_argument("nombre"); pr.add_argument("archivo"); pr.add_argument("--grupo")
    pr.add_argument("--descripcion")
    lt = sub.add_parser("lote", help="crea y envía un lote con todos los archivos de una carpeta")
    lt.add_argument("grupo"); lt.add_argument("tipo"); lt.add_argument("version"); lt.add_argument("carpeta")
    lt.add_argument("--nombre"); lt.add_argument("--subcarpetas", action="store_true")
    lt.add_argument("--prompt", help="nombre del prompt del grupo o común")
    a = p.parse_args(argv)

    if a.cmd == "mover-esquema":
        from .db import SCHEMA, mover_desde_public
        movidas = mover_desde_public()
        print(f"{len(movidas)} tablas movidas de public a {SCHEMA}: {', '.join(movidas)}" if movidas
              else "No hay tablas de Argos en public.")
        init_db()
        return
    if a.cmd == "estado":
        from sqlalchemy import func, inspect
        from .db import SCHEMA, engine
        from .models import Base
        print("BD:", engine.url.render_as_string(hide_password=True), "| esquema:", SCHEMA or "(n/a)")
        existentes = set(inspect(engine).get_table_names(schema=SCHEMA))
        with session_scope() as s:
            for t in Base.metadata.sorted_tables:
                n = s.scalar(select(func.count()).select_from(t)) if t.name in existentes else "NO EXISTE"
                print(f"  {t.name:22s} {n}")
        return
    init_db()
    with session_scope() as s:
        if a.cmd in ("comunes", "init"):
            for clave, nombre, versiones in COMUNES:
                t = s.scalar(select(TipoDocumento).where(TipoDocumento.clave == clave,
                                                         TipoDocumento.grupo_id.is_(None)))
                t = t or servicios.crear_tipo(s, clave, nombre, None)
                for v in versiones:
                    if not any(x.version == v for x in t.versiones):
                        servicios.crear_version(s, t, v,
                                                clases=CLASES_INE if clave == "ine" else None)
            print("Documentos comunes listos.")
            from pathlib import Path
            from .models import PromptNegocio
            if Path("prompt.txt").is_file() and not s.scalar(select(PromptNegocio.id).limit(1)):
                servicios.guardar_prompt(s, None, "General (prompt.txt)",
                                         Path("prompt.txt").read_text(encoding="utf-8"),
                                         "Prompt original de gradio_linux.py")
                print("prompt.txt cargado como prompt común.")
        elif a.cmd == "grupo":
            print("Grupo id", servicios.crear_grupo(s, a.clave, a.nombre, a.email, a.webhook).id)
        elif a.cmd == "migrar-templates":
            gid = s.scalar(select(Grupo.id).where(Grupo.clave == a.grupo)) if a.grupo else None
            data = json.load(open(a.archivo, encoding="utf-8"))
            if isinstance(data, dict):  # formato viejo {tipo: cajas}
                data = [{"nombre": k, "tipo": k.lower().replace(" ", "_"), "pagina": 1,
                         "coordenadas": v} for k, v in data.items()]
            n = 0
            for e in data:
                if not e.get("coordenadas"):
                    continue
                if a.tipo:
                    e["tipo"] = a.tipo
                t = s.scalar(select(TipoDocumento).where(
                    TipoDocumento.clave == e["tipo"],
                    TipoDocumento.grupo_id.is_(None) if gid is None else TipoDocumento.grupo_id == gid))
                t = t or servicios.crear_tipo(s, e["tipo"], e.get("nombre", e["tipo"]), gid)
                v = next((x for x in t.versiones if x.version == a.version), None) if a.version else (
                    t.versiones[0] if t.versiones else None)
                v = v or servicios.crear_version(s, t, a.version or "1")
                n += servicios.guardar_zonas(s, v.id, int(e.get("pagina", 1)), e["coordenadas"])
            print(f"{n} zonas migradas de {len(data)} plantillas.")
        elif a.cmd == "importar-dataset":
            v = _version(s, a.tipo, a.version, a.grupo)
            print(yolo.importar_dataset_yolo(s, v, a.carpeta), "imágenes importadas")
        elif a.cmd == "prompt":
            from pathlib import Path
            gid = None
            if a.grupo:
                gid = s.scalar(select(Grupo.id).where(Grupo.clave == a.grupo))
                if gid is None:
                    raise SystemExit(f"No existe el grupo '{a.grupo}'")
            p = servicios.guardar_prompt(s, gid, a.nombre, Path(a.archivo).read_text(encoding="utf-8"),
                                         a.descripcion)
            print(f"Prompt #{p.id} '{p.nombre}' guardado ({'grupo ' + a.grupo if a.grupo else 'común'}).")
        elif a.cmd == "lote":
            gid = s.scalar(select(Grupo.id).where(Grupo.clave == a.grupo))
            if gid is None:
                raise SystemExit(f"No existe el grupo '{a.grupo}'")
            v = _version(s, a.tipo, a.version)
            rutas = servicios.archivos_de_carpeta(a.carpeta, a.subcarpetas)
            from pathlib import Path
            opciones = {}
            if a.prompt:
                p = next((x for x in servicios.prompts_visibles(s, gid) if x.nombre == a.prompt), None)
                if p is None:
                    raise SystemExit(f"El grupo no tiene el prompt '{a.prompt}'")
                opciones = {"prompt_id": p.id, "prompt_nombre": p.nombre, "prompt_negocio": p.contenido}
            lote = servicios.crear_lote(s, gid, a.nombre or Path(a.carpeta).name, opciones)
            servicios.agregar_documentos(s, lote, v.id, rutas)
            servicios.enviar_lote(s, lote)
            print(f"Lote #{lote.id} con {len(rutas)} archivos en cola.")
        elif a.cmd == "registrar-pesos":
            v = _version(s, a.tipo, a.version, a.grupo)
            print("Modelo id", yolo.registrar_pesos(s, v, a.pesos).id)


if __name__ == "__main__":
    main()
