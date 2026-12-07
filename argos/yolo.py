"""YOLO con coordenadas en BD.

- importar_dataset_yolo(): carga un dataset YOLO existente (images/ + labels/*.txt + data.yaml)
  a las tablas imagen_entrenamiento / anotacion / clase_campo.
- registrar_pesos(): registra un best.pt ya entrenado (p. ej. weights/best.pt) como ModeloYolo.
- exportar_dataset(): genera, desde la BD, la carpeta YOLO (labels normalizados) para entrenar.
- entrenar(): entrena con ultralytics y registra el modelo (lo llama el worker).
- detectar(): inferencia de una página -> lista de cajas (x1,y1,x2,y2,clase,confianza).
"""
from __future__ import annotations

import os
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from .models import (Anotacion, ClaseCampo, EstadoModelo, ImagenEntrenamiento, ModeloYolo,
                     VersionDocumento)

DATA_DIR = Path(os.environ.get("ARGOS_DATA_DIR", "./argos_data"))
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


# ───────────────────────── clases ─────────────────────────
def asegurar_clases(s: Session, version: VersionDocumento, nombres: list[str]) -> dict[int, ClaseCampo]:
    """Crea/actualiza las clases de la versión con el orden dado (índice = posición)."""
    existentes = {c.indice: c for c in version.clases}
    for i, n in enumerate(nombres):
        c = existentes.get(i)
        if c is None:
            c = ClaseCampo(version=version, indice=i, nombre=n)
            s.add(c)
            existentes[i] = c
        elif c.nombre != n:
            c.nombre = n
    s.flush()
    return existentes


def _leer_nombres_yaml(data_yaml: Path) -> list[str]:
    import yaml
    d = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    names = d["names"]
    return [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)


# ───────────────────── importar lo existente ─────────────────────
def _pares_dataset(raiz: Path):
    """Devuelve [(imagen, label, particion)] para los layouts soportados:
    - el de gradio_coordenadas_wyolo2.py: yolo_images/ + yolo_labels/ (+ classes.txt)
    - estándar ultralytics: images/{train,val}/ + labels/{train,val}/ (o images/ + labels/)"""
    if (raiz / "yolo_images").is_dir():
        dir_img, dir_lbl = raiz / "yolo_images", raiz / "yolo_labels"
    else:
        dir_img, dir_lbl = raiz / "images", raiz / "labels"
    for img in sorted(dir_img.rglob("*")):
        if img.suffix.lower() not in IMG_EXT:
            continue
        rel = img.relative_to(dir_img)
        particion = "val" if "val" in rel.parts[:-1] else "train"
        yield img, (dir_lbl / rel).with_suffix(".txt"), particion


def _nombres_dataset(raiz: Path) -> list[str] | None:
    for c in (raiz / "yolo_labels" / "classes.txt", raiz / "labels" / "classes.txt", raiz / "classes.txt"):
        if c.exists():
            return [l.strip() for l in c.read_text(encoding="utf-8").splitlines() if l.strip()]
    yaml_f = next(iter(sorted(raiz.glob("*.yaml"))), None)
    return _leer_nombres_yaml(yaml_f) if yaml_f else None


def importar_dataset_yolo(s: Session, version: VersionDocumento, carpeta: str,
                          grupo_id: int | None = None, copiar: bool = True) -> int:
    """Importa imágenes + labels YOLO existentes a imagen_entrenamiento / anotacion."""
    raiz = Path(carpeta)
    nombres = _nombres_dataset(raiz)
    clases = asegurar_clases(s, version, nombres) if nombres else {c.indice: c for c in version.clases}
    destino = DATA_DIR / "dataset" / f"v{version.id}"
    destino.mkdir(parents=True, exist_ok=True)
    ya = {Path(i.ruta).name.split("_", 1)[-1] for i in version.imagenes}
    n = 0
    for img, lbl, particion in _pares_dataset(raiz):
        if img.name in ya:  # reimportar no duplica
            continue
        with Image.open(img) as im:
            w, h = im.size
        ruta = str(img)
        if copiar:
            ruta = str(destino / f"{len(ya) + n:06d}_{img.name}")
            shutil.copy2(img, ruta)
        ie = ImagenEntrenamiento(version=version, grupo_id=grupo_id, ruta=ruta,
                                 ancho=w, alto=h, particion=particion)
        s.add(ie)
        if lbl.exists():
            for linea in lbl.read_text().split("\n"):
                p = linea.split()
                if len(p) < 5:
                    continue
                k, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
                if k not in clases:
                    clases[k] = ClaseCampo(version=version, indice=k, nombre=f"clase_{k}")
                    s.add(clases[k])
                ie.anotaciones.append(Anotacion(
                    clase=clases[k],
                    x1=(cx - bw / 2) * w, y1=(cy - bh / 2) * h,
                    x2=(cx + bw / 2) * w, y2=(cy + bh / 2) * h))
        n += 1
    s.flush()
    return n


def registrar_pesos(s: Session, version: VersionDocumento, ruta_pesos: str,
                    grupo_id: int | None = None, activar: bool = True) -> ModeloYolo:
    """Registra un best.pt existente. Si el modelo trae nombres de clase, los sincroniza."""
    nombres = None
    try:
        from ultralytics import YOLO
        names = YOLO(ruta_pesos).names
        nombres = [names[k] for k in sorted(names)]
        asegurar_clases(s, version, nombres)
    except Exception:
        pass
    m = ModeloYolo(version=version, grupo_id=grupo_id, estado=EstadoModelo.LISTO,
                   ruta_pesos=ruta_pesos, clases_snapshot=nombres, modelo_base="importado",
                   terminado_en=datetime.now(timezone.utc))
    s.add(m)
    s.flush()
    if activar:
        version.modelo_activo = m
    return m


# ───────────────────────── entrenamiento ─────────────────────────
def exportar_dataset(s: Session, version: VersionDocumento, destino: Path,
                     val_ratio: float = 0.2) -> Path:
    """Escribe images/ + labels/ + data.yaml desde la BD. Devuelve la ruta al data.yaml."""
    if destino.exists():
        shutil.rmtree(destino)
    imgs = s.scalars(select(ImagenEntrenamiento).where(
        ImagenEntrenamiento.version_id == version.id)).all()
    if not imgs:
        raise ValueError(f"{version.etiqueta}: no hay imágenes anotadas para entrenar.")
    tiene_val = any(i.particion == "val" for i in imgs)
    rnd = random.Random(42)
    for i in imgs:
        part = i.particion if tiene_val else ("val" if rnd.random() < val_ratio else "train")
        (destino / "images" / part).mkdir(parents=True, exist_ok=True)
        (destino / "labels" / part).mkdir(parents=True, exist_ok=True)
        nombre = f"{i.id}{Path(i.ruta).suffix}"
        shutil.copy2(i.ruta, destino / "images" / part / nombre)
        lineas = []
        for a in i.anotaciones:
            cx = (a.x1 + a.x2) / 2 / i.ancho
            cy = (a.y1 + a.y2) / 2 / i.alto
            bw = abs(a.x2 - a.x1) / i.ancho
            bh = abs(a.y2 - a.y1) / i.alto
            lineas.append(f"{a.clase.indice} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (destino / "labels" / part / f"{i.id}.txt").write_text("\n".join(lineas))
    val_dir = destino / "images" / "val"
    if not val_dir.exists() or not any(val_dir.iterdir()):
        # garantiza al menos una imagen de validación
        val_dir.mkdir(parents=True, exist_ok=True)
        (destino / "labels" / "val").mkdir(parents=True, exist_ok=True)
        primero = next((destino / "images" / "train").glob("*"))
        shutil.copy2(primero, val_dir / primero.name)
        shutil.copy2(destino / "labels" / "train" / f"{primero.stem}.txt",
                     destino / "labels" / "val" / f"{primero.stem}.txt")
    nombres = "\n".join(f"  {c.indice}: {c.nombre}" for c in version.clases)
    data_yaml = destino / "data.yaml"
    data_yaml.write_text(f"path: {destino.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{nombres}\n")
    return data_yaml


def entrenar(s: Session, modelo: ModeloYolo) -> ModeloYolo:
    from ultralytics import YOLO
    version = modelo.version
    trabajo = DATA_DIR / "entrenamientos" / f"m{modelo.id}"
    data_yaml = exportar_dataset(s, version, trabajo / "dataset")
    modelo.clases_snapshot = [c.nombre for c in version.clases]
    res = YOLO(modelo.modelo_base).train(
        data=str(data_yaml), epochs=modelo.epocas, imgsz=modelo.tam_imagen,
        project=str(trabajo), name="run", exist_ok=True, verbose=False)
    best = trabajo / "run" / "weights" / "best.pt"
    pesos = DATA_DIR / "pesos" / f"version{version.id}_modelo{modelo.id}.pt"
    pesos.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, pesos)
    modelo.ruta_pesos = str(pesos)
    modelo.metricas = {k: float(v) for k, v in getattr(res, "results_dict", {}).items()}
    return modelo


# ───────────────────────── inferencia ─────────────────────────
_cache: dict[str, object] = {}


def detectar(ruta_pesos: str, imagen: Image.Image, conf: float = 0.25) -> list[dict]:
    if os.environ.get("ARGOS_YOLO_BACKEND") == "fake":  # solo para pruebas
        w, h = imagen.size
        return [{"clase": "pagina", "confianza": 1.0, "box": [0, 0, w, h]}]
    from ultralytics import YOLO
    if ruta_pesos not in _cache:
        _cache[ruta_pesos] = YOLO(ruta_pesos)
    model = _cache[ruta_pesos]
    r = model.predict(imagen, conf=conf, verbose=False)[0]
    out = []
    for box, k, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
        out.append({"clase": model.names[int(k)], "indice": int(k), "confianza": float(c), "box": box})
    # orden de lectura: arriba-abajo, izquierda-derecha
    out.sort(key=lambda d: (round(d["box"][1] / 20), d["box"][0]))
    return out
