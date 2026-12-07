# Argos 2.0 · Grupos, documentos versionados y lotes asíncronos

Paquete `argos/` que agrega a Argos:

- **Grupos**: cada grupo sube sus documentos, ve sus lotes, sus avisos y sus resultados.
- **Documentos comunes vs propios**: INE, recibos de luz/agua/teléfono y Constancia Fiscal son
  *comunes* (los ven todos los grupos); un grupo puede crear tipos propios (p. ej. un contrato).
- **Versiones** por tipo de documento (INE E, G, H…), cada una con sus clases YOLO, sus zonas de
  plantilla y su modelo YOLO activo.
- **Coordenadas en BD, no en archivos**: `templates.json` → tabla `zona_plantilla`; labels YOLO
  → `anotacion`; cajas detectadas en inferencia → `deteccion`.
- **Procesamiento en flujo alterno**: la UI solo encola; un worker (RQ + Redis, ya en tus
  requirements) procesa en la GPU. Al terminar, aviso al grupo (campana en la UI, correo y/o
  webhook opcional) y el grupo descarga un ZIP con los JSON.
- **JSON en BD**: `documento.json_resultado` (JSON final) y `resultado_pagina.json_final` por página.

## Modelo de datos

```mermaid
erDiagram
    GRUPO ||--o{ TIPO_DOCUMENTO : "tipos propios (grupo_id NULL = común)"
    TIPO_DOCUMENTO ||--o{ VERSION_DOCUMENTO : versiones
    VERSION_DOCUMENTO ||--o{ CLASE_CAMPO : "clases YOLO"
    VERSION_DOCUMENTO ||--o{ ZONA_PLANTILLA : "zonas (antes templates.json)"
    VERSION_DOCUMENTO ||--o{ IMAGEN_ENTRENAMIENTO : dataset
    IMAGEN_ENTRENAMIENTO ||--o{ ANOTACION : "bounding boxes"
    VERSION_DOCUMENTO ||--o{ MODELO_YOLO : entrenamientos
    VERSION_DOCUMENTO |o--o| MODELO_YOLO : "modelo activo"
    GRUPO ||--o{ LOTE : lotes
    LOTE ||--o{ DOCUMENTO : archivos
    DOCUMENTO }o--|| VERSION_DOCUMENTO : "se procesa como"
    DOCUMENTO ||--o{ RESULTADO_PAGINA : páginas
    RESULTADO_PAGINA ||--o{ DETECCION : "cajas + texto OCR"
    GRUPO ||--o{ NOTIFICACION : avisos
    GRUPO ||--o{ PROMPT_NEGOCIO : "prompts (grupo_id NULL = común)"
```

Reglas clave:
- Un grupo ve las versiones de tipos comunes + las de sus tipos propios (`servicios.versiones_visibles`).
  Intentar procesar una versión de otro grupo lanza `PermissionError`.
- Clave de tipo única por grupo, y única entre comunes (índice parcial `grupo_id IS NULL`).
- Varias versiones conviven; cada documento guarda con qué versión y con qué modelo YOLO
  (`modelo_usado_id`) se procesó, así un reentrenamiento no "reescribe" la historia.
- Las coordenadas se guardan en píxeles absolutos; el formato YOLO normalizado se genera al exportar.

## Flujo de un lote

```mermaid
sequenceDiagram
    actor G as Grupo (UI Gradio)
    participant DB as PostgreSQL
    participant Q as Redis (RQ)
    participant W as Worker GPU
    G->>DB: crea lote + documentos (estado borrador → en_cola)
    G->>Q: encola procesar_lote(lote_id)
    G-->>G: sigue trabajando (no espera)
    Q->>W: procesar_lote
    loop cada documento
        W->>W: páginas → YOLO (modelo activo) o zonas de plantilla o página completa
        W->>W: recorte + OCR → Gemma 4 / GPT-4o mini
        W->>DB: resultado_pagina, deteccion, documento.json_resultado
    end
    W->>DB: lote completado / con_errores + notificación
    W-->>G: correo / webhook (opcional)
    G->>DB: ve 🔔, descarga ZIP con los JSON
```

## Conexión a PostgreSQL (Azure)

Se configura en el archivo `.env` o como variables de entorno:

```ini
LLM_BACKEND=azure_openai
AZURE_OPENAI_ENDPOINT=https://xxxxx-openai.openai.azure.com
AZURE_OPENAI_API_KEY=6OHXmf.....AAABACOGgQnj
AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini
AZURE_OPENAI_API_VERSION=2024-12-01-preview
# AZURE_OPENAI_MAX_TOKENS=1024
# AZURE_OPENAI_TEMPERATURE=0.0

ARGOS_DB_HOST=psql-xxxx-xxx-123.postgres.database.azure.com
ARGOS_DB_PORT=5432
ARGOS_DB_NAME=xxxx
ARGOS_DB_USER=xxxxxxxxxxxx
ARGOS_DB_PASSWORD=contraseña         
ARGOS_DB_SSLMODE=require             # Azure exige SSL
ARGOS_DB_SCHEMA=argos                # opcional; default "argos" (las tablas NO van en public)
```

## Puesta en marcha

```bash
pip install -r requirements.txt
# conexión a la BD: ver sección anterior (.env)
export ARGOS_REDIS_URL=redis://localhost:6379/0
export ARGOS_DATA_DIR=./argos_data          # archivos subidos, datasets y pesos
export ARGOS_POSTPROC=gemma                 # none | gemma | openai

python -m argos.cli init                 # tablas + documentos comunes (INE E/G/H con 13 clases, recibos…)

python -m argos.cli grupo credito "Crédito Hipotecario" --email equipo@ejemplo.com
python -m argos.cli prompt "INE domicilio" prompt_ine.txt --grupo credito   # prompt del grupo (sin --grupo = común)
python -m argos.cli migrar-templates templates.json --tipo ine --version G  # {"INE": [...]} → zonas de INE G
python -m argos.cli importar-dataset ine G /ruta/a/glm_ocr          # yolo_images/ + yolo_labels/ (classes.txt)
python -m argos.cli registrar-pesos ine G weights/best.pt           # si ya tienes un best.pt entrenado

# terminal 1:
rq worker argos-yolo argos-ocr --url $ARGOS_REDIS_URL
o
rq worker argos-yolo argos-ocr --url redis://localhost:6379/0

# terminal 2: UI
python -m argos.ui_grupos --port 7861
```

Sin Redis, para desarrollo: `ARGOS_COLA=hilo` (procesa en un hilo de la propia UI).


## Menú de grupos (UI)

| Pestaña | Qué hace |
|---|---|
| Grupos | Alta de grupos con correo/webhook de aviso (solo admin, `ARGOS_ADMIN=1`) |
| Documentos | Lista 🌐 comunes y 📁 propios con sus versiones; alta de tipo/versión y clases YOLO |
| YOLO | Anotar páginas con clases (se guarda en BD), importar dataset/best.pt, encolar entrenamiento, elegir modelo activo |
| Prompts | Prompts de negocio del grupo: cargar desde .txt o pegar, editar, desactivar. Admin puede marcarlos como comunes |
| Lotes | Elegir el prompt de la lista del grupo (se precarga el primero del grupo); subir una carpeta o varios archivos desde el navegador, elegir versión y post-procesador, enviar; avance en vivo; menú ⋯ por renglón: descargar ZIP, reintentar fallidos, cancelar, borrar de la BD |
| Avisos | Notificaciones del grupo; la 🔔 muestra las no leídas (se refresca cada 10 s) |

## Archivos

| Archivo | Contenido |
|---|---|
| `argos/models.py` | Modelos SQLAlchemy 2.0 (14 tablas) |
| `argos/db.py` | Engine, sesiones, `init_db()` |
| `argos/servicios.py` | Reglas de negocio (visibilidad, lotes, ZIP, avisos) |
| `argos/tasks.py` | Trabajos del worker: `procesar_lote`, `entrenar_modelo` |
| `argos/pipeline.py` | Documento → YOLO/zonas → OCR → LLM → BD |
| `argos/yolo.py` | Importar/exportar dataset, registrar pesos, entrenar, detectar |
| `argos/ocr_engine.py` | OCR + Gemma/GPT-4o mini |
| `argos/notificar.py` | Aviso en BD + correo SMTP + webhook |
| `argos/ui_grupos.py` | Menú de grupos |
| `argos/cli.py` | init, comunes, grupo, migrar-templates, importar-dataset, registrar-pesos |


