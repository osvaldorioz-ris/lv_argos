"""Motor OCR + post-procesador LLM, extraído de gradio_linux.py para usarlo desde el worker
sin argparse ni Gradio. Los modelos se cargan una sola vez por proceso (lazy).

Variables de entorno:
  ARGOS_OCR_BACKEND   glm (default) | fake (pruebas sin GPU)
  ARGOS_OCR_DIR       ./modelo_ocr  (alias antiguo: ARGOS_GLM_DIR; si ./modelo_ocr no existe
                      se usa ./modelo_glm y, si tampoco, se descarga zai-org/GLM-OCR)
  ARGOS_POSTPROC      none | gemma | openai   (default: none)
  ARGOS_LLAMA_URL     http://localhost:8081/v1
  ARGOS_GEMMA_MAX_TOKENS 1024
  AZURE_OPENAI_*      igual que en gradio_linux.py (.env)
"""
from __future__ import annotations

import json
import os
import threading

from PIL import Image

_lock = threading.Lock()
_glm = {"processor": None, "model": None, "device": "cpu"}
_llm = {"client": None, "model": None, "max_tokens": 1024, "temperature": 0.0, "listo": False}

BACKEND = os.environ.get("ARGOS_OCR_BACKEND", "glm")
# ARGOS_POSTPROC manda; si no está, se respeta LLM_BACKEND del .env original (azure_openai → openai)
POSTPROC = os.environ.get("ARGOS_POSTPROC") or {
    "azure_openai": "openai", "openai": "openai", "gemma": "gemma", "llama": "gemma",
}.get(os.environ.get("LLM_BACKEND", "").lower(), "none")

DEFAULT_OCR_PROMPT = "Text Recognition:"


def prompt_por_defecto() -> str:
    """Prompt de negocio por defecto: prompt.txt (como gradio_linux.py) o ARGOS_PROMPT_FILE."""
    from pathlib import Path
    for ruta in (os.environ.get("ARGOS_PROMPT_FILE"), Path.cwd() / "prompt.txt",
                 Path(__file__).resolve().parent.parent / "prompt.txt"):
        if ruta and Path(ruta).is_file():
            return Path(ruta).read_text(encoding="utf-8").strip()
    return ""
SYSTEM_PROMPT = (
    "Eres un asistente experto en extracción de datos de documentos oficiales mexicanos. "
    "Recibes texto extraído por OCR (puede tener palabras cortadas por márgenes) "
    "y devuelves ÚNICAMENTE un objeto JSON válido, sin explicaciones, "
    "sin bloques markdown, sin texto adicional."
)


def clean_repeated_substrings(text: str) -> str:
    n = len(text)
    if n < 8000:
        return text
    for length in range(2, n // 10 + 1):
        candidate = text[-length:]
        count, i = 0, n - length
        while i >= 0 and text[i: i + length] == candidate:
            count += 1
            i -= length
        if count >= 10:
            return text[: n - length * (count - 1)]
    return text


def _dir_lleno(d: str) -> bool:
    return bool(d) and os.path.isdir(d) and bool(os.listdir(d))


def _dir_modelo_ocr() -> str:
    """Carpeta local del modelo OCR: ARGOS_OCR_DIR (o ARGOS_GLM_DIR), luego ./modelo_ocr,
    luego ./modelo_glm (nombre antiguo). Si ninguna existe, el id de HuggingFace."""
    for d in (os.environ.get("ARGOS_OCR_DIR"), os.environ.get("ARGOS_GLM_DIR"),
              "./modelo_ocr", "./modelo_glm"):
        if _dir_lleno(d):
            return d
    return "zai-org/GLM-OCR"


def _cargar_glm():
    if _glm["model"] is not None:
        return
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    src = _dir_modelo_ocr()
    _glm["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    _glm["processor"] = AutoProcessor.from_pretrained(src)
    m = AutoModelForImageTextToText.from_pretrained(src, dtype=torch.bfloat16, device_map="auto")
    m.eval()
    _glm["model"] = m


def ocr(image: Image.Image, prompt: str = "") -> str:
    if BACKEND == "fake":
        return f"[fake-ocr {image.width}x{image.height}]"
    import torch
    _cargar_glm()
    proc, model = _glm["processor"], _glm["model"]
    with _lock:
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt.strip() or DEFAULT_OCR_PROMPT}]}]
        text_input = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = proc(text=text_input, images=image, return_tensors="pt").to(_glm["device"])
        inputs.pop("token_type_ids", None)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=4096, do_sample=False)
        out = proc.decode(gen[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return clean_repeated_substrings(out)


def _cargar_llm(modo: str):
    if _llm["listo"]:
        return
    if modo == "gemma":
        from openai import OpenAI
        c = OpenAI(base_url=os.environ.get("ARGOS_LLAMA_URL", "http://localhost:8081/v1"),
                   api_key="no-key")
        ids = [m.id for m in c.models.list().data]
        _llm.update(client=c, model=ids[0] if ids else "gemma",
                    max_tokens=int(os.environ.get("ARGOS_GEMMA_MAX_TOKENS", "1024")))
    elif modo == "openai":
        from openai import AzureOpenAI
        c = AzureOpenAI(api_key=os.environ["AZURE_OPENAI_API_KEY"],
                        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-12-01-preview"))
        _llm.update(client=c, model=os.environ.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
                    max_tokens=int(os.environ.get("AZURE_OPENAI_MAX_TOKENS", "4096")),
                    temperature=float(os.environ.get("AZURE_OPENAI_TEMPERATURE", "0.0")))
    _llm["listo"] = True


def _limpiar(output: str) -> str:
    output = (output or "").strip()
    if output.startswith("```"):
        parts = output.split("```")
        output = parts[1] if len(parts) > 1 else output
        if output.startswith("json"):
            output = output[4:]
    return output.strip()


def postprocesar(texto: str, prompt_negocio: str, modo: str | None = None) -> dict:
    """Devuelve el JSON final (dict). Sin post-procesador, intenta parsear el texto OCR."""
    modo = modo or POSTPROC
    raw = texto
    prompt_negocio = (prompt_negocio or "").strip() or prompt_por_defecto()
    if modo in ("gemma", "openai") and prompt_negocio:
        _cargar_llm(modo)
        r = _llm["client"].chat.completions.create(
            model=_llm["model"],
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content":
                          f"{prompt_negocio}\n\nTexto OCR:\n{texto}\n\nDevuelve solo el JSON."}],
            max_tokens=_llm["max_tokens"], temperature=_llm["temperature"])
        raw = _limpiar(r.choices[0].message.content)
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {"raw": raw} if raw is not texto else {"texto": texto}
