"""Aviso al grupo cuando termina un lote o un entrenamiento:
1) siempre: fila en `notificacion` (la UI la muestra con contador de no leídas);
2) opcional: correo (ARGOS_SMTP_HOST/PORT/USER/PASSWORD/FROM) a grupo.email_notificacion;
3) opcional: POST JSON a grupo.webhook_notificacion (Teams/Slack/n8n…)."""
from __future__ import annotations

import json
import logging
import os
import smtplib
import urllib.request
from email.message import EmailMessage

from sqlalchemy.orm import Session

from .models import Grupo, Notificacion

log = logging.getLogger("argos.notificar")


def _correo(destino: str, titulo: str, mensaje: str) -> bool:
    host = os.environ.get("ARGOS_SMTP_HOST")
    if not host:
        return False
    m = EmailMessage()
    m["Subject"], m["From"], m["To"] = titulo, os.environ.get("ARGOS_SMTP_FROM", "argos@localhost"), destino
    m.set_content(mensaje)
    with smtplib.SMTP(host, int(os.environ.get("ARGOS_SMTP_PORT", "587")), timeout=20) as smtp:
        if os.environ.get("ARGOS_SMTP_USER"):
            smtp.starttls()
            smtp.login(os.environ["ARGOS_SMTP_USER"], os.environ.get("ARGOS_SMTP_PASSWORD", ""))
        smtp.send_message(m)
    return True


def _webhook(url: str, payload: dict) -> None:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    urllib.request.urlopen(req, timeout=10).read()


def avisar(s: Session, grupo: Grupo, titulo: str, mensaje: str,
           lote_id: int | None = None, modelo_id: int | None = None) -> Notificacion:
    n = Notificacion(grupo=grupo, titulo=titulo, mensaje=mensaje, lote_id=lote_id, modelo_id=modelo_id)
    s.add(n)
    try:
        if grupo.email_notificacion:
            n.email_enviado = _correo(grupo.email_notificacion, titulo, mensaje)
    except Exception as e:  # el aviso en BD no debe fallar por el correo
        log.warning("correo no enviado: %s", e)
    try:
        if grupo.webhook_notificacion:
            _webhook(grupo.webhook_notificacion, {"titulo": titulo, "mensaje": mensaje,
                                                  "grupo": grupo.clave, "lote_id": lote_id,
                                                  "modelo_id": modelo_id})
    except Exception as e:
        log.warning("webhook falló: %s", e)
    return n
