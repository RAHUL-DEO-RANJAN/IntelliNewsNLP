"""Optional email and WhatsApp delivery adapters configured with environment variables."""

from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage

import requests


def send_email_alert(recipient: str, subject: str, body: str) -> None:
    host = os.getenv("SMTP_HOST")
    port = int(os.getenv("SMTP_PORT", "587"))
    username = os.getenv("SMTP_USER")
    password = os.getenv("SMTP_PASSWORD")
    sender = os.getenv("SMTP_FROM") or username
    if not all((host, sender, recipient)):
        raise RuntimeError("Set SMTP_HOST, SMTP_FROM, SMTP_USER, and SMTP_PASSWORD to send email alerts.")
    message = EmailMessage()
    message["From"] = sender
    message["To"] = recipient
    message["Subject"] = subject
    message.set_content(body)
    with smtplib.SMTP(host, port, timeout=20) as server:
        server.starttls()
        if username and password:
            server.login(username, password)
        server.send_message(message)


def send_whatsapp_alert(recipient: str, body: str) -> None:
    token = os.getenv("WHATSAPP_ACCESS_TOKEN")
    phone_id = os.getenv("WHATSAPP_PHONE_NUMBER_ID")
    version = os.getenv("WHATSAPP_API_VERSION")
    if not all((token, phone_id, version, recipient)):
        raise RuntimeError("Set WHATSAPP_ACCESS_TOKEN, WHATSAPP_PHONE_NUMBER_ID, WHATSAPP_API_VERSION, and a recipient number.")
    response = requests.post(
        f"https://graph.facebook.com/{version}/{phone_id}/messages",
        headers={"Authorization": f"Bearer {token}"},
        json={"messaging_product": "whatsapp", "to": recipient, "type": "text", "text": {"body": body[:4000]}},
        timeout=20,
    )
    response.raise_for_status()
