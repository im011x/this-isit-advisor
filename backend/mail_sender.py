"""SMTP 메일 발송 도우미 (mail_sender.py)

표준 라이브러리(smtplib, ssl, email.message)만 사용한다.
환경변수(SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD 등)가 설정된 경우에만
서버에서 Word(.docx) 첨부파일을 포함한 메일을 직접 발송한다.
"""

from __future__ import annotations

from email.message import EmailMessage
import os
from pathlib import Path
import re
import smtplib
import ssl
from typing import Any

DOCX_MIME_TYPE = ("application", "vnd.openxmlformats-officedocument.wordprocessingml.document")
MAX_ATTACHMENT_BYTES = 10 * 1024 * 1024
MAX_RECIPIENTS = 5

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def _as_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def smtp_config() -> dict[str, Any]:
    """환경변수에서 SMTP 설정을 읽는다 (비밀번호는 외부에 노출하지 않는다)."""
    port_raw = os.getenv("SMTP_PORT", "587").strip() or "587"
    try:
        port = int(port_raw)
    except ValueError:
        port = 587
    user = os.getenv("SMTP_USER", "").strip()
    password = os.getenv("SMTP_PASSWORD", "")
    from_addr = os.getenv("SMTP_FROM", "").strip() or user
    timeout_raw = os.getenv("SMTP_TIMEOUT", "15").strip() or "15"
    try:
        timeout = max(3, min(60, int(timeout_raw)))
    except ValueError:
        timeout = 15
    use_ssl = _as_bool(os.getenv("SMTP_USE_SSL"), default=(port == 465))
    use_tls = False if use_ssl else _as_bool(os.getenv("SMTP_USE_TLS"), default=True)
    return {
        "host": os.getenv("SMTP_HOST", "").strip(),
        "port": port,
        "user": user,
        "password": password,
        "from_addr": from_addr,
        "use_ssl": use_ssl,
        "use_tls": use_tls,
        "timeout": timeout,
        "allow_anon": _as_bool(os.getenv("SMTP_ALLOW_ANON"), default=False),
    }


def is_smtp_configured() -> bool:
    cfg = smtp_config()
    if not cfg["host"]:
        return False
    if cfg["user"] and cfg["password"]:
        return True
    return bool(cfg["allow_anon"] and cfg["from_addr"])


def sanitize_header(text: str, max_len: int = 200) -> str:
    cleaned = re.sub(r"[\r\n]+", " ", str(text or "")).strip()
    return cleaned[:max_len]


def parse_recipients(raw: str) -> list[str]:
    text = str(raw or "")
    if "\r" in text or "\n" in text:
        raise ValueError("이메일 주소에 줄바꿈 문자를 넣을 수 없습니다.")
    parts = [p.strip() for p in re.split(r"[,;]", text) if p.strip()]
    if not parts:
        raise ValueError("받는 사람 이메일 주소를 입력해 주세요.")
    unique: list[str] = []
    for addr in parts:
        if not _EMAIL_RE.fullmatch(addr):
            raise ValueError(f"올바른 이메일 주소 형식이 아닙니다: {addr}")
        if addr not in unique:
            unique.append(addr)
    if len(unique) > MAX_RECIPIENTS:
        raise ValueError(f"받는 사람은 한 번에 최대 {MAX_RECIPIENTS}명까지 입력할 수 있습니다.")
    return unique


def build_email_message(
    *,
    sender: str,
    recipients: list[str],
    subject: str,
    body: str,
    attachment_name: str = "",
    attachment_bytes: bytes = b"",
) -> EmailMessage:
    msg = EmailMessage()
    msg["From"] = sanitize_header(sender, 200)
    msg["To"] = ", ".join(recipients)
    msg["Subject"] = sanitize_header(subject, 200) or "[This ISIT Advisor] 상담 대화 기록"
    msg.set_content(str(body or ""), subtype="plain", charset="utf-8")
    if attachment_bytes:
        if len(attachment_bytes) > MAX_ATTACHMENT_BYTES:
            raise ValueError("첨부 파일 크기가 10MB 제한을 초과했습니다.")
        safe_name = Path(sanitize_header(attachment_name, 160) or "ThisISIT_chat.docx").name
        if not safe_name.lower().endswith(".docx"):
            safe_name += ".docx"
        maintype, subtype = DOCX_MIME_TYPE
        msg.add_attachment(
            attachment_bytes,
            maintype=maintype,
            subtype=subtype,
            filename=safe_name,
        )
    return msg


def send_mail(
    *,
    to_email: str,
    subject: str,
    body: str,
    attachment_name: str = "",
    attachment_bytes: bytes = b"",
) -> dict[str, Any]:
    """SMTP로 메일을 발송한다. 미설정 시 RuntimeError('SMTP_NOT_CONFIGURED')."""
    if not is_smtp_configured():
        raise RuntimeError("SMTP_NOT_CONFIGURED")
    cfg = smtp_config()
    recipients = parse_recipients(to_email)
    safe_name = ""
    if attachment_bytes:
        safe_name = Path(sanitize_header(attachment_name, 160) or "ThisISIT_chat.docx").name
        if not safe_name.lower().endswith(".docx"):
            safe_name += ".docx"
    msg = build_email_message(
        sender=cfg["from_addr"],
        recipients=recipients,
        subject=subject,
        body=body,
        attachment_name=safe_name,
        attachment_bytes=attachment_bytes,
    )
    context = ssl.create_default_context()
    if cfg["use_ssl"]:
        with smtplib.SMTP_SSL(cfg["host"], cfg["port"], timeout=cfg["timeout"], context=context) as server:
            if cfg["user"]:
                server.login(cfg["user"], cfg["password"])
            server.send_message(msg)
    else:
        with smtplib.SMTP(cfg["host"], cfg["port"], timeout=cfg["timeout"]) as server:
            server.ehlo()
            if cfg["use_tls"]:
                server.starttls(context=context)
                server.ehlo()
            if cfg["user"]:
                server.login(cfg["user"], cfg["password"])
            server.send_message(msg)
    return {"sent": True, "recipients": recipients, "attachment": safe_name}
