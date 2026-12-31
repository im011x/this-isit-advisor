"""SMTP 메일 발송 모듈 및 API 단위 테스트."""

import base64
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "backend", ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import advisor_test_env  # noqa: E402,F401
from mail_sender import build_email_message, is_smtp_configured, parse_recipients, send_mail  # noqa: E402
from main import api  # noqa: E402


def test_parse_recipients_validation():
    assert parse_recipients("a@example.com") == ["a@example.com"]
    assert parse_recipients("a@example.com, b@example.com; a@example.com") == [
        "a@example.com",
        "b@example.com",
    ]
    with pytest.raises(ValueError):
        parse_recipients("")
    with pytest.raises(ValueError):
        parse_recipients("not-an-email")
    with pytest.raises(ValueError):
        parse_recipients("a@example.com\r\nBcc:evil@example.com")
    with pytest.raises(ValueError):
        parse_recipients(",".join(f"u{i}@example.com" for i in range(6)))


def test_build_email_message_sanitizes_attachment_name():
    msg = build_email_message(
        sender="sender@example.com",
        recipients=["to@example.com"],
        subject="테스트 제목\r\n추가",
        body="본문 내용",
        attachment_name="../../evil_dir/report",
        attachment_bytes=b"PK\x03\x04dummy",
    )
    assert "\r" not in msg["Subject"] and "\n" not in msg["Subject"]
    atts = list(msg.iter_attachments())
    assert len(atts) == 1
    assert atts[0].get_filename() == "report.docx"
    assert atts[0].get_payload(decode=True) == b"PK\x03\x04dummy"


def test_send_mail_starttls_and_ssl(monkeypatch):
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "bot@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "secret")
    monkeypatch.delenv("SMTP_USE_SSL", raising=False)
    monkeypatch.setenv("SMTP_USE_TLS", "true")
    assert is_smtp_configured() is True

    fake_smtp = MagicMock()
    with patch("mail_sender.smtplib.SMTP", return_value=fake_smtp):
        fake_smtp.__enter__.return_value = fake_smtp
        res = send_mail(
            to_email="user@example.com",
            subject="제목",
            body="본문",
            attachment_name="chat.docx",
            attachment_bytes=b"PK\x03\x04abc",
        )
    assert res == {"sent": True, "recipients": ["user@example.com"], "attachment": "chat.docx"}
    fake_smtp.starttls.assert_called_once()
    fake_smtp.login.assert_called_once_with("bot@example.com", "secret")
    fake_smtp.send_message.assert_called_once()

    # SSL (port 465)
    monkeypatch.setenv("SMTP_PORT", "465")
    monkeypatch.setenv("SMTP_USE_SSL", "true")
    fake_ssl = MagicMock()
    with patch("mail_sender.smtplib.SMTP_SSL", return_value=fake_ssl):
        fake_ssl.__enter__.return_value = fake_ssl
        res_ssl = send_mail(to_email="user@example.com", subject="SSL 제목", body="본문")
    assert res_ssl["sent"] is True
    fake_ssl.login.assert_called_once_with("bot@example.com", "secret")
    fake_ssl.send_message.assert_called_once()


def test_mail_api_endpoints(monkeypatch):
    client = TestClient(api)
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.delenv("SMTP_USER", raising=False)
    monkeypatch.delenv("SMTP_PASSWORD", raising=False)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["smtp_configured"] is False

    status = client.get("/mail/status")
    assert status.status_code == 200
    assert status.json() == {"configured": False, "from_addr": ""}

    # Unauthorized without Bearer token
    r_unauth = client.post(
        "/mail/send",
        json={"to_email": "to@example.com", "subject": "제목", "body": "본문"},
    )
    assert r_unauth.status_code == 401

    login = client.post("/auth/login", json={"username": "user", "password": "user1234!"})
    assert login.status_code == 200
    token = login.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Unconfigured SMTP -> 503
    r_unconf = client.post(
        "/mail/send",
        headers=headers,
        json={"to_email": "to@example.com", "subject": "제목", "body": "본문"},
    )
    assert r_unconf.status_code == 503

    # Configured SMTP with mocked send
    monkeypatch.setenv("SMTP_HOST", "smtp.example.com")
    monkeypatch.setenv("SMTP_PORT", "587")
    monkeypatch.setenv("SMTP_USER", "bot@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "secret")

    raw_docx = b"PK\x03\x04test-docx"
    fake_smtp = MagicMock()
    with patch("mail_sender.smtplib.SMTP", return_value=fake_smtp):
        fake_smtp.__enter__.return_value = fake_smtp
        r_ok = client.post(
            "/mail/send",
            headers=headers,
            json={
                "to_email": "to@example.com",
                "subject": "상담 기록",
                "body": "첨부 확인 바랍니다.",
                "attachment_name": "ThisISIT_chat_20261229_2200.docx",
                "attachment_b64": base64.b64encode(raw_docx).decode("ascii"),
            },
        )
    assert r_ok.status_code == 200
    assert r_ok.json() == {
        "sent": True,
        "recipients": ["to@example.com"],
        "attachment": "ThisISIT_chat_20261229_2200.docx",
    }
    sent_msg = fake_smtp.send_message.call_args.args[0]
    atts = list(sent_msg.iter_attachments())
    assert len(atts) == 1 and atts[0].get_payload(decode=True) == raw_docx
