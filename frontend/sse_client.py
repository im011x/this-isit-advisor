"""Streamlit 프론트엔드용 서버 확인 · SSE 스트리밍 클라이언트 (sse_client.py)

Test4_1_app.py의 check_server, read_sse, stream_chat, handle_event 패턴을 그대로 계승한다.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Iterable

import requests


def check_server(backend_url: str) -> dict[str, Any] | None:
    """GET /health 가 200이면 응답 dict를, 연결 실패면 None을 반환한다."""
    try:
        resp = requests.get(backend_url.rstrip("/") + "/health", timeout=3)
        if resp.status_code == 200:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def read_sse(lines: Iterable[str]):
    """SSE 텍스트 줄 목록을 (event_name, data_dict) 쌍으로 순차 yield한다."""
    event = ""
    data_lines: list[str] = []

    for line in lines:
        if not line:
            if event or data_lines:
                yield event, json.loads("\n".join(data_lines) or "{}")
            event, data_lines = "", []
        elif line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())

    if event or data_lines:
        yield event, json.loads("\n".join(data_lines) or "{}")


async def stream_chat(
    backend_url: str,
    payload: dict[str, Any],
    on_event: Callable[[str, dict[str, Any]], None],
    token: str = "",
) -> None:
    """POST /chat/stream SSE 응답을 비동기로 수신해 on_event 콜백으로 전달한다."""
    import httpx

    url = backend_url.rstrip("/") + "/chat/stream"
    try:
        headers = {"Authorization": "Bearer " + token} if token else {}
        async with httpx.AsyncClient(timeout=300, headers=headers) as client:
            async with client.stream("POST", url, json=payload) as response:
                response.raise_for_status()
                lines: list[str] = []

                async for line in response.aiter_lines():
                    if line:
                        lines.append(line)
                    else:
                        for event, data in read_sse(lines + [""]):
                            on_event(event, data)
                        lines = []

                for event, data in read_sse(lines):
                    on_event(event, data)
    except Exception as exc:
        on_event("error", {"error": str(exc)})


def handle_event(event: str, data: dict[str, Any], status: Any, result: dict[str, Any]) -> None:
    """SSE 이벤트를 Streamlit st.status 및 결과 dict에 반영한다."""
    if event == "start":
        status.write(f"질의 시작 · 번들 `{data.get('bundle_version', '-')}`")
    elif event == "node":
        label = data.get("label", data.get("node", "단계"))
        msg = data.get("message", "")
        sec = data.get("seconds", 0)
        status.write(f"**{label}** ({sec}초) — {msg}")
    elif event == "done":
        result.update(data)
        status.update(
            label="입력 대기" if data.get("pending") else f"완료 · 판정 {data.get('judgment', '-')} · {data.get('seconds', 0)}초",
            state="complete",
        )
    elif event == "error":
        result["error"] = data.get("error", data.get("message", "알 수 없는 오류"))
        status.update(label="오류 발생", state="error")
