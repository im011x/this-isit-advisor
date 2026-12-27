"""교육 표준 로그 함수 · SSE 파서(read_sse) · Public 레포 경계 자동 검증 테스트."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unittest
from pathlib import Path

import advisor_test_env  # noqa: F401  (환경 고정이 먼저)

ADVISOR_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = str(ADVISOR_ROOT / "backend")
FRONTEND_DIR = str(ADVISOR_ROOT / "frontend")
for d in (BACKEND_DIR, FRONTEND_DIR):
    if d not in sys.path:
        sys.path.insert(0, d)

from advisor_common import clean_answer, log_call, log_line, log_note, log_result, log_title, one_line  # noqa: E402
from sse_client import handle_event, read_sse  # noqa: E402


class DummyStatus:
    def __init__(self) -> None:
        self.messages: list[str] = []
        self.state = "running"
        self.label = ""

    def write(self, text: str) -> None:
        self.messages.append(text)

    def update(self, label: str = "", state: str = "complete") -> None:
        self.label = label
        self.state = state


class TestSseLoggingAndBoundary(unittest.TestCase):
    def test_clean_answer_and_logging_helpers(self) -> None:
        self.assertEqual(clean_answer("<think>내부 추론</think>최종 답"), "최종 답")
        self.assertEqual(one_line("가   나\n다", limit=10), "가 나 다")
        log_title("TEST", "로그 테스트", "표준 로그 함수 호출 확인")
        log_call("dummy_call", q="CCTV")
        log_note("안내 메시지")
        log_line("[확인] 테스트 통과")
        log_result("결과 1", "결과 2")

    def test_read_sse_and_handle_event(self) -> None:
        raw_lines = [
            "event: start",
            'data: {"question": "CCTV", "bundle_version": "v1.0"}',
            "",
            "event: node",
            'data: {"node": "analyze_query", "label": "질문 분석", "message": "ok", "seconds": 0.1}',
            "",
            "event: done",
            'data: {"answer": "조건별 분류표", "judgment": "GREY", "seconds": 0.2}',
            "",
        ]
        events = list(read_sse(raw_lines))
        self.assertEqual([e[0] for e in events], ["start", "node", "done"])

        status = DummyStatus()
        result: dict = {}
        for ev, dt in events:
            handle_event(ev, dt, status, result)
        self.assertEqual(status.state, "complete")
        self.assertEqual(result["judgment"], "GREY")
        self.assertEqual(len(status.messages), 2)

    def test_public_repo_boundary_no_private_references(self) -> None:
        """apps/advisor 소스 코드와 배포 데이터 팩에 사내 Private 앱 명칭·경로가 없는지 확인한다."""
        forbidden = [
            r"\brule-studio\b",
            r"\brule_studio\b",
            r"sample_ledgers",
            r"kakaotalk-low-trust",
            r"\.\./bolt/",
            r"\.\./foundry/",
            r"C:\\Users",
        ]
        scan_dirs = [
            ADVISOR_ROOT / "backend",
            ADVISOR_ROOT / "build_db",
            ADVISOR_ROOT / "frontend",
            ADVISOR_ROOT / "eval",
            ADVISOR_ROOT / "data" / "pack",
        ]
        violations: list[str] = []
        for folder in scan_dirs:
            if not folder.exists():
                continue
            for file_path in folder.rglob("*"):
                if not file_path.is_file() or file_path.suffix not in (".py", ".json", ".jsonl", ".md"):
                    continue
                text = file_path.read_text(encoding="utf-8")
                for pat in forbidden:
                    if re.search(pat, text, re.IGNORECASE):
                        violations.append(f"{file_path.name}: {pat}")
        self.assertEqual(violations, [])

    def test_bundled_kisa_pack_manifest_and_hashes(self) -> None:
        """data/pack/KISA_2025.2 배포 스냅샷의 4종 세트 해시와 건수를 검증한다."""
        pack_dir = ADVISOR_ROOT / "data" / "pack" / "KISA_2025.2"
        manifest_path = pack_dir / "manifest.json"
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        cur = manifest["criteria"]["current_version"]
        rel = next(r for r in manifest["criteria"]["releases"] if r["version"] == cur)

        chunks_file = pack_dir / rel["chunks"]
        terms_file = pack_dir / rel["terms"]
        self.assertEqual(hashlib.sha256(chunks_file.read_bytes()).hexdigest(), rel["chunks_sha256"])
        self.assertEqual(hashlib.sha256(terms_file.read_bytes()).hexdigest(), rel["terms_sha256"])

        self.assertEqual(len(chunks_file.read_text(encoding="utf-8").splitlines()), 74)
        self.assertEqual(len(terms_file.read_text(encoding="utf-8").splitlines()), 540)
        self.assertEqual(len((pack_dir / "rag_chunks.jsonl").read_text(encoding="utf-8").splitlines()), 304)
        self.assertEqual(len(json.loads((pack_dir / "evidence_catalog.json").read_text(encoding="utf-8"))), 299)
        self.assertEqual(len(json.loads((pack_dir / "figure_review_queue.json").read_text(encoding="utf-8"))), 78)


if __name__ == "__main__":
    unittest.main()
