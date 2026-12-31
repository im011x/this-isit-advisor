from pathlib import Path

import advisor_test_env  # noqa: F401
import pymupdf
import pytest
from fastapi import HTTPException

import main


@pytest.mark.parametrize("code", ["EVD-FAQ-2025-Q001", "EVD-GDL-2025-p059-01", "EVD-EDU-2026-p002-01"])
def test_original_page(code):
    item = main.get_evidence(code)
    if "FAQ" in code:
        assert item["page"] == 7 and item["printed_page"] == 6
    response = main.get_evidence_page(code)
    assert response.media_type == "image/png"
    with pymupdf.open(Path(main.DATA_DIR) / "raw" / item["source_file"]) as doc:
        assert response.body == doc[item["page"] - 1].get_pixmap(dpi=144, alpha=False).tobytes("png")


@pytest.mark.parametrize("code", ["unknown", "IS-02-007"])
def test_missing_page(code):
    with pytest.raises(HTTPException) as exc:
        main.get_evidence_page(code)
    assert exc.value.status_code == 404


def test_registered_pages():
    store = main.get_store()
    for doc in store.manifest["documents"]:
        with pymupdf.open(Path(main.DATA_DIR) / "raw" / doc["file_name"]) as pdf:
            for item in store.list_evidences():
                if item["doc_id"] == doc["doc_id"]:
                    assert 1 <= item["page"] <= len(pdf)
