from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


LOCAL_DATA_VERSION = "local-data-v1.0-last-report-json"
MAX_REPORT_FILE_BYTES = 20 * 1024 * 1024
LOCAL_STORAGE_NOTICE = (
    "음성·전사문을 외부로 전송하지 않습니다. 원본 음성과 전사 원문 파일은 검증 데이터에 보관하지 않으며, "
    "최근 Markdown 보고서와 검증용 점수·ID·사용자 평가·메모를 PC에 저장합니다. "
    "최근 보고서에는 문장 분석과 문장 끝 근거의 전사문 발췌가 포함됩니다."
)


def data_directory() -> Path:
    configured = os.environ.get("KOREAN_VOICE_DATA_DIR")
    if configured:
        return Path(configured).expanduser()
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "KoreanVoiceAnalyzer" / "data"
    return Path.home() / ".korean_voice_analyzer" / "data"


def last_report_path() -> Path:
    return data_directory() / "last_report.json"


def _clean_record(record: dict[str, Any]) -> dict[str, str]:
    report = record.get("report")
    if not isinstance(report, str) or not report:
        raise ValueError("A non-empty Markdown report is required.")
    file_name = record.get("file_name")
    saved_at = record.get("saved_at")
    return {
        "report": report,
        "file_name": file_name if isinstance(file_name, str) and file_name else "korean_voice_analysis_report.md",
        "saved_at": saved_at if isinstance(saved_at, str) else "",
    }


def save_last_report(record: dict[str, Any]) -> Path:
    clean_record = _clean_record(record)
    payload = {
        "schema_version": LOCAL_DATA_VERSION,
        "record": clean_record,
    }
    encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    if len(encoded) > MAX_REPORT_FILE_BYTES:
        raise ValueError("The Markdown report is too large for local persistence.")

    target = last_report_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        temporary.write_bytes(encoded)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()
    return target


def load_last_report() -> dict[str, str] | None:
    target = last_report_path()
    try:
        if not target.is_file() or target.stat().st_size > MAX_REPORT_FILE_BYTES:
            return None
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema_version") != LOCAL_DATA_VERSION:
            return None
        record = payload.get("record")
        if not isinstance(record, dict):
            return None
        return _clean_record(record)
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return None
