from __future__ import annotations

import hashlib
import platform
from datetime import datetime, timezone
from typing import Any, Dict

import numpy as np
import pandas as pd

RUBRIC_VERSION = "voice-rubric-v1.3-segment-evidence-guard"
SCORING_VERSION = "score-formula-v1.6-segment-duration-evidence-guard"
THRESHOLD_VERSION = "thresholds-v1.4-segment-and-ending-duration-guards"
ROUNDING_VERSION = "rounding-v1.0"
DISPLAY_VERSION = "v5.4.8.6"
RELEASE_LABEL = "v5.4.8.6 Segment Evidence Context"
FILE_VERSION_TAG = "v5_4_8_6"
PROGRAM_VERSION = "python-local-v5.4.8.6-segment-evidence-context"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data or b"").hexdigest()


def sha256_text(text: str) -> str:
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def audio_fingerprint(y: np.ndarray, sr: int, max_samples: int = 50000) -> str:
    """Stable fingerprint for decoded/normalized PCM used by the analyzer.

    This is not meant to reconstruct audio. It is only a repeatability check.
    It hashes sample rate, length, and quantized samples at fixed intervals.
    """
    if y is None or len(y) == 0:
        return sha256_bytes(f"sr={sr};len=0".encode("utf-8"))
    arr = np.asarray(y, dtype=np.float32)
    step = max(1, int(len(arr) // max_samples))
    # Sample first. np.nan_to_num on the full 44.1 kHz array used to create a
    # second hundreds-of-megabytes buffer before analysis even started.
    sampled = np.nan_to_num(arr[::step], copy=True)
    sampled = np.clip(sampled, -1.0, 1.0)
    q = np.round(sampled * 32767).astype(np.int16)
    h = hashlib.sha256()
    h.update(f"sr={int(sr)};len={int(len(arr))};step={int(step)};".encode("utf-8"))
    h.update(q.tobytes())
    return h.hexdigest()


def make_reproducibility_metadata(
    *,
    source_name: str,
    source_bytes: bytes,
    y: np.ndarray,
    sr: int,
    transcript: str,
    analysis_mode: str,
    settings: Dict[str, Any] | None = None,
    audio_hash_override: str | None = None,
    audio_samples_override: int | None = None,
) -> Dict[str, Any]:
    file_hash = sha256_bytes(source_bytes or b"")
    transcript_hash = sha256_text(transcript or "")
    audio_hash = audio_hash_override or audio_fingerprint(y, sr)
    audio_samples = int(audio_samples_override) if audio_samples_override is not None else int(len(y)) if y is not None else 0
    settings = settings or {}
    settings_text = repr(sorted(settings.items()))
    settings_hash = sha256_text(settings_text)

    return {
        "program_version": PROGRAM_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "scoring_version": SCORING_VERSION,
        "threshold_version": THRESHOLD_VERSION,
        "rounding_version": ROUNDING_VERSION,
        "analysis_mode": analysis_mode,
        "file_name": source_name or "",
        "file_size_bytes": len(source_bytes or b""),
        "file_hash": file_hash,
        "audio_hash": audio_hash,
        "transcript_hash": transcript_hash,
        "settings_hash": settings_hash,
        "file_id": file_hash[:16],
        "audio_id": audio_hash[:16],
        "transcript_id": transcript_hash[:16],
        "settings_id": settings_hash[:16],
        "sample_rate": int(sr),
        "audio_samples": audio_samples,
        "settings": settings,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "analyzed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "deterministic_rule": (
            "같은 파일 ID + 같은 음성 ID + 같은 전사문 ID + 같은 설정 ID + "
            "같은 분석 모드 + 같은 평가기준 버전이면 같은 결과가 나와야 정상입니다."
        ),
    }


def metadata_dataframe(meta: Dict[str, Any]) -> pd.DataFrame:
    rows = [
        ("프로그램 버전", meta.get("program_version", ""), "프로그램 파일 자체가 같은지 확인"),
        ("평가기준 버전", meta.get("rubric_version", ""), "점수 기준이 같은지 확인"),
        ("점수 공식 버전", meta.get("scoring_version", ""), "계산 공식이 같은지 확인"),
        ("감점 기준 버전", meta.get("threshold_version", ""), "임계값이 같은지 확인"),
        ("반올림 기준", meta.get("rounding_version", ""), "표시 기준이 같은지 확인"),
        ("분석 모드", meta.get("analysis_mode", ""), "같은 분석 모드인지 확인"),
        ("파일 ID", meta.get("file_id", ""), "원본 음성 파일이 같은지 확인"),
        ("음성 ID", meta.get("audio_id", ""), "분석에 사용된 디코딩 음성이 같은지 확인"),
        ("전사문 ID", meta.get("transcript_id", ""), "수동 전사문이 같은지 확인"),
        ("설정 ID", meta.get("settings_id", ""), "샘플레이트/구간 기준이 같은지 확인"),
        ("파일명", meta.get("file_name", ""), "참고용"),
        ("파일 크기", meta.get("file_size_bytes", ""), "참고용"),
        ("샘플레이트", meta.get("sample_rate", ""), "분석 샘플레이트"),
        ("오디오 샘플 수", meta.get("audio_samples", ""), "디코딩된 길이 확인"),
        ("Python", meta.get("python_version", ""), "실행 환경"),
        ("운영체제", meta.get("platform", ""), "실행 환경"),
    ]
    return pd.DataFrame(rows, columns=["항목", "값", "설명"])


def report_section(meta: Dict[str, Any]) -> str:
    if not meta:
        return "재현성 정보 없음"
    return f"""- 프로그램 버전: {meta.get('program_version', '-')}
- 평가기준 버전: {meta.get('rubric_version', '-')}
- 점수 공식 버전: {meta.get('scoring_version', '-')}
- 감점 기준 버전: {meta.get('threshold_version', '-')}
- 분석 모드: {meta.get('analysis_mode', '-')}
- 파일 ID: {meta.get('file_id', '-')}
- 음성 ID: {meta.get('audio_id', '-')}
- 전사문 ID: {meta.get('transcript_id', '-')}
- 설정 ID: {meta.get('settings_id', '-')}
- 분석 샘플레이트: {meta.get('sample_rate', '-')} Hz
- 분석 샘플 수: {meta.get('audio_samples', '-')}
- 판정 원칙: {meta.get('deterministic_rule', '-')}"""
