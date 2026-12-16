from __future__ import annotations

import math
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import librosa
import imageio_ffmpeg
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, resample_poly


CANONICAL_MIN_SEGMENT_SEC = 0.50
CANONICAL_MERGE_GAP_SEC = 0.25
SCORING_CORE_MAX_SR = 22050
ADAPTIVE_SEGMENT_VERSION = "adaptive-segment-v1.1-robust-quantile-hard-boundary"
AUTO_OPTIMIZER_VERSION = "analysis-auto-optimizer-v1.0-duration-memory-guard"
SPEAKER_EXTRACTION_VERSION = "speaker-extraction-v1.1-zero-gap-hard-boundary"
SOURCE_TIMELINE_VERSION = "source-timeline-v1.0-interval-map"
SEGMENT_EVIDENCE_VERSION = "speech-segment-evidence-v1.1-review-priority-terminology"
SEGMENT_END_EVIDENCE_MIN_SEC = 1.20
SEGMENT_INTONATION_EVIDENCE_MIN_SEC = 1.50


def recommend_analysis_optimization(
    source_sample_rate: Optional[int],
    duration_sec: Optional[float],
    file_size_bytes: int = 0,
) -> Dict:
    """Choose deterministic processing limits without changing scoring rules.

    The same probed source metadata always produces the same profile.  The
    optimizer controls decode resolution and display density only; acoustic
    scores still use the fixed core and fixed thresholds.
    """
    source_sr = int(source_sample_rate or 0)
    duration = float(duration_sec or 0.0)
    known_duration = np.isfinite(duration) and duration > 0

    if 0 < source_sr <= 16000:
        selected_sr = source_sr
        profile_label = "원본 보존형"
        resolution_reason = f"원본이 {source_sr} Hz 이하라 불필요한 고해상도 확대를 생략"
    elif known_duration and duration <= 12 * 60 and source_sr >= 44100:
        selected_sr = 44100
        profile_label = "단시간 고해상도"
        resolution_reason = "12분 이하 고해상도 원본이라 44,100Hz 파형 세부를 보존"
    else:
        selected_sr = 22050
        profile_label = "장시간 안정 정밀"
        if known_duration:
            resolution_reason = f"{duration / 60.0:.1f}분 녹음의 속도·메모리 안정을 위해 22,050Hz 선택"
        else:
            resolution_reason = "길이 정보가 불확실해 공정 점수 코어와 같은 22,050Hz 선택"

    if not known_duration or duration <= 10 * 60:
        graph_points = 24000
        display_rows = 2000
    elif duration <= 30 * 60:
        graph_points = 18000
        display_rows = 1400
    elif duration <= 60 * 60:
        graph_points = 14000
        display_rows = 1000
    else:
        graph_points = 10000
        display_rows = 700

    if known_duration:
        decoded_mib = duration * selected_sr * 4.0 / (1024 ** 2)
        scoring_sr = min(selected_sr, SCORING_CORE_MAX_SR)
        scoring_mib = duration * scoring_sr * 4.0 / (1024 ** 2)
        estimated_peak_mib = int(round(170.0 + decoded_mib * 1.15 + scoring_mib * 1.60))
    else:
        decoded_mib = scoring_mib = None
        estimated_peak_mib = None

    reason = (
        f"{resolution_reason}; 그래프 최대 {graph_points:,}점, 화면 표 최대 {display_rows:,}행"
    )
    return {
        "enabled": True,
        "algorithm_version": AUTO_OPTIMIZER_VERSION,
        "profile_label": profile_label,
        "selected_sample_rate": int(selected_sr),
        "max_graph_points": int(graph_points),
        "max_display_rows": int(display_rows),
        "source_sample_rate": source_sr or None,
        "source_duration_sec": round(duration, 3) if known_duration else None,
        "source_file_size_bytes": int(file_size_bytes or 0),
        "decoded_audio_mib": None if decoded_mib is None else round(decoded_mib, 1),
        "scoring_audio_mib": None if scoring_mib is None else round(scoring_mib, 1),
        "estimated_peak_mib": estimated_peak_mib,
        "fairness_guard": "점수 코어·점수 공식·임계값·점수용 0.50초/0.25초 구간은 변경하지 않음",
        "reason": reason,
    }


def manual_analysis_optimization(
    selected_sample_rate: int,
    source_sample_rate: Optional[int],
    duration_sec: Optional[float],
    file_size_bytes: int = 0,
) -> Dict:
    """Describe a manual profile using the same reproducibility fields."""
    base = recommend_analysis_optimization(source_sample_rate, duration_sec, file_size_bytes)
    base.update({
        "enabled": False,
        "profile_label": "수동 분석 설정",
        "selected_sample_rate": int(selected_sample_rate),
        "max_graph_points": 20000,
        "max_display_rows": 2000,
        "decoded_audio_mib": None,
        "scoring_audio_mib": None,
        "estimated_peak_mib": None,
        "fairness_guard": "수동 해상도도 점수 공식·임계값·점수용 0.50초/0.25초 구간은 변경하지 않음",
        "reason": f"사용자가 분석 입력 {int(selected_sample_rate):,} Hz를 직접 선택",
    })
    return base


def safe_db(x, amin: float = 1e-10):
    return 20.0 * np.log10(np.maximum(np.asarray(x), amin))


def clamp(v: float, lo: float = 0.0, hi: float = 100.0) -> float:
    if not np.isfinite(v):
        return 0.0
    return float(max(lo, min(hi, v)))


def score_range(v: float, ideal_low: float, ideal_high: float, hard_low: float, hard_high: float) -> float:
    if not np.isfinite(v):
        return 0.0
    if ideal_low <= v <= ideal_high:
        return 100.0
    if v < ideal_low:
        if v <= hard_low:
            return 0.0
        return clamp((v - hard_low) / (ideal_low - hard_low) * 100.0)
    if v >= hard_high:
        return 0.0
    return clamp((hard_high - v) / (hard_high - ideal_high) * 100.0)


def score_lower_better(v: float, good: float, bad: float) -> float:
    if not np.isfinite(v):
        return 0.0
    if v <= good:
        return 100.0
    if v >= bad:
        return 0.0
    return clamp((bad - v) / (bad - good) * 100.0)


def label_for(score: float) -> str:
    if score >= 85:
        return "매우 좋음"
    if score >= 70:
        return "좋음"
    if score >= 55:
        return "보통"
    if score >= 40:
        return "개선 필요"
    return "주의 필요"


def mmss(seconds: float) -> str:
    if not np.isfinite(seconds):
        return "-"
    m = int(seconds // 60)
    s = int(seconds % 60)
    return f"{m:02d}:{s:02d}"


def mmss_tenth(seconds: float) -> str:
    """Format a location with 0.1-second precision for practical replay."""
    if not np.isfinite(seconds):
        return "-"
    total_tenths = max(0, int(round(float(seconds) * 10.0)))
    minutes = total_tenths // 600
    seconds_tenths = total_tenths % 600
    return f"{minutes:02d}:{seconds_tenths / 10.0:04.1f}"


def normalize_audio(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    y = np.nan_to_num(y, copy=False)
    if len(y) == 0:
        return y
    peak = float(np.max(np.abs(y)))
    if peak > 1.0:
        y = y / peak
    return y


def make_waveform_envelope(
    y: np.ndarray,
    sr: int,
    max_points: int = 20000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return a deterministic min/max waveform envelope with bounded memory.

    Long 44.1 kHz recordings must never be sent to Matplotlib sample by sample.
    Each fixed bin contributes its minimum and maximum, so short peaks remain
    visible while the plotted arrays stay small.
    """
    arr = np.asarray(y, dtype=np.float32)
    if len(arr) == 0:
        return np.array([], dtype=np.float32), np.array([], dtype=np.float32)
    max_points = max(200, int(max_points))
    if len(arr) <= max_points:
        times = np.arange(len(arr), dtype=np.float32) / max(int(sr), 1)
        return times, arr.copy()

    bin_count = max(1, max_points // 2)
    edges = np.linspace(0, len(arr), bin_count + 1, dtype=np.int64)
    times = np.empty(bin_count * 2, dtype=np.float32)
    values = np.empty(bin_count * 2, dtype=np.float32)
    for index in range(bin_count):
        start = int(edges[index])
        end = max(start + 1, int(edges[index + 1]))
        chunk = arr[start:end]
        midpoint = (start + end - 1) * 0.5 / max(int(sr), 1)
        times[index * 2:index * 2 + 2] = midpoint
        values[index * 2] = float(np.min(chunk))
        values[index * 2 + 1] = float(np.max(chunk))
    return times, values


def prepare_scoring_audio(
    y: np.ndarray,
    sr: int,
    max_sr: int = SCORING_CORE_MAX_SR,
) -> Tuple[np.ndarray, int, Dict]:
    """Create the fixed-rate scoring stream used for fair sample-rate comparison."""
    arr = np.asarray(y, dtype=np.float32)
    input_sr = int(sr)
    scoring_sr = min(input_sr, int(max_sr))
    if input_sr <= scoring_sr:
        return arr, input_sr, {
            "input_sample_rate": input_sr,
            "scoring_sample_rate": input_sr,
            "resampled_for_scoring": False,
            "scoring_rule": f"입력 해상도 사용({input_sr} Hz)",
        }

    common = math.gcd(input_sr, scoring_sr)
    up = scoring_sr // common
    down = input_sr // common
    scoring_y = resample_poly(arr, up, down).astype(np.float32, copy=False)
    return scoring_y, scoring_sr, {
        "input_sample_rate": input_sr,
        "scoring_sample_rate": scoring_sr,
        "resampled_for_scoring": True,
        "scoring_rule": (
            f"{input_sr} Hz 입력·파형 보존, 점수 특성은 {scoring_sr} Hz 고정 코어로 계산"
        ),
    }


def extract_audio_intervals(
    y: np.ndarray,
    sr: int,
    intervals: List[Tuple[float, float]],
    join_silence_sec: float = 0.0,
) -> Tuple[np.ndarray, Dict]:
    """Create a deterministic target-speaker stream and source-time map.

    A zero-length join avoids counting synthetic silence as the selected
    speaker's pause. ``analysis_boundaries_sec`` remains available so segment
    grouping can keep separate speaker turns apart without score pollution.
    """
    clips = []
    valid = []
    total_duration = len(y) / max(int(sr), 1)
    for start_sec, end_sec in intervals:
        start = max(0.0, min(float(start_sec), total_duration))
        end = max(start, min(float(end_sec), total_duration))
        start_sample = int(round(start * sr))
        end_sample = int(round(end * sr))
        if end_sample - start_sample < max(1, int(0.10 * sr)):
            continue
        clips.append(np.asarray(y[start_sample:end_sample], dtype=np.float32))
        valid.append((start, end))

    if not clips:
        return np.asarray(y, dtype=np.float32), {
            "target_audio_extracted": False,
            "interval_count": 0,
            "selected_duration_sec": total_duration,
            "join_silence_sec": 0.0,
            "analysis_boundaries_sec": [],
            "timeline_map": [],
            "speaker_extraction_version": SPEAKER_EXTRACTION_VERSION,
            "source_timeline_version": SOURCE_TIMELINE_VERSION,
        }

    silence = np.zeros(max(0, int(round(join_silence_sec * sr))), dtype=np.float32)
    parts = []
    timeline_map = []
    analysis_boundaries_sec = []
    analysis_cursor = 0.0
    for index, clip in enumerate(clips):
        if index and len(silence):
            parts.append(silence)
            analysis_cursor += len(silence) / max(int(sr), 1)
        if index:
            analysis_boundaries_sec.append(analysis_cursor)
        source_start, source_end = valid[index]
        clip_duration = len(clip) / max(int(sr), 1)
        timeline_map.append({
            "analysis_start_sec": analysis_cursor,
            "analysis_end_sec": analysis_cursor + clip_duration,
            "source_start_sec": source_start,
            "source_end_sec": min(source_end, source_start + clip_duration),
        })
        parts.append(clip)
        analysis_cursor += clip_duration
    selected = np.concatenate(parts) if parts else np.asarray(y, dtype=np.float32)
    return selected, {
        "target_audio_extracted": True,
        "interval_count": len(valid),
        "selected_duration_sec": len(selected) / max(int(sr), 1),
        "source_interval_duration_sec": sum(end - start for start, end in valid),
        "join_silence_sec": float(join_silence_sec),
        "analysis_boundaries_sec": analysis_boundaries_sec,
        "timeline_map": timeline_map,
        "speaker_extraction_version": SPEAKER_EXTRACTION_VERSION,
        "source_timeline_version": SOURCE_TIMELINE_VERSION,
    }


def analysis_time_to_source_time(
    analysis_sec: float,
    timeline_map: List[Dict],
    prefer_next: bool = False,
) -> Optional[float]:
    """Map a compressed selected-speaker time back to the original recording."""
    value = float(analysis_sec)
    if not np.isfinite(value):
        return None
    epsilon = 1e-6
    matches = []
    for entry in timeline_map or []:
        analysis_start = float(entry.get("analysis_start_sec", 0.0))
        analysis_end = float(entry.get("analysis_end_sec", analysis_start))
        if analysis_start - epsilon <= value <= analysis_end + epsilon:
            matches.append(entry)
    if not matches:
        if not prefer_next and timeline_map:
            final_entry = timeline_map[-1]
            final_end = float(final_entry.get("analysis_end_sec", 0.0))
            if 0.0 <= value - final_end <= 0.12:
                return float(final_entry.get("source_end_sec", 0.0))
        return None
    entry = matches[-1] if prefer_next else matches[0]
    analysis_start = float(entry.get("analysis_start_sec", 0.0))
    analysis_end = float(entry.get("analysis_end_sec", analysis_start))
    source_start = float(entry.get("source_start_sec", 0.0))
    source_end = float(entry.get("source_end_sec", source_start))
    offset = min(max(value - analysis_start, 0.0), max(analysis_end - analysis_start, 0.0))
    return min(source_start + offset, source_end)


def attach_source_timeline(
    dataframe: pd.DataFrame,
    timeline_map: List[Dict],
    start_col: str = "시작초",
    end_col: str = "끝초",
) -> pd.DataFrame:
    """Add compact source positions without changing analysis-time score fields."""
    if dataframe is None or dataframe.empty or not timeline_map:
        return dataframe.copy() if isinstance(dataframe, pd.DataFrame) else pd.DataFrame()
    result = dataframe.copy()
    source_starts = [analysis_time_to_source_time(value, timeline_map, prefer_next=True) for value in result[start_col]]
    source_ends = [analysis_time_to_source_time(value, timeline_map) for value in result[end_col]]
    result["원본시작초"] = [None if value is None else round(value, 2) for value in source_starts]
    result["원본끝초"] = [None if value is None else round(value, 2) for value in source_ends]
    result["분석위치"] = [f"{mmss_tenth(st)}-{mmss_tenth(et)}" for st, et in zip(result[start_col], result[end_col])]
    result["원본위치"] = [
        "-" if st is None or et is None else f"{mmss_tenth(st)}-{mmss_tenth(et)}"
        for st, et in zip(source_starts, source_ends)
    ]
    preferred = []
    for col in list(result.columns):
        if col in {"분석위치", "원본위치", "원본시작초", "원본끝초"}:
            continue
        preferred.append(col)
        if col == "구간" or col == "쉼":
            preferred.extend(["원본위치", "분석위치", "원본시작초", "원본끝초"])
    return result[preferred]


def count_korean_eojeol(text: str) -> int:
    return len(re.findall(r"[가-힣]+", text))


def count_korean_syllables(text: str) -> int:
    return len(re.findall(r"[가-힣]", text))


def count_mixed_units(text: str) -> int:
    return (
        len(re.findall(r"[가-힣]+", text))
        + len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text))
        + len(re.findall(r"\b\d+(?:[.,]\d+)?\b", text))
    )


@dataclass
class VoiceMetrics:
    duration_sec: float
    speech_time_sec: float
    rms_dbfs: float
    peak_dbfs: float
    clipping_percent: float
    dynamic_range_db: float

    pause_ratio_percent: float
    avg_pause_sec: float
    max_pause_sec: float
    pause_count_per_minute: float
    speech_ratio_percent: float

    median_f0_hz: float
    f0_std_semitones: float
    f0_range_semitones: float
    jitter_proxy_percent: float
    voiced_ratio_percent: float

    median_centroid_hz: float
    median_rolloff_hz: float
    spectral_flatness_percent: float
    zcr_percent: float
    hnr_proxy_db: float
    rhythm_peaks_per_minute: float

    korean_eojeol_count: Optional[int] = None
    korean_syllable_count: Optional[int] = None
    mixed_unit_count: Optional[int] = None
    eojeol_per_minute: Optional[float] = None
    syllables_per_minute: Optional[float] = None
    eojeol_per_speech_minute: Optional[float] = None
    syllables_per_speech_minute: Optional[float] = None


def _load_audio_with_ffmpeg_fallback(
    input_path: str,
    target_sr: int,
) -> Tuple[np.ndarray, int, str]:
    """Load audio directly, then use the bundled FFmpeg when a codec is unsupported.

    Windows libsndfile builds commonly cannot open M4A/AAC files.  The fallback
    converts only the local temporary copy to PCM WAV and never modifies the
    user's original file.
    """
    try:
        y, sr = librosa.load(input_path, sr=target_sr, mono=True)
        return y, sr, "직접 디코딩"
    except Exception as direct_error:
        wav_path = ""
        try:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as wav_tmp:
                wav_path = wav_tmp.name

            command = [
                ffmpeg_exe,
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                input_path,
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(int(target_sr)),
                "-c:a",
                "pcm_s16le",
                wav_path,
            ]
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                creationflags=creationflags,
            )
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "알 수 없는 FFmpeg 오류").strip()
                raise RuntimeError(detail[-800:])
            if not Path(wav_path).exists() or Path(wav_path).stat().st_size <= 44:
                raise RuntimeError("FFmpeg가 유효한 WAV 파일을 만들지 못했습니다.")
            y, sr = librosa.load(wav_path, sr=target_sr, mono=True)
            return y, sr, "로컬 FFmpeg 자동 변환"
        except Exception as ffmpeg_error:
            raise ValueError(
                "오디오 파일을 읽지 못했습니다. 직접 디코딩과 로컬 FFmpeg 변환이 모두 실패했습니다. "
                f"파일이 손상되지 않았는지 확인하세요. FFmpeg 오류: {ffmpeg_error}"
            ) from direct_error
        finally:
            if wav_path:
                Path(wav_path).unlink(missing_ok=True)


def _probe_audio_source(input_path: str) -> Dict:
    info = {
        "source_sample_rate": None,
        "source_channels": "확인 불가",
        "source_codec": "확인 불가",
        "source_duration_sec": None,
    }
    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        completed = subprocess.run(
            [ffmpeg_exe, "-nostdin", "-hide_banner", "-i", input_path],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            creationflags=creationflags,
        )
        detail = completed.stderr or completed.stdout or ""
        audio_line = next((line.strip() for line in detail.splitlines() if "Audio:" in line), "")
        rate_match = re.search(r"\b(\d{4,6})\s*Hz\b", audio_line)
        channel_match = re.search(r"\b(mono|stereo|\d+(?:\.\d+)?\s*channels?)\b", audio_line, re.IGNORECASE)
        codec_match = re.search(r"Audio:\s*([^,\s]+)", audio_line)
        duration_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", detail)
        if rate_match:
            info["source_sample_rate"] = int(rate_match.group(1))
        if channel_match:
            info["source_channels"] = channel_match.group(1)
        if codec_match:
            info["source_codec"] = codec_match.group(1)
        if duration_match:
            hours, minutes, seconds = duration_match.groups()
            info["source_duration_sec"] = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    except Exception:
        pass
    return info


def load_uploaded_audio(
    uploaded_file,
    target_sr: Optional[int] = 22050,
    auto_optimize: bool = False,
) -> Tuple[np.ndarray, int, Dict]:
    original_name = str(getattr(uploaded_file, "name", "uploaded.audio"))
    suffix = Path(original_name).suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
        suffix = ".audio"

    if hasattr(uploaded_file, "getvalue"):
        data = uploaded_file.getvalue()
    else:
        data = uploaded_file.read()

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        source_info = _probe_audio_source(tmp_path)
        if auto_optimize:
            optimization = recommend_analysis_optimization(
                source_info.get("source_sample_rate"),
                source_info.get("source_duration_sec"),
                len(data),
            )
            effective_sr = int(optimization["selected_sample_rate"])
        else:
            effective_sr = int(target_sr or 22050)
            optimization = manual_analysis_optimization(
                effective_sr,
                source_info.get("source_sample_rate"),
                source_info.get("source_duration_sec"),
                len(data),
            )
        y, sr, decode_method = _load_audio_with_ffmpeg_fallback(tmp_path, effective_sr)
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    if len(y) == 0:
        raise ValueError("오디오 데이터를 읽지 못했습니다.")
    audio_info = {
        **source_info,
        "source_extension": suffix,
        "decode_method": decode_method,
        "analysis_sample_rate": int(sr),
        "analysis_channels": "mono",
        "optimization": optimization,
    }
    return normalize_audio(y), sr, audio_info


def load_recorded_audio(
    audio_bytes,
    target_sr: Optional[int] = 22050,
    auto_optimize: bool = False,
) -> Tuple[np.ndarray, int, Dict]:
    data = audio_bytes.getvalue()
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        source_info = _probe_audio_source(tmp_path)
        if auto_optimize:
            optimization = recommend_analysis_optimization(
                source_info.get("source_sample_rate"),
                source_info.get("source_duration_sec"),
                len(data),
            )
            effective_sr = int(optimization["selected_sample_rate"])
        else:
            effective_sr = int(target_sr or 22050)
            optimization = manual_analysis_optimization(
                effective_sr,
                source_info.get("source_sample_rate"),
                source_info.get("source_duration_sec"),
                len(data),
            )
        y, sr, decode_method = _load_audio_with_ffmpeg_fallback(tmp_path, effective_sr)
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    if len(y) == 0:
        raise ValueError("녹음 데이터를 읽지 못했습니다.")
    audio_info = {
        **source_info,
        "source_extension": ".wav",
        "decode_method": decode_method,
        "analysis_sample_rate": int(sr),
        "analysis_channels": "mono",
        "optimization": optimization,
    }
    return normalize_audio(y), sr, audio_info


def detect_pauses(
    rms_db: np.ndarray,
    frame_times: np.ndarray,
    hard_boundaries_sec=None,
):
    if len(rms_db) == 0:
        return np.nan, np.nan, np.nan, np.nan, np.array([], dtype=bool), []

    finite = rms_db[np.isfinite(rms_db)]
    if len(finite) == 0:
        return np.nan, np.nan, np.nan, np.nan, np.array([], dtype=bool), []

    threshold = max(-45.0, float(np.median(finite)) - 12.0)
    speech_mask = rms_db > threshold
    pause_mask = ~speech_mask
    frame_duration = float(np.median(np.diff(frame_times))) if len(frame_times) >= 2 else 0.023
    hard_boundaries = np.asarray([] if hard_boundaries_sec is None else hard_boundaries_sec, dtype=float)
    hard_boundaries = np.sort(hard_boundaries[np.isfinite(hard_boundaries)])

    def boundary_group(time_sec: float) -> int:
        return int(np.searchsorted(hard_boundaries, float(time_sec), side="right"))

    pause_segments = []
    start = None
    for i, is_pause in enumerate(pause_mask):
        if i and len(hard_boundaries) and start is not None:
            if boundary_group(frame_times[i - 1]) != boundary_group(frame_times[i]):
                st = float(frame_times[start])
                crossed = hard_boundaries[
                    (hard_boundaries > float(frame_times[i - 1]))
                    & (hard_boundaries <= float(frame_times[i]))
                ]
                et = float(crossed[0]) if len(crossed) else float(frame_times[i - 1] + frame_duration)
                dur = et - st
                if dur >= 0.25:
                    pause_segments.append((st, et, dur))
                start = i if is_pause else None
        if is_pause and start is None:
            start = i
        elif not is_pause and start is not None:
            st = float(frame_times[start])
            et = float(frame_times[i - 1] + frame_duration)
            dur = et - st
            if dur >= 0.25:
                pause_segments.append((st, et, dur))
            start = None
    if start is not None and len(frame_times):
        st = float(frame_times[start])
        et = float(frame_times[-1] + frame_duration)
        dur = et - st
        if dur >= 0.25:
            pause_segments.append((st, et, dur))

    pause_lengths = [x[2] for x in pause_segments]
    pause_ratio = float(np.mean(pause_mask) * 100.0)
    avg_pause = float(np.mean(pause_lengths)) if pause_lengths else 0.0
    max_pause = float(np.max(pause_lengths)) if pause_lengths else 0.0
    total_min = max((frame_times[-1] - frame_times[0]) / 60.0, 1e-6) if len(frame_times) else 1e-6
    pause_count_per_minute = len(pause_lengths) / total_min
    return pause_ratio, avg_pause, max_pause, pause_count_per_minute, speech_mask, pause_segments


def _mask_run_durations(mask: np.ndarray, frame_duration: float, target: bool) -> List[float]:
    durations: List[float] = []
    start = None
    for index, value in enumerate(np.asarray(mask, dtype=bool)):
        if bool(value) == target and start is None:
            start = index
        elif bool(value) != target and start is not None:
            durations.append((index - start) * frame_duration)
            start = None
    if start is not None:
        durations.append((len(mask) - start) * frame_duration)
    return durations


def _round_to_step(value: float, step: float = 0.05) -> float:
    return float(round(round(float(value) / step) * step, 2))


def recommend_segment_parameters(
    frame_times: np.ndarray,
    speech_mask: np.ndarray,
    hard_boundaries_sec=None,
) -> Dict:
    """Derive display/coaching segmentation from robust duration quantiles.

    The values only control the user-facing segment detail. Scoring continues to
    use the fixed canonical parameters, so auto tuning cannot improve or reduce
    a score merely by changing the number of displayed segments.
    """
    n = min(len(frame_times), len(speech_mask))
    if n < 3:
        return {
            "algorithm_version": ADAPTIVE_SEGMENT_VERSION,
            "min_segment_sec": CANONICAL_MIN_SEGMENT_SEC,
            "merge_gap_sec": CANONICAL_MERGE_GAP_SEC,
            "speech_run_count": 0,
            "pause_run_count": 0,
            "speech_quantile_sec": None,
            "pause_quantile_sec": None,
            "reason": "분석 프레임이 부족해 고정 권장값 사용",
        }

    times = np.asarray(frame_times[:n], dtype=float)
    mask = np.asarray(speech_mask[:n], dtype=bool)
    frame_duration = float(np.median(np.diff(times)))
    frame_duration = frame_duration if np.isfinite(frame_duration) and frame_duration > 0 else 0.023
    boundaries = np.asarray([] if hard_boundaries_sec is None else hard_boundaries_sec, dtype=float)
    boundaries = np.sort(boundaries[np.isfinite(boundaries)])
    split_indices = sorted({
        int(np.searchsorted(times, boundary, side="left"))
        for boundary in boundaries
        if times[0] < boundary < times[-1]
    })
    edges = [0] + [index for index in split_indices if 0 < index < n] + [n]
    mask_chunks = [mask[start:end] for start, end in zip(edges[:-1], edges[1:]) if end > start]

    speech_runs = np.asarray([
        duration for chunk in mask_chunks for duration in _mask_run_durations(chunk, frame_duration, True)
    ], dtype=float)
    pause_runs = np.asarray([
        duration for chunk in mask_chunks for duration in _mask_run_durations(chunk, frame_duration, False)
    ], dtype=float)
    speech_candidates = speech_runs[(speech_runs >= max(frame_duration * 2, 0.08)) & (speech_runs <= 12.0)]
    pause_candidates = pause_runs[(pause_runs >= max(frame_duration * 2, 0.06)) & (pause_runs <= 1.20)]

    if len(pause_candidates) >= 4:
        pause_q = float(np.percentile(pause_candidates, 35))
        merge_gap = _round_to_step(np.clip(pause_q, 0.15, 0.45))
    else:
        pause_q = None
        merge_gap = CANONICAL_MERGE_GAP_SEC

    # Merge the raw speech runs with the chosen short-pause boundary before
    # estimating the minimum useful display segment length.
    merged_durations: List[float] = []
    for chunk in mask_chunks:
        current = 0.0
        run_value = bool(chunk[0])
        run_length = 0
        alternating: List[Tuple[bool, float]] = []
        for value in chunk:
            value = bool(value)
            if value == run_value:
                run_length += 1
            else:
                alternating.append((run_value, run_length * frame_duration))
                run_value = value
                run_length = 1
        alternating.append((run_value, run_length * frame_duration))
        for value, duration in alternating:
            if value:
                current += duration
            elif duration <= merge_gap and current > 0:
                current += duration
            elif current > 0:
                merged_durations.append(current)
                current = 0.0
        if current > 0:
            merged_durations.append(current)

    useful_merged = np.asarray([d for d in merged_durations if 0.10 <= d <= 30.0], dtype=float)
    if len(useful_merged) >= 4:
        speech_q = float(np.percentile(useful_merged, 20))
        min_segment = _round_to_step(np.clip(speech_q * 0.50, 0.35, 0.80))
    elif len(speech_candidates) >= 4:
        speech_q = float(np.percentile(speech_candidates, 25))
        min_segment = _round_to_step(np.clip(speech_q * 0.65, 0.35, 0.80))
    else:
        speech_q = None
        min_segment = CANONICAL_MIN_SEGMENT_SEC

    pause_reason = (
        f"짧은 쉼 {len(pause_candidates)}개의 35백분위({pause_q:.2f}초)"
        if pause_q is not None else "짧은 쉼 표본 부족"
    )
    speech_reason = (
        f"병합 후 발화 {len(useful_merged)}개의 20백분위({speech_q:.2f}초)"
        if speech_q is not None and len(useful_merged) >= 4 else
        f"원시 발화 {len(speech_candidates)}개의 25백분위({speech_q:.2f}초)"
        if speech_q is not None else "발화 표본 부족"
    )
    return {
        "algorithm_version": ADAPTIVE_SEGMENT_VERSION,
        "min_segment_sec": float(min_segment),
        "merge_gap_sec": float(merge_gap),
        "speech_run_count": int(len(speech_runs)),
        "pause_run_count": int(len(pause_runs)),
        "speech_quantile_sec": None if speech_q is None else round(speech_q, 4),
        "pause_quantile_sec": None if pause_q is None else round(pause_q, 4),
        "reason": f"{speech_reason}; {pause_reason}",
    }


def harmonic_noise_proxy(y: np.ndarray) -> float:
    try:
        harmonic, _ = librosa.effects.hpss(y)
        residual = y - harmonic
        h = float(np.mean(harmonic ** 2))
        n = float(np.mean(residual ** 2))
        return float(10.0 * np.log10(max(h, 1e-10) / max(n, 1e-10)))
    except Exception:
        return np.nan


def rhythm_peak_rate(y: np.ndarray, sr: int, duration_sec: float) -> float:
    try:
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        if len(onset_env) < 3:
            return np.nan
        # 말의 강약 봉우리 추정. 실제 음절 수가 아니라 리듬 밀도 보조 지표.
        peaks, _ = find_peaks(onset_env, distance=2, prominence=np.std(onset_env) * 0.4)
        return float(len(peaks) / max(duration_sec / 60.0, 1e-6))
    except Exception:
        return np.nan


def analyze_audio(
    y: np.ndarray,
    sr: int,
    transcript: str = "",
    progress_callback: Optional[Callable[[float, str], None]] = None,
    hard_boundaries_sec=None,
):
    def progress(fraction: float, message: str) -> None:
        if progress_callback is not None:
            progress_callback(float(fraction), message)

    progress(0.02, "오디오 프레임과 음량을 계산하는 중")
    duration_sec = float(librosa.get_duration(y=y, sr=sr))
    frame_length = 2048
    hop_length = 512

    rms = librosa.feature.rms(y=y, frame_length=frame_length, hop_length=hop_length)[0]
    rms_db = safe_db(rms)
    frame_times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    rms_dbfs = float(safe_db(np.sqrt(np.mean(y ** 2))))
    peak = float(np.max(np.abs(y)))
    peak_dbfs = float(safe_db(peak))
    clipping_percent = float(np.mean(np.abs(y) > 0.99) * 100.0)

    progress(0.14, "발화와 쉼을 구분하는 중")
    pause_ratio, avg_pause, max_pause, pause_count_per_minute, speech_mask, pause_segments = detect_pauses(
        rms_db,
        frame_times,
        hard_boundaries_sec=hard_boundaries_sec,
    )
    speech_ratio = 100.0 - pause_ratio if np.isfinite(pause_ratio) else np.nan
    speech_time_sec = duration_sec * speech_ratio / 100.0 if np.isfinite(speech_ratio) else np.nan

    progress(0.24, "피치 분석 중 · 긴 녹음에서 가장 오래 걸리는 단계")
    try:
        f0, voiced_flag, voiced_probs = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("G4"),
            sr=sr,
            frame_length=frame_length,
            hop_length=hop_length,
        )
    except Exception:
        f0 = np.full_like(rms, np.nan, dtype=float)

    valid_f0 = f0[np.isfinite(f0)]
    if len(valid_f0) >= 5:
        median_f0 = float(np.median(valid_f0))
        semitones = 12.0 * np.log2(valid_f0 / median_f0)
        f0_std = float(np.std(semitones))
        f0_range = float(np.percentile(semitones, 95) - np.percentile(semitones, 5))
        diffs = np.abs(np.diff(valid_f0))
        jitter_proxy = float(np.median(diffs) / median_f0 * 100.0) if len(diffs) else 0.0
        voiced_ratio = float(len(valid_f0) / max(len(f0), 1) * 100.0)
    else:
        median_f0 = np.nan
        f0_std = np.nan
        f0_range = np.nan
        jitter_proxy = np.nan
        voiced_ratio = 0.0

    progress(0.62, "음색·밝기·거칠기 특성을 계산하는 중")
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, hop_length=hop_length, roll_percent=0.85)[0]
    flatness = librosa.feature.spectral_flatness(y=y, hop_length=hop_length)[0]
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=frame_length, hop_length=hop_length)[0]

    min_len = min(len(rms_db), len(centroid), len(speech_mask))
    speech_mask_use = speech_mask[:min_len]
    rms_use = rms_db[:min_len]
    centroid_use_all = centroid[:min_len]
    rolloff_use_all = rolloff[:min_len]
    flatness_use_all = flatness[:min_len]
    zcr_use_all = zcr[:min_len]

    if np.any(speech_mask_use):
        rms_speech = rms_use[speech_mask_use]
        centroid_use = centroid_use_all[speech_mask_use]
        rolloff_use = rolloff_use_all[speech_mask_use]
        flatness_use = flatness_use_all[speech_mask_use]
        zcr_use = zcr_use_all[speech_mask_use]
    else:
        rms_speech = rms_use
        centroid_use = centroid_use_all
        rolloff_use = rolloff_use_all
        flatness_use = flatness_use_all
        zcr_use = zcr_use_all

    dynamic_range = float(np.percentile(rms_speech, 95) - np.percentile(rms_speech, 10)) if len(rms_speech) else np.nan
    median_centroid = float(np.median(centroid_use)) if len(centroid_use) else np.nan
    median_rolloff = float(np.median(rolloff_use)) if len(rolloff_use) else np.nan
    flatness_percent = float(np.median(flatness_use) * 100.0) if len(flatness_use) else np.nan
    zcr_percent = float(np.median(zcr_use) * 100.0) if len(zcr_use) else np.nan
    progress(0.78, "맑음과 리듬 지표를 계산하는 중")
    hnr_proxy = harmonic_noise_proxy(y)
    rhythm_rate = rhythm_peak_rate(y, sr, duration_sec)

    progress(0.90, "한국어 발화 밀도를 계산하는 중")
    clean = transcript.strip()
    korean_eojeol = korean_syllables = mixed_units = None
    eojeol_per_min = syll_per_min = eojeol_speech_min = syll_speech_min = None
    if clean:
        korean_eojeol = count_korean_eojeol(clean)
        korean_syllables = count_korean_syllables(clean)
        mixed_units = count_mixed_units(clean)
        minutes = max(duration_sec / 60.0, 1e-6)
        speech_minutes = max(speech_time_sec / 60.0, 1e-6) if np.isfinite(speech_time_sec) else minutes
        eojeol_per_min = korean_eojeol / minutes
        syll_per_min = korean_syllables / minutes
        eojeol_speech_min = korean_eojeol / speech_minutes
        syll_speech_min = korean_syllables / speech_minutes

    metrics = VoiceMetrics(
        duration_sec=duration_sec,
        speech_time_sec=speech_time_sec,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        clipping_percent=clipping_percent,
        dynamic_range_db=dynamic_range,
        pause_ratio_percent=pause_ratio,
        avg_pause_sec=avg_pause,
        max_pause_sec=max_pause,
        pause_count_per_minute=pause_count_per_minute,
        speech_ratio_percent=speech_ratio,
        median_f0_hz=median_f0,
        f0_std_semitones=f0_std,
        f0_range_semitones=f0_range,
        jitter_proxy_percent=jitter_proxy,
        voiced_ratio_percent=voiced_ratio,
        median_centroid_hz=median_centroid,
        median_rolloff_hz=median_rolloff,
        spectral_flatness_percent=flatness_percent,
        zcr_percent=zcr_percent,
        hnr_proxy_db=hnr_proxy,
        rhythm_peaks_per_minute=rhythm_rate,
        korean_eojeol_count=korean_eojeol,
        korean_syllable_count=korean_syllables,
        mixed_unit_count=mixed_units,
        eojeol_per_minute=eojeol_per_min,
        syllables_per_minute=syll_per_min,
        eojeol_per_speech_minute=eojeol_speech_min,
        syllables_per_speech_minute=syll_speech_min,
    )

    series = {
        "y": y,
        "sr": np.array([sr]),
        "frame_times": frame_times,
        "rms_db": rms_db,
        "f0": f0,
        "speech_mask": speech_mask,
        "centroid": centroid,
        "rolloff": rolloff,
        "flatness": flatness,
    }
    progress(1.0, "음향 특성 분석 완료")
    return metrics, series, pause_segments


def get_speech_segments(
    frame_times,
    speech_mask,
    rms_db,
    f0,
    centroid,
    min_segment_sec=0.5,
    merge_gap_sec=0.25,
    hard_boundaries_sec=None,
) -> pd.DataFrame:
    if len(frame_times) < 2 or len(speech_mask) == 0:
        return pd.DataFrame()

    frame_dur = float(np.median(np.diff(frame_times)))
    n = min(len(frame_times), len(speech_mask), len(rms_db), len(f0), len(centroid))
    frame_times = frame_times[:n]
    speech_mask = speech_mask[:n]
    rms_db = rms_db[:n]
    f0 = f0[:n]
    centroid = centroid[:n]
    hard_boundaries = np.asarray([] if hard_boundaries_sec is None else hard_boundaries_sec, dtype=float)
    hard_boundaries = np.sort(hard_boundaries[np.isfinite(hard_boundaries)])

    def boundary_group(time_sec: float) -> int:
        return int(np.searchsorted(hard_boundaries, float(time_sec), side="right"))

    raw = []
    start = None
    for i, speech in enumerate(speech_mask):
        if i and len(hard_boundaries) and start is not None:
            previous_time = float(frame_times[i - 1])
            current_time = float(frame_times[i])
            if boundary_group(previous_time) != boundary_group(current_time):
                crossed = hard_boundaries[
                    (hard_boundaries > previous_time) & (hard_boundaries <= current_time)
                ]
                segment_end = float(crossed[0]) if len(crossed) else float(frame_times[i - 1] + frame_dur)
                raw.append((start, i - 1, float(frame_times[start]), segment_end))
                start = None
        if speech and start is None:
            start = i
        elif not speech and start is not None:
            raw.append((start, i - 1, float(frame_times[start]), float(frame_times[i - 1] + frame_dur)))
            start = None
    if start is not None:
        raw.append((start, n - 1, float(frame_times[start]), float(frame_times[-1] + frame_dur)))

    merged = []
    for seg in raw:
        if not merged:
            merged.append(list(seg))
        else:
            prev = merged[-1]
            gap = seg[2] - prev[3]
            same_boundary_group = boundary_group(prev[2]) == boundary_group(seg[2])
            if gap <= merge_gap_sec and same_boundary_group:
                prev[1] = seg[1]
                prev[3] = seg[3]
            else:
                merged.append(list(seg))

    rows = []
    for idx, (sidx, eidx, st, et) in enumerate(merged, start=1):
        dur = et - st
        if dur < min_segment_sec:
            continue
        seg_rms = rms_db[sidx:eidx + 1]
        seg_f0 = f0[sidx:eidx + 1]
        seg_cent = centroid[sidx:eidx + 1]
        if len(seg_rms) < 3:
            continue

        first_n = max(1, int(len(seg_rms) * 0.30))
        last_n = max(1, int(len(seg_rms) * 0.25))
        first_rms = float(np.nanmean(seg_rms[:first_n]))
        last_rms = float(np.nanmean(seg_rms[-last_n:]))
        end_volume_delta = last_rms - first_rms

        valid_f0 = seg_f0[np.isfinite(seg_f0)]
        if len(valid_f0) >= 5:
            med_f0 = float(np.nanmedian(valid_f0))
            semis = 12.0 * np.log2(valid_f0 / med_f0)
            pitch_var = float(np.nanstd(semis))
        else:
            med_f0 = np.nan
            pitch_var = np.nan

        first_f0 = seg_f0[:first_n]
        last_f0 = seg_f0[-last_n:]
        first_f0_valid = first_f0[np.isfinite(first_f0)]
        last_f0_valid = last_f0[np.isfinite(last_f0)]
        if len(first_f0_valid) >= 2 and len(last_f0_valid) >= 2:
            a = float(np.nanmedian(first_f0_valid))
            b = float(np.nanmedian(last_f0_valid))
            end_pitch_delta = 12.0 * np.log2(b / a) if a > 0 and b > 0 else np.nan
        else:
            end_pitch_delta = np.nan

        flags = []
        if dur >= 18:
            flags.append("매우 긴 발화")
        elif dur >= 12:
            flags.append("긴 발화")
        # A short VAD fragment is not enough evidence for phrase-final or
        # intonation coaching.  Keep its measurements in the table, but do not
        # turn them into risk labels or score penalties.
        if dur >= SEGMENT_END_EVIDENCE_MIN_SEC:
            if end_volume_delta <= -5:
                flags.append("발화 말미 음량 하락")
            elif end_volume_delta >= 5:
                flags.append("발화 말미 힘 과다")
            if np.isfinite(end_pitch_delta) and end_pitch_delta <= -4:
                flags.append("발화 말미 피치 급하강")
            elif np.isfinite(end_pitch_delta) and end_pitch_delta >= 4:
                flags.append("발화 말미 피치 상승")
        if dur >= SEGMENT_INTONATION_EVIDENCE_MIN_SEC:
            if np.isfinite(pitch_var) and pitch_var < 0.9:
                flags.append("단조로운 구간")
            elif np.isfinite(pitch_var) and pitch_var > 6:
                flags.append("감정선 과다 가능")

        risk = 0
        risk += 25 if "매우 긴 발화" in flags else 15 if "긴 발화" in flags else 0
        risk += 25 if "발화 말미 음량 하락" in flags else 0
        risk += 15 if "발화 말미 피치 급하강" in flags else 0
        risk += 18 if "단조로운 구간" in flags else 0
        risk += 12 if "감정선 과다 가능" in flags else 0

        rows.append({
            "구간": idx,
            "시작초": round(st, 2),
            "끝초": round(et, 2),
            "시작": mmss(st),
            "끝": mmss(et),
            "길이(초)": round(dur, 2),
            "평균음량(dB)": round(float(np.nanmean(seg_rms)), 1),
            "끝음량변화(dB)": round(end_volume_delta, 1),
            "중앙피치(Hz)": None if not np.isfinite(med_f0) else round(med_f0, 1),
            "끝피치변화(st)": None if not np.isfinite(end_pitch_delta) else round(end_pitch_delta, 1),
            "억양변화(st)": None if not np.isfinite(pitch_var) else round(pitch_var, 1),
            "음색밝기(Hz)": round(float(np.nanmedian(seg_cent)), 0),
            # Evidence metadata uses the original, unrounded duration.
            "억양판정상태": (
                "짧은 구간 제외" if dur < SEGMENT_INTONATION_EVIDENCE_MIN_SEC else
                "판정 가능" if np.isfinite(pitch_var) else "피치 근거 부족"
            ),
            # This is a deterministic signal-overlap index for review order,
            # not a probability or an absolute high-risk classification.
            "우선검토지수": min(risk, 100),
            "코칭신호": ", ".join(flags) if flags else "양호",
        })
    return pd.DataFrame(rows)


def analyze_pause_table(pause_segments) -> pd.DataFrame:
    rows = []
    for idx, (st, et, dur) in enumerate(pause_segments, start=1):
        if dur >= 3:
            signal = "매우 긴 쉼"
        elif dur >= 1.8:
            signal = "긴 쉼"
        elif dur <= 0.35:
            signal = "짧은 쉼"
        else:
            signal = "양호"
        rows.append({"쉼": idx, "시작초": round(st, 2), "끝초": round(et, 2), "시작": mmss(st), "끝": mmss(et), "길이(초)": round(dur, 2), "코칭신호": signal})
    return pd.DataFrame(rows)


def metrics_table(m: VoiceMetrics) -> pd.DataFrame:
    rows = [
        ("길이", mmss(m.duration_sec), "분석한 전체 길이"),
        ("실제 발화 시간 추정", mmss(m.speech_time_sec), "쉼을 제외한 발화 시간 추정"),
        ("평균 음량", f"{m.rms_dbfs:.1f} dBFS", "낮으면 어미·조사·받침이 묻힐 수 있음"),
        ("최대 음량", f"{m.peak_dbfs:.1f} dBFS", "0 dBFS에 가까우면 찢어질 수 있음"),
        ("클리핑 비율", f"{m.clipping_percent:.2f}%", "소리가 깨진 샘플 비율"),
        ("음량 변화폭", f"{m.dynamic_range_db:.1f} dB", "강조와 단조로움 사이의 균형"),
        ("쉼 비율", f"{m.pause_ratio_percent:.1f}%", "청중이 의미를 처리할 수 있는 공간"),
        ("평균 쉼", f"{m.avg_pause_sec:.2f}초", "문장/문단 사이 호흡 평균"),
        ("최장 쉼", f"{m.max_pause_sec:.2f}초", "가장 긴 침묵"),
        ("분당 쉼", f"{m.pause_count_per_minute:.1f}회", "0.25초 이상 쉼 빈도"),
        ("중앙 피치", "-" if not np.isfinite(m.median_f0_hz) else f"{m.median_f0_hz:.1f} Hz", "평균적 음높이"),
        ("억양 표준편차", "-" if not np.isfinite(m.f0_std_semitones) else f"{m.f0_std_semitones:.1f} st", "단조로움/과도한 감정선 보조 지표"),
        ("피치 변화폭", "-" if not np.isfinite(m.f0_range_semitones) else f"{m.f0_range_semitones:.1f} st", "전체 억양 움직임"),
        ("피치 불안정 근사", "-" if not np.isfinite(m.jitter_proxy_percent) else f"{m.jitter_proxy_percent:.2f}%", "정밀 임상 지터가 아닌 훈련용 보조 지표"),
        ("유성음 감지", f"{m.voiced_ratio_percent:.1f}%", "피치가 감지된 구간 비율"),
        ("음색 밝기", f"{m.median_centroid_hz:.0f} Hz", "낮으면 둔탁, 높으면 날카로울 수 있음"),
        ("고역 롤오프", f"{m.median_rolloff_hz:.0f} Hz", "고역 성분 분포"),
        ("거친 소리 가능성", f"{m.spectral_flatness_percent:.2f}%", "높으면 잡음성/거친 느낌 가능"),
        ("영교차율", f"{m.zcr_percent:.2f}%", "자음·잡음성·밝기 보조 지표"),
        ("맑음/거침 근사(HNR)", "-" if not np.isfinite(m.hnr_proxy_db) else f"{m.hnr_proxy_db:.1f} dB", "높을수록 상대적으로 맑은 소리 가능"),
        ("리듬 봉우리 밀도", "-" if not np.isfinite(m.rhythm_peaks_per_minute) else f"{m.rhythm_peaks_per_minute:.1f}회/분", "발화 리듬/강약 밀도 보조 지표"),
    ]
    if m.eojeol_per_minute is not None:
        rows.extend([
            ("한국어 어절 속도", f"{m.eojeol_per_minute:.1f}개/분", "전체 시간 기준"),
            ("한국어 음절 속도", f"{m.syllables_per_minute:.1f}개/분", "전체 시간 기준"),
            ("발화시간 기준 어절 속도", f"{m.eojeol_per_speech_minute:.1f}개/분", "쉼 제외, 실제 말하는 속도에 가까움"),
            ("발화시간 기준 음절 속도", f"{m.syllables_per_speech_minute:.1f}개/분", "쉼 제외, 실제 발화 밀도에 가까움"),
            ("원고 어절 수", f"{m.korean_eojeol_count}개", "붙여 넣은 원고 기준"),
            ("원고 음절 수", f"{m.korean_syllable_count}개", "붙여 넣은 원고 기준"),
        ])
    return pd.DataFrame(rows, columns=["지표", "결과", "해석"])
