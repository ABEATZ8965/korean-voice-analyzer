from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional

import pandas as pd


ALL_SPEAKERS = "전체 화자(녹음 흐름만 평가)"
SELECTED_ALIGNMENT_VERSION = "selected-speaker-alignment-v1.3-compressed-and-single-speaker-timestamps"

_TIME_TOKEN = r"\d{1,2}:\d{2}(?::\d{2})?"
_NUMBERED_SPEAKER_RE = re.compile(
    rf"^\s*\[?(?P<speaker>(?:참석자|화자|speaker)\s*[-_#]?\s*\d+)\]?\s*"
    rf"(?:/|\||-|:)??\s*\[?(?P<time>{_TIME_TOKEN})\]?\s*$",
    re.IGNORECASE,
)
_NAMED_SPEAKER_RE = re.compile(
    rf"^\s*\[?(?P<speaker>[가-힣A-Za-z][가-힣A-Za-z0-9 _-]{{0,30}})\]?\s*"
    rf"/\s*\[?(?P<time>{_TIME_TOKEN})\]?\s*$",
    re.IGNORECASE,
)
_LEADING_TIME_RE = re.compile(rf"^\s*\[?{_TIME_TOKEN}\]?\s*[-:/|]?\s*")


def _time_to_seconds(token: str) -> float:
    parts = [int(x) for x in token.split(":")]
    if len(parts) == 2:
        return float(parts[0] * 60 + parts[1])
    return float(parts[0] * 3600 + parts[1] * 60 + parts[2])


def _normalize_speaker(name: str) -> str:
    clean = re.sub(r"\s+", " ", name.strip())
    marker = re.match(r"^(참석자|화자|speaker)\s*[-_#]?\s*(\d+)$", clean, re.IGNORECASE)
    if marker:
        prefix = marker.group(1)
        if prefix.lower() == "speaker":
            prefix = "Speaker"
        return f"{prefix} {marker.group(2)}"
    return clean


def _format_compressed_timestamp(seconds: float) -> str:
    total_tenths = max(0, int(round(float(seconds) * 10.0)))
    minutes = total_tenths // 600
    seconds_tenths = total_tenths % 600
    return f"{minutes:02d}:{seconds_tenths / 10.0:04.1f}"


def parse_speaker_blocks(text: str) -> List[Dict]:
    blocks: List[Dict] = []
    current: Optional[Dict] = None
    for line_number, raw_line in enumerate((text or "").splitlines(), start=1):
        line = raw_line.strip()
        match = _NUMBERED_SPEAKER_RE.match(line) or _NAMED_SPEAKER_RE.match(line)
        if match:
            if current is not None:
                current["text"] = "\n".join(current.pop("lines")).strip()
                blocks.append(current)
            current = {
                "speaker": _normalize_speaker(match.group("speaker")),
                "start_sec": _time_to_seconds(match.group("time")),
                "header_line": line_number,
                "lines": [],
            }
            continue
        if current is not None and line:
            current["lines"].append(line)

    if current is not None:
        current["text"] = "\n".join(current.pop("lines")).strip()
        blocks.append(current)
    return blocks


def detected_speakers(text: str) -> List[str]:
    seen = []
    for block in parse_speaker_blocks(text):
        speaker = block["speaker"]
        if speaker not in seen:
            seen.append(speaker)
    return seen


def recommended_speaker(text: str) -> Optional[str]:
    counts: Counter = Counter()
    for block in parse_speaker_blocks(text):
        counts[block["speaker"]] += len(re.findall(r"[가-힣]", block.get("text", "")))
    return counts.most_common(1)[0][0] if counts else None


def _clean_plain_text(text: str) -> tuple[str, int]:
    cleaned: List[str] = []
    removed = 0
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _NUMBERED_SPEAKER_RE.match(line) or _NAMED_SPEAKER_RE.match(line):
            removed += 1
            continue
        stripped = _LEADING_TIME_RE.sub("", line).strip()
        if not stripped:
            removed += 1
            continue
        cleaned.append(stripped)
    return "\n".join(cleaned).strip(), removed


def clean_transcript_metadata(text: str) -> tuple[str, int]:
    """Remove speaker/timestamp metadata without changing spoken wording."""
    blocks = parse_speaker_blocks(text)
    if blocks:
        body = "\n".join(block.get("text", "") for block in blocks if block.get("text", ""))
        return body.strip(), len(blocks)
    return _clean_plain_text(text)


def prepare_transcript_scope(
    text: str,
    duration_sec: float,
    selected_speaker: Optional[str],
) -> Dict:
    blocks = parse_speaker_blocks(text)
    speakers = []
    for block in blocks:
        if block["speaker"] not in speakers:
            speakers.append(block["speaker"])

    multi_speaker = len(speakers) >= 2
    target = selected_speaker if selected_speaker in speakers else None
    use_all = selected_speaker == ALL_SPEAKERS or (multi_speaker and target is None)
    intervals = []
    alignment_text = ""

    if blocks:
        chosen = blocks if use_all or target is None else [b for b in blocks if b["speaker"] == target]
        clean_text = "\n".join(b.get("text", "") for b in chosen if b.get("text", "")).strip()
        if use_all:
            stamped_lines = []
            for block in chosen:
                minute = int(block["start_sec"] // 60)
                second = int(block["start_sec"] % 60)
                if block.get("text", ""):
                    stamped_lines.append(f"[{minute:02d}:{second:02d}] {block['text']}")
            alignment_text = "\n".join(stamped_lines).strip()
            alignment_basis = "원본 화자 블록 타임스탬프"
        elif multi_speaker and target is not None:
            stamped_lines = []
            analysis_cursor = 0.0
            for index, block in enumerate(blocks):
                if block["speaker"] != target:
                    continue
                start = max(0.0, min(float(block["start_sec"]), duration_sec))
                if index + 1 < len(blocks):
                    end = max(start, min(float(blocks[index + 1]["start_sec"]), duration_sec))
                else:
                    end = duration_sec
                if end - start < 0.10:
                    continue
                intervals.append((start, end))
                if block.get("text", ""):
                    stamp = _format_compressed_timestamp(analysis_cursor)
                    stamped_lines.append(f"[{stamp}] {block['text']}")
                analysis_cursor += end - start
            alignment_text = "\n".join(stamped_lines).strip()
            alignment_basis = "선택 화자 블록의 압축 타임스탬프"
        else:
            stamped_lines = []
            for block in chosen:
                if block.get("text", ""):
                    stamp = _format_compressed_timestamp(block["start_sec"])
                    stamped_lines.append(f"[{stamp}] {block['text']}")
            alignment_text = "\n".join(stamped_lines).strip() or clean_text
            alignment_basis = "단일 화자 블록의 원본 타임스탬프"
        removed_lines = len(blocks)
    else:
        clean_text, removed_lines = _clean_plain_text(text)
        alignment_text = text.strip()
        alignment_basis = "원문 타임스탬프 또는 음절 비례 추정"

    if multi_speaker and use_all:
        scope = "다중 화자 녹음 전체"
    elif target is not None:
        scope = f"선택 화자: {target}"
    else:
        scope = "단일 화자 또는 화자 미표시"

    summary_rows = []
    for speaker in speakers:
        own = [b for b in blocks if b["speaker"] == speaker]
        body = " ".join(b.get("text", "") for b in own)
        summary_rows.append({
            "화자": speaker,
            "발화 블록": len(own),
            "한글 음절": len(re.findall(r"[가-힣]", body)),
            "선택": "분석 대상" if target == speaker and not use_all else "",
        })

    return {
        "clean_text": clean_text,
        "alignment_text": alignment_text,
        "blocks": blocks,
        "speakers": speakers,
        "speaker_count": len(speakers),
        "multi_speaker": multi_speaker,
        "selected_speaker": target,
        "use_all_speakers": use_all,
        "scope": scope,
        "intervals": intervals,
        "alignment_basis": alignment_basis,
        "selected_alignment_version": SELECTED_ALIGNMENT_VERSION,
        "metadata_removed_lines": removed_lines,
        "has_speaker_timestamps": bool(blocks),
        "speaker_summary": pd.DataFrame(summary_rows),
    }
