
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from analyzer_core import count_korean_eojeol, count_korean_syllables, mmss, mmss_tenth

SENTENCE_BOUNDARY_VERSION = "korean-sentence-boundary-v1.1-incomplete-ending-guard"
MANUAL_ALIGNMENT_VERSION = "manual-alignment-v1.3-boundary-proximity"
TIMESTAMP_RE = re.compile(
    r"\[?(?P<a>\d{1,2}):(?P<b>\d{2})(?::(?P<c>\d{2}))?(?P<fraction>\.\d+)?\]?"
)
CONTINUATION_ENDING_RE = re.compile(
    r"(?:고|며|면서|지만|는데|은데|ㄴ데|니까|으니까|라서|해서|되어서|돼서|면|으면|거나|든지|도록|다가|려고|려면|듯이|때문에|반면에|그리고|그런데|그러나|그래서|혹은|또는)$"
)
INCOMPLETE_ENDING_RE = re.compile(
    r"(?:는|은|ㄴ|을|ㄹ|던|라는|이라는|하는|되는|있는|없는|같은|위한|대한|통한|관한|했던|였던|이었던|것을|것이|것은|것과|위해|대해|관해|통해|근거해|되게|하게|있게|없게)$"
)
CONFIDENT_ENDING_RE = re.compile(
    r"(?:니다|습니다|ㅂ니다|입니다|합니다|됩니다|드립니다|겠습니다|했어요|였어요|있어요|없어요|해요|돼요|예요|이에요|네요|군요|거예요|것이에요|것입니다|주세요|하십시오|하세요|할까요|인가요|나요|까요|잖아요|죠|지요|어요|아요|었어|았어|했어|있어|없어|괜찮아|맞아|잖아|거야|것이다|한다|했다|된다|이다|아니다|좋다|맞다|없다|있다|괜찮다|필요하다|중요하다|가능하다|해라|하자|가자|보자|거지|뭐지|되지|맞지|알지|있지|없지|하니|했니|되니|있니|없니|할까|일까|인가|건가|돼|해|줘|봐|말아)$"
)
SECTION_ALIASES = {
    "도입": ["도입", "서론", "오프닝", "시작"],
    "본문 설명": ["본문", "본문설명", "해석", "강해", "설명", "본문 설명"],
    "예화": ["예화", "사례", "이야기"],
    "적용": ["적용", "권면", "실천"],
    "결론": ["결론", "마무리", "맺음"],
    "기도": ["기도", "마침기도"],
}

def timestamp_to_seconds(text: str) -> Optional[float]:
    m = TIMESTAMP_RE.search(text)
    if not m:
        return None
    a = m.group("a")
    b = m.group("b")
    c = m.group("c")
    fraction = float(m.group("fraction") or 0.0)
    if c is None:
        return int(a) * 60 + int(b) + fraction
    return int(a) * 3600 + int(b) * 60 + int(c) + fraction

def remove_timestamps(text: str) -> str:
    return TIMESTAMP_RE.sub("", text).strip()

def normalize_section_name(raw: str) -> str:
    key = raw.strip().replace(" ", "")
    for canonical, aliases in SECTION_ALIASES.items():
        if key in [a.replace(" ", "") for a in aliases]:
            return canonical
    return raw.strip() or "미분류"

def classify_sentence_boundary(raw_piece: str, sentence: str) -> Tuple[str, str]:
    """Classify only defensible Korean sentence endings for score evidence."""
    clean = sentence.strip()
    if re.search(r"[!?！？]\s*$", raw_piece):
        return "높음", "질문·감탄 문장부호로 종결 확인"
    if CONTINUATION_ENDING_RE.search(clean):
        return "낮음", "연결형 어미로 끝나 실제 문장 끝으로 확정하지 않음"
    if INCOMPLETE_ENDING_RE.search(clean):
        return "낮음", "관형형·조사 등 미완성 형태로 끝나 문장부호가 있어도 제외"
    if CONFIDENT_ENDING_RE.search(clean):
        return "높음", "한국어 종결형 어미 확인"
    if re.search(r"[.。]\s*$", raw_piece):
        return "낮음", "마침표는 있지만 한국어 종결형 근거가 부족해 보수적으로 제외"
    return "낮음", "종결형·문장부호 근거 부족"


def split_sentence_records(text: str) -> List[Dict]:
    text = text.strip()
    if not text:
        return []
    # A line break is useful as a candidate boundary, but it is not evidence of
    # punctuation.  Keep the original ending intact so transcript fragments do
    # not become high-confidence sentence endings merely because they occupy a
    # separate line.
    pieces = re.split(
        r"\n+|(?<=[.!?。！？])\s+|(?<=다)\.\s*|(?<=요)\.\s*|(?<=죠)\.\s*",
        text,
    )
    out = []
    for piece in pieces:
        raw_piece = remove_timestamps(piece.strip())
        sentence = raw_piece.strip(" \t\r\n.!?。！？")
        if len(sentence) >= 2 and re.search(r"[가-힣]", sentence):
            confidence, basis = classify_sentence_boundary(raw_piece, sentence)
            out.append({
                "sentence": sentence,
                "boundary_confidence": confidence,
                "boundary_basis": basis,
            })
    return out


def split_sentences(text: str) -> List[str]:
    return [record["sentence"] for record in split_sentence_records(text)]

def parse_manual_transcript(text: str, duration_sec: float) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    clean = text.strip()
    if not clean:
        return pd.DataFrame(), pd.DataFrame(), {}
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    rows = []
    current_section = "미분류"
    line_index = 0
    for line in lines:
        section_match = re.match(r"^(#{1,3}\s*|\[)([가-힣A-Za-z\s]+)(\])?\s*$", line)
        if section_match:
            candidate = section_match.group(2).strip()
            if len(candidate) <= 12:
                current_section = normalize_section_name(candidate)
                continue
        explicit_time = timestamp_to_seconds(line)
        text_no_ts = remove_timestamps(line)
        inline = re.match(r"^\[([가-힣A-Za-z\s]{1,12})\]\s*(.+)$", text_no_ts)
        if inline:
            current_section = normalize_section_name(inline.group(1))
            text_no_ts = inline.group(2).strip()
        sentence_records = split_sentence_records(text_no_ts)
        if not sentence_records and text_no_ts:
            confidence, basis = classify_sentence_boundary(text_no_ts, text_no_ts)
            sentence_records = [{
                "sentence": text_no_ts,
                "boundary_confidence": confidence,
                "boundary_basis": basis,
            }]
        for sentence_index, record in enumerate(sentence_records):
            sent = record["sentence"]
            line_index += 1
            rows.append({
                "순서": line_index,
                "명시시각초": explicit_time if sentence_index == 0 else None,
                "구간명": current_section,
                "문장": sent,
                "문장경계신뢰도": record["boundary_confidence"],
                "문장경계근거": record["boundary_basis"],
                "어절": count_korean_eojeol(sent),
                "음절": count_korean_syllables(sent),
            })
    if not rows:
        return pd.DataFrame(), pd.DataFrame(), {}
    df = pd.DataFrame(rows)
    has_time_anchors = bool(df["명시시각초"].notna().sum() >= 2)
    if has_time_anchors:
        times = df["명시시각초"].astype(float).to_numpy()
        known = np.where(np.isfinite(times))[0]
        starts = np.zeros(len(df), dtype=float)

        def distribute_group(start_index: int, end_index: int, start_time: float, end_time: float) -> None:
            if end_index <= start_index:
                return
            weights = np.maximum(df.iloc[start_index:end_index]["음절"].to_numpy(dtype=float), 1.0)
            before = np.concatenate([[0.0], np.cumsum(weights[:-1])])
            span = max(float(end_time) - float(start_time), 0.1 * len(weights))
            starts[start_index:end_index] = float(start_time) + before / max(weights.sum(), 1.0) * span

        first_known = int(known[0])
        if first_known > 0:
            distribute_group(0, first_known, 0.0, float(times[first_known]))
        for anchor_position, start_index in enumerate(known):
            start_index = int(start_index)
            if anchor_position + 1 < len(known):
                end_index = int(known[anchor_position + 1])
                end_time = float(times[end_index])
            else:
                end_index = len(df)
                end_time = float(duration_sec)
            distribute_group(start_index, end_index, float(times[start_index]), end_time)

        starts = np.clip(starts, 0, duration_sec)
        ends = np.empty_like(starts)
        ends[:-1] = np.maximum(starts[1:], starts[:-1] + 0.1)
        ends[-1] = max(float(duration_sec), starts[-1] + 0.1)
        ends = np.clip(ends, 0, max(float(duration_sec), float(ends[-1])))
    else:
        weights = np.maximum(df["음절"].to_numpy(dtype=float), 1)
        cumulative = np.cumsum(weights) / max(weights.sum(), 1)
        starts = np.concatenate([[0.0], cumulative[:-1] * duration_sec])
        ends = cumulative * duration_sec
    df["추정시작초"] = starts
    df["추정끝초"] = ends
    df["추정길이초"] = np.maximum(df["추정끝초"] - df["추정시작초"], 0.1)
    df["추정시작"] = df["추정시작초"].apply(mmss_tenth)
    df["추정끝"] = df["추정끝초"].apply(mmss_tenth)
    df["어절/분"] = df["어절"] / (df["추정길이초"] / 60.0)
    df["음절/분"] = df["음절"] / (df["추정길이초"] / 60.0)
    df["음절/어절"] = df["음절"] / df["어절"].replace(0, 1)
    df["시간추정신뢰도"] = "보통" if has_time_anchors else "낮음"
    df["시간추정근거"] = (
        "명시/화자 블록 타임스탬프 구간 내 음절 보간"
        if has_time_anchors else
        "전체 길이에 음절 수를 비례 배분한 참고용 추정"
    )
    signals = []
    for _, r in df.iterrows():
        flags = []
        if r["어절"] >= 45 or r["음절"] >= 170:
            flags.append("매우 긴 문장")
        elif r["어절"] >= 32 or r["음절"] >= 120:
            flags.append("긴 문장")
        if r["음절/어절"] >= 4.2:
            flags.append("음절 밀도 높음")
        if r["어절/분"] >= 170 or r["음절/분"] >= 520:
            flags.append("문장 추정 속도 빠름")
        elif r["어절/분"] <= 75 or r["음절/분"] <= 230:
            flags.append("문장 추정 속도 느림")
        signals.append(", ".join(flags) if flags else "양호")
    df["코칭신호"] = signals
    section_rows = []
    for sec, g in df.groupby("구간명", sort=False):
        start = float(g["추정시작초"].min())
        end = float(g["추정끝초"].max())
        dur = max(end - start, 0.1)
        section_rows.append({
            "구간명": sec,
            "추정시작": mmss(start),
            "추정끝": mmss(end),
            "추정길이": mmss(dur),
            "문장수": len(g),
            "어절": int(g["어절"].sum()),
            "음절": int(g["음절"].sum()),
            "어절/분": round(float(g["어절"].sum() / (dur / 60.0)), 1),
            "음절/분": round(float(g["음절"].sum() / (dur / 60.0)), 1),
            "문제문장수": int((g["코칭신호"] != "양호").sum()),
        })
    section_df = pd.DataFrame(section_rows)
    meta = {
        "manual_sentence_count": len(df),
        "manual_section_count": len(section_df),
        "manual_long_sentence_count": int(df["코칭신호"].str.contains("긴 문장|매우 긴 문장").sum()),
        "manual_fast_sentence_count": int(df["코칭신호"].str.contains("빠름").sum()),
        "manual_unclear_ending_count": int((df["문장경계신뢰도"] != "높음").sum()),
        "manual_high_confidence_boundary_count": int((df["문장경계신뢰도"] == "높음").sum()),
        "sentence_boundary_version": SENTENCE_BOUNDARY_VERSION,
        "manual_alignment_version": MANUAL_ALIGNMENT_VERSION,
        "manual_alignment_basis": "명시/화자 블록 타임스탬프 보간" if has_time_anchors else "음절 수 비례 시간 추정",
        "manual_has_timestamps": has_time_anchors,
    }
    display_cols = [
        "순서", "구간명", "추정시작", "추정끝", "추정시작초", "추정끝초", "추정길이초",
        "어절", "음절", "어절/분", "음절/분", "음절/어절", "문장경계신뢰도",
        "문장경계근거", "시간추정신뢰도", "시간추정근거", "코칭신호", "문장",
    ]
    df_display = df[display_cols].copy()
    for col in ["추정시작초", "추정끝초", "추정길이초", "어절/분", "음절/분", "음절/어절"]:
        df_display[col] = df_display[col].round(2)
    return df_display, section_df, meta

def combine_audio_text_segments(segment_df: pd.DataFrame, manual_sentence_df: pd.DataFrame) -> pd.DataFrame:
    if segment_df is None or segment_df.empty or manual_sentence_df is None or manual_sentence_df.empty:
        return pd.DataFrame()
    def to_seconds(v):
        parts = str(v).split(":")
        if len(parts) == 2:
            return float(parts[0]) * 60 + float(parts[1])
        if len(parts) == 3:
            return float(parts[0]) * 3600 + float(parts[1]) * 60 + float(parts[2])
        return 0.0
    rows = []
    for _, sent in manual_sentence_df.iterrows():
        sent_st = float(sent.get("추정시작초", to_seconds(sent["추정시작"])))
        sent_et = float(sent.get("추정끝초", to_seconds(sent["추정끝"])))
        sent_duration = max(sent_et - sent_st, 0.1)
        alignment_tolerance = round(
            min(1.20, max(0.65, 0.55 + 0.12 * min(sent_duration, 5.5))),
            2,
        )
        matches = []
        for _, seg in segment_df.iterrows():
            st = float(seg.get("시작초", 0))
            et = float(seg.get("끝초", 0))
            ov = max(0, min(sent_et, et) - max(sent_st, st))
            boundary_gap = abs(sent_et - et)
            if ov > 0 or boundary_gap <= alignment_tolerance:
                midpoint_gap = abs((sent_st + sent_et) / 2.0 - (st + et) / 2.0)
                matches.append((boundary_gap, -ov, midpoint_gap, seg))
        if matches:
            # Sentence-ending evidence must follow the nearest acoustic ending,
            # not whichever speech segment happens to overlap the most.
            matches.sort(key=lambda item: (item[0], item[1], item[2]))
            boundary_gap, _, _, seg = matches[0]
            time_basis_confidence = str(sent.get("시간추정신뢰도", "낮음"))
            alignment_confidence = (
                "높음"
                if time_basis_confidence != "낮음" and boundary_gap <= alignment_tolerance
                else "낮음"
            )
            rows.append({
                "문장순서": sent["순서"],
                "추정시간": f'{sent["추정시작"]}-{sent["추정끝"]}',
                "구간명": sent["구간명"],
                "문장신호": sent["코칭신호"],
                "문장경계신뢰도": sent.get("문장경계신뢰도", "낮음"),
                "문장경계근거": sent.get("문장경계근거", "근거 없음"),
                "정렬신뢰도": alignment_confidence,
                "정렬근거": (
                    f'추정 문장 끝과 음성 구간 끝 차이 {boundary_gap:.2f}초 '
                    f'(허용 {alignment_tolerance:.2f}초) · {sent.get("시간추정근거", "시간 근거 없음")}'
                ),
                "경계시간차(초)": round(float(boundary_gap), 2),
                "허용오차(초)": alignment_tolerance,
                "음성구간": seg.get("구간"),
                "음성길이(초)": seg.get("길이(초)"),
                "음성신호": seg.get("코칭신호"),
                "원본위치": seg.get("원본위치", f'{seg.get("시작", "-")}-{seg.get("끝", "-")}'),
                "분석위치": seg.get("분석위치", f'{seg.get("시작", "-")}-{seg.get("끝", "-")}'),
                "끝음량변화(dB)": seg.get("끝음량변화(dB)"),
                "우선검토지수": seg.get("우선검토지수"),
                "문장": sent["문장"],
            })
    return pd.DataFrame(rows)
