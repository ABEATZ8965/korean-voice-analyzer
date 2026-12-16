from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
import pandas as pd

from analyzer_core import (
    SEGMENT_INTONATION_EVIDENCE_MIN_SEC,
    VoiceMetrics, score_range, score_lower_better, clamp, label_for,
)


ENDING_EVIDENCE_VERSION = "ending-evidence-v1.1-boundary-proximity-duration-severity"
ENDING_MIN_SEGMENT_SEC = 1.20
ENDING_FADE_THRESHOLD_DB = -7.0
ENDING_MIN_EVIDENCE_COUNT = 8

ANALYSIS_CONDITION_NOTE = (
    "분석 조건 지수는 녹음 길이·음량·전사·화자 분리·문장 끝 근거를 점검한 고정 지수입니다. "
    "정확도 확률이나 인간 청취 검증률이 아닙니다."
)


@dataclass
class Scores:
    overall: float
    vocal_stability: float
    listening_comfort: float
    korean_delivery: float
    sermon_coaching: float
    fatigue_index: float
    confidence: float
    sub_scores: Dict[str, float]


@dataclass
class DiagnosisCard:
    title: str
    score: float
    metric: str
    strength: str
    weakness: str
    reason: str
    training: str
    evidence_available: bool = True


def korean_speed_guidance(m: VoiceMetrics) -> tuple[str, str, str]:
    """Keep the deterministic pace judgment and its coaching direction aligned."""
    if m.eojeol_per_minute is None or m.syllables_per_minute is None:
        return (
            "원고 없음",
            "원고가 없으면 한국어 어절/음절 기준 속도 분석은 제외됩니다.",
            "동일한 원고를 함께 넣고 다시 분석해 한국어 속도에 맞춘 훈련을 확인하세요.",
        )

    speed_metric = (
        f"전체 기준 어절 {m.eojeol_per_minute:.1f}/분(적정 95~145), "
        f"음절 {m.syllables_per_minute:.1f}/분(적정 280~430) / "
        f"발화시간 기준 어절 {m.eojeol_per_speech_minute:.1f}/분(적정 115~175), "
        f"음절 {m.syllables_per_speech_minute:.1f}/분(적정 330~520)"
    )
    if m.eojeol_per_minute > 145 or m.syllables_per_minute > 430:
        return (
            speed_metric,
            "말 빠르기가 빠른 편입니다. 조사, 어미, 본문 설명이 지나가듯 들릴 수 있습니다.",
            "본문의 핵심 문장은 10~15% 늦추고 조사와 어미를 또렷하게 말한 뒤, 적용 한 문장마다 0.5초 쉬세요.",
        )
    if m.eojeol_per_minute < 95 or m.syllables_per_minute < 280:
        return (
            speed_metric,
            "말 빠르기가 느린 편입니다. 설명부가 늘어지거나 긴장감이 떨어질 수 있습니다.",
            "본문 설명의 반복 표현을 줄이고 연결·예화 구간을 10~15% 빠르게 말한 뒤, 적용의 핵심 문장 뒤에서만 0.5초 쉬세요.",
        )
    return (
        speed_metric,
        "속도는 비교적 안정적입니다. 본문 설명, 예화, 적용의 속도 차이를 의도적으로 조절해보세요.",
        "본문은 또렷하게, 예화는 자연스럽게, 적용은 한 문장 뒤 짧게 쉬며 구간별 속도 차이를 유지하세요.",
    )


def intonation_guidance(m: VoiceMetrics) -> tuple[str, str, str]:
    """Explain the direction of the existing global pitch-variation score.

    Global dispersion is not a count of monotonous phrases or proof of an
    emotional delivery problem. Keep the official acoustic measurements and
    score unchanged, and ask for listening confirmation before coaching.
    """
    std = m.f0_std_semitones
    spread = m.f0_range_semitones
    std_text = f"{std:.1f} st" if std is not None and np.isfinite(std) else "측정 불가"
    spread_text = f"{spread:.1f} st" if spread is not None and np.isfinite(spread) else "측정 불가"
    metric = f"전체 피치 표준편차 {std_text} / 피치 변화폭(P95-P5) {spread_text}"
    if std is None or not np.isfinite(std):
        return (
            metric,
            "유효한 피치 근거가 부족해 억양 변화 방향을 판단하지 못했습니다. "
            "계산상 0점을 단조로움이나 과장된 억양으로 해석하지 마세요.",
            "원본 녹음과 피치 그래프를 먼저 확인하고, 같은 문단을 조용한 환경에서 다시 녹음해 비교하세요.",
        )
    if std < 1.2:
        return (
            metric,
            "전체 피치 분산이 프로그램 기준보다 작은 방향입니다. "
            "단조로운 전달인지 원본을 다시 들어 확인해야 합니다.",
            "재청취에서 평평한 전달이 확인되면, 한 문단의 핵심어 2~3개에만 작게 높낮이 대비를 주고 다시 녹음해 비교하세요.",
        )
    if std > 4.5:
        return (
            metric,
            "전체 피치 분산이 프로그램 기준보다 큰 방향으로 감점됐습니다. "
            "이는 단조로움 판정이 아니며, 자연스러운 강조·말투 변화나 피치 추정 오차도 원인이 될 수 있습니다. "
            "과장된 억양인지 원본 재청취로 확인하세요.",
            "원본과 피치 그래프를 먼저 대조하세요. 실제로 과한 높낮이가 들릴 때만 설명부를 편안한 높이로 유지하고 "
            "핵심어에 선택적으로 강조를 남긴 뒤 다시 녹음해 비교하세요.",
        )
    return (
        metric,
        "전체 피치 분산은 프로그램의 고정 범위 안입니다. "
        "특정 구간의 단조로움이나 강조의 적절성은 별도 재청취로 확인하세요.",
        "내용에 맞는 핵심어 강조를 유지하고 설명·질문·적용 구간의 전달 차이를 다시 들어 확인하세요.",
    )


def derive_segment_pitch_evidence(segment_df: pd.DataFrame) -> Dict:
    """Count pitch-assessable segments without changing score weights."""
    total = 0 if segment_df is None else len(segment_df)
    stats = {
        "total_count": total, "assessed_count": 0, "short_count": 0,
        "missing_pitch_count": 0, "monotony_count": 0,
        "count_basis": "구간 데이터 없음" if not total else "판정 상태",
    }
    if not total:
        return stats
    if "억양판정상태" in segment_df.columns:
        status = segment_df["억양판정상태"].fillna("").astype(str)
        short = status.eq("짧은 구간 제외")
        assessed = status.eq("판정 가능")
        stats["count_basis"] = "반올림 전 길이와 유효 피치로 기록한 판정 상태"
    else:
        lengths = pd.to_numeric(
            segment_df.get("길이(초)", pd.Series(np.nan, index=segment_df.index)), errors="coerce"
        )
        pitch = pd.to_numeric(
            segment_df.get("억양변화(st)", pd.Series(np.nan, index=segment_df.index)), errors="coerce"
        )
        short = np.isfinite(lengths) & lengths.lt(SEGMENT_INTONATION_EVIDENCE_MIN_SEC)
        assessed = np.isfinite(lengths) & lengths.ge(SEGMENT_INTONATION_EVIDENCE_MIN_SEC) & np.isfinite(pitch) & pitch.ge(0)
        stats["count_basis"] = "이전 구간표의 표시 길이와 유효 피치에서 추정"
    signals = segment_df.get("코칭신호", pd.Series("", index=segment_df.index)).fillna("").astype(str)
    stats.update({
        "assessed_count": int(assessed.sum()),
        "short_count": int(short.sum()),
        "missing_pitch_count": int((~(short | assessed)).sum()),
        "monotony_count": int((assessed & signals.str.contains("단조로운 구간", regex=False)).sum()),
    })
    return stats


def select_ending_evidence(combined_df: pd.DataFrame) -> tuple[pd.DataFrame, Dict]:
    """Return conservative, de-duplicated acoustic sentence-ending evidence."""
    stats = {
        "ending_evidence_version": ENDING_EVIDENCE_VERSION,
        "ending_candidate_count": 0,
        "ending_boundary_count": 0,
        "ending_aligned_count": 0,
        "ending_evaluated_count": 0,
        "ending_excluded_boundary_count": 0,
        "ending_excluded_alignment_count": 0,
        "ending_excluded_short_count": 0,
        "ending_fade_count": 0,
    }
    if combined_df is None or combined_df.empty:
        return pd.DataFrame(), stats

    work = combined_df.copy()
    if "음성구간" not in work.columns or "끝음량변화(dB)" not in work.columns:
        return pd.DataFrame(), stats
    work = work[work["음성구간"].notna()].copy()
    work["끝음량변화(dB)"] = pd.to_numeric(work["끝음량변화(dB)"], errors="coerce")
    work = work[np.isfinite(work["끝음량변화(dB)"])].copy()
    if work.empty:
        return pd.DataFrame(), stats

    def dedupe_best(frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty:
            return frame.copy()
        out = frame.copy()
        if "경계시간차(초)" in out.columns:
            out["경계시간차(초)"] = pd.to_numeric(out["경계시간차(초)"], errors="coerce")
            out = out.sort_values("경계시간차(초)", ascending=True, na_position="last")
        return out.drop_duplicates(subset=["음성구간"], keep="first")

    candidate_rows = dedupe_best(work)
    boundary_confidence = (
        work["문장경계신뢰도"].fillna("낮음").astype(str)
        if "문장경계신뢰도" in work.columns else
        pd.Series("낮음", index=work.index, dtype=str)
    )
    boundary_rows = work[boundary_confidence.eq("높음")].copy()
    boundary_unique = dedupe_best(boundary_rows)
    alignment_confidence = (
        boundary_rows["정렬신뢰도"].fillna("낮음").astype(str)
        if "정렬신뢰도" in boundary_rows.columns else
        pd.Series("낮음", index=boundary_rows.index, dtype=str)
    )
    aligned_rows = boundary_rows[alignment_confidence.eq("높음")].copy()
    aligned_unique = dedupe_best(aligned_rows)
    if "음성길이(초)" in aligned_rows.columns:
        lengths = pd.to_numeric(aligned_rows["음성길이(초)"], errors="coerce")
        usable_rows = aligned_rows[lengths >= ENDING_MIN_SEGMENT_SEC].copy()
    else:
        usable_rows = aligned_rows.iloc[0:0].copy()
    usable_rows = dedupe_best(usable_rows)

    candidate_count = int(len(candidate_rows))
    boundary_count = int(len(boundary_unique))
    aligned_count = int(len(aligned_unique))
    evaluated_count = int(len(usable_rows))
    fade_count = int((usable_rows["끝음량변화(dB)"] <= ENDING_FADE_THRESHOLD_DB).sum())
    stats.update({
        "ending_candidate_count": candidate_count,
        "ending_boundary_count": boundary_count,
        "ending_aligned_count": aligned_count,
        "ending_evaluated_count": evaluated_count,
        "ending_excluded_boundary_count": max(0, candidate_count - boundary_count),
        "ending_excluded_alignment_count": max(0, boundary_count - aligned_count),
        "ending_excluded_short_count": max(0, aligned_count - evaluated_count),
        "ending_fade_count": fade_count,
    })
    return usable_rows, stats


def derive_coaching_meta(segment_df: pd.DataFrame, combined_df: pd.DataFrame) -> Dict:
    meta = {
        "ending_alignment_available": False,
        "ending_fade_count": 0,
        "ending_evaluated_count": 0,
        "ending_excluded_boundary_count": 0,
        "ending_excluded_alignment_count": 0,
        "ending_excluded_short_count": 0,
        "ending_candidate_count": 0,
        "ending_evidence_version": ENDING_EVIDENCE_VERSION,
        "ending_min_segment_sec": ENDING_MIN_SEGMENT_SEC,
        "ending_fade_threshold_db": ENDING_FADE_THRESHOLD_DB,
        "ending_alignment_basis": "실제 문장과 음성 구간 정렬 자료 없음",
    }
    _, evidence_stats = select_ending_evidence(combined_df)
    total = int(evidence_stats.get("ending_evaluated_count", 0))
    candidate_count = int(evidence_stats.get("ending_candidate_count", 0))
    meta.update(evidence_stats)
    if candidate_count:
        meta.update({
            "ending_alignment_available": total >= ENDING_MIN_EVIDENCE_COUNT,
            "ending_alignment_basis": (
                "종결형 검증 + 문장·음성 끝 근접 + 1.20초 이상 음향 구간"
                if total >= ENDING_MIN_EVIDENCE_COUNT else
                f"최종 신뢰 문장 끝 {total}개로 최소 {ENDING_MIN_EVIDENCE_COUNT}개에 미달"
            ),
        })
    return meta


def calculate_scores(
    m: VoiceMetrics,
    segment_df: pd.DataFrame,
    transcript_meta: Dict,
    analysis_context: Dict | None = None,
) -> Scores:
    analysis_context = analysis_context or {}
    loudness = score_range(m.rms_dbfs, -30, -16, -45, -6)
    clipping = score_lower_better(m.clipping_percent, 0.05, 1.0)
    dynamic = score_range(m.dynamic_range_db, 6, 18, 2, 30)
    jitter = score_lower_better(m.jitter_proxy_percent, 2, 8)
    voiced = score_range(m.voiced_ratio_percent, 45, 85, 20, 98)

    pause_ratio = score_range(m.pause_ratio_percent, 12, 35, 3, 55)
    avg_pause = score_range(m.avg_pause_sec, 0.35, 1.6, 0, 3.5)
    pause_count = score_range(m.pause_count_per_minute, 6, 22, 1, 40)

    pitch_var = score_range(m.f0_std_semitones, 1.2, 4.5, 0.2, 9)
    brightness = score_range(m.median_centroid_hz, 1200, 3500, 500, 6000)
    flatness = score_lower_better(m.spectral_flatness_percent, 3, 15)
    zcr = score_range(m.zcr_percent, 2, 10, 0.5, 18)
    hnr = score_range(m.hnr_proxy_db, 2, 18, -8, 30)
    rhythm = score_range(m.rhythm_peaks_per_minute, 80, 210, 25, 330)

    if m.eojeol_per_minute is not None and m.syllables_per_minute is not None:
        eojeol_speed = score_range(m.eojeol_per_minute, 95, 145, 60, 195)
        syllable_speed = score_range(m.syllables_per_minute, 280, 430, 180, 580)
        articulation_eojeol = score_range(m.eojeol_per_speech_minute, 115, 175, 70, 230)
        articulation_syll = score_range(m.syllables_per_speech_minute, 330, 520, 220, 700)
        korean_speed = eojeol_speed * 0.35 + syllable_speed * 0.35 + articulation_eojeol * 0.15 + articulation_syll * 0.15
    else:
        korean_speed = 70.0

    if segment_df.empty:
        long_segment = monotonous = overemotional = 70.0
    else:
        n = max(len(segment_df), 1)
        signals = segment_df["코칭신호"].astype(str)
        long_segment = clamp(100 - signals.str.contains("긴 발화|매우 긴 발화").sum() / n * 170)
        monotonous = clamp(100 - signals.str.contains("단조로운 구간").sum() / n * 150)
        overemotional = clamp(100 - signals.str.contains("감정선 과다 가능|발화 말미 힘 과다").sum() / n * 120)

    if transcript_meta.get("ending_alignment_available"):
        ending_total = max(int(transcript_meta.get("ending_evaluated_count", 0)), 1)
        ending_fades = int(transcript_meta.get("ending_fade_count", 0))
        ending = clamp(100 - ending_fades / ending_total * 130)
    else:
        ending = 70.0

    if transcript_meta:
        fillers_per_min = float(transcript_meta.get("fillers_per_minute", 0))
        filler = score_lower_better(fillers_per_min, 0.4, 4.0)
        long_ratio = float(transcript_meta.get("long_sentence_ratio", 0))
        sentence = clamp(100 - long_ratio * 180)
        repeat_score = 70.0
    else:
        filler = sentence = repeat_score = 70.0

    vocal_stability = loudness*.18 + clipping*.22 + jitter*.22 + dynamic*.18 + voiced*.10 + hnr*.10
    listening_comfort = pause_ratio*.20 + avg_pause*.12 + pitch_var*.18 + brightness*.16 + flatness*.12 + zcr*.08 + hnr*.08 + rhythm*.06
    korean_delivery = korean_speed*.25 + pause_ratio*.14 + pause_count*.10 + pitch_var*.14 + dynamic*.10 + brightness*.08 + ending*.09 + long_segment*.06 + sentence*.04
    sermon_coaching = ending*.20 + long_segment*.18 + monotonous*.16 + overemotional*.10 + filler*.16 + sentence*.12 + repeat_score*.08

    # 낮을수록 좋은 피로 요인들을 0~100 피로지수로 환산
    fatigue = 100 - (
        listening_comfort*.34 + korean_delivery*.26 + long_segment*.16 + ending*.12 + filler*.12
    )
    fatigue = clamp(fatigue)

    confidence = 100.0
    if m.duration_sec < 45:
        confidence -= 25
    elif m.duration_sec < 90:
        confidence -= 10
    if m.clipping_percent > 0.5:
        confidence -= 20
    if m.voiced_ratio_percent < 20:
        confidence -= 20
    if m.eojeol_per_minute is None:
        confidence -= 12
    if m.rms_dbfs < -40:
        confidence -= 15
    confidence_notes = []
    if analysis_context.get("multi_speaker"):
        if analysis_context.get("target_audio_extracted"):
            confidence -= 10
            confidence_notes.append("화자 타임스탬프 기반 추출 오차 가능")
        else:
            confidence -= 45
            confidence_notes.append("다중 화자를 분리하지 않은 녹음 전체 분석")
    if analysis_context.get("target_audio_extracted") and m.duration_sec < 90:
        confidence -= 10
        confidence_notes.append("선택 화자 분석 길이 90초 미만")
    if not transcript_meta.get("ending_alignment_available"):
        confidence -= 8
        confidence_notes.append("문장 끝 음성 대조 근거 부족")
    confidence = clamp(confidence)
    analysis_context["confidence_notes"] = confidence_notes or ["길이·음량·전사·화자 범위 기본 조건 충족"]

    overall = vocal_stability*.25 + listening_comfort*.27 + korean_delivery*.26 + sermon_coaching*.16 + confidence*.06
    if analysis_context.get("multi_speaker") and not analysis_context.get("target_audio_extracted"):
        overall = min(overall, confidence + 15.0)

    sub = {
        "loudness": loudness, "clipping": clipping, "dynamic": dynamic, "jitter": jitter, "voiced": voiced,
        "pause_ratio": pause_ratio, "avg_pause": avg_pause, "pause_count": pause_count,
        "pitch_var": pitch_var, "brightness": brightness, "flatness": flatness, "zcr": zcr, "hnr": hnr,
        "rhythm": rhythm, "korean_speed": korean_speed, "ending": ending, "long_segment": long_segment,
        "monotonous": monotonous, "overemotional": overemotional, "filler": filler, "sentence": sentence,
        "repeat": repeat_score
    }
    return Scores(
        overall=round(overall,1),
        vocal_stability=round(vocal_stability,1),
        listening_comfort=round(listening_comfort,1),
        korean_delivery=round(korean_delivery,1),
        sermon_coaching=round(sermon_coaching,1),
        fatigue_index=round(fatigue,1),
        confidence=round(confidence,1),
        sub_scores=sub,
    )


def build_diagnosis(m: VoiceMetrics, scores: Scores, segment_df: pd.DataFrame, transcript_meta: Dict) -> List[DiagnosisCard]:
    ss = scores.sub_scores
    cards = []
    def add(title, score, metric, strength, weakness, reason, training, evidence_available=True):
        cards.append(DiagnosisCard(title, round(score,1), metric, strength, weakness, reason, training, evidence_available))

    volume_score = ss["loudness"]*.55 + ss["clipping"]*.45
    if m.rms_dbfs < -35:
        vw = "전체 음량이 낮아 문장 끝 어미, 조사, 받침이 묻힐 수 있습니다."
    elif m.peak_dbfs > -0.5 or m.clipping_percent > .2:
        vw = "큰 소리에서 음성이 찢어지거나 청중에게 압박감 있게 들릴 수 있습니다."
    else:
        vw = "큰 문제는 적지만, 긴 문장 후반부의 음량 하락은 구간 분석에서 계속 확인하세요."
    add("음량과 기본 발성 크기", volume_score,
        f"평균 {m.rms_dbfs:.1f} dBFS / 최대 {m.peak_dbfs:.1f} dBFS / 클리핑 {m.clipping_percent:.2f}%",
        "기본 음량이 안정되면 청중이 내용 자체에 집중하기 쉽습니다.", vw,
        "한국어는 문장 끝의 어미와 조사가 의미를 닫습니다. 끝이 작아지면 확신과 구조가 함께 흐려집니다.",
        "마지막 3음절을 작게 하지 않는 훈련을 하세요. 문장 첫 단어보다 끝 어미를 더 또렷하게 남깁니다.")

    pause_score = ss["pause_ratio"]*.50 + ss["avg_pause"]*.30 + ss["pause_count"]*.20
    if m.pause_ratio_percent < 10:
        pw = "쉼이 부족해 청중이 앞 문장을 이해하기 전에 다음 문장이 들어올 수 있습니다."
    elif m.pause_ratio_percent > 40:
        pw = "쉼이 많아 흐름이 끊기거나 원고를 찾는 듯한 인상을 줄 수 있습니다."
    else:
        pw = "쉼의 양은 비교적 안정적입니다. 이제는 ‘어디서 쉬는가’를 정교하게 조절하면 좋습니다."
    add("쉼과 호흡", pause_score,
        f"쉼 비율 {m.pause_ratio_percent:.1f}% / 평균 쉼 {m.avg_pause_sec:.2f}초 / 분당 쉼 {m.pause_count_per_minute:.1f}회",
        "적절한 쉼은 청중이 의미를 붙잡고 다음 문장을 받을 준비를 하게 합니다.", pw,
        "설교와 발표에서 쉼은 침묵이 아니라 의미 단락을 나누는 표지입니다.",
        "본문 설명 뒤, 예화 전환 전, 적용 문장 앞에 0.5~1초 쉼을 의도적으로 넣어보세요.")

    pitch_metric, pitch_weakness, pitch_training = intonation_guidance(m)
    add("전체 억양 변화", ss["pitch_var"], pitch_metric,
        "전체 피치 분산은 핵심 문장과 보조 문장의 높낮이 대비를 살펴보는 참고값입니다.",
        pitch_weakness,
        "이 점수는 전체 피치 표준편차만 고정 범위와 대조합니다. "
        "구간별 단조로움 횟수나 실제 감정의 적절성을 직접 측정하는 점수가 아닙니다.",
        pitch_training)

    color_score = ss["brightness"]*.45 + ss["flatness"]*.20 + ss["zcr"]*.15 + ss["hnr"]*.20
    if m.median_centroid_hz < 1200:
        cw = "소리가 둔탁하게 잡혀 자음, 받침, 조사 부분이 흐릿할 수 있습니다."
    elif m.median_centroid_hz > 4200:
        cw = "소리가 밝거나 날카롭게 잡혀 장시간 청취 시 피로감을 줄 수 있습니다."
    else:
        cw = "음색 밝기는 비교적 무난합니다. 발음의 앞부분과 문장 끝 처리를 더 다듬으면 좋습니다."
    add("음색 밝기와 명료도", color_score,
        f"밝기 {m.median_centroid_hz:.0f} Hz / 거친 소리 {m.spectral_flatness_percent:.2f}% / HNR근사 {m.hnr_proxy_db:.1f} dB",
        "명료한 음색은 큰 소리보다 오래 편하게 들립니다.", cw,
        "청중은 ‘크다’보다 ‘분명하다’를 더 오래 듣기 편하게 느낍니다.",
        "‘그러나/그러므로/본문은/우리는’ 같은 연결어를 앞쪽으로 또렷하게 말해보세요.")

    stability_score = ss["jitter"]*.40 + ss["dynamic"]*.30 + ss["voiced"]*.15 + ss["hnr"]*.15
    add("발성 안정성과 힘 조절", stability_score,
        f"피치 불안정 {m.jitter_proxy_percent:.2f}% / 음량 변화폭 {m.dynamic_range_db:.1f} dB / 유성음 {m.voiced_ratio_percent:.1f}%",
        "발성이 안정되면 청중은 소리 자체가 아니라 내용에 집중합니다.",
        "점수가 낮다면 목 긴장, 호흡 부족, 강조 과다, 긴 문장 후반부 힘 빠짐 가능성이 있습니다.",
        "피치 불안정과 음량 변화폭은 발성 긴장과 호흡 유지의 간접 신호입니다.",
        "첫 문장을 70% 힘으로 시작하고, 문장 끝까지 같은 방향으로 호흡을 유지하세요.")

    speed_metric, sw, speed_training = korean_speed_guidance(m)
    add("한국어 말 빠르기", ss["korean_speed"], speed_metric,
        "한국어는 어절과 음절을 함께 볼 때 속도 해석이 더 안정적입니다.", sw,
        "영어식 WPM은 한국어 말하기를 정확히 설명하기 어렵습니다. 어절은 의미 단위, 음절은 실제 발화 밀도에 가깝습니다.",
        speed_training)

    if segment_df.empty:
        end_metric = "구간 데이터 없음"
        end_weak = "문장 끝 힘 빠짐 구간을 확인하지 못했습니다."
        long_metric = "구간 데이터 없음"
        long_weak = "긴 발화 구간을 확인하지 못했습니다."
    else:
        total = max(len(segment_df), 1)
        signals = segment_df["코칭신호"].astype(str)
        long = signals.str.contains("긴 발화|매우 긴 발화").sum()
        long_metric = f"긴 발화 의심 {long}개 / 전체 {total}개"
        long_weak = "긴 호흡 구간이 많아 청중이 중간에 의미를 놓칠 수 있습니다." if long/total >= .25 else "일부 긴 발화 구간은 문장 분리가 필요합니다." if long else "긴 발화 구간은 크지 않습니다."

        if transcript_meta.get("ending_alignment_available"):
            fade = int(transcript_meta.get("ending_fade_count", 0))
            ending_total = max(int(transcript_meta.get("ending_evaluated_count", 0)), 1)
            boundary_excluded = int(transcript_meta.get("ending_excluded_boundary_count", 0))
            alignment_excluded = int(transcript_meta.get("ending_excluded_alignment_count", 0))
            short_excluded = int(transcript_meta.get("ending_excluded_short_count", 0))
            ratio = fade / ending_total
            end_metric = (
                f"신뢰 문장 끝 음량 급하락 {fade}개 / 최종 평가 {ending_total}개 ({ratio * 100:.1f}%)"
                f" · 조각 {boundary_excluded}개·정렬 {alignment_excluded}개·짧은 구간 {short_excluded}개 제외"
            )
            end_weak = "실제 문장과 대조된 구간에서 끝 음량 하락이 반복됩니다." if ratio >= .25 else "일부 문장 말미에서 음량 하락 신호가 있습니다." if fade else "대조된 문장에서 끝 음량 하락 신호는 크지 않습니다."
        else:
            boundary_count = int(transcript_meta.get("ending_evaluated_count", 0))
            boundary_excluded = int(transcript_meta.get("ending_excluded_boundary_count", 0))
            alignment_excluded = int(transcript_meta.get("ending_excluded_alignment_count", 0))
            short_excluded = int(transcript_meta.get("ending_excluded_short_count", 0))
            end_metric = (
                f"최종 신뢰 문장 끝 {boundary_count}개 / "
                f"조각 {boundary_excluded}개·정렬 {alignment_excluded}개·짧은 구간 {short_excluded}개 제외 "
                f"· 최소 {ENDING_MIN_EVIDENCE_COUNT}개 필요"
                if boundary_count or boundary_excluded or alignment_excluded or short_excluded
                else "실제 문장 경계와 대조할 근거 부족"
            )
            end_weak = "실제 문장 끝 근거가 충분하지 않아 발화 구간 끝을 문장 끝으로 단정하지 않고 감점을 보류했습니다."

    add("문장 끝 힘 빠짐", ss["ending"], end_metric,
        "문장 끝이 살아 있으면 한국어 어미와 결론성이 분명하게 전달됩니다.", end_weak,
        "문장 끝은 의미를 닫는 지점입니다. 끝이 약해지면 확신과 구조가 흐려질 수 있습니다.",
        "원고 마지막 3음절에 밑줄을 긋고 끝까지 수평으로 보내는 연습을 하세요.")

    add("긴 호흡 구간", ss["long_segment"], long_metric,
        "발화 구간이 적절히 나뉘면 청중은 내용을 더 쉽게 붙잡습니다.", long_weak,
        "긴 호흡은 말하는 사람에게는 자연스러워도 듣는 사람에게는 처리 부담이 큽니다.",
        "12초 이상 이어지는 구간은 원고에서 문장 두 개로 나누거나 중간에 의미 쉼표를 넣으세요.")

    pitch_evidence = derive_segment_pitch_evidence(segment_df)
    assessed = pitch_evidence["assessed_count"]
    mono = pitch_evidence["monotony_count"]
    mono_metric = (
        f"단조로움 신호 {mono}개 / 판정 가능 {assessed}개 · "
        f"짧은 구간 {pitch_evidence['short_count']}개·피치 근거 부족 {pitch_evidence['missing_pitch_count']}개 제외 · "
        f"점수용 전체 {pitch_evidence['total_count']}개"
    )
    mono_weak = (
        "판정 가능한 구간이 없어 단조로움 해석을 보류했습니다. 현재 점수만으로 억양이 좋다고 판단하지 마세요."
        if not assessed else
        "판정 가능한 구간에서 단조로움 신호가 있습니다. 해당 위치를 다시 들어 확인하세요." if mono else
        "판정 가능한 구간에서는 단조로움 신호를 찾지 못했습니다. 제외 구간까지 같은 결과로 해석하지 마세요."
    )
    add("단조로운 구간", ss["monotonous"], mono_metric,
        "판정 가능한 구간의 신호 수를 별도로 확인할 수 있습니다. 제외 구간의 억양은 판정하지 않았습니다.", mono_weak,
        "구간별 판정은 최소 길이와 유효 피치 근거를 충족한 범위에서만 해석합니다. "
        "기존 점수 산식의 분모는 점수용 전체 구간 수로 유지하며, 이 점수는 전체 녹음의 비단조로움을 입증하지 않습니다.",
        "본문 설명 구간에서 핵심 동사와 결론 문장에만 억양 변화를 의도적으로 주세요."
        if assessed else "같은 문단을 다시 녹음하고 충분한 길이의 구간에서 유효 피치가 측정되는지 확인하세요.",
        evidence_available=bool(assessed))

    if transcript_meta:
        filler_metric = (
            f"원문 후보 {int(transcript_meta.get('total_fillers_raw',0))}회 / "
            f"가중 반영 {float(transcript_meta.get('total_fillers',0)):.1f}회 / "
            f"분당 {float(transcript_meta.get('fillers_per_minute',0)):.2f}회"
        )
        fpm = float(transcript_meta.get("fillers_per_minute", 0))
        fw = "습관어가 많은 편입니다." if fpm >= 3 else "습관어가 약간 있습니다." if fpm >= 1 else "습관어 사용은 크지 않습니다."
        sent_metric = f"긴 문장 {int(transcript_meta.get('long_sentence_count',0))}개 / 전체 문장 {int(transcript_meta.get('sentences',0))}개"
        sr = float(transcript_meta.get("long_sentence_ratio", 0))
        sent_w = "긴 문장 비율이 높아 귀로 듣기에 무거울 수 있습니다." if sr >= .25 else "일부 긴 문장을 나누면 더 선명합니다." if sr > 0 else "원고 문장 길이는 비교적 안정적입니다."
    else:
        filler_metric = "원고 없음"
        fw = "원고가 없으면 습관어를 분석할 수 없습니다."
        sent_metric = "원고 없음"
        sent_w = "원고가 없으면 긴 문장/고밀도 문장 분석을 할 수 없습니다."

    add("습관어와 머뭇거림 표현", ss["filler"], filler_metric,
        "습관어가 적으면 문장이 단정하고 확신 있게 들립니다.", fw,
        "‘이제, 그, 뭐, 그러니까’는 연결을 돕기도 하지만 반복되면 청중의 집중을 흐립니다.",
        "습관어가 나오는 전환부에서 말 대신 0.5초 침묵을 사용해보세요.")

    add("원고 문장 밀도", ss["sentence"], sent_metric,
        "문장이 짧고 분명하면 청중이 내용을 놓치지 않습니다.", sent_w,
        "글로 읽기 좋은 문장과 귀로 듣기 좋은 문장은 다릅니다. 설교는 문장을 짧게 가져가는 편이 안전합니다.",
        "긴 문장은 ‘원인/설명/적용’으로 나누고, 한 문장에는 한 가지 주장만 담으세요.")

    return cards


def summarize(cards: List[DiagnosisCard]):
    strengths, weaknesses, evidence, training = [], [], [], []
    for c in cards:
        if not c.evidence_available:
            evidence.append(f"{c.title}: {c.metric}. 평가 근거 부족으로 해석 보류")
            continue
        if c.score >= 70:
            strengths.append(f"{c.title}: {c.metric}. {c.strength}")
        else:
            weaknesses.append(f"{c.title}: {c.metric}. {c.weakness}")
        evidence.append(f"{c.title}: {c.metric}")
        if c.score < 70 and c.training not in training:
            training.append(c.training)
    if not strengths:
        strengths.append("평가 근거가 확인된 70점 이상 항목이 없습니다. 같은 문단을 동일한 환경에서 다시 녹음해 비교하세요.")
    if not weaknesses:
        weaknesses.append("평가 가능한 항목에서 70점 미만의 개선 신호가 없습니다. 근거가 부족한 항목은 상세 근거를 확인하세요.")
    return strengths, weaknesses, evidence, training


def priority_actions(cards: List[DiagnosisCard], limit: int = 5) -> pd.DataFrame:
    weak = sorted((c for c in cards if c.evidence_available and c.score < 70), key=lambda c: c.score)
    rows = []
    for i, c in enumerate(weak[:limit], start=1):
        rows.append({"우선순위": i, "항목": c.title, "점수": c.score, "핵심 문제": c.weakness, "훈련": c.training})
    return pd.DataFrame(rows)
