from __future__ import annotations

import numpy as np
import pandas as pd

from analyzer_core import (
    SEGMENT_END_EVIDENCE_MIN_SEC,
    SEGMENT_EVIDENCE_VERSION,
    SEGMENT_INTONATION_EVIDENCE_MIN_SEC,
    VoiceMetrics,
    label_for,
    mmss,
    score_range,
)
from feedback_engine import (
    ANALYSIS_CONDITION_NOTE,
    ENDING_EVIDENCE_VERSION,
    ENDING_FADE_THRESHOLD_DB,
    ENDING_MIN_EVIDENCE_COUNT,
    ENDING_MIN_SEGMENT_SEC,
    Scores,
    DiagnosisCard,
    derive_segment_pitch_evidence,
    intonation_guidance,
    select_ending_evidence,
    summarize,
)
from reproducibility import RELEASE_LABEL, report_section
from local_storage import LOCAL_STORAGE_NOTICE


def neutralize_coaching_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Use measured signal names for display/export; preserve scoring data."""
    if df is None:
        return pd.DataFrame()
    display = df.copy()
    for column in ("코칭신호", "음성신호", "문장끝음성신호"):
        if column not in display.columns:
            continue
        display[column] = display[column].map(
            lambda value: value.replace("감정선 과다 가능", "구간 피치 분산 큼")
            .replace("발화 말미 힘 과다", "발화 말미 음량 상승")
            .replace("문장 끝 힘 과다", "문장 끝 음량 상승")
            if isinstance(value, str) else value
        )
    return display


def df_preview(df: pd.DataFrame, limit: int = 12, sort_by: str | None = None) -> str:
    if df is None or df.empty:
        return "분석 데이터 없음"
    preview = df.copy()
    if sort_by and sort_by in preview.columns:
        preview = preview.sort_values(sort_by, ascending=False)
    preview = preview.head(limit).replace([np.inf, -np.inf], np.nan).fillna("-")
    try:
        return preview.to_markdown(index=False)
    except Exception:
        return preview.to_string(index=False)


def compact_timeline_table(df: pd.DataFrame) -> pd.DataFrame:
    """Keep report tables readable while CSVs retain exact numeric seconds."""
    if df is None or df.empty or "원본위치" not in df.columns:
        return df
    hidden = {"원본시작초", "원본끝초", "시작초", "끝초", "시작", "끝"}
    return df[[col for col in df.columns if col not in hidden]].copy()


def prepare_sentence_ending_evidence_display(df: pd.DataFrame) -> pd.DataFrame:
    """Label generic segment-tail signals as sentence endings only in this verified table."""
    if df is None or df.empty or "음성신호" not in df.columns:
        return df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()
    display = df.copy()
    display["문장끝음성신호"] = (
        display["음성신호"]
        .fillna("-")
        .astype(str)
        .str.replace("발화 말미", "문장 끝", regex=False)
    )
    return neutralize_coaching_signals(display.drop(columns=["음성신호"]))


def korean_speed_score_evidence(metrics: VoiceMetrics, scores: Scores) -> str:
    """Explain the four fixed pace subscores without changing official scoring."""
    pace_values = [
        metrics.eojeol_per_minute,
        metrics.syllables_per_minute,
        metrics.eojeol_per_speech_minute,
        metrics.syllables_per_speech_minute,
    ]
    if any(value is None for value in pace_values):
        return """### 한국어 말 빠르기 점수 근거

- 전사문 없음: 한국어 어절·음절 속도를 계산하지 않고 보호 기준 **70.0점**을 적용했습니다.
- 확인 방법: 같은 녹음의 완전한 전사문을 함께 넣으면 고정 속도 기준으로 다시 판정합니다."""

    rows = [
        (
            "전체 길이 기준 어절",
            float(metrics.eojeol_per_minute),
            "95~145/분",
            "60 이하 또는 195 이상",
            score_range(float(metrics.eojeol_per_minute), 95, 145, 60, 195),
            35,
        ),
        (
            "전체 길이 기준 음절",
            float(metrics.syllables_per_minute),
            "280~430/분",
            "180 이하 또는 580 이상",
            score_range(float(metrics.syllables_per_minute), 280, 430, 180, 580),
            35,
        ),
        (
            "실제 발화시간 기준 어절",
            float(metrics.eojeol_per_speech_minute),
            "115~175/분",
            "70 이하 또는 230 이상",
            score_range(float(metrics.eojeol_per_speech_minute), 115, 175, 70, 230),
            15,
        ),
        (
            "실제 발화시간 기준 음절",
            float(metrics.syllables_per_speech_minute),
            "330~520/분",
            "220 이하 또는 700 이상",
            score_range(float(metrics.syllables_per_speech_minute), 330, 520, 220, 700),
            15,
        ),
    ]
    table_lines = [
        "| 구성 | 측정값 | 100점 범위 | 0점 경계 | 하위 점수 | 반영 |",
        "|:--|--:|:--|:--|--:|--:|",
    ]
    table_lines.extend(
        f"| {name} | {value:.1f}/분 | {ideal} | {hard} | {component:.1f}점 | {weight}% |"
        for name, value, ideal, hard, component, weight in rows
    )
    components = [row[4] for row in rows]
    weighted_score = components[0] * .35 + components[1] * .35 + components[2] * .15 + components[3] * .15
    official_score = float(scores.sub_scores.get("korean_speed", weighted_score))
    formula = (
        f"{components[0]:.1f}×35% + {components[1]:.1f}×35% + "
        f"{components[2]:.1f}×15% + {components[3]:.1f}×15% = **{official_score:.1f}점**"
    )
    return "\n".join([
        "### 한국어 말 빠르기 점수 근거",
        "",
        *table_lines,
        "",
        f"- 결합 산식: {formula}",
        "- 전사문 완전성 주의: 이 속도는 선택 화자의 입력 전사량을 분석 길이로 나눈 값입니다. "
        "전사문이 일부만 입력되었거나 화자 표기가 빠졌다면 실제보다 느리게 계산될 수 있으므로, "
        "0점 판정 전에는 선택 화자의 전체 발화가 전사되었는지 확인하세요.",
    ])


def intonation_score_evidence(metrics: VoiceMetrics, scores: Scores) -> str:
    """Expose the existing global pitch score and separate it from local flags."""
    std = metrics.f0_std_semitones
    official_score = float(scores.sub_scores.get("pitch_var", 0.0))
    metric, interpretation, _ = intonation_guidance(metrics)
    if std is None or not np.isfinite(std):
        formula = (
            f"유효한 피치 표준편차가 없어 계산상 **{official_score:.1f}점**이 표시됩니다. "
            "억양 방향은 판단 보류입니다."
        )
        direction = "근거 부족"
    elif std < 1.2:
        formula = f"100 × (σ - 0.2) / (1.2 - 0.2) = **{official_score:.1f}점** (0~100점으로 제한)"
        direction = "전체 피치 분산이 작은 방향"
    elif std > 4.5:
        formula = f"100 × (9.0 - σ) / (9.0 - 4.5) = **{official_score:.1f}점** (0~100점으로 제한)"
        direction = "전체 피치 분산이 큰 방향"
    else:
        formula = f"1.2 ≤ σ ≤ 4.5이므로 **{official_score:.1f}점**"
        direction = "프로그램 고정 범위 안"
    return "\n".join([
        "### 전체 억양 변화 점수 근거",
        "",
        f"- 측정값: **{metric}** · st는 반음 단위입니다.",
        "- 고정 기준: 표준편차(σ) **1.2~4.5 st에서 100점**, **0.2 st 이하 또는 9.0 st 이상에서 0점**.",
        f"- 감점 방향: **{direction}**",
        f"- 산식: {formula}",
        "- 표시값은 반올림되며, 점수는 반올림 전 σ로 계산합니다. 피치 변화폭(P95-P5)은 참고값으로 직접 가중하지 않습니다.",
        f"- 해석: {interpretation}",
        f"- 구간별 단조로움과 구분: 전체 분산과 달리, 구간 신호는 {SEGMENT_INTONATION_EVIDENCE_MIN_SEC:.2f}초 이상 발화의 "
        "구간 내부 피치 표준편차가 0.9 st 미만일 때 표시합니다. 전체 점수가 낮아도 단조로운 구간이 많다는 뜻은 아닙니다.",
        "- 기준 성격: 프로그램의 고정 휴리스틱 범위이며, 실제 청취자 평가로 보정된 정상 범위가 아닙니다.",
    ])


def segment_pitch_evidence_section(segment_df: pd.DataFrame) -> str:
    evidence = derive_segment_pitch_evidence(segment_df)
    return "\n".join([
        "### 구간별 억양 판정 범위",
        "",
        f"- 점수용 전체 구간: **{evidence['total_count']}개**",
        f"- 억양 판정 가능: **{evidence['assessed_count']}개** · 단조로움 신호 **{evidence['monotony_count']}개**",
        f"- 제외: 짧은 구간 **{evidence['short_count']}개** · 피치 근거 부족 **{evidence['missing_pitch_count']}개**",
        f"- 집계 근거: {evidence['count_basis']}",
        "- 점수 해석: 기존 단조로움 산식은 점수용 전체 구간 수를 분모로 사용합니다. "
        "판정에서 제외된 구간을 정상으로 확인했다는 뜻은 아닙니다. 판정 가능한 구간이 없으면 강점 해석을 보류합니다.",
    ])


def make_markdown_report(
    metrics: VoiceMetrics,
    scores: Scores,
    cards: list[DiagnosisCard],
    priority_df: pd.DataFrame,
    segment_df: pd.DataFrame,
    pause_df: pd.DataFrame,
    sentence_df: pd.DataFrame,
    filler_df: pd.DataFrame,
    repeat_df: pd.DataFrame,
    ending_evidence_df: pd.DataFrame | None = None,
    reproducibility: dict | None = None,
    analysis_context: dict | None = None,
    audio_info: dict | None = None,
    segmentation_meta: dict | None = None,
    human_validation: dict | None = None,
    scoring_segment_df: pd.DataFrame | None = None,
) -> str:
    strengths, weaknesses, evidence, training = summarize(cards)
    context = analysis_context or {}
    audio = audio_info or {}
    segmentation = segmentation_meta or {}
    optimizer = audio.get("optimization", {}) or {}
    validation = human_validation or {}
    speed_score_evidence = korean_speed_score_evidence(metrics, scores)
    pitch_score_evidence = intonation_score_evidence(metrics, scores)
    segment_evidence_text = (
        segment_pitch_evidence_section(scoring_segment_df)
        if scoring_segment_df is not None else
        "### 구간별 억양 판정 범위\n\n점수용 구간표가 전달되지 않아 집계를 보류했습니다. 표시용 구간표로 대체하지 않습니다."
    )

    def bullet(items, empty_message="해당 항목 없음"):
        return "\n".join([f"- {item}" for item in items]) if items else f"- {empty_message}"

    speed = (
        f"- 한국어 어절 속도: {metrics.eojeol_per_minute:.1f}개/분\n"
        f"- 한국어 음절 속도: {metrics.syllables_per_minute:.1f}개/분\n"
        f"- 발화시간 기준 어절 속도: {metrics.eojeol_per_speech_minute:.1f}개/분"
        if metrics.eojeol_per_minute is not None
        else "- 한국어 속도: 원고가 없어 분석 제외"
    )

    if context.get("multi_speaker") and not context.get("target_audio_extracted"):
        scope_notice = "다중 화자를 분리하지 않은 녹음 전체 분석입니다. 개인 발성 점수는 확정 판정으로 사용하지 마세요."
    elif context.get("target_audio_extracted"):
        scope_notice = "선택 화자의 타임스탬프 구간만 추출했습니다. 화자 전환 시각의 오차 가능성을 분석 조건 지수에 반영했습니다."
    else:
        scope_notice = "단일 화자 또는 화자 미표시 녹음으로 분석했습니다."

    source_sr = audio.get("source_sample_rate")
    source_sr_text = f"{source_sr} Hz" if source_sr else "확인 불가"
    source_duration = audio.get("source_duration_sec")
    if source_duration is None or not np.isfinite(source_duration):
        source_duration = metrics.duration_sec
    confidence_notes = context.get("confidence_notes", [])
    priority_text = df_preview(priority_df, 5) if priority_df is not None and not priority_df.empty else "70점 미만의 최우선 훈련 과제가 없습니다."
    critical_cards = [card for card in cards if float(card.score) < 55.0]
    if critical_cards:
        critical_text = ", ".join(
            f"{card.title} {float(card.score):.1f}점" for card in critical_cards
        )
        score_interpretation = (
            f"- 우선 확인 항목: **{critical_text}** · 종합점수와 별도로 근거와 원본을 확인한 뒤 훈련 방향을 정하세요."
        )
    else:
        score_interpretation = "- 점수 해석: **55점 미만의 별도 핵심 취약점이 확인되지 않았습니다.**"

    if validation.get("snapshot_persisted"):
        validation_snapshot_status = (
            f"공용 데이터 폴더 저장 완료 · 녹음 ID `{validation.get('snapshot_recording_id', '-')}`"
        )
    elif validation.get("snapshot_ready"):
        validation_snapshot_status = "현재 세션에서만 준비됨 · 공용 데이터 저장 실패"
    else:
        validation_snapshot_status = "아직 준비되지 않음"

    speaker_summary = context.get("speaker_summary")
    speaker_table = df_preview(speaker_summary, 20) if isinstance(speaker_summary, pd.DataFrame) and not speaker_summary.empty else "화자 표기 없음"

    estimated_peak = optimizer.get("estimated_peak_mib")
    estimated_peak_text = "계산 불가" if estimated_peak is None else f"약 {estimated_peak:,} MiB"
    optimizer_mode = "자동" if optimizer.get("enabled") else "수동"
    segment_report_df = neutralize_coaching_signals(compact_timeline_table(segment_df))
    pause_report_df = compact_timeline_table(pause_df)
    sentence_report_df = sentence_df.drop(
        columns=[col for col in ["추정시작초", "추정끝초"] if col in sentence_df.columns]
    ) if sentence_df is not None else sentence_df
    ending_candidate_count = 0
    ending_boundary_count = 0
    ending_aligned_count = 0
    ending_usable_count = 0
    ending_excluded_boundary_count = 0
    ending_excluded_alignment_count = 0
    ending_excluded_short_count = 0
    ending_fade_count = 0
    usable_rows, ending_stats = select_ending_evidence(ending_evidence_df)
    if ending_evidence_df is not None and not ending_evidence_df.empty:
        ending_candidate_count = int(ending_stats.get("ending_candidate_count", 0))
        ending_boundary_count = int(ending_stats.get("ending_boundary_count", 0))
        ending_aligned_count = int(ending_stats.get("ending_aligned_count", 0))
        ending_usable_count = int(ending_stats.get("ending_evaluated_count", 0))
        ending_excluded_boundary_count = int(ending_stats.get("ending_excluded_boundary_count", 0))
        ending_excluded_alignment_count = int(ending_stats.get("ending_excluded_alignment_count", 0))
        ending_excluded_short_count = int(ending_stats.get("ending_excluded_short_count", 0))
        ending_fade_count = int(ending_stats.get("ending_fade_count", 0))
        ending_evidence = usable_rows[
            usable_rows["끝음량변화(dB)"] <= ENDING_FADE_THRESHOLD_DB
        ].copy()
        if ending_evidence.empty:
            ending_evidence_text = (
                f"최종 신뢰 기준을 통과한 {ENDING_FADE_THRESHOLD_DB:.1f} dB 이하 "
                "문장 끝 음량 급하락 근거가 없습니다."
            )
        else:
            ending_evidence = ending_evidence.sort_values("끝음량변화(dB)", ascending=True)
            ending_evidence = prepare_sentence_ending_evidence_display(ending_evidence)
            evidence_columns = [
                col for col in [
                    "문장순서", "원본위치", "분석위치", "구간명", "끝음량변화(dB)",
                    "음성길이(초)", "경계시간차(초)", "허용오차(초)", "정렬신뢰도",
                    "문장경계신뢰도", "문장경계근거", "문장끝음성신호", "문장",
                ] if col in ending_evidence.columns
            ]
            ending_evidence_text = df_preview(ending_evidence[evidence_columns], 12)
    else:
        ending_evidence_text = "실제 문장과 연결된 문장 끝 음량 하락 근거가 없습니다."
    ending_fade_rate_percent = (
        ending_fade_count / ending_usable_count * 100.0
        if ending_usable_count else 0.0
    )
    ending_score = float(scores.sub_scores.get("ending", 70.0))
    if ending_usable_count >= ENDING_MIN_EVIDENCE_COUNT:
        ending_score_formula = (
            f"**100 - {ending_fade_rate_percent:.1f}% × 130 = {ending_score:.1f}점** "
            "(최종값은 0~100점 범위로 제한)"
        )
    else:
        ending_score_formula = (
            f"최종 근거가 {ENDING_MIN_EVIDENCE_COUNT}개 미만이므로 감점을 보류하고 "
            f"보호 기준값 **{ending_score:.1f}점** 적용"
        )
    if context.get("target_audio_extracted"):
        timeline_details = f"""- 화자 추출 기준 버전: {context.get('speaker_extraction_version', '-')}
- 원본 시간 추적 버전: {context.get('source_timeline_version', '-')}
- 선택 화자 블록 수: **{context.get('interval_count', 0)}개**
- 화자 블록 연결 무음: **{context.get('join_silence_sec', 0.0):.2f}초**
- 경계 처리: **인공 무음을 점수 입력에 넣지 않고 {len(context.get('analysis_boundaries_sec', []))}개 화자 경계를 강제로 분리**
- 원본 녹음 길이: **{mmss(source_duration)}**
- 선택 화자 분석 길이: **{mmss(metrics.duration_sec)}**"""
        evidence_time_note = (
            "선택 화자 분석에서는 `원본위치`가 실제 녹음 파일을 다시 찾아 들을 때 사용할 시간입니다.\n"
            "`분석위치`는 선택 화자 블록만 이어 붙인 내부 분석 시간입니다."
        )
        segment_time_note = "선택 화자 추출 시 `원본위치`를 실제 녹음 탐색 기준으로 사용하세요."
    else:
        timeline_details = f"""- 선택 화자 추출: **미적용**
- 시간축: **원본 녹음과 내부 분석 시간이 동일**
- 분석 길이: **{mmss(metrics.duration_sec)}**"""
        evidence_time_note = "단일 시간축 분석이므로 표의 시간은 원본 녹음과 동일합니다."
        segment_time_note = "표의 시작·끝은 원본 녹음 시간입니다."

    return f"""# 한국어 목소리 발성·청취감 분석 보고서 {RELEASE_LABEL}

## 1. 분석 범위와 판정 상태

- 분석 범위: **{context.get('scope', '단일 화자 또는 화자 미표시')}**
- 화자 수: **{context.get('speaker_count', 0)}명 감지**
- 판정 상태: **{scope_notice}**
- 분석 조건 지수 근거: {', '.join(confidence_notes) if confidence_notes else '기본 조건 충족'}
- 구간 시간 기준: **{context.get('timeline_basis', '원본 녹음과 내부 분석의 시간축이 동일')}**

### 화자 확인

{speaker_table}

## 2. 종합 점수

- 종합: **{scores.overall:.1f}점** ({label_for(scores.overall)})
- 발성 안정성: **{scores.vocal_stability:.1f}점** ({label_for(scores.vocal_stability)})
- 청취 편안함: **{scores.listening_comfort:.1f}점** ({label_for(scores.listening_comfort)})
- 한국어 전달력: **{scores.korean_delivery:.1f}점** ({label_for(scores.korean_delivery)})
- 설교/발표 코칭: **{scores.sermon_coaching:.1f}점** ({label_for(scores.sermon_coaching)})
- 청중 피로도 추정: **{scores.fatigue_index:.1f}/100**
- 분석 조건 지수: **{scores.confidence:.1f}/100**
- 지수 해석: {ANALYSIS_CONDITION_NOTE}
{score_interpretation}

{speed_score_evidence}

{pitch_score_evidence}

## 3. 오디오 처리 정보

- 원본 형식: {audio.get('source_extension', '확인 불가')}
- 원본 코덱: {audio.get('source_codec', '확인 불가')}
- 원본 샘플레이트: {source_sr_text}
- 원본 채널: {audio.get('source_channels', '확인 불가')}
- 디코딩 방법: {audio.get('decode_method', '확인 불가')}
- 분석 입력 샘플레이트: **{audio.get('analysis_sample_rate', reproducibility.get('sample_rate') if reproducibility else '확인 불가')} Hz**
- 점수 코어 샘플레이트: **{audio.get('scoring_sample_rate', audio.get('analysis_sample_rate', '확인 불가'))} Hz**
- 분석 채널: {audio.get('analysis_channels', 'mono')}
- 해상도 처리: {audio.get('scoring_rule', '입력 해상도 그대로 사용')}
- 그래프 처리: {audio.get('waveform_rule', '표시용 파형을 제한된 점 수로 요약')}
- 로컬 보관 기준: **{context.get('local_data_version', '로컬 보고서 보관 미설정')}**
- 인간 검증 보관 기준: **{validation.get('data_schema_version', '인간 검증 보관 미설정')}**
- 데이터 처리: **{LOCAL_STORAGE_NOTICE}**

### 시간축과 선택 화자 경계

{timeline_details}

### 문장-음성 정렬과 문장 끝 공정성

- 정렬 기준: **{context.get('manual_alignment_basis', context.get('alignment_basis', '음절 비례 시간 추정'))}**
- 선택 화자 정렬 버전: {context.get('selected_alignment_version', '-')}
- 문장 내부 정렬 버전: {context.get('manual_alignment_version', '-')}
- 문장 경계 판정 버전: {context.get('sentence_boundary_version', '-')}
- 문장 끝 음향 근거 버전: {ENDING_EVIDENCE_VERSION}
- 음성 대조 후보: **{ending_candidate_count}개** (같은 음성 구간 중복 제거)
- 종결형 검증 통과: **{ending_boundary_count}개** · 문장 조각/연결형 **{ending_excluded_boundary_count}개 제외**
- 문장 끝·음성 끝 근접 통과: **{ending_aligned_count}개** · 정렬 오차 **{ending_excluded_alignment_count}개 제외**
- 점수에 사용한 최종 문장 끝: **{ending_usable_count}개** · {ENDING_MIN_SEGMENT_SEC:.2f}초 미만 **{ending_excluded_short_count}개 제외**
- 음량 급하락 기준: **{ENDING_FADE_THRESHOLD_DB:.1f} dB 이하**
- 신뢰 문장 끝 급하락: **{ending_fade_count}/{ending_usable_count}개 ({ending_fade_rate_percent:.1f}%)**
- 문장 끝 점수 산식: {ending_score_formula}
- 최소 근거 보호: **최종 근거 {ENDING_MIN_EVIDENCE_COUNT}개 미만이면 문장 끝 감점을 보류**

### 전체 분석 자동 최적화

- 최적화 모드: **{optimizer_mode}**
- 적용 프로필: **{optimizer.get('profile_label', '수동 분석 설정')}**
- 자동 기준 버전: {optimizer.get('algorithm_version', '-')}
- 선택된 분석 입력: **{optimizer.get('selected_sample_rate', audio.get('analysis_sample_rate', '확인 불가'))} Hz**
- 그래프 최대 점 수: **{optimizer.get('max_graph_points', 20000):,}점**
- 화면 표 최대 행 수: **{optimizer.get('max_display_rows', 2000):,}행**
- 예상 최대 메모리: **{estimated_peak_text}**
- 선택 근거: {optimizer.get('reason', '수동 분석 설정')}
- 공정성 보호: **{optimizer.get('fairness_guard', '점수 공식과 임계값을 변경하지 않음')}**

### 발화 구간 자동 맞춤과 점수 공정성

- 표시 구간 모드: **{segmentation.get('mode_label', '오디오 자동 맞춤')}**
- 표시용 발화 최소 길이: **{segmentation.get('display_min_segment_sec', 0.50):.2f}초**
- 표시용 짧은 쉼 병합: **{segmentation.get('display_merge_gap_sec', 0.25):.2f}초**
- 자동 산출 근거: {segmentation.get('reason', '기본 권장값 사용')}
- 자동 기준 버전: {segmentation.get('algorithm_version', '-')}
- 점수용 고정 기준: **발화 최소 {segmentation.get('scoring_min_segment_sec', 0.50):.2f}초 / 짧은 쉼 병합 {segmentation.get('scoring_merge_gap_sec', 0.25):.2f}초**
- 공정성 보호: **자동값은 표·CSV·그래프의 구간 표시만 조정하며 점수 계산에는 사용하지 않습니다.**

### 발화 구간 코칭 근거 보호

- 구간 코칭 기준 버전: {SEGMENT_EVIDENCE_VERSION}
- 말미 음량·피치 판정 최소 길이: **{SEGMENT_END_EVIDENCE_MIN_SEC:.2f}초**
- 단조로움·감정선 판정 최소 길이: **{SEGMENT_INTONATION_EVIDENCE_MIN_SEC:.2f}초**
- 짧은 조각 처리: **수치는 표에 남기되 코칭 신호·우선검토지수·관련 점수 감점에서 제외**
- 용어 구분: **일반 음성 검출 구간은 실제 문장이 아니므로 `발화 말미`로 표시하고, `문장 끝`은 전사 정렬을 통과한 근거에만 사용**

{segment_evidence_text}

## 4. 재현성 확인

{report_section(reproducibility or {})}

### 인간 청취 누적 검증 상태

- 검증 기준 버전: {validation.get('validation_version', '인간 청취 검증 미연결')}
- 현재 분석 점수 스냅샷: **{validation_snapshot_status}**
- 동일 점수 공식으로 평가한 녹음: **{validation.get('recording_count', 0)}개**
- 누적 청취 평가: **{validation.get('rating_count', 0)}개**
- 데이터셋 ID: `{validation.get('dataset_id', '-')}`
- 현재 상태: **{validation.get('status', '평가 자료 없음')}**
- 다음 단계: **분석 화면의 `인간 청취 검증 보관함`에서 현재 녹음을 듣고 실제 청취 평가를 저장**
- 공정성 보호: **사람 평가는 공식 점수를 자동 변경하지 않으며, 충분한 표본의 가중치 권고안만 별도 제시**

## 5. 최우선 훈련 과제

{priority_text}

## 6. 70점 이상으로 확인된 항목

{bullet(strengths)}

## 7. 개선하면 좋은 점

{bullet(weaknesses, '70점 미만의 확정 개선 항목 없음')}

## 8. 판단 근거

{bullet(evidence)}

## 9. 바로 해볼 훈련

{bullet(training, '70점 미만 항목이 없어 필수 훈련을 제시하지 않음')}

## 10. 주요 수치

- 분석 음성 길이: {mmss(metrics.duration_sec)}
- 실제 발화 시간 추정: {mmss(metrics.speech_time_sec)}
- 평균 음량: {metrics.rms_dbfs:.1f} dBFS
- 쉼 비율: {metrics.pause_ratio_percent:.1f}%
- 평균 쉼: {metrics.avg_pause_sec:.2f}초
- 억양 표준편차: {"-" if not np.isfinite(metrics.f0_std_semitones) else f"{metrics.f0_std_semitones:.1f} st"}
- 음색 밝기: {metrics.median_centroid_hz:.0f} Hz
- 맑음/거침 근사: {"-" if not np.isfinite(metrics.hnr_proxy_db) else f"{metrics.hnr_proxy_db:.1f} dB"}
{speed}

## 11. 신뢰 문장 끝 음량 급하락 원본 위치 근거 상위 12개

{evidence_time_note}

종결형 검증, 문장·음성 끝 근접, {ENDING_MIN_SEGMENT_SEC:.2f}초 이상 음향 구간을 모두 통과하고 끝 음량이 {ENDING_FADE_THRESHOLD_DB:.1f} dB 이하로 떨어진 경우만 표시합니다. 문장부호가 있어도 관형형·조사로 끝난 미완성 조각은 제외합니다.

이 표는 실제 정렬 검증을 통과했으므로 일반 구간의 `발화 말미` 신호를 `문장 끝`으로 바꾸어 표시합니다. 원본 분석 데이터와 일반 발화 구간 표의 용어는 변경하지 않습니다.

{ending_evidence_text}

## 12. 우선 검토 발화 구간 상위 15개

{segment_time_note}

`우선검토지수`는 여러 코칭 신호의 고정 가중치를 합쳐 다시 들을 순서를 정하는 상대 지수입니다. 질환·실패 확률이나 절대적 고위험 등급이 아니며, 상위 15개에 포함됐다는 이유만으로 모두 심각한 구간이라고 단정하지 않습니다.

`구간 피치 분산 큼`과 `발화 말미 음량 상승`은 측정 신호입니다. 감정 과다나 발성 힘 과다를 직접 판정하지 않습니다. `억양판정상태`에서 짧은 구간과 피치 근거 부족을 구분합니다.

{SEGMENT_END_EVIDENCE_MIN_SEC:.2f}초 미만 조각에는 말미 음량·피치 코칭 신호를 부여하지 않고, {SEGMENT_INTONATION_EVIDENCE_MIN_SEC:.2f}초 미만 조각에는 단조로움·감정선 코칭 신호를 부여하지 않습니다.

{df_preview(segment_report_df, 15, sort_by='우선검토지수')}

## 13. 쉼 분석

{df_preview(pause_report_df, 15)}

## 14. 정제된 원고 문장 분석

{df_preview(sentence_report_df, 15)}

## 15. 습관어 분석

{df_preview(filler_df, 12)}

※ `그/그런/그게`, `이런/저런`은 문맥에 따라 정상 표현일 수 있어 빈도만 표시하고 자동 감점하지 않습니다.

## 16. 반복어 참고 분석

{df_preview(repeat_df, 12)}

※ 반복어는 문맥에 따라 핵심어 반복일 수 있으므로 결정론적 점수에서 자동 감점하지 않습니다.

---

※ 이 결과는 의학적 진단이 아니라 녹음 기반 훈련용 피드백입니다. 다중 화자 녹음은 반드시 분석 범위와 선택 화자를 확인하세요.
"""
