from __future__ import annotations

import gc
import hashlib
import time

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from local_storage import LOCAL_DATA_VERSION, LOCAL_STORAGE_NOTICE, load_last_report, save_last_report

from analyzer_core import (
    AUTO_OPTIMIZER_VERSION,
    ADAPTIVE_SEGMENT_VERSION,
    CANONICAL_MERGE_GAP_SEC,
    CANONICAL_MIN_SEGMENT_SEC,
    SEGMENT_END_EVIDENCE_MIN_SEC,
    SEGMENT_EVIDENCE_VERSION,
    SEGMENT_INTONATION_EVIDENCE_MIN_SEC,
    SPEAKER_EXTRACTION_VERSION,
    SOURCE_TIMELINE_VERSION,
    load_uploaded_audio,
    load_recorded_audio,
    extract_audio_intervals,
    attach_source_timeline,
    make_waveform_envelope,
    prepare_scoring_audio,
    analyze_audio,
    get_speech_segments,
    recommend_segment_parameters,
    analyze_pause_table,
    metrics_table,
    label_for,
    clamp,
)
from text_korean import analyze_transcript
from manual_alignment import (
    MANUAL_ALIGNMENT_VERSION,
    SENTENCE_BOUNDARY_VERSION,
    parse_manual_transcript,
    combine_audio_text_segments,
)
from feedback_engine import (
    ANALYSIS_CONDITION_NOTE,
    ENDING_EVIDENCE_VERSION,
    ENDING_FADE_THRESHOLD_DB,
    ENDING_MIN_EVIDENCE_COUNT,
    ENDING_MIN_SEGMENT_SEC,
    calculate_scores,
    build_diagnosis,
    summarize,
    priority_actions,
    derive_coaching_meta,
)
from report_utils import (
    intonation_score_evidence, make_markdown_report,
    neutralize_coaching_signals, segment_pitch_evidence_section,
)
from reproducibility import (
    FILE_VERSION_TAG,
    RELEASE_LABEL,
    SCORING_VERSION,
    audio_fingerprint,
    make_reproducibility_metadata,
    metadata_dataframe,
)
from human_calibration import (
    HUMAN_VALIDATION_VERSION,
    MIN_HUMAN_SCORE_STD,
    MIN_WEIGHT_RATINGS,
    MIN_WEIGHT_RECORDINGS,
    SCORE_LABELS,
    WEIGHT_KEYS,
    load_analysis_snapshot,
    load_ratings,
    make_analysis_snapshot,
    make_calibration_report,
    ratings_dataframe,
    save_analysis_snapshot,
    summarize_calibration,
    upsert_rating,
)
from transcript_scope import (
    ALL_SPEAKERS,
    SELECTED_ALIGNMENT_VERSION,
    detected_speakers,
    recommended_speaker,
    prepare_transcript_scope,
)
from plot_utils import (
    plot_waveform,
    plot_loudness,
    plot_pitch,
    plot_centroid,
    plot_problem_segments,
    plot_score_radar,
)

ANALYSIS_FAMILY_COMPATIBILITY_KEY = "python_local_v5_4_8_1_compact_validation_ui"
ANALYSIS_REPORT_FILENAME = (
    f"korean_voice_analysis_report_{FILE_VERSION_TAG}_segment_evidence_context.md"
)
HUMAN_VALIDATION_REPORT_FILENAME = f"human_listener_validation_report_{FILE_VERSION_TAG}.md"
HUMAN_RATINGS_FILENAME = f"human_listener_ratings_{FILE_VERSION_TAG}.csv"
MANUAL_SENTENCE_FILENAME = f"manual_sentence_analysis_{FILE_VERSION_TAG}.csv"
SPEECH_SEGMENTS_FILENAME = f"speech_segments_{FILE_VERSION_TAG}.csv"

st.set_page_config(
    page_title=f"한국어 목소리 분석기 {RELEASE_LABEL}",
    page_icon="🎙️",
    layout="wide",
)


def show_plot(figure) -> None:
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)


@st.cache_resource
def get_persistent_report_store():
    """Keep the latest local report across reruns and browser sessions."""
    return {}


def save_persistent_report(report_text: str, file_name: str) -> dict:
    record = {
        "report": report_text,
        "file_name": file_name,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    st.session_state["voice_last_report"] = record
    st.session_state["voice_report_archive_open"] = False
    shared_store = get_persistent_report_store()
    shared_store.clear()
    shared_store.update(record)
    try:
        save_last_report(record)
    except (OSError, ValueError) as exc:
        record["storage_warning"] = f"로컬 디스크에 최근 보고서를 보관하지 못했습니다: {exc}"
    return record


def load_persistent_report() -> dict | None:
    session_record = st.session_state.get("voice_last_report")
    if isinstance(session_record, dict) and session_record.get("report"):
        return session_record
    shared_store = get_persistent_report_store()
    if shared_store.get("report"):
        record = dict(shared_store)
        st.session_state["voice_last_report"] = record
        return record
    disk_record = load_last_report()
    if disk_record:
        shared_store.clear()
        shared_store.update(disk_record)
        st.session_state["voice_last_report"] = disk_record
        return disk_record
    return None


def set_report_archive_open(opened: bool) -> None:
    st.session_state["voice_report_archive_open"] = bool(opened)


def show_report_archive(record: dict) -> None:
    """Keep a restored report compact until the user explicitly opens it."""
    with st.sidebar:
        with st.expander("📁 최근 보고서 보관함", expanded=False):
            st.caption(f"저장 시각: {record.get('saved_at', '확인 불가')}")
            st.caption(f"파일: {record.get('file_name', 'korean_voice_analysis_report.md')}")
            if st.session_state.get("voice_report_archive_open", False):
                st.button(
                    "보고서 본문이 열려 있습니다",
                    key="report_archive_already_open",
                    disabled=True,
                    use_container_width=True,
                )
            else:
                st.button(
                    "보고서 열기",
                    key="report_archive_open",
                    on_click=set_report_archive_open,
                    args=(True,),
                    use_container_width=True,
                )
            st.download_button(
                "Markdown 바로 저장",
                data=str(record.get("report", "")).encode("utf-8"),
                file_name=str(record.get("file_name", "korean_voice_analysis_report.md")),
                mime="text/markdown",
                key="report_archive_download",
                on_click="ignore",
                use_container_width=True,
            )
            st.caption("본문을 열지 않아도 보고서 파일을 바로 저장할 수 있습니다.")


def show_persistent_report(record: dict, restored: bool = False) -> None:
    st.subheader("Markdown 보고서")
    if restored:
        st.success(
            f"보관함에서 마지막 보고서를 열었습니다. 앱을 종료하거나 이전 버전 폴더를 지워도 유지됩니다. "
            f"저장 시각: {record.get('saved_at', '확인 불가')}"
        )
        st.button(
            "보관함으로 접기",
            key="report_archive_close",
            on_click=set_report_archive_open,
            args=(False,),
        )
    else:
        st.caption("분석이 끝나면 가장 먼저 전체 보고서를 확인하고 바로 저장할 수 있습니다.")
    st.download_button(
        "Markdown 보고서 다운로드",
        data=str(record.get("report", "")).encode("utf-8"),
        file_name=str(record.get("file_name", "korean_voice_analysis_report.md")),
        mime="text/markdown",
        key="persistent_markdown_report_download",
        on_click="ignore",
    )
    if record.get("storage_warning"):
        st.warning(str(record["storage_warning"]))
    st.markdown(str(record.get("report", "")))


def _audio_mime_type(source_name: str) -> str:
    extension = str(source_name or "").lower().rsplit(".", 1)[-1]
    return {
        "wav": "audio/wav", "mp3": "audio/mpeg", "m4a": "audio/mp4",
        "aac": "audio/aac", "flac": "audio/flac", "ogg": "audio/ogg",
    }.get(extension, "audio/wav")


def show_human_validation_panel(snapshot: dict | None, audio_bytes: bytes | None = None) -> None:
    """Collect local listener ratings and show guarded validation evidence."""
    scoring_version = str(snapshot.get("scoring_version")) if snapshot else SCORING_VERSION
    records = load_ratings()
    summary = summarize_calibration(records, scoring_version=scoring_version)

    with st.expander("👂 인간 청취 검증 보관함", expanded=False):
        st.caption(
            "여러 녹음의 프로그램 점수와 실제 청취 평가를 로컬에서 대조합니다. "
            "검증 데이터에는 음성·전사 원문 파일을 저장하지 않습니다. 공식 점수도 자동으로 바꾸지 않습니다."
        )
        st.caption(LOCAL_STORAGE_NOTICE)
        entry_tab, summary_tab, export_tab = st.tabs(["최근 분석 평가", "누적 검증", "보고서·CSV"])

        with entry_tab:
            if not snapshot:
                st.info("음성을 한 번 분석하면 최근 분석의 인간 청취 평가를 등록할 수 있습니다.")
            else:
                st.markdown(f"**최근 분석:** {snapshot.get('source_name', '분석 음성')}")
                st.caption(
                    f"녹음 ID: {snapshot.get('recording_id', '-')} · "
                    f"점수 공식: {snapshot.get('scoring_version', '-')}"
                )
                st.info(
                    "가능하면 프로그램 점수를 다시 보지 않고 음성을 먼저 들은 뒤 평가하세요. "
                    "같은 녹음과 같은 평가자 이름으로 다시 저장하면 기존 평가가 수정됩니다."
                )
                if audio_bytes:
                    st.audio(audio_bytes, format=_audio_mime_type(str(snapshot.get("source_name", ""))))
                    st.caption("평가 편의를 위해 현재 업로드된 동일 파일을 재생합니다. 음성은 검증 데이터에 저장되지 않습니다.")
                else:
                    st.caption("앱을 다시 연 경우 원본 파일을 다시 업로드하면 동일 파일인지 확인한 뒤 이곳에 재생기가 나타납니다.")
                with st.form(f"human_listener_rating_{snapshot.get('snapshot_id', 'latest')}"):
                    f1, f2 = st.columns(2)
                    with f1:
                        recording_label = st.text_input(
                            "녹음 구분명",
                            value=str(snapshot.get("source_name", "분석 음성")),
                            help="예: 2026-08-17 주일설교, 연습 1차",
                        )
                    with f2:
                        evaluator = st.text_input(
                            "평가자 구분명",
                            value="평가자 1",
                            help="실명 대신 평가자 1, 동료 A처럼 적어도 됩니다.",
                        )
                    blind_review = st.checkbox(
                        "프로그램 점수를 보지 않고 먼저 들은 블라인드 평가입니다",
                        value=False,
                    )
                    st.markdown("##### 실제로 들은 인상 · 0점 매우 부족 / 100점 매우 우수")
                    human_scores = {}
                    score_columns = st.columns(5)
                    for column, (key, label) in zip(score_columns, SCORE_LABELS.items()):
                        with column:
                            human_scores[key] = st.slider(label, 0, 100, 75, 1)
                    note = st.text_area(
                        "짧은 청취 메모",
                        placeholder="예: 초반은 편안했지만 결론에서 문장 끝이 약하게 들림",
                        height=90,
                    )
                    submitted = st.form_submit_button("이 청취 평가 저장", type="primary")
                if submitted:
                    try:
                        _, action = upsert_rating(
                            snapshot,
                            evaluator,
                            human_scores,
                            recording_label=recording_label,
                            note=note,
                            blind_review=blind_review,
                        )
                        st.success("기존 평가를 수정했습니다." if action == "updated" else "청취 평가를 저장했습니다.")
                        records = load_ratings()
                        summary = summarize_calibration(records, scoring_version=scoring_version)
                    except (OSError, ValueError) as exc:
                        st.error(f"청취 평가를 저장하지 못했습니다: {exc}")

        with summary_tab:
            weight = summary["weight_validation"]
            s1, s2, s3, s4 = st.columns(4)
            s1.metric("검증 녹음", f"{summary['recording_count']}/{MIN_WEIGHT_RECORDINGS}개")
            s2.metric("청취 평가", f"{summary['rating_count']}/{MIN_WEIGHT_RATINGS}개")
            s3.metric("평가자 표기", f"{summary['evaluator_count']}명")
            s4.metric("사람 점수 분산", f"{weight['human_score_std']:.1f}/{MIN_HUMAN_SCORE_STD:.1f}")
            progress_recordings = min(1.0, summary["recording_count"] / MIN_WEIGHT_RECORDINGS)
            progress_ratings = min(1.0, summary["rating_count"] / MIN_WEIGHT_RATINGS)
            progress_spread = min(1.0, weight["human_score_std"] / MIN_HUMAN_SCORE_STD)
            readiness = int(round(min(progress_recordings, progress_ratings, progress_spread) * 100))
            st.progress(readiness, text=f"가중치 검증 준비도 {readiness}%")
            st.markdown(f"**현재 판정:** {summary['status']}")
            st.caption(
                "녹음 수·평가 수·점수 분산을 모두 충족해야 가중치 재검토 여부를 판정합니다. "
                "비슷한 점수의 녹음만 모으면 가중치를 검증할 수 없습니다."
            )
            if summary["rating_count"]:
                st.dataframe(summary["metrics"], use_container_width=True, hide_index=True)
                st.markdown("##### 가청 영역 가중치 검증")
                weight_table = pd.DataFrame([
                    {
                        "항목": SCORE_LABELS[key],
                        "공식(%)": weight["default_weights"][key] * 100.0,
                        "검증권고안(%)": weight["suggested_weights"][key] * 100.0,
                    }
                    for key in WEIGHT_KEYS
                ])
                st.dataframe(weight_table.round(2), use_container_width=True, hide_index=True)
                st.info(weight["recommendation"])
            else:
                st.info("아직 저장된 청취 평가가 없습니다.")

        with export_tab:
            validation_report = make_calibration_report(summary)
            export_df = ratings_dataframe(records)
            st.download_button(
                "인간 청취 검증 Markdown 다운로드",
                data=validation_report.encode("utf-8"),
                file_name=HUMAN_VALIDATION_REPORT_FILENAME,
                mime="text/markdown",
                on_click="ignore",
                use_container_width=True,
            )
            st.download_button(
                "누적 인간 평가 CSV 다운로드",
                data=export_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=HUMAN_RATINGS_FILENAME,
                mime="text/csv",
                on_click="ignore",
                use_container_width=True,
            )
            st.caption(
                "검증 원본은 버전 폴더 밖의 공용 데이터 폴더에 남으므로 프로그램 버전을 교체하거나 "
                "이전 버전 폴더를 지워도 유지됩니다."
            )

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        min-width: 0 !important;
    }
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] * {
        font-size: 0.78rem !important;
        line-height: 1.22 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        word-break: keep-all !important;
        overflow-wrap: anywhere !important;
    }
    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {
        font-size: 1.28rem !important;
        line-height: 1.22 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
        word-break: keep-all !important;
        overflow-wrap: anywhere !important;
    }
    [data-testid="stMetricDelta"],
    [data-testid="stMetricDelta"] * {
        font-size: 0.72rem !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title(f"🎙️ 한국어 목소리 발성·청취감 분석기 {RELEASE_LABEL}")
st.caption("로컬 실행 · 실제 청취 평가 대조 · 가중치 교차검증 · 공식 점수 재현성 유지")

with st.sidebar:
    st.caption("로컬 분석 · 외부 전송 없음 · 공식 점수 고정")
    st.info("비교할 때는 보고서의 파일·음성·전사문·설정 ID가 같은지 확인하세요.")

input_method = st.radio(
    "분석 방식 선택",
    ["음성 파일 업로드", "마이크로 바로 녹음"],
    horizontal=True,
)

uploaded_file = None
recorded_audio = None

if input_method == "음성 파일 업로드":
    uploaded_file = st.file_uploader(
        "분석할 음성 파일을 업로드하세요",
        type=["wav", "mp3", "m4a", "aac", "flac", "ogg"],
    )
else:
    if hasattr(st, "audio_input"):
        recorded_audio = st.audio_input("녹음 버튼을 눌러 한국어 설교/발표 샘플을 녹음하세요")
    else:
        st.error("현재 Streamlit 버전에서는 마이크 녹음을 사용할 수 없습니다. 파일 업로드를 사용하세요.")

transcript = st.text_area(
    "수동 전사문 / 실제 원고",
    height=260,
    placeholder=(
        "실제로 말한 내용에 가까운 전사문을 넣어주세요.\n\n"
        "선택적으로 아래처럼 표시하면 더 좋습니다.\n"
        "[도입]\n"
        "[00:00] 오늘 본문은 우리에게 믿음이 무엇인지 보여줍니다.\n"
        "[본문 설명]\n"
        "[02:10] 바울은 여기서 교회의 정체성을 먼저 말합니다.\n"
        "[적용]\n"
        "[04:30] 그러므로 우리는..."
    ),
)

speaker_names = detected_speakers(transcript)
speaker_choice = None
if len(speaker_names) >= 2:
    recommended = recommended_speaker(transcript) or speaker_names[0]
    ordered_speakers = [recommended] + [name for name in speaker_names if name != recommended]
    speaker_choice = st.selectbox(
        "분석할 화자 선택",
        ordered_speakers + [ALL_SPEAKERS],
        index=0,
        help="한 사람의 발성을 평가하려면 해당 화자를 선택하세요. 가장 많이 말한 화자가 기본 추천됩니다.",
    )
    st.warning(
        f"화자 {len(speaker_names)}명이 감지되었습니다. 현재 선택: {speaker_choice}. "
        "전체 화자를 선택하면 개인 발성 점수의 신뢰도가 제한됩니다."
    )
elif len(speaker_names) == 1:
    speaker_choice = speaker_names[0]
    st.info(f"화자 표기에서 {speaker_choice} 1명을 감지했습니다. 화자 표기는 분석 원고에서 자동 제외됩니다.")

st.subheader("분석 설정")
st.caption("전체 분석과 발화 구간이 기본적으로 자동 최적화됩니다. 점수 공식과 임계값은 고정되어 최적화가 점수를 임의로 바꾸지 않습니다.")
with st.expander("고급 설정", expanded=False):
    auto_optimize = st.toggle(
        "전체 분석 자동 최적화",
        value=True,
        help="파일 길이와 원본 샘플레이트를 보고 분석 입력 해상도, 그래프 점 수, 화면 표 행 수를 결정론적으로 정합니다.",
    )
    manual_target_sr = 22050
    if auto_optimize:
        st.info("분석 시작 후 파일 헤더를 확인해 원본 보존/22,050/44,100Hz와 화면 밀도를 자동으로 선택합니다.")
    else:
        manual_target_sr = st.selectbox("분석 샘플레이트", [16000, 22050, 44100], index=1)
    segmentation_mode = st.radio(
        "발화 구간 기준",
        ["오디오 자동 맞춤 (권장)", "수동 설정"],
        horizontal=True,
        help="자동값은 표·CSV·그래프의 구간 묶음에만 쓰이고 점수는 고정 기준으로 계산됩니다.",
    )
    manual_min_segment_sec = CANONICAL_MIN_SEGMENT_SEC
    manual_merge_gap_sec = CANONICAL_MERGE_GAP_SEC
    if segmentation_mode == "수동 설정":
        manual_min_segment_sec = st.slider("표시용 발화 구간 최소 길이", 0.30, 2.00, 0.50, 0.05)
        manual_merge_gap_sec = st.slider("표시용 짧은 쉼 병합 기준", 0.10, 0.80, 0.25, 0.05)
    show_all_expanders = st.checkbox("상세 해석을 처음부터 펼쳐 보기", value=False)

analyze_clicked = st.button("분석하기", type="primary")

if not analyze_clicked:
    retained_report = load_persistent_report()
    if retained_report:
        show_report_archive(retained_report)
        if st.session_state.get("voice_report_archive_open", False):
            show_persistent_report(retained_report, restored=True)
        else:
            st.info("음성 파일을 업로드하거나 녹음한 뒤 분석하기를 누르세요. 최근 보고서는 왼쪽 보관함에 접어 두었습니다.")
    else:
        st.info("음성 파일을 업로드하거나 녹음한 뒤 분석하기를 누르세요. 수동 전사문을 넣으면 분석력이 가장 높아집니다.")
    rating_snapshot = load_analysis_snapshot()
    rating_audio_bytes = None
    current_audio = uploaded_file if uploaded_file is not None else recorded_audio
    if rating_snapshot and current_audio is not None:
        try:
            candidate_bytes = current_audio.getvalue()
            candidate_file_id = hashlib.sha256(candidate_bytes).hexdigest()[:16]
            if candidate_file_id == str(rating_snapshot.get("file_id", "")):
                rating_audio_bytes = candidate_bytes
        except (AttributeError, OSError, ValueError):
            rating_audio_bytes = None
    show_human_validation_panel(rating_snapshot, rating_audio_bytes)
    st.stop()

try:
    analysis_started = time.perf_counter()
    progress_bar = st.progress(0, text="분석 준비 중 · 0%")
    progress_status = st.empty()

    def update_progress(percent: float, label: str) -> None:
        value = max(0, min(100, int(round(percent))))
        elapsed = time.perf_counter() - analysis_started
        progress_bar.progress(value, text=f"{label} · {value}%")
        progress_status.caption(f"현재 단계: {label} · 경과 {elapsed:.1f}초")

    source_name = ""
    source_bytes = b""
    update_progress(3, "입력 파일을 확인하는 중")
    if uploaded_file is not None:
        source_name = uploaded_file.name
        source_bytes = uploaded_file.getvalue()
        try:
            uploaded_file.seek(0)
        except Exception:
            pass
        update_progress(7, "파일 헤더를 읽고 자동 최적화·디코딩하는 중")
        y, sr, audio_info = load_uploaded_audio(
            uploaded_file,
            target_sr=manual_target_sr,
            auto_optimize=auto_optimize,
        )
    elif recorded_audio is not None:
        source_name = "recorded_audio.wav"
        source_bytes = recorded_audio.getvalue()
        update_progress(7, "녹음 길이를 읽고 자동 최적화·디코딩하는 중")
        y, sr, audio_info = load_recorded_audio(
            recorded_audio,
            target_sr=manual_target_sr,
            auto_optimize=auto_optimize,
        )
    else:
        st.warning("먼저 음성 파일을 업로드하거나 녹음하세요.")
        st.stop()

    optimizer_meta = audio_info.get("optimization", {})
    max_graph_points = int(optimizer_meta.get("max_graph_points", 20000))
    max_display_rows = int(optimizer_meta.get("max_display_rows", 2000))
    update_progress(16, f"{optimizer_meta.get('profile_label', '분석 설정')} 적용·화자 범위 확인 중")
    source_duration_sec = len(y) / max(int(sr), 1)
    source_audio_hash = audio_fingerprint(y, sr)
    source_audio_samples = int(len(y))
    scope_data = prepare_transcript_scope(transcript, source_duration_sec, speaker_choice)
    analysis_y = y
    extraction_meta = {
        "target_audio_extracted": False,
        "interval_count": 0,
        "selected_duration_sec": source_duration_sec,
        "join_silence_sec": 0.0,
        "analysis_boundaries_sec": [],
        "timeline_map": [],
        "speaker_extraction_version": SPEAKER_EXTRACTION_VERSION,
        "source_timeline_version": SOURCE_TIMELINE_VERSION,
    }
    if scope_data["multi_speaker"] and scope_data["selected_speaker"] and not scope_data["use_all_speakers"]:
        update_progress(20, f"{scope_data['selected_speaker']} 구간을 추출하는 중")
        analysis_y, extraction_meta = extract_audio_intervals(
            y,
            sr,
            scope_data["intervals"],
            join_silence_sec=0.0,
        )

    analyzed_duration_sec = len(analysis_y) / max(int(sr), 1)
    update_progress(24, "장시간 안전 파형을 만드는 중")
    waveform_times, waveform_values = make_waveform_envelope(
        analysis_y,
        sr,
        max_points=max_graph_points,
    )
    update_progress(27, "공정한 점수 코어를 준비하는 중")
    scoring_y, scoring_sr, scoring_meta = prepare_scoring_audio(analysis_y, sr)

    analysis_context = {
        "scope": scope_data["scope"],
        "speaker_count": scope_data["speaker_count"],
        "multi_speaker": scope_data["multi_speaker"],
        "selected_speaker": scope_data["selected_speaker"],
        "use_all_speakers": scope_data["use_all_speakers"],
        "speaker_summary": scope_data["speaker_summary"],
        "metadata_removed_lines": scope_data["metadata_removed_lines"],
        **extraction_meta,
    }
    analysis_context["timeline_basis"] = (
        "표의 원본위치는 실제 녹음 파일 기준이며, 분석위치는 선택 화자 구간을 이어 붙인 내부 분석 기준"
        if extraction_meta.get("target_audio_extracted")
        else "원본 녹음과 내부 분석의 시간축이 동일"
    )
    analysis_context["alignment_basis"] = scope_data.get("alignment_basis", "음절 비례 시간 추정")
    analysis_context["selected_alignment_version"] = SELECTED_ALIGNMENT_VERSION
    analysis_context["manual_alignment_version"] = MANUAL_ALIGNMENT_VERSION
    analysis_context["sentence_boundary_version"] = SENTENCE_BOUNDARY_VERSION
    analysis_context["ending_evidence_version"] = ENDING_EVIDENCE_VERSION
    analysis_context["segment_evidence_version"] = SEGMENT_EVIDENCE_VERSION
    analysis_context["segment_end_evidence_min_sec"] = SEGMENT_END_EVIDENCE_MIN_SEC
    analysis_context["segment_intonation_evidence_min_sec"] = SEGMENT_INTONATION_EVIDENCE_MIN_SEC
    analysis_context["local_data_version"] = LOCAL_DATA_VERSION
    analysis_context["human_validation_version"] = HUMAN_VALIDATION_VERSION
    audio_info.update({
        "source_duration_sec": source_duration_sec,
        "analyzed_duration_sec": analyzed_duration_sec,
        "scoring_sample_rate": int(scoring_sr),
        "scoring_rule": scoring_meta["scoring_rule"],
        "waveform_rule": f"입력 {int(sr)} Hz에서 min/max 파형 {len(waveform_values):,}점으로 결정론적 요약",
        "optimization": optimizer_meta,
    })

    # The scoring stream now owns the analysis. Release long 44.1 kHz arrays
    # before pitch/HPSS so peak memory does not accumulate across stages.
    del analysis_y
    del y
    gc.collect()

    analysis_transcript = scope_data["clean_text"]

    def acoustic_progress(fraction: float, message: str) -> None:
        update_progress(30 + fraction * 50, message)

    metrics, series, pause_segments = analyze_audio(
        scoring_y,
        scoring_sr,
        analysis_transcript,
        progress_callback=acoustic_progress,
        hard_boundaries_sec=extraction_meta.get("analysis_boundaries_sec", []),
    )
    series["waveform_times"] = waveform_times
    series["waveform_values"] = waveform_values

    update_progress(82, "오디오 맞춤 발화 구간을 산출하는 중")
    auto_segment = recommend_segment_parameters(
        series["frame_times"],
        series["speech_mask"],
        hard_boundaries_sec=extraction_meta.get("analysis_boundaries_sec", []),
    )
    if segmentation_mode == "오디오 자동 맞춤 (권장)":
        display_min_segment_sec = float(auto_segment["min_segment_sec"])
        display_merge_gap_sec = float(auto_segment["merge_gap_sec"])
        segmentation_reason = auto_segment["reason"]
        segmentation_algorithm = auto_segment["algorithm_version"]
        segmentation_mode_label = "오디오 자동 맞춤"
    else:
        display_min_segment_sec = float(manual_min_segment_sec)
        display_merge_gap_sec = float(manual_merge_gap_sec)
        segmentation_reason = "사용자가 표시용 구간 기준을 직접 지정"
        segmentation_algorithm = "manual-display-segment-v1.0"
        segmentation_mode_label = "수동 표시 기준"

    segmentation_meta = {
        "mode_label": segmentation_mode_label,
        "algorithm_version": segmentation_algorithm,
        "display_min_segment_sec": display_min_segment_sec,
        "display_merge_gap_sec": display_merge_gap_sec,
        "scoring_min_segment_sec": CANONICAL_MIN_SEGMENT_SEC,
        "scoring_merge_gap_sec": CANONICAL_MERGE_GAP_SEC,
        "reason": segmentation_reason,
        "auto_diagnostics": auto_segment,
    }
    analysis_context["segmentation_fairness"] = (
        "표시용 자동/수동 구간은 점수에 미사용; 점수는 0.50초/0.25초 고정 구간 사용"
    )

    segment_kwargs = {
        "frame_times": series["frame_times"],
        "speech_mask": series["speech_mask"],
        "rms_db": series["rms_db"],
        "f0": series["f0"],
        "centroid": series["centroid"],
    }
    segment_df = get_speech_segments(
        **segment_kwargs,
        min_segment_sec=display_min_segment_sec,
        merge_gap_sec=display_merge_gap_sec,
        hard_boundaries_sec=extraction_meta.get("analysis_boundaries_sec", []),
    )
    scoring_segment_df = get_speech_segments(
        **segment_kwargs,
        min_segment_sec=CANONICAL_MIN_SEGMENT_SEC,
        merge_gap_sec=CANONICAL_MERGE_GAP_SEC,
        hard_boundaries_sec=extraction_meta.get("analysis_boundaries_sec", []),
    )

    timeline_map = extraction_meta.get("timeline_map", [])
    segment_df = attach_source_timeline(segment_df, timeline_map)
    scoring_segment_df = attach_source_timeline(scoring_segment_df, timeline_map)

    update_progress(87, "전사문·문장·반복 신호를 분석하는 중")
    pause_df = analyze_pause_table(pause_segments)
    pause_df = attach_source_timeline(pause_df, timeline_map)
    sentence_df, filler_df, repeat_df, transcript_meta = analyze_transcript(analysis_transcript, metrics.duration_sec)
    manual_sentence_df, manual_section_df, manual_meta = parse_manual_transcript(scope_data["alignment_text"], metrics.duration_sec)
    analysis_context["manual_alignment_basis"] = manual_meta.get("manual_alignment_basis", analysis_context["alignment_basis"])
    combined_df = combine_audio_text_segments(segment_df, manual_sentence_df)
    scoring_combined_df = combine_audio_text_segments(scoring_segment_df, manual_sentence_df)
    coaching_meta = derive_coaching_meta(scoring_segment_df, scoring_combined_df)
    transcript_meta = {**transcript_meta, **manual_meta, **coaching_meta}

    update_progress(93, "점수와 우선 훈련 과제를 계산하는 중")
    scores = calculate_scores(metrics, scoring_segment_df, transcript_meta, analysis_context=analysis_context)
    cards = build_diagnosis(metrics, scores, scoring_segment_df, transcript_meta)
    strengths, weaknesses, evidence, training = summarize(cards)
    priority_df = priority_actions(cards, 5)

    settings = {
        "target_sr": int(sr),
        "scoring_sr": int(scoring_sr),
        "auto_optimization_enabled": bool(auto_optimize),
        "auto_optimizer_version": AUTO_OPTIMIZER_VERSION,
        "optimization_profile": optimizer_meta.get("profile_label", "수동 분석 설정"),
        "max_graph_points": max_graph_points,
        "max_display_rows": max_display_rows,
        "segmentation_mode": segmentation_mode_label,
        "display_min_segment_sec": display_min_segment_sec,
        "display_merge_gap_sec": display_merge_gap_sec,
        "adaptive_segment_version": ADAPTIVE_SEGMENT_VERSION,
        "speaker_extraction_version": SPEAKER_EXTRACTION_VERSION,
        "source_timeline_version": SOURCE_TIMELINE_VERSION,
        "selected_alignment_version": SELECTED_ALIGNMENT_VERSION,
        "manual_alignment_version": MANUAL_ALIGNMENT_VERSION,
        "sentence_boundary_version": SENTENCE_BOUNDARY_VERSION,
        "ending_evidence_version": ENDING_EVIDENCE_VERSION,
        "ending_min_segment_sec": ENDING_MIN_SEGMENT_SEC,
        "ending_fade_threshold_db": ENDING_FADE_THRESHOLD_DB,
        "ending_min_evidence_count": ENDING_MIN_EVIDENCE_COUNT,
        "segment_evidence_version": SEGMENT_EVIDENCE_VERSION,
        "segment_end_evidence_min_sec": SEGMENT_END_EVIDENCE_MIN_SEC,
        "segment_intonation_evidence_min_sec": SEGMENT_INTONATION_EVIDENCE_MIN_SEC,
        "local_data_version": LOCAL_DATA_VERSION,
        "human_validation_version": HUMAN_VALIDATION_VERSION,
        "scoring_min_segment_sec": CANONICAL_MIN_SEGMENT_SEC,
        "scoring_merge_gap_sec": CANONICAL_MERGE_GAP_SEC,
        "speaker_choice": speaker_choice or "화자 미표시",
        "analysis_scope": scope_data["scope"],
        # 인간 평가 누적 자료를 v5.4.8.1 이후 버전에서도 이어 쓰기 위한 고정 호환 키입니다.
        "analysis_family": ANALYSIS_FAMILY_COMPATIBILITY_KEY,
    }
    reproducibility = make_reproducibility_metadata(
        source_name=source_name,
        source_bytes=source_bytes,
        y=scoring_y,
        sr=sr,
        transcript=transcript,
        analysis_mode=f"로컬 정밀 수동전사 · {scope_data['scope']}",
        settings=settings,
        audio_hash_override=source_audio_hash,
        audio_samples_override=source_audio_samples,
    )

    update_progress(96, "인간 청취 검증용 점수 스냅샷을 저장하는 중")
    calibration_warning = ""
    calibration_snapshot_persisted = True
    try:
        calibration_snapshot = save_analysis_snapshot(reproducibility, scores, source_name)
    except (OSError, ValueError) as exc:
        calibration_snapshot_persisted = False
        calibration_snapshot = make_analysis_snapshot(reproducibility, scores, source_name)
        calibration_warning = f"점수 스냅샷을 공용 데이터 폴더에 저장하지 못했습니다: {exc}"
    human_validation_summary = summarize_calibration(
        load_ratings(),
        scoring_version=str(reproducibility.get("scoring_version", SCORING_VERSION)),
    )
    human_validation_summary.update({
        "snapshot_ready": bool(calibration_snapshot),
        "snapshot_persisted": calibration_snapshot_persisted,
        "snapshot_recording_id": str(calibration_snapshot.get("recording_id", "-")),
        "snapshot_source_name": str(calibration_snapshot.get("source_name", source_name)),
    })

    update_progress(98, "완전한 Markdown 보고서를 만드는 중")
    report = make_markdown_report(
        metrics, scores, cards, priority_df, segment_df, pause_df, sentence_df, filler_df, repeat_df,
        ending_evidence_df=scoring_combined_df,
        reproducibility=reproducibility,
        analysis_context=analysis_context,
        audio_info=audio_info,
        segmentation_meta=segmentation_meta,
        human_validation=human_validation_summary,
        scoring_segment_df=scoring_segment_df,
    )

    update_progress(100, "분석과 보고서 생성 완료")
    total_elapsed_sec = time.perf_counter() - analysis_started
    st.success(f"분석이 완료되었습니다. 총 {total_elapsed_sec:.1f}초 걸렸습니다.")

    def show_optimized_table(dataframe) -> None:
        preview = neutralize_coaching_signals(dataframe.head(max_display_rows))
        internal_sentence_columns = [
            col for col in ["추정시작초", "추정끝초"] if col in preview.columns
        ]
        if internal_sentence_columns:
            preview = preview.drop(columns=internal_sentence_columns)
        if "원본위치" in preview.columns:
            hidden_time_columns = [
                col for col in ["원본시작초", "원본끝초", "시작초", "끝초", "시작", "끝"]
                if col in preview.columns
            ]
            preview = preview.drop(columns=hidden_time_columns)
        st.dataframe(preview, use_container_width=True, hide_index=True)
        if len(dataframe) > max_display_rows:
            st.caption(
                f"화면 안정화를 위해 {len(dataframe):,}행 중 {max_display_rows:,}행만 표시했습니다. "
                "분석과 점수에는 전체 행을 사용하며, CSV 다운로드가 있는 표는 전체 행을 저장합니다."
            )

    report_record = save_persistent_report(
        report,
        ANALYSIS_REPORT_FILENAME,
    )
    show_persistent_report(report_record)
    st.divider()
    st.subheader("분석 대시보드")

    st.subheader("분석 범위 확인")
    if analysis_context.get("multi_speaker") and not analysis_context.get("target_audio_extracted"):
        st.error("다중 화자 전체 분석입니다. 개인 발성 점수는 확정 판정으로 사용하지 마세요.")
    elif analysis_context.get("target_audio_extracted"):
        st.success(f"{analysis_context.get('selected_speaker')} 구간 {analysis_context.get('interval_count', 0)}개만 추출해 분석했습니다.")
        st.info(
            "표의 원본위치는 실제 녹음 파일에서 다시 찾을 시간입니다. 분석위치는 선택 화자 구간만 "
            "이어 붙인 내부 시간입니다. 화자 블록 사이에는 점수에 섞이는 인공 무음을 넣지 않았습니다."
        )
    else:
        st.info("단일 화자 또는 화자 미표시 녹음으로 분석했습니다.")
    if not analysis_context["speaker_summary"].empty:
        st.dataframe(analysis_context["speaker_summary"], use_container_width=True, hide_index=True)

    st.markdown(
        f"**원본:** {audio_info.get('source_sample_rate') or '확인 불가'} Hz / "
        f"{audio_info.get('source_channels', '확인 불가')} / {audio_info.get('source_codec', '확인 불가')}  "
        f"\n**분석 입력:** {audio_info.get('analysis_sample_rate')} Hz / mono / {audio_info.get('decode_method')}  "
        f"\n**점수 코어:** {audio_info.get('scoring_sample_rate')} Hz · {audio_info.get('scoring_rule')}"
    )

    st.subheader("전체 분석 자동 최적화")
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("적용 프로필", optimizer_meta.get("profile_label", "수동 분석 설정"))
    o2.metric("분석 입력", f"{int(sr):,} Hz")
    o3.metric("그래프 최대", f"{max_graph_points:,}점")
    estimated_peak = optimizer_meta.get("estimated_peak_mib")
    o4.metric("예상 최대 메모리", "계산 불가" if estimated_peak is None else f"약 {estimated_peak:,} MiB")
    st.caption(optimizer_meta.get("reason", "수동 분석 설정"))
    st.info(optimizer_meta.get("fairness_guard", "점수 공식과 임계값은 변경하지 않습니다."))

    st.subheader("발화 구간 자동 맞춤")
    a1, a2, a3 = st.columns(3)
    a1.metric("표시용 최소 발화", f"{display_min_segment_sec:.2f}초")
    a2.metric("표시용 짧은 쉼 병합", f"{display_merge_gap_sec:.2f}초")
    a3.metric("점수용 고정 기준", "0.50초 / 0.25초")
    st.caption(f"{segmentation_mode_label} · {segmentation_reason}")
    st.info("자동/수동 표시값은 표·CSV·그래프의 구간 묶음만 바꿉니다. 점수는 항상 고정 기준으로 계산합니다.")

    st.subheader("재현성 확인")
    st.caption("아래 ID가 같으면 같은 조건으로 검사한 것입니다. 같은 조건에서는 같은 결과가 나와야 정상입니다.")
    st.dataframe(metadata_dataframe(reproducibility), use_container_width=True, hide_index=True)

    st.subheader("종합 점수")
    c1, c2, c3, c4, c5, c6, c7 = st.columns(7)
    c1.metric("종합", f"{scores.overall:.1f}", label_for(scores.overall))
    c2.metric("발성 안정성", f"{scores.vocal_stability:.1f}", label_for(scores.vocal_stability))
    c3.metric("청취 편안함", f"{scores.listening_comfort:.1f}", label_for(scores.listening_comfort))
    c4.metric("한국어 전달력", f"{scores.korean_delivery:.1f}", label_for(scores.korean_delivery))
    c5.metric("설교/발표 코칭", f"{scores.sermon_coaching:.1f}", label_for(scores.sermon_coaching))
    c6.metric("피로도", f"{scores.fatigue_index:.1f}", "낮을수록 좋음")
    c7.metric("분석 조건 지수", f"{scores.confidence:.1f}/100", help=ANALYSIS_CONDITION_NOTE)
    st.progress(int(clamp(scores.overall)))
    critical_cards = [card for card in cards if float(card.score) < 55.0]
    if critical_cards:
        critical_text = ", ".join(
            f"{card.title} {float(card.score):.1f}점" for card in critical_cards
        )
        st.warning(
            f"종합점수와 별도로 우선 확인할 항목: {critical_text}. "
            "근거와 원본을 확인한 뒤 훈련 방향을 정하세요."
        )

    st.subheader("점수 프로필")
    show_plot(plot_score_radar(scores))

    if calibration_warning:
        st.warning(calibration_warning)
    show_human_validation_panel(calibration_snapshot, source_bytes)

    st.subheader("최우선 훈련 과제")
    if priority_df.empty:
        st.info("70점 미만의 최우선 훈련 과제가 없습니다.")
    else:
        st.dataframe(priority_df, use_container_width=True, hide_index=True)

    st.subheader("한눈에 보는 장단점")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### 잘하고 있는 점")
        for item in strengths[:8]:
            st.success(item)
    with col_b:
        st.markdown("#### 개선하면 좋은 점")
        for item in weaknesses[:8]:
            st.warning(item)

    col_c, col_d = st.columns(2)
    with col_c:
        st.markdown("#### 판단 근거")
        for item in evidence[:12]:
            st.write(f"- {item}")
    with col_d:
        st.markdown("#### 바로 해볼 훈련")
        for item in training[:12]:
            st.write(f"- {item}")

    st.subheader("항목별 상세 해석")
    with st.expander("전체 억양 변화 점수 근거", expanded=False):
        st.markdown(intonation_score_evidence(metrics, scores))
    with st.expander("구간별 억양 판정 범위", expanded=False):
        st.markdown(segment_pitch_evidence_section(scoring_segment_df))
    for card in cards:
        card_label = label_for(card.score) if card.evidence_available else "근거 부족 · 해석 보류"
        with st.expander(f"{card.title} — {card.score:.1f}점 / {card_label}", expanded=show_all_expanders):
            st.markdown(f"**측정값:** {card.metric}")
            x1, x2 = st.columns(2)
            with x1:
                st.markdown("**장점 또는 가능성**")
                st.write(card.strength)
                st.markdown("**왜 이렇게 판단했나**")
                st.write(card.reason)
            with x2:
                st.markdown("**아쉬운 점**")
                st.write(card.weakness)
                st.markdown("**바로 해볼 훈련**")
                st.write(card.training)

    st.subheader(f"{RELEASE_LABEL} 정제 전사 기반 고급 분석")
    tab_m1, tab_m2, tab_m3 = st.tabs(["문장별 추정 속도", "구간별 속도", "음성-문장 대조"])

    with tab_m1:
        if manual_sentence_df.empty:
            st.info("수동 전사문이 없어 문장별 분석을 하지 않았습니다.")
        else:
            st.caption("타임스탬프가 있으면 그것을 우선 사용하고, 없으면 음절 수를 기준으로 시간을 추정합니다.")
            show_optimized_table(manual_sentence_df)
            st.download_button(
                "문장별 분석 CSV 다운로드",
                data=manual_sentence_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=MANUAL_SENTENCE_FILENAME,
                mime="text/csv",
                key="manual_sentence_csv_download",
                on_click="ignore",
            )

    with tab_m2:
        if manual_section_df.empty:
            st.info("구간 표시가 없어 구간별 분석을 하지 않았습니다.")
        else:
            st.caption("[도입], [본문 설명], [예화], [적용], [결론] 같은 표시가 있으면 구간별 속도를 비교합니다.")
            show_optimized_table(manual_section_df)

    with tab_m3:
        if combined_df.empty:
            st.info("음성 구간과 문장 신호를 대조할 충분한 데이터가 없습니다.")
        else:
            st.caption("강제 정렬이 아니라 추정 시간 기반 대조입니다. 타임스탬프를 넣으면 더 정확해집니다.")
            show_optimized_table(combined_df)

    st.subheader(f"{RELEASE_LABEL} 음성 구간별 코칭 분석")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["발화 구간", "쉼 구간", "원고 문장", "습관어", "반복어"])

    with tab1:
        if segment_df.empty:
            st.info("발화 구간을 충분히 찾지 못했습니다.")
        else:
            st.caption(
                f"표시용 자동 기준: 최소 {display_min_segment_sec:.2f}초, 짧은 쉼 {display_merge_gap_sec:.2f}초 병합. "
                f"긴 발화와 발화 말미 변화를 표시합니다. 말미 신호는 {SEGMENT_END_EVIDENCE_MIN_SEC:.2f}초 이상, "
                f"단조로움·감정선은 {SEGMENT_INTONATION_EVIDENCE_MIN_SEC:.2f}초 이상 구간만 판정합니다. "
                "일반 발화 구간을 실제 문장 끝으로 단정하지 않으며, 점수에는 고정 구간표를 사용합니다. "
                "선택 화자 분석이면 원본위치를 실제 녹음 탐색 기준으로 사용하세요."
            )
            show_optimized_table(segment_df)
            st.download_button(
                "발화 구간 CSV 다운로드",
                data=neutralize_coaching_signals(segment_df).to_csv(index=False).encode("utf-8-sig"),
                file_name=SPEECH_SEGMENTS_FILENAME,
                mime="text/csv",
                key="speech_segments_csv_download",
                on_click="ignore",
            )

    with tab2:
        if pause_df.empty:
            st.info("0.25초 이상 의미 있는 쉼을 찾지 못했습니다.")
        else:
            if analysis_context.get("target_audio_extracted"):
                st.caption("원본위치는 실제 녹음 기준이고, 분석위치는 선택 화자 블록을 이어 붙인 기준입니다.")
            show_optimized_table(pause_df)

    with tab3:
        if sentence_df.empty:
            st.info("원고가 없어 문장 분석을 하지 않았습니다.")
        else:
            show_optimized_table(sentence_df)

    with tab4:
        if filler_df.empty:
            st.info("원고가 없어 습관어 분석을 하지 않았습니다.")
        else:
            show_optimized_table(filler_df)

    with tab5:
        if repeat_df.empty:
            st.info("반복어 신호가 크지 않거나 원고가 없습니다.")
        else:
            show_optimized_table(repeat_df)

    st.subheader("그래프")
    st.caption(f"자동 최적화가 모든 그래프를 최대 {max_graph_points:,}점으로 제한해 장시간 녹음의 메모리 폭증을 막습니다.")
    if analysis_context.get("target_audio_extracted"):
        st.caption("그래프 가로축은 선택 화자 구간을 이어 붙인 분석위치입니다. 실제 파일 위치는 발화·쉼 표의 원본위치를 확인하세요.")
    g1, g2, g3, g4, g5 = st.tabs(["파형", "음량 변화", "피치 변화", "음색 밝기", "우선 검토 신호"])
    with g1:
        show_plot(plot_waveform(series["waveform_values"], times=series["waveform_times"], max_points=max_graph_points))
    with g2:
        show_plot(plot_loudness(series["frame_times"], series["rms_db"], max_points=max_graph_points))
    with g3:
        show_plot(plot_pitch(series["frame_times"], series["f0"], max_points=max_graph_points))
    with g4:
        show_plot(plot_centroid(series["frame_times"], series["centroid"], max_points=max_graph_points))
    with g5:
        show_plot(plot_problem_segments(series["frame_times"], series["rms_db"], segment_df, max_points=max_graph_points))

    st.subheader("세부 지표")
    st.dataframe(metrics_table(metrics), use_container_width=True, hide_index=True)

except Exception as e:
    st.error(f"분석 중 오류가 발생했습니다: {e}")
    st.info(
        "M4A/AAC는 직접 읽기에 실패하면 로컬 FFmpeg로 자동 변환합니다. "
        "FFmpeg 설치 관련 오류가 표시되면 이 창을 닫고 run_windows.bat을 한 번 실행하세요. "
        "그 밖의 오류라면 파일 손상 여부를 확인하거나 1~5분 정도의 짧은 샘플로 먼저 테스트하세요."
    )
