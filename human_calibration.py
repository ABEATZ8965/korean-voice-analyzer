from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from local_storage import data_directory
from reproducibility import DISPLAY_VERSION


HUMAN_VALIDATION_VERSION = "human-listener-validation-v1.0-local-aggregate-loocv"
HUMAN_DATA_SCHEMA_VERSION = "human-listener-data-v1.0"
MIN_BASIC_RECORDINGS = 3
MIN_WEIGHT_RECORDINGS = 12
MIN_WEIGHT_RATINGS = 20
MIN_HUMAN_SCORE_STD = 5.0
MIN_CV_MAE_IMPROVEMENT = 1.0
MAX_RATINGS = 5000
MAX_DATA_BYTES = 20 * 1024 * 1024
MAX_EXACT_LOOCV_RECORDINGS = 60
LARGE_DATASET_CV_FOLDS = 10

SCORE_LABELS = {
    "overall": "전체 청취 인상",
    "vocal_stability": "발성 안정성",
    "listening_comfort": "청취 편안함",
    "korean_delivery": "한국어 전달력",
    "sermon_coaching": "설교/발표 적합성",
}
WEIGHT_KEYS = ["vocal_stability", "listening_comfort", "korean_delivery", "sermon_coaching"]
DEFAULT_AUDIBLE_WEIGHTS = np.asarray([0.25, 0.27, 0.26, 0.16], dtype=float)
DEFAULT_AUDIBLE_WEIGHTS /= DEFAULT_AUDIBLE_WEIGHTS.sum()


def calibration_directory() -> Path:
    return data_directory() / "human_validation"


def analysis_snapshot_path() -> Path:
    return calibration_directory() / "latest_analysis_snapshot.json"


def ratings_path() -> Path:
    return calibration_directory() / "human_listener_ratings.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
    if len(encoded) > MAX_DATA_BYTES:
        raise ValueError("인간 청취 검증 데이터가 로컬 보관 한도를 초과했습니다.")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        temporary.write_bytes(encoded)
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            temporary.unlink()


def _score_map(scores: Any) -> dict[str, float]:
    values = {}
    for key in SCORE_LABELS:
        raw = scores.get(key) if isinstance(scores, dict) else getattr(scores, key)
        value = float(raw)
        if not np.isfinite(value):
            raise ValueError(f"유효하지 않은 점수입니다: {key}")
        values[key] = round(float(np.clip(value, 0.0, 100.0)), 6)
    return values


def make_analysis_snapshot(
    reproducibility: dict[str, Any],
    scores: Any,
    source_name: str,
) -> dict[str, Any]:
    settings = reproducibility.get("settings", {}) if isinstance(reproducibility, dict) else {}
    audio_id = str(reproducibility.get("audio_id") or reproducibility.get("file_id") or "unknown")
    scope = str(settings.get("analysis_scope", "단일 화자 또는 화자 미표시"))
    speaker = str(settings.get("speaker_choice", "화자 미표시"))
    subject_seed = f"{audio_id}|{scope}|{speaker}"
    recording_id = hashlib.sha256(subject_seed.encode("utf-8")).hexdigest()[:20]
    snapshot_seed = (
        f"{recording_id}|{reproducibility.get('settings_id', '')}|"
        f"{reproducibility.get('program_version', '')}"
    )
    return {
        "schema_version": HUMAN_DATA_SCHEMA_VERSION,
        "validation_version": HUMAN_VALIDATION_VERSION,
        "snapshot_id": hashlib.sha256(snapshot_seed.encode("utf-8")).hexdigest()[:20],
        "recording_id": recording_id,
        "source_name": str(source_name or reproducibility.get("file_name") or "분석 음성"),
        "saved_at": _utc_now(),
        "audio_id": audio_id,
        "file_id": str(reproducibility.get("file_id", "")),
        "settings_id": str(reproducibility.get("settings_id", "")),
        "program_version": str(reproducibility.get("program_version", "")),
        "rubric_version": str(reproducibility.get("rubric_version", "")),
        "scoring_version": str(reproducibility.get("scoring_version", "")),
        "analysis_scope": scope,
        "speaker_choice": speaker,
        "model_scores": _score_map(scores),
    }


def save_analysis_snapshot(
    reproducibility: dict[str, Any],
    scores: Any,
    source_name: str,
) -> dict[str, Any]:
    snapshot = make_analysis_snapshot(reproducibility, scores, source_name)
    _atomic_write_json(analysis_snapshot_path(), snapshot)
    return snapshot


def load_analysis_snapshot() -> dict[str, Any] | None:
    target = analysis_snapshot_path()
    try:
        if not target.is_file() or target.stat().st_size > MAX_DATA_BYTES:
            return None
        snapshot = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(snapshot, dict) or snapshot.get("schema_version") != HUMAN_DATA_SCHEMA_VERSION:
            return None
        if not isinstance(snapshot.get("model_scores"), dict) or not snapshot.get("recording_id"):
            return None
        _score_map(snapshot["model_scores"])
        return snapshot
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        return None


def load_ratings() -> list[dict[str, Any]]:
    target = ratings_path()
    try:
        if not target.is_file() or target.stat().st_size > MAX_DATA_BYTES:
            return []
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema_version") != HUMAN_DATA_SCHEMA_VERSION:
            return []
        records = payload.get("ratings", [])
        if not isinstance(records, list):
            return []
        clean = []
        for record in records:
            if not isinstance(record, dict) or not record.get("rating_id") or not record.get("recording_id"):
                continue
            try:
                _score_map(record.get("model_scores", {}))
                _score_map(record.get("human_scores", {}))
            except (AttributeError, KeyError, TypeError, ValueError):
                continue
            clean.append(record)
        return clean
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        return []


def _save_ratings(records: list[dict[str, Any]]) -> None:
    if len(records) > MAX_RATINGS:
        raise ValueError(f"평가는 최대 {MAX_RATINGS:,}개까지 보관할 수 있습니다.")
    payload = {
        "schema_version": HUMAN_DATA_SCHEMA_VERSION,
        "validation_version": HUMAN_VALIDATION_VERSION,
        "updated_at": _utc_now(),
        "ratings": records,
    }
    _atomic_write_json(ratings_path(), payload)


def upsert_rating(
    snapshot: dict[str, Any],
    evaluator: str,
    human_scores: dict[str, float],
    *,
    recording_label: str = "",
    note: str = "",
    blind_review: bool = False,
) -> tuple[dict[str, Any], str]:
    if not snapshot or not snapshot.get("recording_id"):
        raise ValueError("먼저 음성을 분석해 점수 스냅샷을 만들어야 합니다.")
    evaluator_clean = " ".join(str(evaluator or "평가자 1").split())[:80] or "평가자 1"
    human = _score_map(human_scores)
    model = _score_map(snapshot.get("model_scores", {}))
    rating_seed = f"{snapshot['recording_id']}|{evaluator_clean.casefold()}"
    rating_id = hashlib.sha256(rating_seed.encode("utf-8")).hexdigest()[:24]
    now = _utc_now()
    records = load_ratings()
    existing = next((item for item in records if item.get("rating_id") == rating_id), None)
    record = {
        "rating_id": rating_id,
        "recording_id": str(snapshot["recording_id"]),
        "snapshot_id": str(snapshot.get("snapshot_id", "")),
        "recording_label": (
            " ".join(str(recording_label or snapshot.get("source_name") or "분석 음성").split())[:160]
        ),
        "evaluator": evaluator_clean,
        "blind_review": bool(blind_review),
        "note": str(note or "").strip()[:1000],
        "created_at": str(existing.get("created_at")) if existing else now,
        "updated_at": now,
        "audio_id": str(snapshot.get("audio_id", "")),
        "file_id": str(snapshot.get("file_id", "")),
        "settings_id": str(snapshot.get("settings_id", "")),
        "program_version": str(snapshot.get("program_version", "")),
        "rubric_version": str(snapshot.get("rubric_version", "")),
        "scoring_version": str(snapshot.get("scoring_version", "")),
        "analysis_scope": str(snapshot.get("analysis_scope", "")),
        "speaker_choice": str(snapshot.get("speaker_choice", "")),
        "model_scores": model,
        "human_scores": human,
    }
    if existing:
        records = [record if item.get("rating_id") == rating_id else item for item in records]
        action = "updated"
    else:
        records.append(record)
        action = "created"
    records.sort(key=lambda item: (str(item.get("created_at", "")), str(item.get("rating_id", ""))))
    _save_ratings(records)
    return record, action


def ratings_dataframe(records: list[dict[str, Any]] | None = None) -> pd.DataFrame:
    rows = []
    for record in records if records is not None else load_ratings():
        row = {
            "평가ID": record.get("rating_id", ""),
            "녹음ID": record.get("recording_id", ""),
            "녹음명": record.get("recording_label", ""),
            "평가자": record.get("evaluator", ""),
            "블라인드평가": "예" if record.get("blind_review") else "아니오",
            "평가시각UTC": record.get("updated_at", ""),
            "점수공식버전": record.get("scoring_version", ""),
            "메모": record.get("note", ""),
        }
        for key, label in SCORE_LABELS.items():
            row[f"프로그램_{label}"] = record.get("model_scores", {}).get(key)
            row[f"청취자_{label}"] = record.get("human_scores", {}).get(key)
        rows.append(row)
    return pd.DataFrame(rows)


def _aggregate_recordings(records: list[dict[str, Any]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame()
    flat_rows = []
    for record in records:
        row = {
            "recording_id": record.get("recording_id", ""),
            "recording_label": record.get("recording_label", ""),
            "evaluator": record.get("evaluator", ""),
            "blind_review": bool(record.get("blind_review")),
        }
        for key in SCORE_LABELS:
            row[f"model_{key}"] = float(record["model_scores"][key])
            row[f"human_{key}"] = float(record["human_scores"][key])
        flat_rows.append(row)
    frame = pd.DataFrame(flat_rows)
    numeric_columns = [
        column for column in frame.columns
        if column.startswith("model_") or column.startswith("human_")
    ]
    aggregate = frame.groupby("recording_id", sort=True)[numeric_columns].mean().reset_index()
    metadata = frame.groupby("recording_id", sort=True).agg(
        recording_label=("recording_label", "first"),
        listener_count=("evaluator", "nunique"),
        rating_count=("evaluator", "size"),
        blind_rating_count=("blind_review", "sum"),
    ).reset_index()
    return metadata.merge(aggregate, on="recording_id", how="inner")


def _correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < MIN_BASIC_RECORDINGS or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _project_simplex(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    ordered = np.sort(values)[::-1]
    cumulative = np.cumsum(ordered) - 1.0
    indices = np.arange(1, len(values) + 1)
    valid = np.nonzero(ordered - cumulative / indices > 0)[0]
    if len(valid) == 0:
        return np.full_like(values, 1.0 / len(values))
    rho = int(valid[-1])
    theta = cumulative[rho] / float(rho + 1)
    return np.maximum(values - theta, 0.0)


def _fit_convex_weights(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    weights = DEFAULT_AUDIBLE_WEIGHTS.copy()
    x_scaled = np.asarray(x, dtype=float) / 100.0
    y_scaled = np.asarray(y, dtype=float) / 100.0
    lipschitz = (2.0 / len(y_scaled)) * float(np.linalg.norm(x_scaled, ord=2) ** 2) + 0.10
    step_size = 0.85 / max(lipschitz, 1e-9)
    for _ in range(600):
        offset = float(np.clip(np.mean(y_scaled - x_scaled @ weights), -0.10, 0.10))
        residual = x_scaled @ weights + offset - y_scaled
        gradient = (2.0 / len(y_scaled)) * (x_scaled.T @ residual)
        gradient += 0.10 * (weights - DEFAULT_AUDIBLE_WEIGHTS)
        updated = _project_simplex(weights - step_size * gradient)
        if float(np.max(np.abs(updated - weights))) < 1e-10:
            weights = updated
            break
        weights = updated
    offset = float(np.clip(np.mean(y_scaled - x_scaled @ weights), -0.10, 0.10)) * 100.0
    return weights, offset


def _weight_validation(aggregate: pd.DataFrame, total_ratings: int) -> dict[str, Any]:
    default_weights = {key: float(value) for key, value in zip(WEIGHT_KEYS, DEFAULT_AUDIBLE_WEIGHTS)}
    empty = {
        "eligible": False,
        "status": "자료 수집 중",
        "default_weights": default_weights,
        "suggested_weights": default_weights,
        "offset": 0.0,
        "cv_default_mae": None,
        "cv_candidate_mae": None,
        "cv_improvement": None,
        "cv_method": "자료 부족",
        "human_score_std": 0.0,
        "recommendation": "공식 가중치를 유지합니다. 표본이 충분해질 때까지 권고안을 적용하지 않습니다.",
    }
    if aggregate.empty:
        return empty
    x = aggregate[[f"model_{key}" for key in WEIGHT_KEYS]].to_numpy(dtype=float)
    y = aggregate["human_overall"].to_numpy(dtype=float)
    human_std = float(np.std(y))
    enough = (
        len(aggregate) >= MIN_WEIGHT_RECORDINGS
        and total_ratings >= MIN_WEIGHT_RATINGS
        and human_std >= MIN_HUMAN_SCORE_STD
    )
    full_weights, full_offset = _fit_convex_weights(x, y)
    result = dict(empty)
    result.update({
        "eligible": bool(enough),
        "suggested_weights": {key: float(value) for key, value in zip(WEIGHT_KEYS, full_weights)},
        "offset": float(full_offset),
        "human_score_std": human_std,
    })
    if len(aggregate) < MIN_BASIC_RECORDINGS:
        return result

    baseline_errors = []
    candidate_errors = []
    if len(aggregate) <= MAX_EXACT_LOOCV_RECORDINGS:
        holdout_groups = [np.asarray([index], dtype=int) for index in range(len(aggregate))]
        cv_method = "녹음 1개씩 제외(LOOCV)"
    else:
        holdout_groups = [
            group for group in np.array_split(np.arange(len(aggregate)), LARGE_DATASET_CV_FOLDS)
            if len(group)
        ]
        cv_method = f"결정론적 {LARGE_DATASET_CV_FOLDS}분할 교차검증"
    result["cv_method"] = cv_method
    for holdout_group in holdout_groups:
        train_mask = np.ones(len(aggregate), dtype=bool)
        train_mask[holdout_group] = False
        x_train, y_train = x[train_mask], y[train_mask]
        if len(y_train) < 2:
            continue
        default_offset = float(np.clip(np.mean(y_train - x_train @ DEFAULT_AUDIBLE_WEIGHTS), -10.0, 10.0))
        fitted_weights, fitted_offset = _fit_convex_weights(x_train, y_train)
        baseline_predictions = x[holdout_group] @ DEFAULT_AUDIBLE_WEIGHTS + default_offset
        candidate_predictions = x[holdout_group] @ fitted_weights + fitted_offset
        baseline_errors.extend(np.abs(baseline_predictions - y[holdout_group]).tolist())
        candidate_errors.extend(np.abs(candidate_predictions - y[holdout_group]).tolist())
    if baseline_errors:
        default_mae = float(np.mean(baseline_errors))
        candidate_mae = float(np.mean(candidate_errors))
        improvement = default_mae - candidate_mae
        result.update({
            "cv_default_mae": default_mae,
            "cv_candidate_mae": candidate_mae,
            "cv_improvement": improvement,
        })
    else:
        improvement = None

    if not enough:
        result["status"] = "예비 계산 · 적용 보류"
        result["recommendation"] = (
            f"녹음 {MIN_WEIGHT_RECORDINGS}개, 평가 {MIN_WEIGHT_RATINGS}개, "
            f"사람 점수 표준편차 {MIN_HUMAN_SCORE_STD:.1f}점이 모두 충족될 때까지 공식 가중치를 유지합니다."
        )
    elif improvement is not None and improvement >= MIN_CV_MAE_IMPROVEMENT:
        result["status"] = "가중치 재검토 권고"
        result["recommendation"] = (
            f"교차검증 평균 절대오차가 {improvement:.2f}점 개선되었습니다. "
            "권고 가중치는 별도 검토 대상으로만 제시하며 공식 점수에는 자동 적용하지 않습니다."
        )
    else:
        result["status"] = "공식 가중치 유지 권고"
        result["recommendation"] = (
            "대체 가중치가 교차검증에서 의미 있는 개선을 보이지 않아 현재 공식 가중치를 유지합니다."
        )
    return result


def summarize_calibration(
    records: list[dict[str, Any]] | None = None,
    *,
    scoring_version: str | None = None,
) -> dict[str, Any]:
    all_records = records if records is not None else load_ratings()
    active_records = [
        record for record in all_records
        if not scoring_version or record.get("scoring_version") == scoring_version
    ]
    aggregate = _aggregate_recordings(active_records)
    metrics = []
    for key, label in SCORE_LABELS.items():
        if aggregate.empty:
            metrics.append({
                "항목": label, "녹음수": 0, "프로그램평균": None, "청취자평균": None,
                "편향(프로그램-사람)": None, "평균절대오차": None, "상관계수": None,
            })
            continue
        model = aggregate[f"model_{key}"].to_numpy(dtype=float)
        human = aggregate[f"human_{key}"].to_numpy(dtype=float)
        metrics.append({
            "항목": label,
            "녹음수": int(len(aggregate)),
            "프로그램평균": float(np.mean(model)),
            "청취자평균": float(np.mean(human)),
            "편향(프로그램-사람)": float(np.mean(model - human)),
            "평균절대오차": float(np.mean(np.abs(model - human))),
            "상관계수": _correlation(model, human),
        })
    canonical = json.dumps(active_records, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    dataset_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16] if active_records else "-"
    total_ratings = len(active_records)
    unique_evaluators = len({str(record.get("evaluator", "")) for record in active_records})
    basic_ready = len(aggregate) >= MIN_BASIC_RECORDINGS
    weight = _weight_validation(aggregate, total_ratings)
    if not total_ratings:
        status = "평가 자료 없음"
    elif not basic_ready:
        status = f"기초 일치도까지 녹음 {MIN_BASIC_RECORDINGS - len(aggregate)}개 더 필요"
    elif not weight["eligible"]:
        status = "기초 일치도 확인 가능 · 가중치 검증 자료 수집 중"
    else:
        status = str(weight["status"])
    return {
        "validation_version": HUMAN_VALIDATION_VERSION,
        "data_schema_version": HUMAN_DATA_SCHEMA_VERSION,
        "scoring_version": scoring_version or "전체 점수 공식",
        "dataset_id": dataset_id,
        "rating_count": total_ratings,
        "recording_count": int(len(aggregate)),
        "evaluator_count": unique_evaluators,
        "blind_rating_count": int(sum(bool(record.get("blind_review")) for record in active_records)),
        "status": status,
        "metrics": pd.DataFrame(metrics),
        "aggregate": aggregate,
        "weight_validation": weight,
    }


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return "자료 없음"
    display = frame.copy()
    numeric = display.select_dtypes(include=[np.number]).columns
    display[numeric] = display[numeric].round(2)
    display = display.fillna("-")
    try:
        return display.to_markdown(index=False)
    except (ImportError, ModuleNotFoundError):
        def cell(value: Any) -> str:
            return str(value).replace("|", "\\|").replace("\n", " ")

        header = "| " + " | ".join(cell(column) for column in display.columns) + " |"
        separator = "| " + " | ".join("---" for _ in display.columns) + " |"
        rows = [
            "| " + " | ".join(cell(value) for value in row) + " |"
            for row in display.itertuples(index=False, name=None)
        ]
        return "\n".join([header, separator, *rows])


def make_calibration_report(summary: dict[str, Any]) -> str:
    weight = summary["weight_validation"]
    weight_rows = []
    for key in WEIGHT_KEYS:
        weight_rows.append({
            "항목": SCORE_LABELS[key],
            "공식가중치(%)": weight["default_weights"][key] * 100.0,
            "검증권고안(%)": weight["suggested_weights"][key] * 100.0,
        })
    aggregate = summary["aggregate"]
    if aggregate.empty:
        aggregate_preview = pd.DataFrame()
    else:
        aggregate_preview = aggregate[[
            "recording_label", "listener_count", "model_overall", "human_overall"
        ]].copy()
        aggregate_preview["차이(프로그램-사람)"] = (
            aggregate_preview["model_overall"] - aggregate_preview["human_overall"]
        )
        aggregate_preview.columns = ["녹음명", "평가자수", "프로그램전체", "청취자전체", "차이(프로그램-사람)"]
    default_mae = weight.get("cv_default_mae")
    candidate_mae = weight.get("cv_candidate_mae")
    improvement = weight.get("cv_improvement")
    cv_text = (
        "자료 부족"
        if default_mae is None else
        f"공식 {default_mae:.2f}점 / 권고안 {candidate_mae:.2f}점 / 개선 {improvement:.2f}점"
    )
    generated_at = _utc_now()
    return f"""# 한국어 목소리 분석 인간 청취 검증 보고서 {DISPLAY_VERSION}

## 1. 검증 상태

- 검증 기준 버전: {summary['validation_version']}
- 점수 공식 버전: {summary['scoring_version']}
- 데이터셋 ID: `{summary['dataset_id']}`
- 녹음: **{summary['recording_count']}개**
- 청취 평가: **{summary['rating_count']}개**
- 평가자 표기: **{summary['evaluator_count']}명**
- 블라인드 평가: **{summary['blind_rating_count']}개**
- 현재 판정: **{summary['status']}**
- 생성 시각(UTC): {generated_at}

## 2. 프로그램과 사람 평가의 일치도

`편향`이 양수면 프로그램이 사람보다 높게 평가한 것이고, 음수면 낮게 평가한 것입니다.
상관계수는 녹음 3개 이상과 충분한 점수 차이가 있을 때만 계산합니다.

{_markdown_table(summary['metrics'])}

## 3. 전체 점수 가중치 교차검증

- 공식 가청 영역 가중치는 발성 안정성·청취 편안함·한국어 전달력·설교/발표 적합성을 합계 100%로 정규화한 값입니다.
- 권고안은 모든 가중치를 0% 이상, 합계 100%로 제한하고 공식 가중치에서 과도하게 멀어지지 않도록 보호합니다.
- 최소 보호 기준: 녹음 {MIN_WEIGHT_RECORDINGS}개, 평가 {MIN_WEIGHT_RATINGS}개, 사람 전체 점수 표준편차 {MIN_HUMAN_SCORE_STD:.1f}점
- 사람 전체 점수 표준편차: **{weight['human_score_std']:.2f}점**
- 교차검증 방식: **{weight['cv_method']}**
- 교차검증 평균 절대오차: **{cv_text}**
- 판정: **{weight['status']}**
- 해석: {weight['recommendation']}

{_markdown_table(pd.DataFrame(weight_rows))}

※ 권고 가중치와 보정 절편({weight['offset']:+.2f}점)은 검증 참고값이며 공식 점수에 자동 적용되지 않습니다.

## 4. 녹음별 전체 점수 대조

{_markdown_table(aggregate_preview)}

## 5. 공정성·개인정보 보호

- 공식 결정론적 점수, 평가기준, 임계값은 이 검증 자료 때문에 바뀌지 않습니다.
- 같은 입력의 공식 점수는 사람 평가를 추가한 뒤에도 동일합니다.
- 음성·전사문은 검증 데이터에 저장하지 않고 녹음 ID, 점수, 사용자가 입력한 평가와 메모만 로컬에 저장합니다.
- 여러 평가자가 같은 녹음을 평가하면 먼저 녹음별 평균을 계산하므로 평가자가 많은 녹음이 가중치 검증을 독점하지 않습니다.
- 같은 녹음 ID와 같은 평가자 이름으로 다시 저장하면 새 행을 늘리지 않고 기존 평가를 수정합니다.

※ 이 검증은 사용자의 녹음 환경과 청취자 집단에 맞춘 개인 로컬 검증입니다. 임상적 진단이나 전체 인구의 표준화 자료를 대신하지 않습니다.
"""
