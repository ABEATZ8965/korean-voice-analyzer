from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager


def configure_korean_font():
    """
    Matplotlib 그래프에서 한글이 깨지는 문제를 방지합니다.
    Windows에서는 Malgun Gothic을 우선 사용합니다.
    """
    font_candidates = [
        "Malgun Gothic",
        "맑은 고딕",
        "AppleGothic",
        "NanumGothic",
        "Nanum Gothic",
        "Noto Sans CJK KR",
        "Noto Sans KR",
        "Arial Unicode MS",
    ]

    available_names = {f.name for f in font_manager.fontManager.ttflist}
    for name in font_candidates:
        if name in available_names:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return name

    possible_files = [
        Path("C:/Windows/Fonts/malgun.ttf"),
        Path("C:/Windows/Fonts/malgunbd.ttf"),
        Path("/System/Library/Fonts/AppleGothic.ttf"),
        Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ]

    for fp in possible_files:
        if fp.exists():
            try:
                font_manager.fontManager.addfont(str(fp))
                prop = font_manager.FontProperties(fname=str(fp))
                name = prop.get_name()
                plt.rcParams["font.family"] = name
                plt.rcParams["axes.unicode_minus"] = False
                return name
            except Exception:
                pass

    plt.rcParams["axes.unicode_minus"] = False
    return None


KOREAN_FONT_NAME = configure_korean_font()


def _safe_title(text_ko: str, text_en: str) -> str:
    return text_ko if KOREAN_FONT_NAME else text_en


MAX_GRAPH_POINTS = 25000


def _bounded_xy(x, y, max_points: int = MAX_GRAPH_POINTS):
    """Deterministically cap plotted points to prevent long-recording crashes."""
    x_arr = np.asarray(x)
    y_arr = np.asarray(y)
    n = min(len(x_arr), len(y_arr))
    if n <= 0:
        return np.array([]), np.array([])
    step = max(1, int(np.ceil(n / max(200, int(max_points)))))
    return x_arr[:n:step], y_arr[:n:step]


def plot_waveform(y, sr=None, times=None, max_points: int = MAX_GRAPH_POINTS):
    configure_korean_font()
    fig, ax = plt.subplots(figsize=(10, 3))
    values = np.asarray(y)
    if times is None:
        sample_rate = max(int(sr or 1), 1)
        step = max(1, int(np.ceil(len(values) / max(200, int(max_points)))))
        values = values[::step]
        plot_times = np.arange(len(values), dtype=np.float32) * step / sample_rate
    else:
        plot_times, values = _bounded_xy(times, values, max_points=max_points)
    ax.plot(plot_times, values, linewidth=0.6)
    ax.set_title(_safe_title("파형", "Waveform"))
    ax.set_xlabel(_safe_title("시간(초)", "Time (s)"))
    ax.set_ylabel(_safe_title("진폭", "Amplitude"))
    ax.grid(True, alpha=0.3)
    return fig


def plot_loudness(times, rms_db, max_points: int = MAX_GRAPH_POINTS):
    configure_korean_font()
    fig, ax = plt.subplots(figsize=(10, 3))
    x, y = _bounded_xy(times, rms_db, max_points=max_points)
    ax.plot(x, y, linewidth=1.0)
    ax.set_title(_safe_title("시간에 따른 음량 변화", "Loudness over time"))
    ax.set_xlabel(_safe_title("시간(초)", "Time (s)"))
    ax.set_ylabel("RMS (dBFS)")
    ax.grid(True, alpha=0.3)
    return fig


def plot_pitch(times, f0, max_points: int = MAX_GRAPH_POINTS):
    configure_korean_font()
    fig, ax = plt.subplots(figsize=(10, 3))
    x, y = _bounded_xy(times, f0, max_points=max_points)
    ax.plot(x, y, linewidth=1.0)
    ax.set_title(_safe_title("시간에 따른 피치 변화", "Pitch over time"))
    ax.set_xlabel(_safe_title("시간(초)", "Time (s)"))
    ax.set_ylabel("F0 (Hz)")
    ax.grid(True, alpha=0.3)
    return fig


def plot_centroid(times, centroid, max_points: int = MAX_GRAPH_POINTS):
    configure_korean_font()
    fig, ax = plt.subplots(figsize=(10, 3))
    x, y = _bounded_xy(times, centroid, max_points=max_points)
    ax.plot(x, y, linewidth=1.0)
    ax.set_title(_safe_title("시간에 따른 음색 밝기", "Brightness / spectral centroid over time"))
    ax.set_xlabel(_safe_title("시간(초)", "Time (s)"))
    ax.set_ylabel("Hz")
    ax.grid(True, alpha=0.3)
    return fig


def plot_problem_segments(times, rms_db, segment_df, max_points: int = MAX_GRAPH_POINTS):
    configure_korean_font()
    fig, ax = plt.subplots(figsize=(10, 3))
    x, y = _bounded_xy(times, rms_db, max_points=max_points)
    ax.plot(x, y, linewidth=1.0)
    ax.set_title(_safe_title("우선 검토 코칭 신호 위치", "Priority coaching-signal markers"))
    ax.set_xlabel(_safe_title("시간(초)", "Time (s)"))
    ax.set_ylabel("RMS (dBFS)")
    ax.grid(True, alpha=0.3)

    if segment_df is not None and not segment_df.empty:
        problem_df = segment_df[segment_df["코칭신호"].astype(str) != "양호"].copy()
        if "우선검토지수" in problem_df.columns:
            problem_df = problem_df.sort_values("우선검토지수", ascending=False).head(15)
        y_top = np.nanmax(rms_db) if len(rms_db) else -10
        for _, row in problem_df.iterrows():
            x = float(row.get("시작초", 0))
            ax.axvline(x, linestyle="--", linewidth=0.9)
            ax.text(x, y_top, str(row.get("구간", "")), fontsize=8, rotation=90, va="top")
    return fig


def plot_score_radar(scores):
    configure_korean_font()

    if KOREAN_FONT_NAME:
        labels = ["발성 안정성", "청취 편안함", "한국어 전달력", "설교/발표 코칭", "분석 조건"]
        title = "점수 프로필"
    else:
        labels = ["Voice stability", "Listening comfort", "Korean delivery", "Coaching", "Conditions"]
        title = "Score profile"

    values = [
        scores.vocal_stability,
        scores.listening_comfort,
        scores.korean_delivery,
        scores.sermon_coaching,
        scores.confidence,
    ]

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values_closed = values + values[:1]
    angles_closed = angles + angles[:1]

    fig, ax = plt.subplots(figsize=(5.8, 5.8), subplot_kw=dict(polar=True))
    ax.plot(angles_closed, values_closed, linewidth=2)
    ax.fill(angles_closed, values_closed, alpha=0.12)

    ax.set_ylim(0, 100)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=10)
    ax.tick_params(axis="x", pad=12)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=8)
    ax.set_title(title, pad=24, fontsize=13)

    fig.tight_layout()
    return fig
