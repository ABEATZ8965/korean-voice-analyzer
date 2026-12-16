from __future__ import annotations

import re
from collections import Counter
from typing import List

import pandas as pd

from analyzer_core import count_korean_eojeol, count_korean_syllables
from transcript_scope import clean_transcript_metadata


FILLER_RULES = [
    ("머뭇거림(어/음/으음/아)", r"(?<![가-힣])(어+|음+|으음+|아+)(?![가-힣])", 1.00, "감점 반영"),
    ("뭐/뭐냐면", r"(?<![가-힣])(뭐|뭐냐면)(?![가-힣])", 0.55, "문맥에 따라 반영"),
    ("그러니까", r"(?<![가-힣])(그러니까|그러니깐)(?![가-힣])", 0.45, "문맥에 따라 반영"),
    ("이제", r"(?<![가-힣])이제(?![가-힣])", 0.25, "약하게 반영"),
    ("좀/약간", r"(?<![가-힣])(좀|약간)(?![가-힣])", 0.20, "약하게 반영"),
    ("사실/사실은", r"(?<![가-힣])(사실|사실은)(?![가-힣])", 0.15, "약하게 반영"),
    ("아무튼/여하튼", r"(?<![가-힣])(아무튼|여하튼)(?![가-힣])", 0.25, "약하게 반영"),
    ("그/그런/그게", r"(?<![가-힣])(그|그런|그게|그거)(?![가-힣])", 0.00, "빈도만 표시"),
    ("이런/저런", r"(?<![가-힣])(이런|저런)(?![가-힣])", 0.00, "빈도만 표시"),
]

TRANSITION_WORDS = ["그러나", "하지만", "그런데", "그러므로", "그래서", "따라서", "결국", "반면", "또한", "먼저", "둘째", "마지막으로"]
ENDING_PATTERNS = ["습니다", "합니다", "입니다", "죠", "요", "다", "까"]


def split_sentences(text: str) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    text = re.sub(r"\n+", ". ", text)
    parts = re.split(r"(?<=[.!?。！？])\s+|(?<=다)\.\s*|(?<=요)\.\s*|(?<=죠)\.\s*", text)
    out = []
    for part in parts:
        part = part.strip(" \t\r\n.。")
        if len(part) >= 3 and re.search(r"[가-힣]", part):
            out.append(part)
    return out


def analyze_transcript(text: str, duration_sec: float):
    clean, removed_metadata_lines = clean_transcript_metadata(text)
    if not clean:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}

    minutes = max(duration_sec / 60.0, 1e-6)
    sentences = split_sentences(clean)

    sentence_rows = []
    for index, sentence in enumerate(sentences, start=1):
        eojeol = count_korean_eojeol(sentence)
        syllables = count_korean_syllables(sentence)
        density = syllables / max(eojeol, 1)
        flags = []
        if eojeol >= 45 or syllables >= 170:
            flags.append("매우 긴 문장")
        elif eojeol >= 32 or syllables >= 120:
            flags.append("긴 문장")
        if density >= 4.2:
            flags.append("음절 밀도 높음")
        if any(sentence.startswith(word) for word in TRANSITION_WORDS):
            flags.append("전환어 시작")
        # Keep the original sentence, counts and segmentation intact. Only
        # ignore trailing punctuation/closing quotes for this display flag.
        ending_text = sentence.rstrip(" \t\r\n.!?。！？…\"'’”」』)]}〉》")
        if not any(ending_text.endswith(pattern) for pattern in ENDING_PATTERNS):
            flags.append("끝맺음 형식 검토")
        sentence_rows.append({
            "번호": index,
            "어절": eojeol,
            "음절": syllables,
            "음절/어절": round(density, 2),
            "코칭신호": ", ".join(flags) if flags else "양호",
            "문장": sentence[:160] + ("..." if len(sentence) > 160 else ""),
        })

    filler_rows = []
    raw_fillers = 0
    weighted_fillers = 0.0
    for name, pattern, weight, policy in FILLER_RULES:
        count = len(re.findall(pattern, clean))
        reflected = count * weight
        raw_fillers += count
        weighted_fillers += reflected
        weighted_per_minute = reflected / minutes
        if weight == 0:
            interpretation = "문맥 검토"
        elif weighted_per_minute >= 1.5:
            interpretation = "주의"
        elif weighted_per_minute >= 0.6:
            interpretation = "관찰"
        else:
            interpretation = "양호"
        filler_rows.append({
            "표현": name,
            "실제 횟수": count,
            "감점 반영": round(reflected, 2),
            "분당 반영": round(weighted_per_minute, 2),
            "처리": policy,
            "해석": interpretation,
        })

    words = re.findall(r"[가-힣]{2,}", clean)
    stop = {
        "그리고", "그러나", "하지만", "그래서", "그러므로", "우리는", "여러분", "여러분들",
        "오늘", "본문", "하나님", "하나님을", "예수님", "그리스도", "있는", "있고", "있어요",
        "있죠", "것도", "우리의", "그런데", "내가", "제가", "하는", "합니다", "됩니다",
    }
    counter = Counter(word for word in words if word not in stop and not re.fullmatch(r"참석자|화자", word))
    repeat_rows = []
    for word, count in counter.most_common(20):
        per_minute = count / minutes
        if count >= 3:
            repeat_rows.append({
                "반복어": word,
                "횟수": count,
                "분당": round(per_minute, 2),
                "해석": "문맥 검토" if per_minute >= 1.5 else "참고",
            })
    repeat_df = pd.DataFrame(repeat_rows)

    long_sentence_count = sum(
        1 for row in sentence_rows
        if "긴 문장" in row["코칭신호"] or "매우 긴 문장" in row["코칭신호"]
    )
    transition_count = sum(clean.count(word) for word in TRANSITION_WORDS)
    meta = {
        "sentences": len(sentences),
        "long_sentence_count": long_sentence_count,
        "long_sentence_ratio": long_sentence_count / max(len(sentences), 1),
        "total_fillers_raw": raw_fillers,
        "total_fillers": weighted_fillers,
        "fillers_per_minute": weighted_fillers / minutes,
        "filler_policy": "문맥 오탐을 줄이기 위한 가중 반영",
        "transition_count": transition_count,
        "transition_per_minute": transition_count / minutes,
        "eojeol": count_korean_eojeol(clean),
        "syllables": count_korean_syllables(clean),
        "repeat_word_count": len(repeat_rows),
        "repeat_score_available": False,
        "metadata_removed_lines": removed_metadata_lines,
    }
    return pd.DataFrame(sentence_rows), pd.DataFrame(filler_rows), repeat_df, meta
