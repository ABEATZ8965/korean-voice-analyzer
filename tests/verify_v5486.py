"""Focused source, synthetic-array, report and storage regression checks."""
from __future__ import annotations

import ast
import atexit
import copy
import dataclasses
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import types
import zipfile
from typing import Optional

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
NEW = BASE
baseline_archive = BASE / 'tests' / 'fixtures' / 'baseline_v5_4_8_5.zip'
assert hashlib.sha256(baseline_archive.read_bytes()).hexdigest() == '813debf8acd94f3dbd1582b9cb0de9f7f7958bf5b78f4f24202005b2e02a1b1a', 'Unexpected baseline archive'
baseline_directory = tempfile.TemporaryDirectory(prefix='voice5486-baseline-')
atexit.register(baseline_directory.cleanup)
with zipfile.ZipFile(baseline_archive) as baseline_zip:
    members = baseline_zip.infolist()
    assert sum(item.file_size for item in members) < 10 * 1024 * 1024
    for item in members:
        member_path = Path(item.filename)
        assert not member_path.is_absolute() and '..' not in member_path.parts
        assert member_path.parts[0] == 'korean_voice_analyzer_python_v5_4_8_5_directional_intonation'
    baseline_zip.extractall(baseline_directory.name)
OLD = Path(baseline_directory.name) / 'korean_voice_analyzer_python_v5_4_8_5_directional_intonation'
sys.path.insert(0, str(NEW))
count = 0

def check(condition, label):
    global count
    assert condition, label
    count += 1

def fn(directory, filename, name):
    return next(n for n in ast.parse((directory / filename).read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == name)

def same_fn(filename, name):
    return ast.dump(fn(OLD, filename, name), include_attributes=False) == ast.dump(fn(NEW, filename, name), include_attributes=False)

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

for filename in ['human_calibration.py', 'manual_alignment.py', 'transcript_scope.py', 'text_korean.py',
                 'requirements.txt', 'requirements.sha256', 'runtime_env.bat', 'start_app_only.bat',
                 'check_install.py', 'check_install.bat', 'open_shared_data_folder.bat']:
    check((OLD / filename).read_bytes() == (NEW / filename).read_bytes(), filename)
for name in ['calculate_scores', 'derive_coaching_meta', 'select_ending_evidence', 'intonation_guidance']:
    check(same_fn('feedback_engine.py', name), name)
for name in ['analyze_audio', 'detect_pauses', 'prepare_scoring_audio', 'extract_audio_intervals']:
    check(same_fn('analyzer_core.py', name), name)
for name in ['data_directory', '_clean_record', 'load_last_report', 'save_last_report']:
    check(same_fn('local_storage.py', name), name)

class RemoveEvidence(ast.NodeTransformer):
    def visit_Dict(self, node):
        node = self.generic_visit(node)
        pairs = [(k, v) for k, v in zip(node.keys, node.values)
                 if not isinstance(k, ast.Constant) or k.value != '억양판정상태']
        node.keys = [k for k, _ in pairs]
        node.values = [v for _, v in pairs]
        return node
check(ast.dump(RemoveEvidence().visit(copy.deepcopy(fn(NEW, 'analyzer_core.py', 'get_speech_segments'))), include_attributes=False)
      == ast.dump(fn(OLD, 'analyzer_core.py', 'get_speech_segments'), include_attributes=False),
      'segment calculation differs only by evidence metadata')

names = {'VoiceMetrics', 'score_range', 'score_lower_better', 'clamp', 'label_for', 'mmss', 'mmss_tenth',
         'count_korean_eojeol', 'count_korean_syllables', 'count_mixed_units', 'get_speech_segments'}
def reduced_core(name, directory):
    tree = ast.parse((directory / 'analyzer_core.py').read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names or
             isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id.startswith('SEGMENT_') for t in n.targets)]
    module = types.ModuleType(name)
    sys.modules[name] = module
    module.__dict__.update(np=np, pd=pd, math=math, re=re, dataclass=dataclasses.dataclass, Optional=Optional)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(directory / 'analyzer_core.py'), 'exec'), module.__dict__)
    return module
old_core = reduced_core('old_core', OLD)
core = reduced_core('analyzer_core', NEW)
old_feedback = load('old_feedback', OLD / 'feedback_engine.py')
feedback = load('feedback_engine', NEW / 'feedback_engine.py')
report = load('report_utils', NEW / 'report_utils.py')
storage = sys.modules['local_storage']

sample = core.VoiceMetrics(**{f.name: 1.0 for f in dataclasses.fields(core.VoiceMetrics) if f.default is dataclasses.MISSING})
sample = dataclasses.replace(sample, duration_sec=1687.0, speech_time_sec=1248.4, rms_dbfs=-18.0,
    peak_dbfs=-0.4, clipping_percent=0.0, dynamic_range_db=19.3, pause_ratio_percent=26.0,
    avg_pause_sec=.72, pause_count_per_minute=18.3, speech_ratio_percent=74.0,
    median_f0_hz=180.0, f0_std_semitones=7.3845, f0_range_semitones=28.8,
    jitter_proxy_percent=.97, voiced_ratio_percent=61.6, median_centroid_hz=1358.0,
    median_rolloff_hz=3800.0, spectral_flatness_percent=.03, zcr_percent=5.0,
    hnr_proxy_db=1.0, rhythm_peaks_per_minute=120.0, eojeol_per_minute=98.6,
    syllables_per_minute=284.0, eojeol_per_speech_minute=133.2, syllables_per_speech_minute=383.8)
meta = dict(ending_alignment_available=True, ending_evaluated_count=87, ending_fade_count=26,
            fillers_per_minute=.22, long_sentence_ratio=12/266, sentences=266, long_sentence_count=12)

def case(n, mode, dt=.02, boundaries=None):
    times = np.arange(n, dtype=float) * dt
    rms = np.linspace(-12, -30, n) if mode == 'wide' else np.linspace(-20, -10, n) if mode == 'loud' else np.full(n, -18.0)
    pitch = np.linspace(360, 67, n) if mode == 'wide' else np.full(n, np.nan) if mode == 'missing' else np.full(n, 180.0)
    if mode == 'few':
        pitch[:] = np.nan
        pitch[:4] = 180.0
    args = (times, np.ones(n, dtype=bool), rms, pitch, np.full(n, 1400.0))
    before = old_core.get_speech_segments(*args, hard_boundaries_sec=boundaries)
    after = core.get_speech_segments(*args, hard_boundaries_sec=boundaries)
    pd.testing.assert_frame_equal(before, after.drop(columns='억양판정상태'))
    check(True, f'preserved values {n}/{mode}/{dt}')
    old_scores = old_feedback.calculate_scores(sample, before, copy.deepcopy(meta))
    scores = feedback.calculate_scores(sample, after, copy.deepcopy(meta))
    check(dataclasses.asdict(old_scores) == dataclasses.asdict(scores), f'preserved scores {n}/{mode}/{dt}')
    return after

short = case(374, 'flat', .004)
flat = case(101, 'flat')
wide = case(121, 'wide')
loud = case(100, 'loud')
missing = case(100, 'missing')
few = case(100, 'few')
case(500, 'wide', boundaries=[3.0, 6.0])
for n in [25, 60, 74, 75, 76, 100, 901]:
    for mode in ['flat', 'wide', 'loud', 'missing']:
        case(n, mode)
check(short.iloc[0]['길이(초)'] == 1.5 and short.iloc[0]['억양판정상태'] == '짧은 구간 제외', 'raw 1.496 seconds cannot pass by rounding')
check(flat.iloc[0]['억양판정상태'] == '판정 가능', 'valid long pitch')
check(missing.iloc[0]['억양판정상태'] == few.iloc[0]['억양판정상태'] == '피치 근거 부족', 'missing/fewer than five pitch estimates')
mix = pd.DataFrame([frame.iloc[0].to_dict() for frame in [short, flat, wide, missing]])
stats = feedback.derive_segment_pitch_evidence(mix)
check(tuple(stats[k] for k in ['total_count', 'assessed_count', 'short_count', 'missing_pitch_count', 'monotony_count'])
      == (4, 2, 1, 1, 1), 'separate assessment/exclusion counts')
check('이전 구간표' in feedback.derive_segment_pitch_evidence(mix.drop(columns='억양판정상태'))['count_basis'], 'legacy evidence explicitly inferred')

original = wide.copy(deep=True)
display = report.neutralize_coaching_signals(wide)
pd.testing.assert_frame_equal(original, wide)
pd.testing.assert_frame_equal(display.drop(columns='코칭신호'), wide.drop(columns='코칭신호'))
check('감정선 과다 가능' not in display.to_csv(index=False), 'CSV neutral signal labels')
check('발화 말미 음량 상승' in report.neutralize_coaching_signals(loud).iloc[0]['코칭신호'], 'volume measured label')
end = report.prepare_sentence_ending_evidence_display(pd.DataFrame({'음성신호':['발화 말미 힘 과다, 감정선 과다 가능']}))
check(end.iloc[0]['문장끝음성신호'] == '문장 끝 음량 상승, 구간 피치 분산 큼', 'sentence evidence neutral labels')

no_evidence = pd.DataFrame([short.iloc[0].to_dict(), missing.iloc[0].to_dict()])
scores = feedback.calculate_scores(sample, no_evidence, copy.deepcopy(meta))
cards = feedback.build_diagnosis(sample, scores, no_evidence, meta)
mono = next(c for c in cards if c.title == '단조로운 구간')
check(mono.score >= 70 and not mono.evidence_available, 'high score without evidence is unconfirmed')
strengths, _, evidence, _ = feedback.summarize(cards)
check(not any(s.startswith('단조로운 구간:') for s in strengths), 'no false strength')
check(any('해석 보류' in s for s in evidence), 'missing evidence visible')

scoring = pd.DataFrame([flat.iloc[0].to_dict()] * 3)
display_rows = pd.DataFrame([wide.iloc[0].to_dict()] * 7)
scores = feedback.calculate_scores(sample, scoring, copy.deepcopy(meta))
cards = feedback.build_diagnosis(sample, scores, scoring, meta)
sentences = pd.DataFrame({'문장':['검증용 문장 발췌입니다'], '코칭신호':['양호']})
args = (sample, scores, cards, feedback.priority_actions(cards), display_rows,
        pd.DataFrame(), sentences, pd.DataFrame(), pd.DataFrame())
rendered = report.make_markdown_report(*args, scoring_segment_df=scoring)
for token in ['v5.4.8.6 Segment Evidence Context', '점수용 전체 구간: **3개**', '억양 판정 가능: **3개**',
              '구간 피치 분산 큼', '전사문 발췌가 포함됩니다', '억양판정상태']:
    check(token in rendered, token)
check('점수용 전체 구간: **7개**' not in rendered, 'display table not used as score evidence')
check('감정선 과다 가능' not in rendered, 'no emotional inference in report')
check('점수용 구간표가 전달되지 않아 집계를 보류' in report.make_markdown_report(*args), 'missing scoring table explicit')
previous = os.environ.get('KOREAN_VOICE_DATA_DIR')
with tempfile.TemporaryDirectory(prefix='voice5486-check-') as directory:
    os.environ['KOREAN_VOICE_DATA_DIR'] = directory
    storage.save_last_report({'report':rendered, 'file_name':'fixture.md', 'saved_at':'fixture'})
    check(storage.load_last_report()['report'] == rendered, 'storage round trip matches excerpt notice')
if previous is None:
    os.environ.pop('KOREAN_VOICE_DATA_DIR', None)
else:
    os.environ['KOREAN_VOICE_DATA_DIR'] = previous

def assigned(directory, name):
    return next(n.value for n in ast.parse((directory/'app.py').read_text()).body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
check(ast.dump(assigned(OLD, 'ANALYSIS_FAMILY_COMPATIBILITY_KEY')) == ast.dump(assigned(NEW, 'ANALYSIS_FAMILY_COMPATIBILITY_KEY')), 'compatibility key retained')
for name in ['get_persistent_report_store', 'save_persistent_report', 'load_persistent_report', 'show_report_archive', 'show_persistent_report']:
    check(same_fn('app.py', name), f'archive behavior {name}')
for name in ['ANALYSIS_REPORT_FILENAME', 'HUMAN_VALIDATION_REPORT_FILENAME', 'HUMAN_RATINGS_FILENAME', 'MANUAL_SENTENCE_FILENAME', 'SPEECH_SEGMENTS_FILENAME']:
    value = eval(compile(ast.Expression(assigned(NEW, name)), 'filename', 'eval'), {'FILE_VERSION_TAG':'v5_4_8_6'})
    check('v5_4_8_6' in value, f'export name {name}')
print(f'Passed {count} checks. No real-file audio decoding/pYIN or live Windows/Streamlit UI was run.')
