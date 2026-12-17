'use strict';

// Added during handoff. These checks do not test browser UI or real M4A decoding.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '..');
const workers = ['analyzer.worker.js', 'm4a.stream.worker.js'];

function worker(file) {
  const ctx = {
    console, Float32Array, ArrayBuffer, Math, Number, String, Object, Array,
    RegExp, Date, Promise, setTimeout, clearTimeout,
    performance: { now: () => Date.now() },
    self: { postMessage() {}, addEventListener() {} }
  };
  vm.createContext(ctx);
  vm.runInContext(fs.readFileSync(path.join(root, file), 'utf8'), ctx, { filename: file });
  return ctx;
}
function call(ctx, fn, ...args) {
  ctx.__args = args;
  return vm.runInContext(`${fn}(...__args)`, ctx);
}
const plain = value => JSON.parse(JSON.stringify(value));

test('two workers preserve the shared transcript/scoring/report rules', () => {
  const a = worker(workers[0]), b = worker(workers[1]);
  for (const fn of ['parseTranscript', 'analyzeSentenceEndDrops', 'computeScores',
    'buildFeedback', 'buildListeningCandidates', 'makeReport']) {
    assert.equal(vm.runInContext(`${fn}.toString()`, a), vm.runInContext(`${fn}.toString()`, b), fn);
  }
});

for (const file of workers) {
  test(`${file}: inline anchors are read and a Bible verse is preserved`, async () => {
    const ctx = worker(file);
    const parsed = await call(ctx, 'parseTranscript',
      '[도입]\n[00:00] 오늘은 요한복음 3:16을 읽습니다. [00:06] 이번 문장입니다. [00:12] 마지막 문장입니다.', 18, 500);
    assert.equal(parsed.meta.timestampAnchorCount, 3);
    assert.equal(parsed.sentenceRows.length, 3);
    assert(parsed.sentenceRows[0].문장.includes('3:16'));
    assert.equal(parsed.sentenceRows[1].추정시작초, 6);
    assert.equal(parsed.meta.timestampQuality, '미검증(음절 비례 추정)');
    assert.equal(parsed.meta.koreanEojeolCount, 8);
    const bible = await call(ctx, 'parseTranscript', '요한복음 3:16은 잘 알려진 말씀입니다.', 18, 500);
    assert.equal(bible.meta.timestampAnchorCount, 0);
  });

  test(`${file}: invalid anchors exclude sentence-end estimation`, async () => {
    const ctx = worker(file);
    const inputs = [
      '[00:00] 처음입니다.\n[00:08] 두 번째입니다.\n[00:04] 역순입니다.',
      '[00:00] 처음입니다.\n[00:06] 두 번째입니다.\n[00:06] 중복입니다.',
      '[00:00] 처음입니다.\n[00:06] 두 번째입니다.\n[99:59] 범위 밖입니다.',
      '[00:00] 처음입니다.\n[00:06] 두 번째입니다.\n[00:90] 잘못된 초입니다.'
    ];
    for (const input of inputs) {
      const parsed = await call(ctx, 'parseTranscript', input, 18, 500);
      assert(parsed.meta.invalidTimestampCount > 0);
      assert.equal(parsed.meta.hasTimestamps, false);
      const end = call(ctx, 'analyzeSentenceEndDrops', {}, parsed.sentenceRows, parsed.meta);
      assert.equal(end.available, false);
      assert.equal(end.scoreEligible, false);
    }
  });

  test(`${file}: unverified end-volume changes cannot alter scores`, () => {
    const ctx = worker(file);
    const m = {
      durationSec: 180, rmsDbfs: -18, clippingPercent: 0, dynamicRangeDb: 8,
      pitchSkipped: false, pitchAnalysisType: '전체 구간 균등 표본',
      voicedRatioPercent: 75, f0StdSemitones: 3, pitchSampleIntervalSec: 1,
      pitchSampleCount: 180, pitchValidCount: 135, analysisSampleRate: 16000,
      pauseRatioPercent: 25, avgPauseSec: .7, pauseCountPerMinute: 15,
      brightnessHz: 2200, zcrPercent: 6, eojeolPerMinute: 110,
      syllablesPerMinute: 310, eojeolPerSpeechMinute: 145, syllablesPerSpeechMinute: 410
    };
    const segments = Array.from({ length: 20 }, () => ({
      '길이(초)': 5, '억양변화(st)': 3, 코칭신호: '양호'
    }));
    const text = { sentences: 25, longSentenceRatio: 0, confirmedFillersPerMinute: 0 };
    const a = call(ctx, 'computeScores', m, segments, text,
      { available: true, scoreEligible: false, matchedCount: 20, dropCount: 0 });
    const b = call(ctx, 'computeScores', m,
      segments.map(s => ({ ...s, 코칭신호: '발화구간 끝 음량 하락' })), text,
      { available: true, scoreEligible: false, matchedCount: 20, dropCount: 20 });
    assert.deepEqual(plain(a), plain(b));
    assert.equal(a.sub.ending, null);
    assert.equal(a.sub.endingOver, null);
    const absent = call(ctx, 'computeScores', { ...m, eojeolPerMinute: null }, segments,
      { sentences: 0, longSentenceRatio: 0, confirmedFillersPerMinute: 0 }, { available: false });
    for (const key of ['koreanSpeed', 'filler', 'sentence']) assert.equal(absent.sub[key], null);
    assert.equal(absent.sub.completenessText, 0);
    const changedYield = call(ctx, 'computeScores', { ...m, voicedRatioPercent: 10 }, segments, text, {});
    assert.equal(changedYield.stability, a.stability);
  });
}

test('synthetic PCM runs reproducibly and a missing transcript is excluded', async () => {
  const ctx = worker('analyzer.worker.js'), sr = 16000;
  const audio = new Float32Array(sr * 12);
  for (let i = 0; i < audio.length; i++) {
    const t = i / sr;
    audio[i] = t % 3 < 2.3 ? .2 * Math.sin(2 * Math.PI * 120 * t) : 0;
  }
  const text = '[00:00] 오늘 음성의 전달을 확인합니다. [00:06] 문장 끝을 직접 듣고 확인합니다.';
  const meta = { fileHash: 'a'.repeat(64), audioHash: 'b'.repeat(64), transcriptHash: 'c'.repeat(64),
    decodeMethod: 'synthetic-pcm', decodeSampleRate: sr };
  const a = await call(ctx, 'analyze', audio, sr, text, 'precise', meta);
  const b = await call(ctx, 'analyze', audio, sr, text, 'precise', meta);
  assert.deepEqual(plain(a), plain(b));
  assert.equal(a.reproducibility.applicationVersion, 'v9.8-evidence-aware');
  assert.equal(a.reproducibility.scoringVersion, 'score-formula-v1.8-measured-only');
  assert(Number.isFinite(a.scores.overall));
  assert(!a.priority.some(p => /문장.*끝|발화.*끝/.test(p.항목)));
  assert(a.report.includes('직접 들어볼 후보'));
  assert(!/undefined|NaN/.test(a.report));
  const absent = await call(ctx, 'analyze', audio, sr, '', 'precise', meta);
  assert.equal(absent.metrics.eojeolPerMinute, null);
  assert.equal(absent.scores.sub.koreanSpeed, null);
  assert(absent.report.includes('평가 제외 — 전사문 없음'));
});
