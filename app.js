/* app.js */
"use strict";
const APP_VERSION = "v9.8-evidence-aware";

let currentAudioArray = null;
let currentSampleRate = null;
let currentResult = null;
let currentM4AFile = null;
let m4aWorker = null;
let m4aWatchdog = null;
let m4aLastProgressAt = 0;
let currentFileHash = null;
let currentAudioHash = null;
let currentDecodeMethod = null;
let currentDecodeSampleRate = null;
let currentFileName = null;
let currentFileSize = null;
let worker = null;
let currentAudioUrl = null;

const HUMAN_REVIEW_FIELDS = [
  ["humanComfort", "실제 듣기 편안함"],
  ["humanClarity", "발음 명료도"],
  ["humanIntonation", "억양 자연스러움"],
  ["humanVoiceStability", "목소리 힘·안정감"],
  ["humanLowFatigue", "장시간 청취 피로가 적음"]
];

const MEDIABUNNY_ESM_URL = "https://cdn.jsdelivr.net/npm/mediabunny@1.50.8/+esm";
let mediabunnyModulePromise = null;

const $ = (id) => document.getElementById(id);

function setProgress(percent, text) {
  $("progressBar").style.width = `${Math.max(0, Math.min(100, percent))}%`;
  $("busy").textContent = text || "";
}
function mmss(sec) {
  if (!Number.isFinite(sec)) return "-";
  const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
  return String(m).padStart(2, "0") + ":" + String(s).padStart(2, "0");
}
function label(score) {
  if (!Number.isFinite(score)) return "평가 제외";
  if (score >= 85) return "기준 적합 높음";
  if (score >= 70) return "기준 적합";
  if (score >= 55) return "중간";
  if (score >= 40) return "개선 후보";
  return "우선 확인";
}

async function unregisterOldServiceWorkers() {
  // 이전 버전의 PWA 캐시가 app.js를 붙잡는 문제 방지
  try {
    if ("serviceWorker" in navigator) {
      const regs = await navigator.serviceWorker.getRegistrations();
      for (const reg of regs) await reg.unregister();
    }
    if ("caches" in window) {
      const keys = await caches.keys();
      for (const key of keys) {
        if (key.includes("korean-voice-analyzer")) await caches.delete(key);
      }
    }
  } catch (_) {}
}
unregisterOldServiceWorkers();

async function getMediabunny() {
  if (!mediabunnyModulePromise) {
    mediabunnyModulePromise = import(MEDIABUNNY_ESM_URL).catch((err) => {
      mediabunnyModulePromise = null;
      throw err;
    });
  }
  return await mediabunnyModulePromise;
}

async function getMediaDuration(file, timeoutMs = 4000) {
  const url = URL.createObjectURL(file);
  try {
    return await new Promise((resolve) => {
      const audio = document.createElement("audio");
      let done = false;

      const finish = (value) => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        audio.removeAttribute("src");
        try { audio.load(); } catch (_) {}
        resolve(value);
      };

      const timer = setTimeout(() => finish(NaN), timeoutMs);

      audio.preload = "metadata";
      audio.onloadedmetadata = () => finish(Number.isFinite(audio.duration) ? audio.duration : NaN);
      audio.onerror = () => finish(NaN);
      audio.src = url;
    });
  } finally {
    URL.revokeObjectURL(url);
  }
}

async function lightweightFileFingerprint(file) {
  const chunk = 512 * 1024;
  const head = await file.slice(0, Math.min(chunk, file.size)).arrayBuffer();
  const tailStart = Math.max(0, file.size - chunk);
  const tail = await file.slice(tailStart, file.size).arrayBuffer();
  const meta = new TextEncoder().encode(
    `${file.name}|${file.size}|${file.lastModified}|${file.type}`
  );

  const combined = new Uint8Array(meta.byteLength + head.byteLength + tail.byteLength);
  combined.set(meta, 0);
  combined.set(new Uint8Array(head), meta.byteLength);
  combined.set(new Uint8Array(tail), meta.byteLength + head.byteLength);
  return await sha256Hex(combined.buffer);
}

function isM4AFamily(file) {
  const ext = (file.name.split(".").pop() || "").toLowerCase();
  return ["m4a", "mp4", "aac", "mov"].includes(ext) ||
    /audio\/(mp4|aac|x-m4a)/i.test(file.type || "");
}

function chooseM4ATargetSampleRate(durationSec) {
  // 같은 길이 조건에 항상 같은 규칙을 적용
  if (Number.isFinite(durationSec) && durationSec > 1800) return 8000;
  if (Number.isFinite(durationSec) && durationSec > 600) return 11025;
  return 22050;
}

function timeoutPromise(ms, message) {
  return new Promise((_, reject) => {
    setTimeout(() => reject(new Error(message)), ms);
  });
}

async function decodeArrayBufferNative(arrayBuffer, sourceBlob) {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) throw new Error("이 브라우저는 Web Audio API를 지원하지 않습니다.");

  const ctx = new Ctx();
  try {
    const buffer = await Promise.race([
      ctx.decodeAudioData(arrayBuffer),
      timeoutPromise(20000, "브라우저 기본 오디오 디코딩이 20초 안에 끝나지 않았습니다.")
    ]);

    const sr = buffer.sampleRate;
    const len = buffer.length;
    const channels = buffer.numberOfChannels;
    const mono = new Float32Array(len);

    for (let ch = 0; ch < channels; ch++) {
      const data = buffer.getChannelData(ch);
      for (let i = 0; i < len; i++) mono[i] += data[i] / channels;
      await new Promise(r => setTimeout(r, 0));
    }

    return {
      audio: mono,
      sampleRate: sr,
      url: URL.createObjectURL(sourceBlob),
      decodeMethod: "browser-native",
      conversionSampleRate: sr
    };
  } finally {
    await ctx.close().catch(() => {});
  }
}

function downmixAudioBuffer(buffer) {
  const len = buffer.length;
  const channels = buffer.numberOfChannels;
  const mono = new Float32Array(len);

  for (let ch = 0; ch < channels; ch++) {
    const data = buffer.getChannelData(ch);
    for (let i = 0; i < len; i++) {
      mono[i] += data[i] / channels;
    }
  }
  return mono;
}

function resampleChunkLinear(input, inRate, outRate) {
  if (inRate === outRate) return input;
  if (!input.length) return new Float32Array(0);

  const ratio = inRate / outRate;
  const outLen = Math.max(1, Math.floor(input.length / ratio));
  const output = new Float32Array(outLen);

  for (let i = 0; i < outLen; i++) {
    const x = i * ratio;
    const x0 = Math.floor(x);
    const x1 = Math.min(input.length - 1, x0 + 1);
    const t = x - x0;
    output[i] = input[x0] * (1 - t) + input[x1] * t;
  }
  return output;
}

function growFloat32Array(oldArray, minLength) {
  let newLength = Math.max(oldArray.length * 2, minLength, 1024);
  const next = new Float32Array(newLength);
  next.set(oldArray);
  return next;
}

async function decodeM4AWithWebCodecs(file) {
  if (!("AudioDecoder" in window)) {
    throw new Error(
      "이 브라우저는 WebCodecs AudioDecoder를 지원하지 않습니다. 최신 Chrome 또는 Edge에서 다시 시도하세요."
    );
  }

  $("codecStatus").textContent = "M4A 컨테이너를 가볍게 읽는 중입니다...";
  setProgress(2, "M4A 정보 확인 중...");

  const {
    Input,
    ALL_FORMATS,
    BlobSource,
    AudioBufferSink
  } = await getMediabunny();

  // useStreamReader:false는 드문 브라우저 스트림 버그를 피하기 위한 안정성 우선 설정
  const input = new Input({
    formats: ALL_FORMATS,
    source: new BlobSource(file, { useStreamReader: false })
  });

  try {
    const readable = await input.canRead();
    if (!readable) {
      throw new Error("M4A/MP4 컨테이너를 읽을 수 없습니다.");
    }

    const track = await input.getPrimaryAudioTrack();
    if (!track) {
      throw new Error("파일 안에서 오디오 트랙을 찾지 못했습니다.");
    }

    const codec = await track.getCodec();
    const codecParam = await track.getCodecParameterString();
    const canDecode = await track.canDecode();

    if (!canDecode) {
      throw new Error(
        `현재 브라우저가 이 M4A 오디오 코덱을 디코딩하지 못합니다. ` +
        `감지 코덱: ${codecParam || codec || "알 수 없음"}. ` +
        `AAC-LC 계열이 아닌 ALAC/특수 코덱일 가능성이 있습니다.`
      );
    }

    let duration = await track.getDurationFromMetadata();
    if (!Number.isFinite(duration) || duration <= 0) {
      duration = await track.computeDuration();
    }

    const targetSR = chooseM4ATargetSampleRate(duration);
    const sink = new AudioBufferSink(track);

    $("codecStatus").textContent =
      `M4A 순차 디코딩 시작 · ${codecParam || codec || "audio"} · 분석용 ${targetSR.toLocaleString()}Hz`;
    setProgress(3, "M4A 순차 디코딩 중...");

    const estimatedLength = Number.isFinite(duration)
      ? Math.ceil(duration * targetSR) + targetSR * 2
      : targetSR * 60;

    let output = new Float32Array(Math.max(estimatedLength, targetSR * 10));
    let writePos = 0;
    let lastYield = performance.now();

    for await (const wrapped of sink.buffers()) {
      const buffer = wrapped.buffer;
      const mono = downmixAudioBuffer(buffer);
      const resampled = resampleChunkLinear(mono, buffer.sampleRate, targetSR);

      if (writePos + resampled.length > output.length) {
        output = growFloat32Array(output, writePos + resampled.length + targetSR);
      }
      output.set(resampled, writePos);
      writePos += resampled.length;

      if (Number.isFinite(duration) && duration > 0) {
        const doneSec = wrapped.timestamp + wrapped.duration;
        const pct = Math.max(0, Math.min(100, Math.round(doneSec / duration * 100)));
        $("codecStatus").textContent =
          `M4A 순차 디코딩 중... ${pct}% · 분석용 ${targetSR.toLocaleString()}Hz`;
        setProgress(Math.max(2, Math.min(35, Math.round(pct * 0.35))), `M4A 디코딩 중... ${pct}%`);
      }

      // UI가 응답할 기회를 주기 위한 주기적 yield
      if (performance.now() - lastYield > 40) {
        await new Promise(r => setTimeout(r, 0));
        lastYield = performance.now();
      }
    }

    if (writePos <= 0) {
      throw new Error("M4A에서 디코딩된 오디오 샘플을 얻지 못했습니다.");
    }

    const audio = output.subarray(0, writePos);

    return {
      audio,
      sampleRate: targetSR,
      url: URL.createObjectURL(file),
      decodeMethod: "mediabunny-webcodecs",
      conversionSampleRate: targetSR,
      detectedCodec: codecParam || codec || ""
    };
  } finally {
    try {
      if (typeof input.dispose === "function") input.dispose();
    } catch (_) {}
  }
}

async function decodeFile(file, knownDuration = NaN) {
  if (isM4AFamily(file)) {
    // M4A는 decodeAudioData/ffmpeg.wasm을 건너뛰고 바로 경량 순차 디코더 사용
    return await decodeM4AWithWebCodecs(file);
  }

  const nativeBuffer = await file.arrayBuffer();
  return await decodeArrayBufferNative(nativeBuffer, file);
}

function selectedMode() {
  return document.querySelector("input[name='mode']:checked")?.value || "safe";
}


async function sha256Hex(buffer) {
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(digest)).map(b => b.toString(16).padStart(2, "0")).join("");
}

async function sha256Text(text) {
  const enc = new TextEncoder();
  return await sha256Hex(enc.encode(text).buffer);
}

async function audioFingerprint(audio, sampleRate) {
  // 브라우저 디코딩 후 PCM을 일정 간격으로 양자화해 만든 안정성 확인용 해시입니다.
  const maxSamples = 20000;
  const step = Math.max(1, Math.floor(audio.length / maxSamples));
  const view = new Int16Array(Math.ceil(audio.length / step) + 3);
  view[0] = sampleRate & 0xffff;
  view[1] = Math.floor(audio.length / sampleRate) & 0xffff;
  let j = 2;
  for (let i = 0; i < audio.length; i += step) {
    const v = Math.max(-1, Math.min(1, audio[i]));
    view[j++] = Math.round(v * 32767);
  }
  return await sha256Hex(view.buffer);
}


function createWorker() {
  if (worker) worker.terminate();
  worker = new Worker("./analyzer.worker.js?v=9.8");
  worker.onmessage = (event) => {
    const msg = event.data;
    if (msg.type === "progress") {
      setProgress(msg.percent, msg.text);
    } else if (msg.type === "done") {
      $("analyzeBtn").disabled = false;
      $("cancelBtn").disabled = true;
      if (!acceptResultVersion(msg.result)) return;
      currentResult = msg.result;
      render(msg.result);
      setProgress(100, "분석 완료");
    } else if (msg.type === "error") {
      $("analyzeBtn").disabled = false;
      $("cancelBtn").disabled = true;
      alert(msg.error || "분석 중 오류가 발생했습니다.");
      setProgress(0, "오류 발생");
    }
  };
}

async function runAnalysis() {
  const transcript = $("transcript").value;
  const transcriptHash = await sha256Text(transcript.replace(/\r\n/g, "\n"));
  const mode = selectedMode();

  // M4A는 업로드 단계에서 디코딩하지 않고, 분석 시점에 전용 Worker에서 바로 처리
  if (currentM4AFile) {
    if (m4aWorker) {
      try { m4aWorker.terminate(); } catch (_) {}
      m4aWorker = null;
    }

    $("analyzeBtn").disabled = true;
    $("cancelBtn").disabled = false;
    $("resultSection").classList.add("hidden");
    setProgress(1, "M4A 전용 Worker 준비 중...");

    const m4aWorkerUrl = "./m4a.stream.worker.js?v=9.8";

    try {
      const workerCheck = await fetch(m4aWorkerUrl, { cache: "no-store" });
      if (!workerCheck.ok) {
        throw new Error(`Worker 파일을 불러오지 못했습니다. HTTP ${workerCheck.status}`);
      }
    } catch (workerLoadErr) {
      $("analyzeBtn").disabled = false;
      $("cancelBtn").disabled = true;
      setProgress(0, "M4A Worker 파일 확인 실패");
      $("codecStatus").textContent = "M4A Worker 파일 확인 실패";
      alert(
        "M4A Worker 파일을 시작하기 전에 불러오지 못했습니다.\n\n" +
        String(workerLoadErr && workerLoadErr.message ? workerLoadErr.message : workerLoadErr)
      );
      return;
    }

    // 일반 Worker로 시작하고, Mediabunny는 Worker 내부에서 동적 import합니다.
    // 일부 모바일/브라우저에서 module Worker 로드 실패가 빈 오류 메시지로 오는 문제를 피합니다.
    m4aWorker = new Worker(m4aWorkerUrl);
    m4aLastProgressAt = Date.now();

    const stopWatchdog = () => {
      if (m4aWatchdog) clearInterval(m4aWatchdog);
      m4aWatchdog = null;
    };

    m4aWatchdog = setInterval(() => {
      if (!m4aWorker) {
        stopWatchdog();
        return;
      }
      const idleMs = Date.now() - m4aLastProgressAt;
      if (idleMs > 60000) {
        try { m4aWorker.terminate(); } catch (_) {}
        m4aWorker = null;
        stopWatchdog();
        $("analyzeBtn").disabled = false;
        $("cancelBtn").disabled = true;
        setProgress(0, "M4A Worker 응답 중단");
        alert(
          "M4A 분석 Worker가 60초 동안 진행 신호를 보내지 않아 자동 종료했습니다.\n\n" +
          "이 경우 브라우저가 해당 코덱을 처리하지 못하거나, Mediabunny 모듈 다운로드가 차단되었을 수 있습니다."
        );
      }
    }, 5000);

    m4aWorker.onmessage = (event) => {
      const msg = event.data || {};
      m4aLastProgressAt = Date.now();

      if (msg.type === "worker-ready") {
        setProgress(1, "M4A Worker 시작 확인 완료");
        $("codecStatus").textContent = `M4A Worker 준비 완료 (${msg.version || "버전 미상"})`;
      } else if (msg.type === "progress") {
        setProgress(msg.percent, msg.text);
        $("codecStatus").textContent = msg.text || "M4A 분석 중...";
      } else if (msg.type === "fatal") {
        stopWatchdog();
        $("analyzeBtn").disabled = false;
        $("cancelBtn").disabled = true;
        setProgress(0, "M4A Worker 치명적 오류");
        $("codecStatus").textContent = "M4A Worker 치명적 오류";
        alert(
          "M4A Worker 치명적 오류\n\n" +
          `단계: ${msg.stage || "알 수 없음"}\n` +
          `오류: ${msg.error || "알 수 없는 오류"}\n` +
          (msg.stack ? `\n${msg.stack}` : "")
        );
        try { m4aWorker.terminate(); } catch (_) {}
        m4aWorker = null;
      } else if (msg.type === "done") {
        stopWatchdog();
        if (!acceptResultVersion(msg.result)) {
          try { m4aWorker.terminate(); } catch (_) {}
          m4aWorker = null;
          return;
        }
        currentResult = msg.result;
        render(msg.result);
        setProgress(100, "M4A 분석 완료");
        $("codecStatus").textContent = "M4A 분석 완료";
        $("analyzeBtn").disabled = false;
        $("cancelBtn").disabled = true;
        try { m4aWorker.terminate(); } catch (_) {}
        m4aWorker = null;
      } else if (msg.type === "error") {
        stopWatchdog();
        $("analyzeBtn").disabled = false;
        $("cancelBtn").disabled = true;
        setProgress(0, "M4A 분석 오류");
        $("codecStatus").textContent = "M4A 분석 실패";
        alert(msg.error || "M4A 분석 중 오류가 발생했습니다.");
        try { m4aWorker.terminate(); } catch (_) {}
        m4aWorker = null;
      }
    };

    m4aWorker.onerror = (err) => {
      stopWatchdog();
      $("analyzeBtn").disabled = false;
      $("cancelBtn").disabled = true;
      setProgress(0, "M4A Worker 로드/실행 오류");
      $("codecStatus").textContent = "M4A Worker 로드/실행 오류";

      const details = [
        `메시지: ${err && err.message ? err.message : "브라우저가 오류 메시지를 제공하지 않음"}`,
        `파일: ${err && err.filename ? err.filename : "알 수 없음"}`,
        `위치: ${err && err.lineno ? err.lineno : "?"}:${err && err.colno ? err.colno : "?"}`
      ].join("\n");

      alert(
        "M4A Worker 로드 또는 실행 중 오류가 발생했습니다.\n\n" +
        details +
        "\n\n이 메시지를 그대로 알려주면 다음 수정에서 정확한 실패 지점을 확인할 수 있습니다."
      );

      try { m4aWorker.terminate(); } catch (_) {}
      m4aWorker = null;
    };

    m4aWorker.postMessage({
      type: "analyze",
      file: currentM4AFile,
      transcript,
      mode,
      inputMeta: {
        fileName: currentFileName,
        fileSize: currentFileSize,
        fileHash: currentFileHash,
        transcriptHash,
        mode,
        browser: navigator.userAgent,
        timezone: Intl.DateTimeFormat().resolvedOptions().timeZone || "",
        createdAt: new Date().toISOString()
      }
    });
    return;
  }

  if (!currentAudioArray) {
    alert("먼저 음성 파일을 업로드하세요.");
    return;
  }

  createWorker();
  $("analyzeBtn").disabled = true;
  $("cancelBtn").disabled = false;
  $("resultSection").classList.add("hidden");
  setProgress(1, "분석 준비 중...");

  const copy = currentAudioArray.slice();
  worker.postMessage({
    type: "analyze",
    audioBuffer: copy.buffer,
    sampleRate: currentSampleRate,
    transcript,
    mode,
    inputMeta: {
      fileName: currentFileName,
      fileSize: currentFileSize,
      fileHash: currentFileHash,
      audioHash: currentAudioHash,
      transcriptHash,
      mode,
      browser: navigator.userAgent,
      timezone: Intl.DateTimeFormat().resolvedOptions().timeZone || "",
      decodeMethod: currentDecodeMethod || "",
      decodeSampleRate: currentDecodeSampleRate || currentSampleRate,
      createdAt: new Date().toISOString()
    }
  }, [copy.buffer]);
}

function cancelAnalysis() {
  if (m4aWorker) {
    try { m4aWorker.postMessage({ type: "cancel" }); } catch (_) {}
    try { m4aWorker.terminate(); } catch (_) {}
    m4aWorker = null;
  }
  if (m4aWatchdog) {
    clearInterval(m4aWatchdog);
    m4aWatchdog = null;
  }
  if (worker) {
    try { worker.postMessage({ type: "cancel" }); } catch (_) {}
    try { worker.terminate(); } catch (_) {}
    worker = null;
  }
  $("analyzeBtn").disabled = false;
  $("cancelBtn").disabled = true;
  setProgress(0, "분석 취소됨");
  $("codecStatus").textContent = "분석 취소됨";
}

function rowsToTable(rows, limit = 250) {
  if (!rows || !rows.length) return "<p class='hint'>분석 데이터 없음</p>";
  const hidden = new Set(["명시시각초"]);
  const keys = Object.keys(rows[0]).filter(k => !hidden.has(k));
  const shown = rows.slice(0, limit);
  const more = rows.length > limit ? `<p class="hint">화면 성능을 위해 ${limit}개까지만 표시했습니다.</p>` : "";
  return `${more}<div class="tableWrap"><table><thead><tr>${keys.map(k => `<th>${escapeHtml(k)}</th>`).join("")}</tr></thead><tbody>${shown.map(r => `<tr>${keys.map(k => `<td>${escapeHtml(r[k] ?? "")}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}
function escapeHtml(v) {
  return String(v).replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;" }[ch]));
}

function drawLine(canvas, xs, ys, title) {
  const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
  const vals = (ys || []).filter(Number.isFinite);
  if (!vals.length) {
    ctx.fillStyle = "#64748b";
    ctx.font = "14px Malgun Gothic, sans-serif";
    ctx.fillText("데이터 없음", 30, 40);
    return;
  }
  const pad = { l: 50, r: 20, t: 25, b: 35 };
  const minY = Math.min(...vals), maxY = Math.max(...vals), minX = Math.min(...xs), maxX = Math.max(...xs);
  ctx.strokeStyle = "#e5e7eb"; ctx.lineWidth = 1;
  for (let i = 0; i < 5; i++) {
    const y = pad.t + (h - pad.t - pad.b) * i / 4;
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
  }
  ctx.strokeStyle = "#2563eb"; ctx.lineWidth = 2; ctx.beginPath();
  let started = false;
  for (let i = 0; i < ys.length; i++) {
    if (!Number.isFinite(ys[i])) { started = false; continue; }
    const x = pad.l + (xs[i] - minX) / Math.max(maxX - minX, 1e-9) * (w - pad.l - pad.r);
    const y = h - pad.b - (ys[i] - minY) / Math.max(maxY - minY, 1e-9) * (h - pad.t - pad.b);
    if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
  }
  ctx.stroke();
  ctx.fillStyle = "#334155"; ctx.font = "13px Malgun Gothic, sans-serif";
  ctx.fillText(title, pad.l, 18);
  ctx.fillText(mmss(minX), pad.l, h - 10);
  ctx.fillText(mmss(maxX), w - pad.r - 45, h - 10);
}

function drawRadar(canvas, scores) {
  const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
  const labels = ["음량·신호 안정성", "청취 용이성 추정", "한국어 전달 지표", "코칭 신호", "분석 조건 적합도"];
  const values = [scores.stability, scores.comfort, scores.delivery, scores.coaching, scores.confidence];
  const cx = w / 2, cy = h / 2 + 12, maxR = Math.min(w, h) * 0.32;
  ctx.font = "15px Malgun Gothic, Apple SD Gothic Neo, sans-serif";
  ctx.textAlign = "center"; ctx.textBaseline = "middle";

  for (let ring = 1; ring <= 5; ring++) {
    ctx.beginPath();
    for (let i = 0; i < labels.length; i++) {
      const a = -Math.PI / 2 + i * 2 * Math.PI / labels.length;
      const r = maxR * ring / 5, x = cx + Math.cos(a) * r, y = cy + Math.sin(a) * r;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.closePath(); ctx.strokeStyle = "#e5e7eb"; ctx.stroke();
  }
  for (let i = 0; i < labels.length; i++) {
    const a = -Math.PI / 2 + i * 2 * Math.PI / labels.length;
    ctx.beginPath(); ctx.moveTo(cx, cy); ctx.lineTo(cx + Math.cos(a) * maxR, cy + Math.sin(a) * maxR);
    ctx.strokeStyle = "#e5e7eb"; ctx.stroke();
    ctx.fillStyle = "#334155";
    ctx.fillText(labels[i], cx + Math.cos(a) * (maxR + 70), cy + Math.sin(a) * (maxR + 45));
  }
  ctx.beginPath();
  for (let i = 0; i < values.length; i++) {
    const a = -Math.PI / 2 + i * 2 * Math.PI / values.length;
    const r = maxR * values[i] / 100, x = cx + Math.cos(a) * r, y = cy + Math.sin(a) * r;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.closePath();
  ctx.fillStyle = "rgba(37,99,235,.18)"; ctx.fill();
  ctx.strokeStyle = "#2563eb"; ctx.lineWidth = 3; ctx.stroke();
  ctx.fillStyle = "#111827"; ctx.font = "18px Malgun Gothic, sans-serif"; ctx.fillText("측정 지표 프로필", cx, 30);
}

function drawProblems(canvas, series, segmentRows) {
  drawLine(canvas, series.frameTimes, series.rmsDb, "측정 후보 구간");
  const ctx = canvas.getContext("2d"), w = canvas.width, h = canvas.height, pad = { l: 50, r: 20, t: 25, b: 35 };
  if (!series.frameTimes?.length) return;
  const minX = Math.min(...series.frameTimes), maxX = Math.max(...series.frameTimes);
  const problems = segmentRows.filter(r => r.코칭신호 !== "양호").sort((a, b) => b.확인순위점수 - a.확인순위점수).slice(0, 15);
  ctx.strokeStyle = "#dc2626"; ctx.fillStyle = "#dc2626"; ctx.font = "12px Malgun Gothic, sans-serif"; ctx.textAlign = "center";
  for (const p of problems) {
    const x = pad.l + (p.시작초 - minX) / Math.max(maxX - minX, 1e-9) * (w - pad.l - pad.r);
    ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, h - pad.b); ctx.stroke(); ctx.fillText(String(p.구간), x, pad.t + 12);
  }
}

function downloadText(filename, text, type = "text/plain") {
  const blob = new Blob([text], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = filename; a.click();
  URL.revokeObjectURL(url);
}

function composedReport() {
  if (!currentResult) return "";
  const ratings = HUMAN_REVIEW_FIELDS
    .map(([id, title]) => ({ title, value: $(id)?.value || "" }))
    .filter(item => item.value);
  const note = ($("humanReviewNote")?.value || "").trim();
  if (!ratings.length && !note) return currentResult.report;

  const lines = ratings.map(item => `- ${item.title}: ${item.value}/5`);
  if (note) lines.push(`- 청취 메모: ${note.replace(/\n+/g, " / ")}`);
  return `${currentResult.report}\n\n## 직접 청취 확인 — 자동점수 미반영\n${lines.join("\n")}\n\n※ 이 항목은 사람이 직접 들은 평가이며 자동 분석 점수와 분리해 기록합니다.`;
}

function refreshReport() {
  if ($("reportBox")) $("reportBox").textContent = composedReport();
}

function acceptResultVersion(r) {
  if (r?.reproducibility?.applicationVersion === APP_VERSION) return true;
  $("analyzeBtn").disabled = false; $("cancelBtn").disabled = true;
  setProgress(0, "분석 파일의 버전이 화면과 다릅니다.");
  alert("분석 파일과 화면의 버전이 다릅니다. 새 배포 폴더의 파일을 모두 업로드한 뒤 페이지를 새로고침하세요.");
  return false;
}
function renderListeningCandidates(rows) {
  $("listeningTable").innerHTML = rows.length ? `<div class="listeningList">${rows.map((row, i) =>
    `<div class="listeningItem"><button type="button" data-listen="${i}">${escapeHtml(row.시작)}–${escapeHtml(row.끝)} 재생</button><div><strong>${escapeHtml(row.항목)}</strong><p>${escapeHtml(row.근거)}</p><p class="hint">${escapeHtml(row.확인할점)}</p></div></div>`).join("")}</div>`
    : "<p class=hint>현재 기준에서 직접 청취 후보가 선별되지 않았습니다.</p>";
}
function render(r) {
  $("resultSection").classList.remove("hidden");
  const s = r.scores;
  renderListeningCandidates(r.listeningCandidates || []);
  [["scoreOverall", s.overall], ["scoreStability", s.stability], ["scoreComfort", s.comfort], ["scoreDelivery", s.delivery], ["scoreCoaching", s.coaching], ["scoreFatigue", s.fatigue]].forEach(([id, v]) => $(id).textContent = Number.isFinite(v) ? v : "평가 제외");
  $("labelOverall").textContent = label(s.overall);
  $("labelStability").textContent = label(s.stability);
  $("labelComfort").textContent = label(s.comfort);
  $("labelDelivery").textContent = label(s.delivery);
  $("labelCoaching").textContent = label(s.coaching);

  drawRadar($("radarCanvas"), s);
  const strengths = r.cards.filter(c => !c.needsTraining && !c.diagnostic).map(c => c.strength);
  const weaknesses = r.cards.filter(c => c.needsTraining).map(c => c.weakness);
  $("strengthList").innerHTML = (strengths.length ? strengths : ["현재 기준 안에 들어온 측정 신호가 자동 선별되지 않았습니다."]).map(x => `<li>${escapeHtml(x)}</li>`).join("");
  $("weakList").innerHTML = (weaknesses.length ? weaknesses : ["현재 기준에서 우선 확인할 측정 신호는 적습니다."]).map(x => `<li>${escapeHtml(x)}</li>`).join("");

  $("priorityTable").innerHTML = rowsToTable(r.priority, 20);
  const m = r.metrics;
  const meta = r.reproducibility || {};
  $("reproTable").innerHTML = rowsToTable([
    { 항목: "프로그램 버전", 값: meta.applicationVersion || "-", 설명: "현재 화면과 분석 파일의 버전 확인" },
    { 항목: "평가기준 버전", 값: meta.rubricVersion || "-", 설명: "점수 기준이 같은지 확인" },
    { 항목: "점수 공식 버전", 값: meta.scoringVersion || "-", 설명: "계산 공식이 같은지 확인" },
    { 항목: "분석 모드", 값: meta.mode || "-", 설명: "초안정/균형/정밀 중 같은 모드인지 확인" },
    { 항목: "파일 ID", 값: meta.fileHashShort || "-", 설명: "원본 음성 파일이 같은지 확인" },
    { 항목: "음성 ID", 값: meta.audioHashShort || "-", 설명: meta.audioIdKind || "지문 종류 확인" },
    { 항목: "전사문 ID", 값: meta.transcriptHashShort || "-", 설명: "수동 전사문이 같은지 확인" },
    { 항목: "분석 입력 샘플레이트", 값: meta.decodeSampleRate ? `${meta.decodeSampleRate} Hz` : "-", 설명: "분석 해상도 확인" },
    { 항목: "사람 청취평가 검증", 값: meta.listenerValidationStatus || "미검증", 설명: "점수는 실제 청중 선호도와의 일치율이 아님" }
  ], 20);

  $("metricTable").innerHTML = rowsToTable([
    { 지표: "분석 모드", 결과: m.profileName, 해석: "파일 길이와 선택 모드에 따른 분석 방식" },
    { 지표: "피치 분석", 결과: m.pitchSkipped ? "평가 제외" : `${m.pitchAnalysisType} (보정 후 ${m.pitchValidCount}/${m.pitchSampleCount} 유효)`, 해석: m.pitchSkipped ? "초안정 장시간 파일 등에서는 안정성을 위해 제외" : `검출 ${Number.isFinite(m.pitchRawValidCount) ? m.pitchRawValidCount : m.pitchValidCount}개 · 품질/이상치 제외 ${Number.isFinite(m.pitchRejectedCount) ? m.pitchRejectedCount : 0}개 · 평균 표본 간격 ${Number.isFinite(m.pitchSampleIntervalSec) ? m.pitchSampleIntervalSec.toFixed(2) : "-"}초` },
    { 지표: "지속 발화구간 피치", 결과: s.sub.segmentPitchUsable ? "평가 포함" : "평가 제외", 해석: `적격 ${s.sub.pitchSegmentEligibleCount}개 중 ${s.sub.pitchSegmentEvaluatedCount}개 평가 · 미평가 ${Math.max(0, s.sub.pitchSegmentEligibleCount - s.sub.pitchSegmentEvaluatedCount)}개 · 적용률 ${s.sub.pitchSegmentCoveragePercent.toFixed(1)}%` },
    { 지표: "분석 조건 적합도", 결과: `${s.confidence}점`, 해석: "길이·음량·전사문·처리 조건이 분석에 적합한 정도이며 정확도가 아님" },
    { 지표: "지표 산출률(가중)", 결과: `${s.evaluationCompleteness}점`, 해석: "설정한 가중치와 유효 표본 비율의 합이며 정확도·타당도가 아님" },
    { 지표: "문장 끝 시각 추정", 결과: r.textMeta?.timestampQuality || "평가 불가", 해석: r.textMeta?.alignmentMethod || "음절 비례 추정" },
    { 지표: "문장 끝 음량 변화", 결과: "점수 미반영", 해석: "직접 청취 후보로만 제공하며 자동 훈련 과제에서 제외" },
    { 지표: "타임스탬프", 결과: `유효 ${r.textMeta?.timestampAnchorCount || 0}개 · 오류 ${r.textMeta?.invalidTimestampCount || 0}개`, 해석: `입력 밀도 ${r.textMeta?.timestampDensity || "산출 불가"} — 정렬 정확도가 아님` },
    { 지표: "길이", 결과: mmss(m.durationSec), 해석: "분석한 전체 길이" },
    { 지표: "실제 발화 시간 추정", 결과: mmss(m.speechTimeSec), 해석: "쉼 제외 발화 시간" },
    { 지표: "평균 음량", 결과: `${m.rmsDbfs.toFixed(1)} dBFS`, 해석: "낮으면 어미·조사·받침이 묻힐 수 있음" },
    { 지표: "최대 음량", 결과: `${m.peakDbfs.toFixed(1)} dBFS`, 해석: "0에 가까우면 찢어질 수 있음" },
    { 지표: "쉼 비율", 결과: `${m.pauseRatioPercent.toFixed(1)}%`, 해석: "의미 처리 공간" },
    { 지표: "평균 쉼", 결과: `${m.avgPauseSec.toFixed(2)}초`, 해석: "호흡 평균" },
    { 지표: "한국어 어절 속도", 결과: m.eojeolPerMinute === null ? "원고 없음" : `${m.eojeolPerMinute.toFixed(1)}개/분`, 해석: "전체 시간 기준" },
    { 지표: "발화시간 기준 어절 속도", 결과: m.eojeolPerSpeechMinute === null ? "원고 없음" : `${m.eojeolPerSpeechMinute.toFixed(1)}개/분`, 해석: "쉼 제외 기준" }
  ], 50);

  drawLine($("loudnessCanvas"), r.series.frameTimes, r.series.rmsDb, "음량 변화");
  drawLine($("pitchCanvas"), r.series.pitchTimes, r.series.f0, "보정 피치 변화 근사");
  drawProblems($("problemCanvas"), r.series, r.segmentRows);

  const limit = r.tableLimit || 250;
  $("segmentTable").innerHTML = rowsToTable(r.segmentRows, limit);
  $("pauseTable").innerHTML = rowsToTable(r.pauseRows, limit);
  $("sentenceTab").innerHTML = rowsToTable(r.sentenceRows, limit);
  $("sectionTab").innerHTML = rowsToTable(r.sectionRows, 200);
  $("fillerTab").innerHTML = rowsToTable(r.fillerRows, 50);
  refreshReport();
}

$("audioFile").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  cancelAnalysis();
  currentResult = null;
  $("resultSection").classList.add("hidden");
  for (const [id] of HUMAN_REVIEW_FIELDS) $(id).value = "";
  $("humanReviewNote").value = "";
  $("reportBox").textContent = "";
  $("listeningStatus").textContent = "";
  listeningStopTime = null;

  setProgress(1, "음성 파일 정보를 확인하는 중입니다...");
  $("codecStatus").textContent = "오디오 형식을 확인하는 중입니다...";

  try {
    currentFileName = file.name;
    currentFileSize = file.size;
    currentFileHash = await lightweightFileFingerprint(file);

    // 이전 파일 상태 초기화
    currentM4AFile = null;
    currentAudioArray = null;
    currentSampleRate = null;
    currentAudioHash = null;
    currentDecodeMethod = null;
    currentDecodeSampleRate = null;

    if (currentAudioUrl) {
      URL.revokeObjectURL(currentAudioUrl);
      currentAudioUrl = null;
    }

    if (isM4AFamily(file)) {
      // 핵심 변경: M4A는 여기서 디코딩하지 않는다.
      currentM4AFile = file;
      currentAudioUrl = URL.createObjectURL(file);
      $("audioPlayer").src = currentAudioUrl;

      $("fileInfo").textContent =
        `M4A 준비 완료 · 파일 크기 ${(file.size / 1024 / 1024).toFixed(1)}MB · 파일 ID ${currentFileHash.slice(0, 12)}`;

      $("codecStatus").textContent =
        "M4A는 아직 디코딩하지 않았습니다. 분석하기를 누르면 별도 Worker에서 순차 분석합니다.";

      setProgress(0, "M4A 파일 준비 완료");
      return;
    }

    // WAV/MP3 등은 기존 브라우저 디코딩 경로 사용
    const durationHint = await getMediaDuration(file);
    const decoded = await decodeFile(file, durationHint);

    currentAudioArray = decoded.audio;
    currentSampleRate = decoded.sampleRate;
    currentDecodeMethod = decoded.decodeMethod;
    currentDecodeSampleRate = decoded.conversionSampleRate || decoded.sampleRate;
    currentAudioHash = await audioFingerprint(decoded.audio, decoded.sampleRate);

    currentAudioUrl = decoded.url;
    $("audioPlayer").src = decoded.url;

    const dur = decoded.audio.length / decoded.sampleRate;
    $("fileInfo").textContent =
      `파일 로드 완료: ${mmss(dur)} · 브라우저 직접 디코딩 · 파일 ID ${currentFileHash.slice(0, 12)} · 음성 ID ${currentAudioHash.slice(0, 12)}`;
    $("codecStatus").textContent = "오디오 준비 완료. 이제 분석하기 버튼을 누르세요.";
    setProgress(0, "파일 로드 완료");

  } catch (err) {
    console.error(err);
    const detail = err && err.message ? err.message : String(err);
    alert("오디오 파일 준비 중 오류가 발생했습니다.\n\n" + detail);
    $("codecStatus").textContent = "파일 준비 실패";
    setProgress(0, "파일 준비 실패");
  }
});

$("analyzeBtn").addEventListener("click", runAnalysis);
$("cancelBtn").addEventListener("click", cancelAnalysis);
$("clearBtn").addEventListener("click", () => location.reload());

$("downloadReportBtn").addEventListener("click", () => {
  if (currentResult) downloadText("voice_analysis_report.md", composedReport(), "text/markdown");
});
for (const [id] of HUMAN_REVIEW_FIELDS) {
  $(id).addEventListener("change", refreshReport);
}
$("humanReviewNote").addEventListener("input", refreshReport);
document.querySelectorAll(".tabBtn").forEach(btn => btn.addEventListener("click", () => {
  document.querySelectorAll(".tabBtn").forEach(b => b.classList.remove("active"));
  document.querySelectorAll(".tabPanel").forEach(p => p.classList.add("hidden"));
  btn.classList.add("active");
  $(btn.dataset.tab).classList.remove("hidden");
}));

let listeningStopTime = null;
$("listeningTable").addEventListener("click", async event => {
  const button = event.target.closest("button[data-listen]");
  if (!button || !currentResult) return;
  const row = currentResult.listeningCandidates?.[Number(button.dataset.listen)];
  const player = $("audioPlayer");
  if (!row || !player.src) return;
  listeningStopTime = row.끝초;
  player.currentTime = row.시작초;
  $("listeningStatus").textContent = `${row.항목}: ${row.시작}–${row.끝} 재생 중`;
  try { await player.play(); } catch (_) {
    listeningStopTime = null;
    $("listeningStatus").textContent = "상단 오디오 플레이어에서 재생 버튼을 누르세요.";
  }
});
$("audioPlayer").addEventListener("timeupdate", () => {
  if (listeningStopTime !== null && $("audioPlayer").currentTime >= listeningStopTime) {
    $("audioPlayer").pause(); listeningStopTime = null;
    $("listeningStatus").textContent = "후보 구간 재생이 끝났습니다.";
  }
});
$("audioPlayer").addEventListener("pause", () => { listeningStopTime = null; });
