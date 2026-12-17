"use strict";

const MEDIABUNNY_ESM_URL = "https://cdn.jsdelivr.net/npm/mediabunny@1.50.8/+esm";
const APPLICATION_VERSION = "v9.8-evidence-aware";
const RUBRIC_VERSION = "voice-rubric-v1.8-evidence-aware";
const SCORING_VERSION = "score-formula-v1.8-measured-only";
const THRESHOLD_VERSION = "thresholds-v1.2-alignment-candidates";
const OUTPUT_ROUNDING_VERSION = "rounding-v1.0";

let cancelled = false;

let currentStage = "worker-init";

function safeFatal(error, stage) {
  try {
    self.postMessage({
      type: "fatal",
      stage: stage || currentStage || "unknown",
      error: String(error && error.message ? error.message : error || "알 수 없는 오류"),
      stack: error && error.stack ? String(error.stack).slice(0, 3000) : ""
    });
  } catch (_) {}
}

self.addEventListener("unhandledrejection", (event) => {
  safeFatal(event.reason, currentStage);
  try { event.preventDefault(); } catch (_) {}
});

self.addEventListener("error", (event) => {
  safeFatal(
    event && event.error ? event.error : (event && event.message ? event.message : "Worker runtime error"),
    currentStage
  );
});

self.postMessage({ type: "worker-ready", version: APPLICATION_VERSION });


self.onmessage = async (event) => {
  const msg = event.data || {};
  if (msg.type === "cancel") {
    cancelled = true;
    return;
  }
  if (msg.type !== "analyze") return;

  cancelled = false;
  try {
    const result = await analyzeM4AStream(
      msg.file,
      msg.transcript || "",
      msg.mode || "safe",
      msg.inputMeta || {}
    );
    if (!cancelled) self.postMessage({ type: "done", result });
  } catch (err) {
    self.postMessage({
      type: "error",
      error: `[${currentStage}] ${String(err && err.message ? err.message : err)}`
    });
  }
};

function progress(percent, text) {
  self.postMessage({
    type: "progress",
    percent: Math.max(0, Math.min(100, percent)),
    text
  });
}
function checkCancel() {
  if (cancelled) throw new Error("분석이 취소되었습니다.");
}
function sleep(ms = 0) {
  return new Promise(resolve => setTimeout(resolve, ms));
}
function clamp(v, lo = 0, hi = 100) {
  if (!Number.isFinite(v)) return 0;
  return Math.max(lo, Math.min(hi, v));
}
function mean(arr) {
  if (!arr || !arr.length) return NaN;
  let s = 0;
  for (const x of arr) s += x;
  return s / arr.length;
}
function median(arr) {
  const s = Array.from(arr || []).filter(Number.isFinite).sort((a,b)=>a-b);
  if (!s.length) return NaN;
  const m = Math.floor(s.length/2);
  return s.length % 2 ? s[m] : (s[m-1]+s[m])/2;
}
function percentile(arr, p) {
  const s = Array.from(arr || []).filter(Number.isFinite).sort((a,b)=>a-b);
  if (!s.length) return NaN;
  const i = (s.length-1)*p;
  const lo = Math.floor(i), hi = Math.ceil(i);
  if (lo === hi) return s[lo];
  return s[lo] + (s[hi]-s[lo])*(i-lo);
}
function db(x) {
  return 20*Math.log10(Math.max(x,1e-10));
}
function mmss(sec) {
  if (!Number.isFinite(sec)) return "-";
  const m = Math.floor(sec/60), s = Math.floor(sec%60);
  return String(m).padStart(2,"0")+":"+String(s).padStart(2,"0");
}
function scoreRange(v, idealLow, idealHigh, hardLow, hardHigh) {
  if (!Number.isFinite(v)) return 0;
  if (v >= idealLow && v <= idealHigh) return 100;
  if (v < idealLow) {
    if (v <= hardLow) return 0;
    return clamp((v-hardLow)/(idealLow-hardLow)*100);
  }
  if (v >= hardHigh) return 0;
  return clamp((hardHigh-v)/(hardHigh-idealHigh)*100);
}
function scoreLower(v, good, bad) {
  if (!Number.isFinite(v)) return 0;
  if (v <= good) return 100;
  if (v >= bad) return 0;
  return clamp((bad-v)/(bad-good)*100);
}
function countKoreanEojeol(text) {
  const m = text.match(/[가-힣]+/g);
  return m ? m.length : 0;
}
function countKoreanSyllables(text) {
  const m = text.match(/[가-힣]/g);
  return m ? m.length : 0;
}
function profileFor(mode, durationSec) {
  if (mode === "precise") {
    return { name: "정밀 모드", rmsMaxFrames: 12000, pitchMaxFrames: 1000, tableLimit: 500 };
  }
  if (mode === "balanced") {
    return { name: "균형 모드", rmsMaxFrames: 9000, pitchMaxFrames: durationSec > 3600 ? 350 : 500, tableLimit: 350 };
  }
  return { name: "초안정 모드", rmsMaxFrames: 6000, pitchMaxFrames: durationSec > 300 ? 0 : 250, tableLimit: 250 };
}
function chooseTargetSR(durationSec, mode) {
  if (mode === "precise") return durationSec > 600 ? 16000 : 22050;
  if (mode === "balanced") return durationSec > 600 ? 11025 : 16000;
  return durationSec > 600 ? 8000 : 11025;
}
function audioSampleToMono(sample) {
  const channels = sample.numberOfChannels;
  const frames = sample.numberOfFrames;
  if (!channels || !frames) return new Float32Array(0);

  const mono = new Float32Array(frames);

  // Worker-safe path:
  // AudioSample -> f32-planar raw PCM, no AudioBuffer/Web Audio dependency.
  for (let ch = 0; ch < channels; ch++) {
    const options = { planeIndex: ch, format: "f32-planar" };
    const bytesNeeded = sample.allocationSize(options);
    const plane = new Float32Array(bytesNeeded / 4);
    sample.copyTo(plane, options);

    const n = Math.min(frames, plane.length);
    for (let i = 0; i < n; i++) {
      mono[i] += plane[i] / channels;
    }
  }
  return mono;
}
function resampleLinear(input, inRate, outRate) {
  if (inRate === outRate) return input;
  if (!input.length) return new Float32Array(0);
  const ratio = inRate/outRate;
  const outLen = Math.max(1, Math.floor(input.length/ratio));
  const out = new Float32Array(outLen);
  for (let i=0; i<outLen; i++) {
    const x = i*ratio;
    const x0 = Math.floor(x), x1 = Math.min(input.length-1, x0+1), t=x-x0;
    out[i] = input[x0]*(1-t)+input[x1]*t;
  }
  return out;
}
function concatFloat32(a,b) {
  if (!a || !a.length) return b.slice();
  if (!b || !b.length) return a.slice();
  const out = new Float32Array(a.length+b.length);
  out.set(a,0); out.set(b,a.length);
  return out;
}
function estimatePitchFrame(frame, sr) {
  const centered=new Float32Array(frame.length);
  const frameMean=mean(frame);
  let energy=0;
  for (let i=0;i<frame.length;i++) {
    const window=.5-.5*Math.cos(2*Math.PI*i/Math.max(frame.length-1,1));
    const v=(frame[i]-frameMean)*window;
    centered[i]=v;
    energy+=v*v;
  }
  if (energy/frame.length<1e-5) return {hz:NaN,quality:0};

  const minLag=Math.floor(sr/360),maxLag=Math.floor(sr/75);
  const correlations=new Float32Array(maxLag+2);
  let bestLag=0,best=0;
  for (let lag=minLag;lag<=maxLag;lag++) {
    let c=0,a=0,b=0;
    for (let i=0;i<centered.length-lag;i+=3) {
      const x=centered[i],y=centered[i+lag];
      c+=x*y;a+=x*x;b+=y*y;
    }
    const corr=c/Math.sqrt(Math.max(a*b,1e-12));
    correlations[lag]=corr;
    if (corr>best){best=corr;bestLag=lag;}
  }
  if (best<.48||!bestLag) return {hz:NaN,quality:Math.max(0,best)};

  const nearBest=Math.max(.48,best*.92);
  let chosenLag=bestLag;
  for (let lag=minLag+1;lag<maxLag;lag++) {
    if (correlations[lag]>=nearBest&&correlations[lag]>=correlations[lag-1]&&correlations[lag]>=correlations[lag+1]) {
      chosenLag=lag;
      break;
    }
  }
  const y0=correlations[Math.max(minLag,chosenLag-1)];
  const y1=correlations[chosenLag];
  const y2=correlations[Math.min(maxLag,chosenLag+1)];
  const denom=y0-2*y1+y2;
  const delta=Math.abs(denom)>1e-9?clamp(.5*(y0-y2)/denom,-.5,.5):0;
  return {hz:sr/(chosenLag+delta),quality:y1};
}
function decimatePair(x,y,maxN) {
  if (!x || !y || x.length<=maxN) return {x,y};
  const ox=[],oy=[],step=x.length/maxN;
  for (let i=0;i<maxN;i++) {
    const idx=Math.floor(i*step);
    ox.push(x[idx]); oy.push(y[idx]);
  }
  return {x:ox,y:oy};
}
function pitchStats(f0,qualities=[]) {
  const cleanedF0=new Array(f0.length).fill(NaN);
  const rawValidCount=f0.filter(Number.isFinite).length;
  const candidates=[];
  for (let i=0;i<f0.length;i++) {
    const quality=Number.isFinite(qualities[i])?qualities[i]:1;
    if (Number.isFinite(f0[i])&&f0[i]>=70&&f0[i]<=380&&quality>=.48) candidates.push({index:i,value:f0[i],quality});
  }
  if (candidates.length<5) return {medianF0:NaN,f0Std:NaN,f0Range:NaN,jitter:NaN,voicedRatio:0,validCount:0,rawValidCount,rejectedCount:rawValidCount,sampleCount:f0.length,meanQuality:0,cleanedF0};

  const base=median(candidates.map(x=>x.value));
  for (const item of candidates) {
    const ratio=item.value/base;
    if (ratio>=1.82&&ratio<=2.18) item.value/=2;
    else if (ratio>=3.65&&ratio<=4.35) item.value/=4;
    else if (ratio>=.46&&ratio<=.55) item.value*=2;
    else if (ratio>=.23&&ratio<=.275) item.value*=4;
  }
  const foldedMedian=median(candidates.map(x=>x.value));
  const candidateSemis=candidates.map(x=>12*Math.log2(x.value/foldedMedian));
  const semiMedian=median(candidateSemis);
  const mad=median(candidateSemis.map(x=>Math.abs(x-semiMedian)));
  const robustLimit=Math.max(5.5,Math.min(9,3.5*1.4826*(Number.isFinite(mad)?mad:0)));
  const accepted=candidates.filter((_,i)=>Math.abs(candidateSemis[i]-semiMedian)<=robustLimit);
  for (const item of accepted) cleanedF0[item.index]=item.value;

  const valid=accepted.map(x=>x.value);
  if (valid.length<5) return {medianF0:NaN,f0Std:NaN,f0Range:NaN,jitter:NaN,voicedRatio:0,validCount:valid.length,rawValidCount,rejectedCount:rawValidCount-valid.length,sampleCount:f0.length,meanQuality:0,cleanedF0};
  const med=median(valid);
  const semis=valid.map(v=>12*Math.log2(v/med));
  const f0Std=Math.sqrt(mean(semis.map(x=>x*x)));
  const f0Range=percentile(semis,.95)-percentile(semis,.05);
  const diffs=[];
  for (let i=1;i<valid.length;i++) diffs.push(Math.abs(valid[i]-valid[i-1]));
  return {medianF0:med,f0Std,f0Range,jitter:median(diffs)/med*100,voicedRatio:valid.length/(f0.length||1)*100,validCount:valid.length,rawValidCount,rejectedCount:Math.max(0,rawValidCount-valid.length),sampleCount:f0.length,meanQuality:mean(accepted.map(x=>x.quality)),cleanedF0};
}

async function analyzeM4AStream(file, transcript, mode, inputMeta) {
  currentStage = "analysis-start";
  progress(1, "M4A 분석 Worker 시작...");
  checkCancel();

  currentStage = "mediabunny-import";
  const {
    Input,
    ALL_FORMATS,
    BlobSource,
    AudioSampleSink
  } = await import(MEDIABUNNY_ESM_URL);

  currentStage = "container-check";
  progress(3, "M4A 컨테이너 확인 중...");
  const input = new Input({
    formats: ALL_FORMATS,
    source: new BlobSource(file, { useStreamReader: false })
  });

  try {
    if (!(await input.canRead())) throw new Error("M4A/MP4 컨테이너를 읽을 수 없습니다.");
    const track = await input.getPrimaryAudioTrack();
    if (!track) throw new Error("오디오 트랙을 찾지 못했습니다.");
    if (!(await track.canDecode())) {
      const cp = await track.getCodecParameterString();
      throw new Error(`현재 브라우저가 이 M4A 코덱을 디코딩하지 못합니다: ${cp || "알 수 없음"}`);
    }

    let durationSec = await track.getDurationFromMetadata();
    if (!Number.isFinite(durationSec) || durationSec <= 0) durationSec = await track.computeDuration();

    const codec = (await track.getCodecParameterString()) || (await track.getCodec()) || "";
    const targetSR = chooseTargetSR(durationSec, mode);
    const profile = profileFor(mode, durationSec);
    const frameSize = Math.min(2048, Math.max(512, 2 ** Math.floor(Math.log2(targetSR/10))));
    const estFrames = Math.max(1, Math.floor(durationSec*targetSR/512));
    const frameStepFactor = Math.max(1, Math.ceil(estFrames/profile.rmsMaxFrames));
    const hop = 512*frameStepFactor;

    progress(5, `순차 디코딩 준비 · ${codec || "audio"} · ${targetSR}Hz`);

    let carry = new Float32Array(0);
    let carryStartSample = 0;
    let nextFrameStartSample = 0;

    const rmsDb=[], frameTimes=[], speechCandidate=[];
    const pitchTimes=[], f0=[], pitchQualities=[];

    let sampleCount=0, sumSq=0, peak=0, clip=0;
    let spectralCount=0, zc=0, diff=0, abs=0, lastSpecSample=0;
    const spectralLimit=Math.floor(targetSR*60);

    const pitchMax=profile.pitchMaxFrames;
    const approxRmsFrames=Math.max(1,Math.floor(durationSec*targetSR/hop));
    const pitchEvery=pitchMax>0 ? Math.max(1,Math.ceil(approxRmsFrames/pitchMax)) : Infinity;
    let rmsFrameIndex=0;

    currentStage = "audio-decode";
    const sink = new AudioSampleSink(track);
    let lastYield=performance.now();

    for await (const sample of sink.samples()) {
      checkCancel();

      try {
        const mono=audioSampleToMono(sample);
        const chunk=resampleLinear(mono,sample.sampleRate,targetSR);

        for (let i=0;i<chunk.length;i++) {
          const v=chunk[i], av=Math.abs(v);
          sumSq += v*v;
          if (av>peak) peak=av;
          if (av>0.99) clip++;
          sampleCount++;

          if (spectralCount<spectralLimit) {
            if (spectralCount>0) {
              if ((lastSpecSample<0&&v>=0)||(lastSpecSample>=0&&v<0)) zc++;
              diff += Math.abs(v-lastSpecSample);
            }
            abs += av;
            lastSpecSample=v;
            spectralCount++;
          }
        }

        const chunkStartSample=sampleCount-chunk.length;
        const combinedStartSample=carry.length?carryStartSample:chunkStartSample;
        const combined=concatFloat32(carry,chunk);
        while (nextFrameStartSample+frameSize<=sampleCount) {
          const pos=nextFrameStartSample-combinedStartSample;
          if (pos<0||pos+frameSize>combined.length) break;
          let e=0;
          for (let i=pos;i<pos+frameSize;i++) e += combined[i]*combined[i];
          const r=Math.sqrt(e/frameSize);
          rmsDb.push(db(r));
          const t=nextFrameStartSample/targetSR;
          frameTimes.push(t);

          if (pitchMax>0 && f0.length<pitchMax && rmsFrameIndex%pitchEvery===0) {
            const pf=combined.slice(pos,pos+frameSize);
            const estimate=estimatePitchFrame(pf,targetSR);
            f0.push(estimate.hz);
            pitchQualities.push(estimate.quality);
            pitchTimes.push(t);
          }
          rmsFrameIndex++;
          nextFrameStartSample += hop;
        }

        const keepStartSample=Math.min(Math.max(nextFrameStartSample,combinedStartSample),sampleCount);
        carry=combined.slice(Math.max(0,keepStartSample-combinedStartSample));
        carryStartSample=keepStartSample;

        if (Number.isFinite(durationSec)&&durationSec>0) {
          const doneSec=sample.timestamp+sample.duration;
          const pct=Math.max(0,Math.min(100,Math.round(doneSec/durationSec*100)));
          progress(5+Math.round(pct*.55),`M4A 순차 디코딩/특징 추출 중... ${pct}%`);
        }
      } finally {
        // Mediabunny docs recommend releasing decoded samples promptly
        // to avoid high memory usage and decoder stalls.
        try { sample.close(); } catch (_) {}
      }

      if (performance.now()-lastYield>35) {
        await sleep(0);
        lastYield=performance.now();
      }
    }

    checkCancel();
    currentStage = "audio-statistics";
    progress(62,"음량·쉼 통계 계산 중...");

    if (!rmsDb.length || sampleCount<=0) throw new Error("디코딩된 오디오 데이터가 없습니다.");

    const threshold=Math.max(-45,median(rmsDb)-12);
    const speechMask=rmsDb.map(v=>v>threshold);
    const pauseMask=speechMask.map(v=>!v);
    const frameDur=hop/targetSR;

    const pauseSegments=[];
    let pStart=null;
    for (let i=0;i<pauseMask.length;i++) {
      if (pauseMask[i]&&pStart===null) pStart=i;
      if ((!pauseMask[i]||i===pauseMask.length-1)&&pStart!==null) {
        const endI=pauseMask[i]?i:i-1;
        const st=frameTimes[pStart], et=frameTimes[endI]+frameDur, dur=et-st;
        if (dur>=.25) pauseSegments.push({start:st,end:et,duration:dur});
        pStart=null;
      }
    }

    const pauseRatio=mean(pauseMask.map(v=>v?1:0))*100;
    const pauseLens=pauseSegments.map(p=>p.duration);
    const avgPause=pauseLens.length?mean(pauseLens):0;
    const maxPause=pauseLens.length?Math.max(...pauseLens):0;
    const pausePerMin=pauseSegments.length/Math.max(durationSec/60,1e-9);
    const speechRatio=100-pauseRatio;
    const speechTimeSec=durationSec*speechRatio/100;
    const speechDb=rmsDb.filter((_,i)=>speechMask[i]);
    const dynamicRange=speechDb.length?percentile(speechDb,.95)-percentile(speechDb,.10):NaN;

    const pstats=pitchStats(f0,pitchQualities);
    f0.splice(0,f0.length,...pstats.cleanedF0);

    const brightnessHz=(diff/Math.max(abs,1e-9))*1800+900;
    const zcrPercent=zc/Math.max(spectralCount,1)*100;

    const text=await parseTranscript(transcript,durationSec,profile.tableLimit);
    const clean=text.meta.sentences>0;
    let koreanEojeol=null,koreanSyllables=null,eojeolPerMinute=null,syllablesPerMinute=null,eojeolSpeech=null,syllSpeech=null;
    if (clean) {
      koreanEojeol=text.meta.koreanEojeolCount;
      koreanSyllables=text.meta.koreanSyllableCount;
      eojeolPerMinute=koreanEojeol/Math.max(durationSec/60,1e-9);
      syllablesPerMinute=koreanSyllables/Math.max(durationSec/60,1e-9);
      eojeolSpeech=koreanEojeol/Math.max(speechTimeSec/60,1e-9);
      syllSpeech=koreanSyllables/Math.max(speechTimeSec/60,1e-9);
    }

    const pitchUsable=pitchMax>0&&pstats.validCount>=5;
    const pitchSampleIntervalSec=pstats.sampleCount>1?durationSec/(pstats.sampleCount-1):null;
    const metrics={
      durationSec,speechTimeSec,profileName:profile.name,
      rmsDbfs:db(Math.sqrt(sumSq/sampleCount)),
      peakDbfs:db(peak),
      clippingPercent:clip/sampleCount*100,
      dynamicRangeDb:dynamicRange,
      pauseRatioPercent:pauseRatio,
      avgPauseSec:avgPause,
      maxPauseSec:maxPause,
      pauseCountPerMinute:pausePerMin,
      speechRatioPercent:speechRatio,
      medianF0Hz:pstats.medianF0,
      f0StdSemitones:pstats.f0Std,
      f0RangeSemitones:pstats.f0Range,
      jitterProxyPercent:pstats.jitter,
      voicedRatioPercent:pstats.voicedRatio,
      pitchSkipped:!pitchUsable,
      pitchAnalysisType:pitchUsable?"전체 구간 균등 표본 · 품질/옥타브/이상치 보정":"평가 제외",
      pitchSampleCount:pstats.sampleCount,
      pitchValidCount:pstats.validCount,
      pitchRawValidCount:pstats.rawValidCount,
      pitchRejectedCount:pstats.rejectedCount,
      pitchMeanQuality:pstats.meanQuality,
      pitchSampleIntervalSec,
      analysisSampleRate:targetSR,
      brightnessHz,zcrPercent,
      koreanEojeolCount:koreanEojeol,
      koreanSyllableCount:koreanSyllables,
      eojeolPerMinute,
      syllablesPerMinute,
      eojeolPerSpeechMinute:eojeolSpeech,
      syllablesPerSpeechMinute:syllSpeech
    };

    currentStage = "speech-segments";
    progress(68,"발화 구간 분석 중...");
    const seriesFull={frameTimes,rmsDb,speechMask,pitchTimes,f0};
    const segmentRows=await speechSegments(seriesFull);

    currentStage = "transcript-analysis";
    progress(75,"수동 전사문 분석 중...");
    currentStage = "sentence-end-estimation";
    progress(80,"문장 끝 매칭 가능성 확인 중...");
    const sentenceEndMeta=analyzeSentenceEndDrops(seriesFull,text.sentenceRows,text.meta);

    currentStage = "scoring-report";
    progress(84,"점수와 피드백 계산 중...");
    const scores=computeScores(metrics,segmentRows,text.meta,sentenceEndMeta);
    const cards=buildFeedback(metrics,scores,segmentRows,text.meta,sentenceEndMeta);
    const priority=cards
      .filter(c=>c.needsTraining)
      .sort((a,b)=>a.score-b.score)
      .slice(0,5)
      .map((c,i)=>({
        우선순위:i+1,항목:c.title,점수:c.score,핵심문제:c.weakness,훈련:c.training
      }));
    const pauseRows=pauseSegments.map((p,i)=>({
      쉼:i+1,시작:mmss(p.start),끝:mmss(p.end),"길이(초)":+p.duration.toFixed(2),
      코칭신호:p.duration>=3?"매우 긴 쉼":p.duration>=1.8?"긴 쉼":p.duration<=.35?"짧은 쉼":"양호"
    }));

    const dp1=decimatePair(frameTimes,rmsDb,2000);
    const dp2=decimatePair(pitchTimes,f0,1200);

    const audioHash=`stream:${targetSR}:${mode}:${(inputMeta.fileHash||"").slice(0,16)}:${Math.round(durationSec*1000)}`;
    const reproducibility={
      applicationVersion:APPLICATION_VERSION,
      audioIdKind:"순차 디코딩 조건 ID(PCM 지문 아님)",
      rubricVersion:RUBRIC_VERSION,
      scoringVersion:SCORING_VERSION,
      thresholdVersion:THRESHOLD_VERSION,
      roundingVersion:OUTPUT_ROUNDING_VERSION,
      mode,
      profileName:metrics.profileName,
      fileName:inputMeta.fileName||"",
      fileSize:inputMeta.fileSize||"",
      fileHash:inputMeta.fileHash||"",
      audioHash,
      transcriptHash:inputMeta.transcriptHash||"",
      fileHashShort:inputMeta.fileHash?inputMeta.fileHash.slice(0,16):"",
      audioHashShort:audioHash,
      transcriptHashShort:inputMeta.transcriptHash?inputMeta.transcriptHash.slice(0,16):"",
      browser:inputMeta.browser||"",
      browserShort:inputMeta.browser?inputMeta.browser.slice(0,120):"",
      timezone:inputMeta.timezone||"",
      decodeMethod:"m4a-stream-worker",
      decodeSampleRate:targetSR,
      analyzedAt:inputMeta.createdAt||"",
      listenerValidationStatus:"미검증 — 사람 청취평가와의 일치율을 뜻하지 않음",
      deterministicRule:"같은 입력·프로그램·평가기준·점수 공식·모드·샘플레이트·디코딩 환경에서 반복 결과를 비교하세요. ID 일치만으로 재현성이 검증되지는 않습니다."
    };

    const listeningCandidates=buildListeningCandidates(segmentRows,sentenceEndMeta,scores);
    const result={
      reproducibility,listeningCandidates,
      metrics,scores,cards,priority,segmentRows,pauseRows,
      sentenceRows:text.sentenceRows,
      sentenceEndRows:sentenceEndMeta.rows,
      sentenceEndMeta,
      sectionRows:text.sectionRows,
      fillerRows:text.fillerRows,
      textMeta:text.meta,
      series:{frameTimes:dp1.x,rmsDb:dp1.y,pitchTimes:dp2.x,f0:dp2.y},
      tableLimit:profile.tableLimit
    };
    result.report=makeReport(result);
    progress(100,"M4A 분석 완료");
    return result;

  } finally {
    try { if (typeof input.dispose==="function") input.dispose(); } catch (_) {}
  }
}

async function speechSegments(series) {
  const {frameTimes,rmsDb,speechMask,pitchTimes,f0}=series;
  const frameDur=frameTimes.length>1?frameTimes[1]-frameTimes[0]:.023;
  const raw=[];
  let st=null;
  for (let i=0;i<speechMask.length;i++) {
    if (speechMask[i]&&st===null) st=i;
    if ((!speechMask[i]||i===speechMask.length-1)&&st!==null) {
      const endI=speechMask[i]?i:i-1;
      raw.push({si:st,ei:endI,start:frameTimes[st],end:frameTimes[endI]+frameDur});
      st=null;
    }
  }
  const merged=[];
  for (const seg of raw) {
    if (!merged.length) merged.push({...seg});
    else {
      const prev=merged[merged.length-1];
      if (seg.start-prev.end<=.25){prev.ei=seg.ei;prev.end=seg.end;}
      else merged.push({...seg});
    }
  }
  const rows=[];
  for (let idx=0;idx<merged.length;idx++) {
    const seg=merged[idx],dur=seg.end-seg.start;
    if (dur<.5) continue;
    const vals=rmsDb.slice(seg.si,seg.ei+1);
    const first=vals.slice(0,Math.max(1,Math.floor(vals.length*.3)));
    const last=vals.slice(Math.max(0,vals.length-Math.max(1,Math.floor(vals.length*.25))));
    const endVol=mean(last)-mean(first);
    const pf=[];
    for (let i=0;i<pitchTimes.length;i++) {
      if (pitchTimes[i]>=seg.start&&pitchTimes[i]<=seg.end&&Number.isFinite(f0[i])) pf.push(f0[i]);
    }
    let medF=NaN,pitchVar=NaN;
    if (pf.length>=4) {
      const initialMedian=median(pf);
      const initialSemis=pf.map(v=>12*Math.log2(v/initialMedian));
      const semiMedian=median(initialSemis);
      const mad=median(initialSemis.map(x=>Math.abs(x-semiMedian)));
      const localLimit=Math.max(4.5,Math.min(8,3.5*1.4826*(Number.isFinite(mad)?mad:0)));
      const localValues=pf.filter((_,i)=>Math.abs(initialSemis[i]-semiMedian)<=localLimit);
      if (localValues.length>=4) {
        medF=median(localValues);
        const semis=localValues.map(v=>12*Math.log2(v/medF));
        pitchVar=Math.sqrt(mean(semis.map(x=>x*x)));
      }
    }
    const flags=[];
    if (dur>=18) flags.push("매우 긴 발화");
    else if (dur>=12) flags.push("긴 발화");
    if (endVol<=-5) flags.push("발화구간 끝 음량 하락");
    else if (endVol>=5) flags.push("발화구간 끝 힘 과다");
    if (Number.isFinite(pitchVar)&&pitchVar<.9) flags.push("단조로운 구간");
    else if (Number.isFinite(pitchVar)&&pitchVar>6) flags.push("억양 폭 큼 후보");
    let risk=0;
    if (dur>=18) risk+=25; else if (dur>=12) risk+=15;
    if (endVol<=-5) risk+=25;
    if (Number.isFinite(pitchVar)&&pitchVar<.9) risk+=18;
    if (Number.isFinite(pitchVar)&&pitchVar>6) risk+=12;
    rows.push({
      구간:rows.length+1,시작초:+seg.start.toFixed(2),끝초:+seg.end.toFixed(2),
      시작:mmss(seg.start),끝:mmss(seg.end),"길이(초)":+dur.toFixed(2),
      "평균음량(dB)":+mean(vals).toFixed(1),"끝음량변화(dB)":+endVol.toFixed(1),
      "중앙피치(Hz)":Number.isFinite(medF)?+medF.toFixed(1):null,
      "억양변화(st)":Number.isFinite(pitchVar)?+pitchVar.toFixed(1):null,
      확인순위점수:Math.min(risk,100),코칭신호:flags.length?flags.join(", "):"양호"
    });
    if (idx%500===0) await sleep(0);
  }
  return rows;
}

function timeToSec(line) {
  // Brackets may appear inline. Bare times are accepted only at the start,
  // so a Bible reference such as 요한복음 3:16 is not a time anchor.
  const m = line.match(/\[(\d{1,3}):(\d{2})(?::(\d{2}))?\]/)
    || line.match(/^\s*(\d{1,3}):(\d{2})(?::(\d{2}))?(?=\s|$)/);
  if (!m) return null;
  if (+m[2] >= 60 || (m[3] !== undefined && +m[3] >= 60)) return NaN;
  return m[3] !== undefined ? +m[1] * 3600 + +m[2] * 60 + +m[3] : +m[1] * 60 + +m[2];
}
function removeTime(s) {
  return s.replace(/\[\d{1,3}:\d{2}(?::\d{2})?\]/g, "")
    .replace(/^\s*\d{1,3}:\d{2}(?::\d{2})?(?=\s|$)/, "").trim();
}
function splitSentences(text) {
  return text.split(/(?<=[.!?。！？])\s+|(?<=다)\.\s*|(?<=요)\.\s*|(?<=죠)\.\s*/)
    .map(s => removeTime(s.trim().replace(/[.。]+$/, "")))
    .filter(s => s.length >= 2 && /[가-힣]/.test(s));
}
const fillerMatchers = [
  { name: "어/음/아", category: "명확한 습관어", rx: /(^|[^가-힣])(어+|음+|으음+|아+)(?=$|[^가-힣])/g },
  { name: "뭐냐면", category: "명확한 습관어", rx: /(^|[^가-힣])(뭐냐면)(?=$|[^가-힣])/g },
  { name: "그러니까", category: "명확한 습관어", rx: /(^|[^가-힣])(그러니까|그러니깐)(?=$|[^가-힣])/g },
  { name: "아무튼", category: "명확한 습관어", rx: /(^|[^가-힣])(아무튼|여하튼)(?=$|[^가-힣])/g },
  { name: "이제", category: "문맥 확인 필요 후보", rx: /(^|[^가-힣])(이제)(?=$|[^가-힣])/g },
  { name: "뭐", category: "문맥 확인 필요 후보", rx: /(^|[^가-힣])(뭐)(?=$|[^가-힣])/g },
  { name: "그/그런/그게", category: "문맥 확인 필요 후보", rx: /(^|[^가-힣])(그|그런|그게|그거)(?=$|[^가-힣])/g },
  { name: "좀/약간", category: "문맥 확인 필요 후보", rx: /(^|[^가-힣])(좀|약간)(?=$|[^가-힣])/g }
];
function countMatches(text, rx) {
  let count = 0;
  rx.lastIndex = 0;
  while (rx.exec(text) !== null) count++;
  return count;
}
async function parseTranscript(text, durationSec, tableLimit) {
  const sentenceRows = [], sectionRows = [], fillerRows = [];
  const lines = text.trim().split(/\r?\n/).map(s => s.trim()).filter(Boolean);
  let section = "미분류";
  for (let li = 0; li < lines.length; li++) {
    const heading = lines[li].match(/^(?:#{1,3}\s*|\[)([가-힣A-Za-z\s]{1,14})\]?\s*$/);
    if (heading) { section = heading[1].trim(); continue; }
    let line = lines[li];
    const inlineSection = line.match(/^\[([가-힣A-Za-z\s]{1,14})\]\s*(.+)$/);
    if (inlineSection) { section = inlineSection[1].trim(); line = inlineSection[2]; }
    // Every bracketed time on a single line starts its own anchor block.
    const blocks = line.split(/(?=\[\d{1,3}:\d{2}(?::\d{2})?\])/).filter(s => s.trim());
    for (const block of blocks) {
      const explicit = timeToSec(block);
      const sentences = splitSentences(block);
      for (let si = 0; si < sentences.length; si++) {
        const sent = sentences[si];
        sentenceRows.push({
          순서: sentenceRows.length + 1, 구간명: section, 라인번호: li,
          명시시각초: si === 0 ? explicit : null,
          문장: sent, 어절: countKoreanEojeol(sent), 음절: countKoreanSyllables(sent)
        });
      }
    }
    if (li % 300 === 0) { await sleep(0); checkCancel(); }
  }

  const anchors = [];
  let invalidTimestampCount = 0, previousTime = -Infinity;
  for (let i = 0; i < sentenceRows.length; i++) {
    const row = sentenceRows[i], t = row.명시시각초;
    if (t === null) continue;
    if (!Number.isFinite(t) || t < 0 || t >= durationSec || t <= previousTime) {
      invalidTimestampCount++;
      row.타임스탬프상태 = "잘못된 범위·순서·중복";
      continue;
    }
    previousTime = t;
    anchors.push({ i, t });
    row.타임스탬프상태 = "입력 시각";
  }
  const anchorIntervals = anchors.slice(1).map((a, i) => a.t - anchors[i].t);
  const averageAnchorIntervalSec = anchorIntervals.length ? mean(anchorIntervals) : null;
  const hasTimestamps = anchors.length >= 2 && invalidTimestampCount === 0;
  const timestampDensity = !hasTimestamps ? "산출 불가"
    : averageAnchorIntervalSec <= 10 ? "촘촘함" : averageAnchorIntervalSec <= 30 ? "중간" : "성김";

  function distribute(startIndex, endIndex, intervalStart, intervalEnd, basis) {
    const group = sentenceRows.slice(startIndex, endIndex);
    const totalSyll = Math.max(1, group.reduce((sum, r) => sum + r.음절, 0));
    const intervalDuration = Math.max(0, intervalEnd - intervalStart);
    let usedSyll = 0;
    for (const row of group) {
      const start = intervalStart + intervalDuration * usedSyll / totalSyll;
      usedSyll += row.음절;
      const end = intervalStart + intervalDuration * usedSyll / totalSyll;
      row.추정시작초 = +start.toFixed(3);
      row.추정끝초 = +end.toFixed(3);
      row.추정시작 = mmss(start); row.추정끝 = mmss(end);
      row.추정길이초 = +Math.max(0.01, end - start).toFixed(3);
      row.시각근거 = basis;
      row.앵커간격초 = +intervalDuration.toFixed(2);
      row.배분문장수 = group.length;
    }
  }
  if (hasTimestamps) {
    if (anchors[0].i > 0) distribute(0, anchors[0].i, 0, anchors[0].t, "첫 앵커 이전 음절 비례 추정");
    for (let ai = 0; ai < anchors.length; ai++) {
      const anchor = anchors[ai], next = anchors[ai + 1];
      distribute(anchor.i, next ? next.i : sentenceRows.length, anchor.t, next ? next.t : durationSec,
        next ? "앵커 사이 음절 비례 추정" : "파일 끝 기준 음절 비례 추정");
    }
  } else {
    distribute(0, sentenceRows.length, 0, durationSec, "전체 시간 음절 비례 추정");
  }
  for (const row of sentenceRows) {
    const dur = Math.max(0.01, row.추정길이초), flags = [];
    row["어절/분"] = +(row.어절 / (dur / 60)).toFixed(1);
    row["음절/분"] = +(row.음절 / (dur / 60)).toFixed(1);
    row["음절/어절"] = +(row.음절 / Math.max(row.어절, 1)).toFixed(2);
    if (row.어절 >= 45 || row.음절 >= 170) flags.push("매우 긴 문장");
    else if (row.어절 >= 32 || row.음절 >= 120) flags.push("긴 문장");
    if (row["음절/어절"] >= 4.2) flags.push("음절 밀도 높음");
    if (row["어절/분"] >= 170 || row["음절/분"] >= 520) flags.push("문장 추정 속도 빠름");
    else if (row["어절/분"] <= 75 || row["음절/분"] <= 230) flags.push("문장 추정 속도 느림");
    if (!/(습니다|합니다|입니다|죠|요|다|까)[!?！？]?$/.test(row.문장)) flags.push("끝맺음 불명확 가능");
    row.코칭신호 = flags.length ? flags.join(", ") : "양호";
  }
  const sections = new Map();
  for (const row of sentenceRows) {
    if (!sections.has(row.구간명)) sections.set(row.구간명, []);
    sections.get(row.구간명).push(row);
  }
  for (const [sec, rows] of sections) {
    const dur = rows.reduce((a, r) => a + r.추정길이초, 0);
    const eo = rows.reduce((a, r) => a + r.어절, 0), sy = rows.reduce((a, r) => a + r.음절, 0);
    sectionRows.push({ 구간명: sec, 문장수: rows.length, 추정길이: mmss(dur), 어절: eo, 음절: sy,
      "어절/분": +(eo / Math.max(dur / 60, 1e-9)).toFixed(1),
      "음절/분": +(sy / Math.max(dur / 60, 1e-9)).toFixed(1),
      긴문장수: rows.filter(r => /긴 문장/.test(r.코칭신호)).length,
      빠른문장수: rows.filter(r => /빠름/.test(r.코칭신호)).length });
  }
  const cleanText = sentenceRows.map(r => r.문장).join("\n");
  const minutes = Math.max(durationSec / 60, 1e-9);
  let totalConfirmedFillers = 0, totalCandidateFillers = 0;
  for (const item of fillerMatchers) {
    const count = countMatches(cleanText, item.rx), rate = count / minutes;
    if (item.category === "명확한 습관어") totalConfirmedFillers += count;
    else totalCandidateFillers += count;
    fillerRows.push({ 분류: item.category, 표현: item.name, 횟수: count, 분당: +rate.toFixed(2),
      해석: item.category === "명확한 습관어" ? (rate >= 1.5 ? "많음" : rate >= 0.5 ? "주의" : "낮음") : "문맥 확인 필요" });
  }
  const longSentenceCount = sentenceRows.filter(r => /긴 문장/.test(r.코칭신호)).length;
  return { sentenceRows, sectionRows, fillerRows, meta: {
    sentences: sentenceRows.length, longSentenceCount, longSentenceRatio: longSentenceCount / Math.max(sentenceRows.length, 1),
    totalFillers: totalConfirmedFillers + totalCandidateFillers, fillersPerMinute: (totalConfirmedFillers + totalCandidateFillers) / minutes,
    totalConfirmedFillers, confirmedFillersPerMinute: totalConfirmedFillers / minutes,
    totalCandidateFillers, candidateFillersPerMinute: totalCandidateFillers / minutes,
    koreanEojeolCount: countKoreanEojeol(cleanText), koreanSyllableCount: countKoreanSyllables(cleanText),
    hasTimestamps, timestampAnchorCount: anchors.length, averageAnchorIntervalSec, invalidTimestampCount,
    timestampDensity, timestampQuality: hasTimestamps ? "미검증(음절 비례 추정)" : "평가 불가",
    alignmentMethod: "음절 비례 시각 추정 — 실제 음성과 정렬하지 않음", renderedSentenceLimit: tableLimit
  } };
}

function analyzeSentenceEndDrops(series, sentenceRows, textMeta) {
  const result = { available: false, scoreEligible: false, confidence: "미검증", reason: "",
    matchedCount: 0, dropCount: 0, dropRatioPercent: 0, rows: [] };
  if (!textMeta || !textMeta.hasTimestamps) {
    result.reason = textMeta?.invalidTimestampCount
      ? "범위 밖·역순·중복 타임스탬프가 있어 문장 끝 후보 산출을 제외했습니다."
      : "서로 다른 유효 타임스탬프가 2개 미만입니다.";
    return result;
  }
  const { frameTimes, rmsDb, speechMask } = series;
  if (!frameTimes?.length) { result.reason = "음량 프레임 데이터가 없습니다."; return result; }
  const frameDur = frameTimes.length > 1 ? frameTimes[1] - frameTimes[0] : 0;
  for (const sentence of sentenceRows) {
    const start = sentence.추정시작초, end = sentence.추정끝초;
    if (!Number.isFinite(start) || !Number.isFinite(end) || end - start < 1.2) continue;
    const baseline = [], tail = [];
    for (let i = 0; i < frameTimes.length; i++) {
      const t = frameTimes[i] + frameDur / 2;
      if (!speechMask[i] || t < start || t >= end) continue;
      if (t >= end - 1.20 && t < end - 0.55) baseline.push(rmsDb[i]);
      if (t >= end - 0.40) tail.push(rmsDb[i]);
    }
    if (baseline.length < 2 || tail.length < 2) continue;
    const change = mean(tail) - mean(baseline), isDrop = change <= -5;
    result.rows.push({ 순서: sentence.순서, 구간명: sentence.구간명, 문장: sentence.문장,
      추정끝: sentence.추정끝, 끝초: end, 시각근거: sentence.시각근거, 앵커간격초: sentence.앵커간격초,
      "끝음량변화(dB)": +change.toFixed(1), 판정: isDrop ? "음량 하락 후보 — 직접 청취 필요" : "뚜렷한 하락 없음" });
    result.matchedCount++;
    if (isDrop) result.dropCount++;
  }
  result.dropRatioPercent = result.matchedCount ? result.dropCount / result.matchedCount * 100 : 0;
  result.available = result.matchedCount >= 5;
  result.reason = result.available ? "시각 정렬 정확도 미검증 — 청취 후보만 제공하며 점수와 자동 훈련에서 제외"
    : "후보를 산출할 수 있는 문장이 5개 미만입니다.";
  return result;
}

function buildListeningCandidates(segments, sentenceEnd, scores) {
  const rows = [];
  function add(type, start, end, evidence, check) {
    if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start) return;
    rows.push({ 후보: rows.length + 1, 항목: type, 시작초: Math.max(0, start), 끝초: end,
      시작: mmss(Math.max(0, start)), 끝: mmss(end), 근거: evidence, 확인할점: check });
  }
  const drops = (sentenceEnd.rows || []).filter(r => r["끝음량변화(dB)"] <= -5)
    .sort((a, b) => a["끝음량변화(dB)"] - b["끝음량변화(dB)"]).slice(0, 8);
  for (const row of drops) add("추정 문장 끝 음량 하락", row.끝초 - 3, row.끝초 + 1,
    `${row.추정끝} · ${row["끝음량변화(dB)"]}dB · 음절 비례 시각 추정`,
    "실제 문장 끝이 이 위치인지, 어미가 잘 들리는지 확인하세요. 자연스러운 음량 하락일 수 있습니다.");
  for (const row of segments.filter(r => /발화구간 끝 음량 하락/.test(r.코칭신호))
    .sort((a, b) => a["끝음량변화(dB)"] - b["끝음량변화(dB)"]).slice(0, 5)) {
    add("발화구간 끝 음량 하락", Math.max(row.시작초, row.끝초 - 3), row.끝초 + 1,
      `구간 ${row.구간} · ${row["끝음량변화(dB)"]}dB`, "자연스러운 마무리인지, 끝부분이 들리지 않는지 확인하세요.");
  }
  for (const row of segments.filter(r => Number(r["길이(초)"]) >= scores.sub.pitchMinEligibleDurationSec
    && /억양 폭 큼 후보|단조로운 구간/.test(r.코칭신호)).slice(0, 5)) {
    add("피치 변화 후보", row.시작초, row.끝초, `구간 ${row.구간} · 보정 피치 편차 ${row["억양변화(st)"]}st`,
      "실제 억양이 문장 의미와 맞는지 확인한 뒤 훈련 여부를 정하세요.");
  }
  for (const row of segments.filter(r => /발화구간 끝 음량 상승/.test(r.코칭신호)).slice(0, 2)) {
    add("발화구간 끝 음량 상승", Math.max(row.시작초, row.끝초 - 3), row.끝초 + 1,
      `구간 ${row.구간} · ${row["끝음량변화(dB)"]}dB`, "의미에 맞는 강조인지, 갑작스럽게 큰 소리인지 직접 확인하세요.");
  }
  return rows;
}

function weightedAverage(pairs) {
  const valid = pairs.filter(([value, weight]) => Number.isFinite(value) && Number.isFinite(weight) && weight > 0);
  const totalWeight = valid.reduce((sum, [, weight]) => sum + weight, 0);
  return totalWeight ? valid.reduce((sum, [value, weight]) => sum + value * weight, 0) / totalWeight : null;
}
function roundScore(value) { return Number.isFinite(value) ? +value.toFixed(1) : null; }
function scoreText(value) { return Number.isFinite(value) ? value.toFixed(1) : "평가 제외"; }

function computeScores(m, segmentRows, textMeta, sentenceEndMeta) {
  const loudness = scoreRange(m.rmsDbfs, -30, -16, -45, -6);
  const clipping = scoreLower(m.clippingPercent, 0.05, 1.0);
  const dynamic = Number.isFinite(m.dynamicRangeDb) ? scoreRange(m.dynamicRangeDb, 6, 18, 2, 30) : null;
  const hasText = !!textMeta.sentences;

  // 균등 표본 사이의 피치 차이는 주기 단위 jitter가 아니므로 안정성 점수에서 제외한다.
  const jitter = m.pitchSkipped || /표본/.test(m.pitchAnalysisType || "") ? null : scoreLower(m.jitterProxyPercent, 2, 8);
  // Valid pitch yield is a processing statistic, not a voice-quality score.
  const voiced = null;

  const pauseRatio = scoreRange(m.pauseRatioPercent, 12, 35, 3, 55);
  const avgPause = scoreRange(m.avgPauseSec, 0.35, 1.6, 0, 3.5);
  const pauseCount = scoreRange(m.pauseCountPerMinute, 6, 22, 1, 40);
  const pitchVar = m.pitchSkipped ? null : scoreRange(m.f0StdSemitones, 1.2, 4.5, 0.2, 9);
  // 8 kHz 분석에서는 고주파 대역이 잘리므로 밝기와 ZCR을 점수에서 제외한다.
  const lowRateSpectralExcluded = Number(m.analysisSampleRate) <= 8000;
  const brightness = lowRateSpectralExcluded ? null : scoreRange(m.brightnessHz, 1200, 3500, 500, 6000);
  const zcr = lowRateSpectralExcluded ? null : scoreRange(m.zcrPercent, 2, 10, 0.5, 18);

  let koreanSpeed = null;
  if (hasText && Number.isFinite(m.eojeolPerMinute)) {
    koreanSpeed =
      scoreRange(m.eojeolPerMinute, 95, 145, 60, 195) * 0.35 +
      scoreRange(m.syllablesPerMinute, 280, 430, 180, 580) * 0.35 +
      scoreRange(m.eojeolPerSpeechMinute, 115, 175, 70, 230) * 0.15 +
      scoreRange(m.syllablesPerSpeechMinute, 330, 520, 220, 700) * 0.15;
  }

  // End-volume changes are listening candidates, not confirmed defects.
  const ending = null;
  let longSegment = null;
  let mono = null;
  let over = null;
  let endingOver = null;
  const pitchMinEligibleDurationSec = Number.isFinite(m.pitchSampleIntervalSec)
    ? Math.max(1.2, m.pitchSampleIntervalSec * 3.5)
    : Infinity;
  const pitchEligibleSegments = segmentRows.filter(r => Number(r["길이(초)"]) >= pitchMinEligibleDurationSec);
  const pitchEvaluatedSegments = pitchEligibleSegments.filter(r => Number.isFinite(r["억양변화(st)"]));
  const pitchSegmentEligibleCount = pitchEligibleSegments.length;
  const pitchSegmentEvaluatedCount = pitchEvaluatedSegments.length;
  const pitchSegmentCoveragePercent = pitchSegmentEligibleCount
    ? pitchSegmentEvaluatedCount / pitchSegmentEligibleCount * 100
    : 0;
  const segmentPitchUsable = !m.pitchSkipped && pitchSegmentEligibleCount >= 10 && pitchSegmentCoveragePercent >= 60;

  if (segmentRows.length) {
    const n = segmentRows.length;
    longSegment = clamp(100 - segmentRows.filter(r => /긴 발화|매우 긴 발화/.test(r.코칭신호)).length / n * 170);

    if (segmentPitchUsable) {
      mono = clamp(100 - pitchEvaluatedSegments.filter(r => /단조로운 구간/.test(r.코칭신호)).length / pitchSegmentEvaluatedCount * 150);
      // This remains a pitch-based proxy; end-volume changes are listening-only.
      over = clamp(100 - pitchEvaluatedSegments.filter(r => /억양 폭 큼 후보/.test(r.코칭신호)).length / pitchSegmentEvaluatedCount * 120);
    }
  }


  // 문맥 오탐이 많은 후보 표현은 습관어 점수에서 제외한다.
  const confirmedFillerRate = Number.isFinite(textMeta.confirmedFillersPerMinute)
    ? textMeta.confirmedFillersPerMinute
    : (textMeta.fillersPerMinute || 0);

  const filler = hasText ? scoreLower(confirmedFillerRate, 0.25, 2.0) : null;
  const sentence = hasText ? clamp(100 - textMeta.longSentenceRatio * 180) : null;
  const stability = weightedAverage([
    [loudness, .20], [clipping, .25], [jitter, .20], [dynamic, .20], [voiced, 0]
  ]);

  const comfort = weightedAverage([
    [pauseRatio, .22], [avgPause, .13], [pitchVar, .20], [brightness, .18], [zcr, .12], [pauseCount, .15]
  ]);

  const delivery = weightedAverage([
    [koreanSpeed, .28], [pauseRatio, .14], [pauseCount, .10], [pitchVar, .14],
    [dynamic, .10], [brightness, .08], [longSegment, .06]
  ]);

  const coaching = weightedAverage([
    [longSegment, .17], [mono, .15], [over, .10],
    [filler, .15], [sentence, .11]
  ]);

  let confidence = 100;
  if (m.durationSec < 45) confidence -= 25;
  else if (m.durationSec < 90) confidence -= 10;
  if (m.clippingPercent > 0.5) confidence -= 20;
  if (m.eojeolPerMinute === null) confidence -= 12;
  if (m.rmsDbfs < -40) confidence -= 15;
  if (m.pitchSkipped) confidence -= 8;
  confidence = clamp(confidence);
  const pitchValidRatioPercent = !m.pitchSkipped && m.pitchSampleCount > 0
    ? clamp(m.pitchValidCount / m.pitchSampleCount * 100)
    : 0;
  const completenessCore = 50;
  const completenessText = hasText ? 15 : 0;
  const completenessSpectral = lowRateSpectralExcluded ? 0 : 10;
  const completenessOverallPitch = m.pitchSkipped ? 0 : 15 * pitchValidRatioPercent / 100;
  const completenessSegmentPitch = !m.pitchSkipped && pitchSegmentEligibleCount >= 10
    ? 10 * clamp(pitchSegmentCoveragePercent) / 100
    : 0;
  const evaluationCompleteness = clamp(
    completenessCore + completenessText + completenessSpectral +
    completenessOverallPitch + completenessSegmentPitch
  );

  const fatigue = clamp(100 - weightedAverage([
    [comfort, .34], [delivery, .26], [longSegment, .16], [filler, .12]
  ]));

  const overall = weightedAverage([
    [stability, .27], [comfort, .29], [delivery, .27], [coaching, .17]
  ]);

  return {
    overall: roundScore(overall),
    stability: roundScore(stability),
    comfort: roundScore(comfort),
    delivery: roundScore(delivery),
    coaching: roundScore(coaching),
    fatigue: roundScore(fatigue),
    confidence: roundScore(confidence),
    evaluationCompleteness: roundScore(evaluationCompleteness),
    pitchExcluded: !!m.pitchSkipped,
    sub: {
      loudness, clipping, dynamic, jitter, voiced,
      pauseRatio, avgPause, pauseCount, pitchVar,
      brightness, zcr, koreanSpeed, lowRateSpectralExcluded,
      pitchMinEligibleDurationSec,
      pitchSegmentEligibleCount, pitchSegmentEvaluatedCount,
      pitchSegmentCoveragePercent, segmentPitchUsable,
      pitchValidRatioPercent,
      completenessCore, completenessText, completenessSpectral,
      completenessOverallPitch, completenessSegmentPitch,
      ending, endingOver, endingExcluded: true, longSegment, mono, over,
      filler, sentence
    }
  };
}

function buildFeedback(m, s, segments, textMeta, sentenceEndMeta) {
  const cards = [];

  const add = (title, score, metric, strength, weakness, training, diagnostic = false, needsTraining = null) => {
    if (!Number.isFinite(score)) return;
    cards.push({
      title,
      score: +score.toFixed(1),
      metric,
      strength,
      weakness,
      training,
      diagnostic,
      needsTraining: typeof needsTraining === "boolean" ? needsTraining : score < 70
    });
  };

  add(
    "녹음 음량과 클리핑",
    s.sub.loudness * .55 + s.sub.clipping * .45,
    `평균 ${m.rmsDbfs.toFixed(1)} dBFS / 최대 ${m.peakDbfs.toFixed(1)} dBFS / 클리핑 ${m.clippingPercent.toFixed(2)}%`,
    `평균 음량 ${m.rmsDbfs.toFixed(1)} dBFS, 클리핑 ${m.clippingPercent.toFixed(2)}%로 녹음 신호가 안정적입니다.`,
    m.rmsDbfs < -35
      ? "전체 음량이 낮아 어미, 조사, 받침이 묻힐 수 있습니다."
      : m.clippingPercent > .2
        ? "큰 소리에서 녹음이 찢어져 들릴 수 있습니다. 마이크 거리와 입력 음량을 함께 확인하세요."
        : "녹음 음량과 클리핑은 비교적 안정적입니다.",
    "같은 마이크 거리에서 문장 마지막까지 또렷한 크기를 유지하세요."
  );

  add(
    "쉼 패턴",
    s.sub.pauseRatio * .5 + s.sub.avgPause * .3 + s.sub.pauseCount * .2,
    `쉼 비율 ${m.pauseRatioPercent.toFixed(1)}% / 평균 쉼 ${m.avgPauseSec.toFixed(2)}초 / 분당 쉼 ${m.pauseCountPerMinute.toFixed(1)}회`,
    `쉼 비율 ${m.pauseRatioPercent.toFixed(1)}%, 평균 쉼 ${m.avgPauseSec.toFixed(2)}초로 쉼 신호가 기준 범위 안에 있습니다.`,
    m.pauseRatioPercent < 10
      ? "쉼이 부족해 청중이 앞 문장을 이해하기 전에 다음 문장이 들어올 수 있습니다."
      : m.pauseRatioPercent > 40
        ? "쉼이 많아 흐름이 자주 끊길 수 있습니다."
        : "쉼의 양은 비교적 안정적입니다.",
    "본문 설명 뒤, 예화 전환 전, 적용 문장 앞에 의미 중심의 쉼을 사용하세요."
  );

  add(
    "한국어 말 빠르기",
    s.sub.koreanSpeed,
    !Number.isFinite(m.eojeolPerMinute)
      ? "원고 없음"
      : `전체시간 ${m.eojeolPerMinute.toFixed(1)}어절/분·${m.syllablesPerMinute.toFixed(1)}음절/분 / 실제 발화시간 ${m.eojeolPerSpeechMinute.toFixed(1)}어절/분·${m.syllablesPerSpeechMinute.toFixed(1)}음절/분`,
    !Number.isFinite(m.eojeolPerMinute)
      ? "속도 평가는 전사문이 없어 제외되었습니다."
      : `실제 발화 속도 ${m.eojeolPerSpeechMinute.toFixed(1)}어절/분으로 기준 범위 안에 있습니다.`,
    !Number.isFinite(m.eojeolPerMinute)
      ? "원고가 없으면 속도 분석은 제외됩니다."
      : m.eojeolPerSpeechMinute > 175
        ? "실제 말하는 구간의 속도가 빠른 편입니다."
        : m.eojeolPerSpeechMinute < 115
          ? "실제 말하는 구간의 속도가 느린 편입니다."
          : "실제 발화 속도는 비교적 안정적입니다.",
    "본문 설명은 천천히, 예화는 자연스럽게, 적용은 한 문장씩 끊어 말하세요.",
    !Number.isFinite(m.eojeolPerMinute)
  );

  const segmentDrop = segments.filter(r => /발화구간 끝 음량 하락/.test(r.코칭신호)).length;
  const segmentDropRatio = segments.length ? segmentDrop / segments.length * 100 : 0;
  const long = segments.filter(r => /긴 발화|매우 긴 발화/.test(r.코칭신호)).length;
  const mono = segments.filter(r => Number(r["길이(초)"]) >= s.sub.pitchMinEligibleDurationSec && Number.isFinite(r["억양변화(st)"]) && /단조로운 구간/.test(r.코칭신호)).length;
  const overPitch = segments.filter(r => Number(r["길이(초)"]) >= s.sub.pitchMinEligibleDurationSec && Number.isFinite(r["억양변화(st)"]) && /억양 폭 큼 후보/.test(r.코칭신호)).length;
  const endingOver = segments.filter(r => /발화구간 끝 힘 과다/.test(r.코칭신호)).length;

  add(
    "긴 연속 발화",
    s.sub.longSegment,
    `긴 발화 의심 ${long}개 / 전체 ${segments.length}개`,
    `전체 ${segments.length}개 발화구간 중 긴 발화 신호는 ${long}개입니다.`,
    long ? "일부 긴 발화 구간은 문장 분리가 필요합니다." : "긴 발화 구간은 크지 않습니다.",
    "12초 이상 이어지는 구간은 문장을 나누거나 의미 쉼표를 넣으세요."
  );

  if (!m.pitchSkipped) {
    const pitchDirection = m.f0StdSemitones < 1.2 ? "좁음" : m.f0StdSemitones <= 4.5 ? "적절" : "넓음";
    const localOverAvailable = s.sub.segmentPitchUsable && Number.isFinite(s.sub.over);
    const localOverNeedsTraining = localOverAvailable && s.sub.over < 70;
    const needsPitchTraining = pitchDirection !== "적절" || localOverNeedsTraining;
    const combinedPitchScore = localOverAvailable ? Math.min(s.sub.pitchVar, s.sub.over) : s.sub.pitchVar;
    const localMetric = localOverAvailable
      ? ` · 지속 발화구간 억양 후보 ${overPitch}/${s.sub.pitchSegmentEvaluatedCount}`
      : " · 지속 발화구간 판정 제외";
    const pitchStrength = localOverAvailable
      ? `보정 피치 편차(RMS) ${m.f0StdSemitones.toFixed(2)}st와 지속 발화구간 억양 폭 큼 후보 ${overPitch}/${s.sub.pitchSegmentEvaluatedCount}개를 함께 확인했습니다.`
      : `보정 피치 편차(RMS)이 ${m.f0StdSemitones.toFixed(2)}st로 기준 범위 안에 있습니다.`;
    const pitchWeakness = pitchDirection === "좁음"
      ? `보정 피치 편차(RMS)이 ${m.f0StdSemitones.toFixed(2)}st로 기준 범위보다 좁게 측정되었습니다.`
      : pitchDirection === "넓음" && localOverAvailable
        ? `보정 피치 편차(RMS)이 ${m.f0StdSemitones.toFixed(2)}st로 넓고, 지속 발화구간 ${s.sub.pitchSegmentEvaluatedCount}개 중 ${overPitch}개에서 억양 폭 큼 후보가 감지되었습니다.`
        : pitchDirection === "넓음"
          ? `보정 피치 편차(RMS)이 ${m.f0StdSemitones.toFixed(2)}st로 기준 범위보다 넓게 측정되었습니다.`
          : localOverNeedsTraining
            ? `전체 보정 피치 편차은 기준 안이지만, 지속 발화구간 ${s.sub.pitchSegmentEvaluatedCount}개 중 ${overPitch}개에서 억양 폭 큼 후보가 감지되었습니다.`
            : "전체 및 지속 발화구간의 보정 피치 변화 범위는 비교적 안정적입니다.";
    const pitchTraining = pitchDirection === "좁음"
      ? "후보 구간을 먼저 들으세요. 실제로 단조롭게 들릴 때 핵심 동사와 결론에 억양 변화를 주세요."
      : needsPitchTraining
        ? "후보 구간을 먼저 들으세요. 설명에 비해 강조가 지나치게 들릴 때만 억양 폭을 줄여보세요."
        : "현재의 억양 변화 범위를 유지하세요.";
    add(
      "억양 변화 확인 후 조절",
      combinedPitchScore,
      `보정 피치 편차(RMS) ${m.f0StdSemitones.toFixed(2)}st (${pitchDirection}) · 보정 후 유효 ${m.pitchValidCount}/${m.pitchSampleCount} · 품질/이상치 제외 ${m.pitchRejectedCount}${localMetric}`,
      pitchStrength,
      pitchWeakness,
      pitchTraining,
      false,
      needsPitchTraining
    );
  }

  if (s.sub.segmentPitchUsable) {
    add(
      "지속 발화구간 단조로움",
      s.sub.mono,
      `단조로운 구간 ${mono}개 / 피치 평가 가능 ${s.sub.pitchSegmentEvaluatedCount}개 (적격 ${s.sub.pitchSegmentEligibleCount}개)`,
      `평가된 지속 발화구간 ${s.sub.pitchSegmentEvaluatedCount}개 중 단조로움 신호는 ${mono}개입니다.`,
      mono ? "단조로운 구간이 반복됩니다." : "단조로운 구간 신호는 크지 않습니다.",
      "본문 설명 구간에서 핵심 동사와 결론 문장에만 억양 변화를 주세요."
    );
  }

  if (Number.isFinite(s.sub.endingOver)) {
    add(
      "발화구간 끝 음량 과다",
      s.sub.endingOver,
      `끝 음량 과다 ${endingOver}개 / 전체 발화구간 ${segments.length}개`,
      `전체 발화구간 ${segments.length}개 중 끝 음량 과다 신호는 ${endingOver}개입니다.`,
      endingOver
        ? `발화구간 ${segments.length}개 중 ${endingOver}개에서 끝 음량이 과도하게 커지는 신호가 감지되었습니다.`
        : "발화구간 끝 음량 과다 신호는 크지 않습니다.",
      "문장 끝을 밀어붙이지 말고 마지막 어미까지 같은 음량으로 마무리하세요."
    );
  }

  const confirmedCount = Number.isFinite(textMeta.totalConfirmedFillers) ? textMeta.totalConfirmedFillers : textMeta.totalFillers || 0;
  const confirmedRate = Number.isFinite(textMeta.confirmedFillersPerMinute) ? textMeta.confirmedFillersPerMinute : textMeta.fillersPerMinute || 0;
  const candidateCount = Number.isFinite(textMeta.totalCandidateFillers) ? textMeta.totalCandidateFillers : 0;

  add(
    "습관어와 문장 밀도",
    textMeta.sentences ? (s.sub.filler + s.sub.sentence) / 2 : null,
    textMeta.sentences
      ? `명확한 습관어 ${confirmedCount}회 (${confirmedRate.toFixed(2)}회/분) / 문맥 확인 후보 ${candidateCount}회 / 긴 문장 ${textMeta.longSentenceCount}개`
      : "원고 없음",
    textMeta.sentences
      ? `명확한 습관어 ${confirmedCount}회(${confirmedRate.toFixed(2)}회/분), 긴 문장 ${textMeta.longSentenceCount}개로 측정되었습니다.`
      : "습관어와 문장 밀도는 전사문이 없어 평가에서 제외되었습니다.",
    textMeta.sentences
      ? (confirmedRate >= .5
        ? `명확한 습관어가 분당 ${confirmedRate.toFixed(2)}회 감지되었습니다. 후보 표현은 점수에서 제외했습니다.`
        : "명확한 습관어 사용은 크지 않습니다. 후보 표현은 문맥을 직접 확인해야 합니다.")
      : "원고가 없으면 습관어와 문장 밀도 분석을 할 수 없습니다.",
    "명확한 습관어가 나오는 전환부에서 말 대신 0.5초 침묵을 사용하세요.",
    !textMeta.sentences
  );

  return cards;
}

function makeReport(result) {
  const { metrics: m, scores: s, cards, priority } = result;
  const b = arr => arr.map(x => `- ${x}`).join("\n");

  const strengths = cards
    .filter(c => !c.needsTraining && !c.diagnostic)
    .map(c => c.strength);

  const weaknesses = cards
    .filter(c => c.needsTraining)
    .map(c => c.weakness);

  const segmentDropCount = (result.segmentRows || [])
    .filter(r => /발화구간 끝 음량 하락/.test(r.코칭신호)).length;
  const segmentTotal = (result.segmentRows || []).length;
  const segmentDropRatio = segmentTotal ? segmentDropCount / segmentTotal * 100 : 0;

  const confirmedFillers = (result.fillerRows || [])
    .filter(r => r.분류 === "명확한 습관어" && Number(r.횟수) > 0)
    .sort((a, b) => Number(b.횟수) - Number(a.횟수));

  const candidateFillers = (result.fillerRows || [])
    .filter(r => r.분류 === "문맥 확인 필요 후보" && Number(r.횟수) > 0)
    .sort((a, b) => Number(b.횟수) - Number(a.횟수));

  const confirmedDetail = !result.textMeta?.sentences ? "- 평가 제외(전사문 없음)" : confirmedFillers.length
    ? confirmedFillers.map(r => `- ${r.표현}: ${r.횟수}회 (${Number(r.분당).toFixed(2)}회/분)`).join("\n")
    : "- 감지된 명확한 습관어 없음";

  const candidateDetail = !result.textMeta?.sentences ? "- 평가 제외(전사문 없음)" : candidateFillers.length
    ? candidateFillers.map(r => `- ${r.표현}: ${r.횟수}회 (${Number(r.분당).toFixed(2)}회/분)`).join("\n")
    : "- 문맥 확인이 필요한 후보 없음";

  const pitchExcludedText = m.pitchSkipped
    ? "\n## 평가 제외 항목\n- 피치·억양·단조로움 후보: 모드 설정 또는 유효 표본 부족으로 피치 지표를 사용할 수 없습니다. 해당 항목은 측정 신호·우선 훈련 및 점수 가중치에서 제외했습니다.\n"
    : "";

  const sentenceEnd = result.sentenceEndMeta || {};
  const sentenceEndText = sentenceEnd.available
    ? `- 추정 문장 끝 음량 하락 후보: ${sentenceEnd.dropCount}개 / 후보 산출 문장 ${sentenceEnd.matchedCount}개 (${sentenceEnd.dropRatioPercent.toFixed(1)}%) · 점수 미반영`
    : `- 추정 문장 끝 후보: 산출 제외 (${sentenceEnd.reason || "타임스탬프 기반 매칭 불가"})`;
  const listeningLines = (result.listeningCandidates || []).map((row, i) =>
    `${i + 1}. ${row.항목} (${row.시작}–${row.끝}): ${row.근거}. ${row.확인할점}`).join("\n");
  const anchorIntervalText = Number.isFinite(result.textMeta?.averageAnchorIntervalSec)
    ? `${result.textMeta.averageAnchorIntervalSec.toFixed(1)}초`
    : "계산 불가";
  const comfortParts = [
    `쉼 비율 ${s.sub.pauseRatio.toFixed(1)}`,
    `평균 쉼 ${s.sub.avgPause.toFixed(1)}`,
    `쉼 빈도 ${s.sub.pauseCount.toFixed(1)}`,
    Number.isFinite(s.sub.pitchVar) ? `보정 피치 편차 ${s.sub.pitchVar.toFixed(1)}` : "피치 분산 제외",
    Number.isFinite(s.sub.brightness) ? `밝기 ${s.sub.brightness.toFixed(1)}` : "밝기 제외(8,000Hz)",
    Number.isFinite(s.sub.zcr) ? `고주파 변화 ${s.sub.zcr.toFixed(1)}` : "고주파 변화 제외(8,000Hz)"
  ].join(" / ");
  const coachingParts = [
    "문장·발화 끝 음량 변화 제외(직접 청취 필요)",
    `긴 연속 발화 ${scoreText(s.sub.longSegment)}`,
    Number.isFinite(s.sub.mono) ? `단조로움 후보 ${s.sub.mono.toFixed(1)}` : "단조로움 후보 제외",
    Number.isFinite(s.sub.over) ? `억양 폭 큼 후보 ${s.sub.over.toFixed(1)}` : "억양 폭 큼 후보 제외",
    Number.isFinite(s.sub.endingOver) ? `끝 음량 과다 ${s.sub.endingOver.toFixed(1)}` : "끝 음량 과다 제외",
    `습관어 표현 ${scoreText(s.sub.filler)}`,
    `긴 문장 ${scoreText(s.sub.sentence)}`
  ].join(" / ");
  const pitchSummary = m.pitchSkipped
    ? "평가 제외"
    : `${m.pitchAnalysisType} · 검출 ${m.pitchRawValidCount}/${m.pitchSampleCount}개 · 보정 후 유효 ${m.pitchValidCount}개 · 품질/이상치 제외 ${m.pitchRejectedCount}개 · 평균 품질 ${Number.isFinite(m.pitchMeanQuality) ? m.pitchMeanQuality.toFixed(2) : "-"} · 평균 간격 ${Number.isFinite(m.pitchSampleIntervalSec) ? m.pitchSampleIntervalSec.toFixed(2) : "-"}초`;
  const scopeExclusions = ["문장·발화 끝 음량 변화(직접 청취 후보만 제공)"];
  if (!result.textMeta?.sentences) scopeExclusions.push("전사문 속도·습관어·문장 밀도");
  const unevaluatedEligiblePitchSegments = Math.max(0, s.sub.pitchSegmentEligibleCount - s.sub.pitchSegmentEvaluatedCount);
  if (m.pitchSkipped) {
    scopeExclusions.push("피치·억양·단조로움");
  } else {
    if (!s.sub.segmentPitchUsable) scopeExclusions.push("지속 발화구간 피치 판정(표본 범위 부족)");
    if (Number.isFinite(s.sub.pitchMinEligibleDurationSec)) {
      scopeExclusions.push(`${s.sub.pitchMinEligibleDurationSec.toFixed(2)}초 미만 짧은 발화구간의 피치 판정`);
    }
    if (unevaluatedEligiblePitchSegments > 0) {
      scopeExclusions.push(`피치 유효 표본 부족으로 미평가된 적격 지속 발화구간 ${unevaluatedEligiblePitchSegments}개`);
    }
  }
  if (s.sub.lowRateSpectralExcluded) scopeExclusions.push("8,000Hz 민감 지표(밝기·고주파 변화)");
  const pitchScopeExclusion = scopeExclusions.length ? scopeExclusions.join(" / ") : "없음";
  const pitchDirection = m.pitchSkipped || !Number.isFinite(m.f0StdSemitones)
    ? "평가 제외"
    : m.f0StdSemitones < 1.2 ? "좁음" : m.f0StdSemitones <= 4.5 ? "적절" : "넓음";
  const segmentPitchScope = m.pitchSkipped
    ? "평가 제외"
    : `${s.sub.segmentPitchUsable ? "사용 가능" : "평가 제외"} · 분석 적격 ${s.sub.pitchSegmentEligibleCount}개 · 실제 평가 ${s.sub.pitchSegmentEvaluatedCount}개 · 미평가 적격 ${unevaluatedEligiblePitchSegments}개 · 적격 구간 적용률 ${s.sub.pitchSegmentCoveragePercent.toFixed(1)}% · 최소 구간 길이 ${s.sub.pitchMinEligibleDurationSec.toFixed(2)}초`;
  const completenessParts = `음량·쉼·발화구간 ${s.sub.completenessCore.toFixed(1)} / 전사문·속도 ${s.sub.completenessText.toFixed(1)} / 음색 ${s.sub.completenessSpectral.toFixed(1)} / 보정 피치 ${s.sub.completenessOverallPitch.toFixed(1)}(보정 후 유효률 ${s.sub.pitchValidRatioPercent.toFixed(1)}%) / 지속 발화구간 피치 ${s.sub.completenessSegmentPitch.toFixed(1)}(적용률 ${s.sub.pitchSegmentCoveragePercent.toFixed(1)}%)`;

  return `# 한국어 음성 전달 지표 분석 보고서 Netlify v9.8 Evidence Aware

## 분석 조건·재현성 비교 정보
- 프로그램 버전: ${result.reproducibility.applicationVersion}
- 평가기준 버전: ${result.reproducibility.rubricVersion}
- 점수 공식 버전: ${result.reproducibility.scoringVersion}
- 분석 모드: ${result.reproducibility.mode}
- 파일 ID: ${result.reproducibility.fileHashShort || "-"}
- 음성 ID: ${result.reproducibility.audioHashShort || "-"}
- 음성 ID 종류: ${result.reproducibility.audioIdKind || "표본 PCM 지문"}
- 전사문 ID: ${result.reproducibility.transcriptHashShort || "-"}
- 디코딩 방식: ${result.reproducibility.decodeMethod || "-"}
- 분석 입력 샘플레이트: ${result.reproducibility.decodeSampleRate || "-"} Hz
- 사람 청취평가 검증: ${result.reproducibility.listenerValidationStatus}
- 판정 원칙: ${result.reproducibility.deterministicRule}

## 해석 범위
- 직접 계산: 녹음 음량·클리핑·전사문 표현 빈도
- 조건부 추정: 쉼·발화 시간·전사문 기반 속도·발화 길이
- 간접 추정: 억양 폭·문장 끝 음량·청취 용이성·피로 신호
- 평가하지 않음: 성대 건강·압박/숨샘·공명·발음 명료도·의미에 맞는 강조·실제 청중 선호도
- 점수 의미: 측정 지표가 설정한 기준 범위에 들어온 정도이며, 실제 발성 품질이나 청중 만족도의 백분율이 아닙니다.
- 점수 호환성: v9.8은 v9.7·v9.6.x와 직접 비교하지 마세요. 같은 새 버전에서 다시 분석해야 합니다.
- 비교 권장: 같은 화자의 녹음을 같은 기기·마이크 거리·공간·분석 모드에서 반복 비교하세요.

## 측정 지표 점수
- 측정 지표 기준 적합도: ${s.overall}점
- 음량·신호 안정성: ${s.stability}점
- 청취 용이성 추정: ${s.comfort}점
  - 세부 근거: ${comfortParts}
- 한국어 전달 지표: ${s.delivery}점
- 코칭 신호 적합도: ${scoreText(s.coaching)}${Number.isFinite(s.coaching) ? "점" : ""}
  - 세부 근거: ${coachingParts}
- 청취 피로 신호 추정: ${s.fatigue}/100 (낮을수록 양호)
- 분석 조건 적합도: ${s.confidence}점 (정확도가 아님)
- 지표 산출률(가중): ${s.evaluationCompleteness}점 (타당도가 아님)
  - 산정 근거: ${completenessParts}
- 평가 범위: 음량·쉼·발화구간${result.textMeta?.sentences ? "·전사문 기반 속도·표현 빈도·문장 밀도" : ""}${m.pitchSkipped ? "" : "·전체 피치"}${s.sub.segmentPitchUsable ? "·지속 발화구간 피치(적격 구간)" : ""}
- 평가 제외: ${pitchScopeExclusion}
- 분석 모드: ${m.profileName}
- 피치 분석: ${pitchSummary}
- 보정 피치 편차(RMS): ${m.pitchSkipped ? "평가 제외" : `${m.f0StdSemitones.toFixed(2)}st (${pitchDirection})`}
${pitchExcludedText}
## 직접 들어볼 후보 — 문장 끝 음량 변화는 점수 미반영
${listeningLines || "- 현재 기준에서 자동 선별된 직접 청취 후보가 없습니다."}
- 문장 끝 후보는 음절 비례 시각 추정이며 실제 어미 위치가 아닐 수 있습니다. 원고와 녹음을 대조해 확인하세요.
- 자연스러운 음량 하락과 들리지 않는 어미를 구분한 뒤 훈련 여부를 정하세요.

## 기준 안에 들어온 측정 신호
${b(strengths.length ? strengths : ["현재 기준 안에 들어온 측정 신호가 자동 선별되지 않았습니다."])}

## 확인하면 좋은 측정 신호
${b(weaknesses.length ? weaknesses : ["현재 방향 판정과 점수 기준에서 우선 확인 항목은 없습니다."])}

## 주요 수치
- 길이: ${mmss(m.durationSec)}
- 실제 발화 시간 추정: ${mmss(m.speechTimeSec)}
- 평균 음량: ${m.rmsDbfs.toFixed(1)} dBFS
- 쉼 비율: ${m.pauseRatioPercent.toFixed(1)}%
- 평균 쉼: ${m.avgPauseSec.toFixed(2)}초
- 피치 표본: ${m.pitchSkipped ? "평가 제외" : `${m.pitchRawValidCount}개 검출 / ${m.pitchSampleCount}개 시도 · 보정 후 ${m.pitchValidCount}개 유효 · 품질/이상치 제외 ${m.pitchRejectedCount}개 (평균 간격 ${Number.isFinite(m.pitchSampleIntervalSec) ? m.pitchSampleIntervalSec.toFixed(2) : "-"}초)`}
- 지속 발화구간 피치 판정 범위: ${segmentPitchScope}
- 전체시간 기준 속도: ${m.eojeolPerMinute === null ? "원고 없음" : `${m.eojeolPerMinute.toFixed(1)}어절/분, ${m.syllablesPerMinute.toFixed(1)}음절/분`}
- 실제 발화시간 기준 속도: ${m.eojeolPerSpeechMinute === null ? "원고 없음" : `${m.eojeolPerSpeechMinute.toFixed(1)}어절/분, ${m.syllablesPerSpeechMinute.toFixed(1)}음절/분`}
- 발화구간 끝 음량 하락: ${segmentDropCount}개 / 전체 발화구간 ${segmentTotal}개 (${segmentDropRatio.toFixed(1)}%)
${sentenceEndText}
- 타임스탬프 앵커: ${result.textMeta?.timestampAnchorCount ?? 0}개
- 평균 앵커 간격: ${anchorIntervalText}
- 문장 끝 시각 근거: ${result.textMeta?.alignmentMethod || "산출 불가"}
- 시각 정렬 정확도: ${result.textMeta?.timestampQuality || "평가 불가"}
- 타임스탬프 입력 밀도: ${result.textMeta?.timestampDensity || "산출 불가"} (정확도를 뜻하지 않음)
- 잘못된 타임스탬프: ${result.textMeta?.invalidTimestampCount || 0}개

## 습관어 상세

### 명확한 습관어 — 점수 반영
- 산출 상태: ${result.textMeta?.sentences ? "전사문 규칙 기반 분류(문맥 미검증)" : "평가 제외 — 전사문 없음"}
- 총 횟수: ${result.textMeta?.sentences ? `${result.textMeta.totalConfirmedFillers}회` : "평가 제외"}
- 전체시간 기준 분당: ${result.textMeta?.sentences ? `${result.textMeta.confirmedFillersPerMinute.toFixed(2)}회` : "평가 제외"}
${confirmedDetail}

### 문맥 확인 필요 후보 — 점수 미반영
- 총 후보 횟수: ${result.textMeta?.sentences ? `${result.textMeta.totalCandidateFillers}회` : "평가 제외"}
- 전체시간 기준 분당: ${result.textMeta?.sentences ? `${result.textMeta.candidateFillersPerMinute.toFixed(2)}회` : "평가 제외"}
${candidateDetail}

## 우선 훈련
${priority.length
  ? priority.map((p, i) => `${i + 1}. ${p.항목}: ${p.훈련}`).join("\n")
  : "- 현재 방향 판정과 점수 기준에서 자동 선별된 우선 훈련 항목이 없습니다."}

※ '발화구간 끝 음량 하락'은 음향적으로 감지된 발화 덩어리의 종료부를 뜻하며 실제 문장 끝과 동일하지 않을 수 있습니다.
※ '추정 문장 끝 음량 하락 후보'는 서로 다른 유효 타임스탬프 2개 이상과 충분한 음량 프레임이 있을 때만 산출하며 자동점수·문장 끝 훈련에서 제외합니다.
※ 문맥 확인 필요 습관어 후보는 정상적인 문장 성분일 수 있으므로 점수에 반영하지 않습니다.
※ 보정 피치 편차(RMS)는 중앙 피치 대비 반음 편차의 제곱 평균 제곱근이며 분산이나 정확도를 뜻하지 않습니다.
※ 보정 피치는 검출 품질, 옥타브 후보, 극단 표본을 걸러 계산한 음향적 근사치입니다.
※ 이 보고서는 음성 질환을 진단하거나 사람의 청취평가를 대체하지 않습니다.`;
}

