/**
 * app.js — Main-Thread Audio Pipeline, Silero VAD Barge-In, Gapless 24 kHz Playback & UI Controller
 *
 * Architecture:
 *   - llm.worker.js  : Gemma 4 E2B (q4f16 on WebGPU via @huggingface/transformers v4)
 *   - tts.worker.js  : Kokoro-82M (fp32 on WebGPU via kokoro-js)
 *   - Main thread    : @ricky0123/vad-web (Silero VAD v5 in AudioWorklet) + single AudioContext 24 kHz timeline
 *
 * Zero COOP/COEP / SharedArrayBuffer dependency: ort.env.wasm.numThreads = 1.
 */

const VAD_ASSET_BASE = 'https://cdn.jsdelivr.net/npm/@ricky0123/vad-web@0.0.31/dist/';
const ORT_WASM_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/';
const TARGET_INPUT_RATE = 16000;
const OUTPUT_PLAYBACK_RATE = 24000;

/* --------------------------------------------------------------------------
   DOM References
   -------------------------------------------------------------------------- */
const el = {
  webgpuPill: document.getElementById('webgpu-pill'),
  stateBadge: document.getElementById('state-badge'),
  stateLabel: document.getElementById('state-label'),
  cacheStatus: document.getElementById('cache-status'),
  initModelsBtn: document.getElementById('init-models-btn'),
  clearCacheBtn: document.getElementById('clear-cache-btn'),
  workerStatusLine: document.getElementById('worker-status-line'),
  llmReadyBadge: document.getElementById('llm-ready-badge'),
  ttsReadyBadge: document.getElementById('tts-ready-badge'),
  llmProgressList: document.getElementById('llm-progress-list'),
  ttsProgressList: document.getElementById('tts-progress-list'),

  metricTtft: document.getElementById('metric-ttft'),
  metricTtfa: document.getElementById('metric-ttfa'),
  metricTps: document.getElementById('metric-tps'),
  metricQueue: document.getElementById('metric-queue'),

  vadProbPill: document.getElementById('vad-prob-pill'),
  visualizerCanvas: document.getElementById('mic-visualizer'),
  visualizerCaption: document.getElementById('visualizer-caption'),
  micDbReadout: document.getElementById('mic-db-readout'),

  liveToggleBtn: document.getElementById('live-toggle-btn'),
  pttBtn: document.getElementById('ptt-btn'),
  interruptBtn: document.getElementById('interrupt-btn'),
  testToneBtn: document.getElementById('test-tone-btn'),

  voiceSelect: document.getElementById('voice-select'),
  speedRange: document.getElementById('speed-range'),
  speedValue: document.getElementById('speed-value'),
  systemPromptInput: document.getElementById('system-prompt-input'),
  applyPromptBtn: document.getElementById('apply-prompt-btn'),
  clearHistoryBtn: document.getElementById('clear-history-btn'),

  transcriptLog: document.getElementById('transcript-log'),
  textPromptForm: document.getElementById('text-prompt-form'),
  textPromptInput: document.getElementById('text-prompt-input'),
  textSendBtn: document.getElementById('text-send-btn'),

  manifestDialog: document.getElementById('manifest-dialog'),
};

/* --------------------------------------------------------------------------
   Application State
   -------------------------------------------------------------------------- */
const state = {
  appState: 'idle', // idle | loading | listening | thinking | speaking
  llmReady: false,
  ttsReady: false,
  initializing: false,
  liveMode: false,
  pttActive: false,

  turnCounter: 0,
  activeTurnId: 0,
  turnStartMs: 0,
  turnFirstTokenMs: null,
  turnFirstAudioMs: null,
  turnLastTps: 0,
  turnPendingSentences: 0,
  llmDoneForTurn: true,

  // Active transcript DOM handles
  activeAssistantNode: null,
  activeAssistantMeta: null,

  // Per-file progress maps
  llmFiles: new Map(),
  ttsFiles: new Map(),
};

/* --------------------------------------------------------------------------
   Workers
   -------------------------------------------------------------------------- */
const llmWorker = new Worker(new URL('./llm.worker.js', import.meta.url), { type: 'module' });
const ttsWorker = new Worker(new URL('./tts.worker.js', import.meta.url), { type: 'module' });

llmWorker.onerror = (err) => {
  const detail = err?.message || 'LLM worker failed to load';
  setWorkerStatus(`Gemma 4 worker error: ${detail}`);
  el.llmReadyBadge.textContent = 'Worker Error';
  el.llmReadyBadge.className = 'pill pill-error';
  state.initializing = false;
  el.initModelsBtn.disabled = false;
  setAppState('idle');
};

ttsWorker.onerror = (err) => {
  const detail = err?.message || 'TTS worker failed to load';
  setWorkerStatus(`Kokoro-82M worker error: ${detail}`);
  el.ttsReadyBadge.textContent = 'Worker Error';
  el.ttsReadyBadge.className = 'pill pill-error';
  state.initializing = false;
  el.initModelsBtn.disabled = false;
  setAppState('idle');
};

/* --------------------------------------------------------------------------
   Gapless 24 kHz AudioContext Scheduler
   -------------------------------------------------------------------------- */
class GaplessAudioScheduler {
  constructor() {
    this.ctx = null;
    this.masterGain = null;
    this.activeSources = new Set();
    this.nextStartTime = 0;
    this.onDrain = null;
  }

  ensureContext() {
    if (!this.ctx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AudioCtx({ sampleRate: OUTPUT_PLAYBACK_RATE });
      this.masterGain = this.ctx.createGain();
      this.masterGain.gain.value = 1.0;
      this.masterGain.connect(this.ctx.destination);
    }
    if (this.ctx.state === 'suspended') {
      this.ctx.resume().catch(() => {});
    }
    return this.ctx;
  }

  schedule(float32Pcm, sampleRate = OUTPUT_PLAYBACK_RATE) {
    const ctx = this.ensureContext();
    if (!float32Pcm || float32Pcm.length === 0) return { startDelayMs: 0, durationMs: 0 };

    // Restore full gain cleanly if previous turn was faded out
    const now = ctx.currentTime;
    this.masterGain.gain.cancelScheduledValues(now);
    this.masterGain.gain.setValueAtTime(1.0, now);

    const buffer = ctx.createBuffer(1, float32Pcm.length, sampleRate);
    buffer.copyToChannel(float32Pcm, 0);

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(this.masterGain);

    // 25 ms initial jitter cushion for the first chunk; subsequent chunks chain gaplessly
    const startAt = Math.max(now + 0.025, this.nextStartTime);
    this.nextStartTime = startAt + buffer.duration;

    this.activeSources.add(source);
    source.onended = () => {
      this.activeSources.delete(source);
      source.disconnect();
      updateQueueTelemetry();
      if (this.activeSources.size === 0 && typeof this.onDrain === 'function') {
        this.onDrain();
      }
    };

    source.start(startAt);
    updateQueueTelemetry();

    return {
      startDelayMs: Math.max(0, (startAt - now) * 1000),
      durationMs: buffer.duration * 1000,
    };
  }

  getQueuedMs() {
    if (!this.ctx || this.activeSources.size === 0) return 0;
    return Math.max(0, Math.round((this.nextStartTime - this.ctx.currentTime) * 1000));
  }

  get isPlaying() {
    return this.activeSources.size > 0;
  }

  stopAll() {
    if (!this.ctx) return;
    const now = this.ctx.currentTime;

    // 15 ms micro-fade prevents speaker pop on sudden barge-in
    try {
      this.masterGain.gain.cancelScheduledValues(now);
      this.masterGain.gain.setValueAtTime(this.masterGain.gain.value, now);
      this.masterGain.gain.linearRampToValueAtTime(0.0001, now + 0.015);
    } catch {
      // Ignore audio param timing edge cases
    }

    const sources = Array.from(this.activeSources);
    this.activeSources.clear();
    this.nextStartTime = 0;

    for (const src of sources) {
      src.onended = null;
      try {
        src.stop(now + 0.018);
      } catch {
        // Source may already be finished
      }
      setTimeout(() => {
        try { src.disconnect(); } catch {}
      }, 30);
    }

    updateQueueTelemetry();
  }
}

const audioScheduler = new GaplessAudioScheduler();
audioScheduler.onDrain = () => {
  if (state.llmDoneForTurn && state.turnPendingSentences <= 0) {
    setAppState(state.liveMode ? 'listening' : 'idle');
  }
};

/* --------------------------------------------------------------------------
   Mic Stream, Visualizer & Fallback Push-to-Talk Recorder
   -------------------------------------------------------------------------- */
let sharedMicStream = null;
let micAudioCtx = null;
let micSourceNode = null;
let micAnalyser = null;
let micFreqBins = null;
let visualizerRaf = 0;

let micVad = null;
let pttChunks = [];
let pttProcessorNode = null;
let pttInputRate = 48000;

async function ensureMicStream() {
  if (sharedMicStream && sharedMicStream.getAudioTracks().some((t) => t.readyState === 'live')) {
    return sharedMicStream;
  }
  sharedMicStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });
  attachVisualizer(sharedMicStream);
  return sharedMicStream;
}

function attachVisualizer(stream) {
  if (!micAudioCtx) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    micAudioCtx = new AudioCtx();
  }
  if (micAudioCtx.state === 'suspended') {
    micAudioCtx.resume().catch(() => {});
  }
  if (micSourceNode) {
    try { micSourceNode.disconnect(); } catch {}
  }
  micSourceNode = micAudioCtx.createMediaStreamSource(stream);
  micAnalyser = micAudioCtx.createAnalyser();
  micAnalyser.fftSize = 128;
  micAnalyser.smoothingTimeConstant = 0.78;
  micFreqBins = new Uint8Array(micAnalyser.frequencyBinCount);
  micSourceNode.connect(micAnalyser);
  startVisualizerLoop();
}

function releaseMicStream() {
  if (micSourceNode) {
    try { micSourceNode.disconnect(); } catch {}
    micSourceNode = null;
  }
  micAnalyser = null;
  if (sharedMicStream) {
    for (const track of sharedMicStream.getTracks()) {
      track.stop();
    }
    sharedMicStream = null;
  }
  el.visualizerCaption.textContent = 'Microphone idle';
  el.micDbReadout.textContent = '0%';
}

function startVisualizerLoop() {
  if (visualizerRaf) return;
  const canvas = el.visualizerCanvas;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const draw = () => {
    visualizerRaf = requestAnimationFrame(draw);

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle baseline
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();

    const barCount = 36;
    const gap = 4;
    const barW = (w - gap * (barCount + 1)) / barCount;

    if (micAnalyser && micFreqBins && (state.liveMode || state.pttActive)) {
      micAnalyser.getByteFrequencyData(micFreqBins);
      let sum = 0;
      for (let i = 0; i < micFreqBins.length; i++) sum += micFreqBins[i];
      const levelPct = Math.min(100, Math.round((sum / (micFreqBins.length * 140)) * 100));
      el.micDbReadout.textContent = `${levelPct}%`;

      for (let i = 0; i < barCount; i++) {
        const binIdx = Math.min(micFreqBins.length - 1, Math.floor((i / barCount) * (micFreqBins.length * 0.75)));
        const norm = micFreqBins[binIdx] / 255;
        const barH = Math.max(4, norm * (h - 24));
        const x = gap + i * (barW + gap);
        const y = (h - barH) / 2;

        ctx.fillStyle =
          state.appState === 'speaking'
            ? '#38bdf8'
            : state.appState === 'thinking'
              ? '#818cf8'
              : '#34d399';
        ctx.beginPath();
        ctx.roundRect(x, y, barW, barH, 3);
        ctx.fill();
      }
    } else {
      // Idle / speaking synthetic subtle wave
      const t = performance.now() * 0.004;
      for (let i = 0; i < barCount; i++) {
        const amp = state.appState === 'speaking' ? 14 : 3;
        const barH = Math.max(4, 6 + Math.abs(Math.sin(t + i * 0.35)) * amp);
        const x = gap + i * (barW + gap);
        const y = (h - barH) / 2;
        ctx.fillStyle =
          state.appState === 'speaking'
            ? 'rgba(56, 189, 248, 0.75)'
            : 'rgba(148, 163, 184, 0.22)';
        ctx.beginPath();
        ctx.roundRect(x, y, barW, barH, 3);
        ctx.fill();
      }
    }
  };

  visualizerRaf = requestAnimationFrame(draw);
}

/**
 * Resample arbitrary mono Float32Array PCM to 16 kHz for Gemma 4 E2B.
 */
function resampleTo16k(input, inputRate) {
  if (inputRate === TARGET_INPUT_RATE) return input;
  const ratio = inputRate / TARGET_INPUT_RATE;
  const outLength = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = input[idx] ?? 0;
    const s1 = input[Math.min(idx + 1, input.length - 1)] ?? s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

/* --------------------------------------------------------------------------
   Hands-Free Silero VAD (@ricky0123/vad-web in AudioWorklet)
   -------------------------------------------------------------------------- */
async function startLiveVAD() {
  if (!window.vad?.MicVAD) {
    setWorkerStatus('Error: @ricky0123/vad-web bundle did not load from CDN.');
    return;
  }

  // CRITICAL for GitHub Pages (no COOP/COEP headers): force single-threaded WASM BEFORE MicVAD.new()
  if (window.ort?.env?.wasm) {
    window.ort.env.wasm.numThreads = 1;
    window.ort.env.wasm.proxy = false;
    window.ort.env.wasm.wasmPaths = ORT_WASM_BASE;
  }

  audioScheduler.ensureContext();
  el.liveToggleBtn.disabled = true;
  el.visualizerCaption.textContent = 'Starting Silero VAD AudioWorklet…';

  try {
    await ensureMicStream();

    if (!micVad) {
      micVad = await window.vad.MicVAD.new({
        model: 'v5',
        processorType: 'AudioWorklet',
        baseAssetPath: VAD_ASSET_BASE,
        onnxWASMBasePath: ORT_WASM_BASE,
        ortConfig: (ort) => {
          if (ort?.env?.wasm) {
            ort.env.wasm.numThreads = 1;
            ort.env.wasm.proxy = false;
            ort.env.wasm.wasmPaths = ORT_WASM_BASE;
          }
        },
        getStream: async () => ensureMicStream(),
        pauseStream: async () => {},
        resumeStream: async () => ensureMicStream(),
        positiveSpeechThreshold: 0.65,
        negativeSpeechThreshold: 0.45,
        minSpeechFrames: 4,
        redemptionFrames: 10,
        preSpeechPadFrames: 5,
        startOnLoad: false,
        onFrameProcessed: (probs) => {
          const p = Math.round((probs?.isSpeech ?? 0) * 100);
          el.vadProbPill.textContent = `VAD: ${p}%`;
          el.vadProbPill.className = p >= 65 ? 'pill pill-ok' : 'pill pill-neutral';
        },
        onSpeechStart: () => {
          el.visualizerCaption.textContent = 'Voice detected — capturing 16 kHz PCM…';
          // Immediate barge-in: cancel active audio playback AND abort ongoing Gemma 4 / Kokoro work
          if (state.appState === 'speaking' || state.appState === 'thinking' || audioScheduler.isPlaying) {
            interruptPipeline('Barge-in detected');
          }
          setAppState('listening');
        },
        onVADMisfire: () => {
          el.visualizerCaption.textContent = 'Listening (hands-free Silero VAD)…';
        },
        onSpeechEnd: (audio16kFloat32) => {
          if (!state.liveMode) return;
          if (!audio16kFloat32 || audio16kFloat32.length < TARGET_INPUT_RATE * 0.25) {
            el.visualizerCaption.textContent = 'Listening (hands-free Silero VAD)…';
            return;
          }
          el.visualizerCaption.textContent = 'Utterance captured — running Gemma 4 E2B…';
          submitAudioTurn(audio16kFloat32);
        },
      });
    }

    await micVad.start();
    state.liveMode = true;
    el.liveToggleBtn.setAttribute('aria-pressed', 'true');
    el.liveToggleBtn.textContent = 'Stop Live Conversation';
    el.visualizerCaption.textContent = 'Listening (hands-free Silero VAD)…';
    setAppState('listening');
  } catch (err) {
    setWorkerStatus(`VAD startup error: ${err?.message || err}`);
    el.visualizerCaption.textContent = 'Microphone / VAD unavailable';
    state.liveMode = false;
    el.liveToggleBtn.setAttribute('aria-pressed', 'false');
    el.liveToggleBtn.textContent = 'Start Live Conversation';
  } finally {
    el.liveToggleBtn.disabled = !(state.llmReady && state.ttsReady);
  }
}

async function stopLiveVAD() {
  state.liveMode = false;
  if (micVad) {
    try { await micVad.pause(); } catch {}
  }
  releaseMicStream();
  el.liveToggleBtn.setAttribute('aria-pressed', 'false');
  el.liveToggleBtn.textContent = 'Start Live Conversation';
  el.vadProbPill.textContent = 'VAD: Off';
  el.vadProbPill.className = 'pill pill-muted';
  if (!audioScheduler.isPlaying && state.llmDoneForTurn) {
    setAppState('idle');
  }
}

/* --------------------------------------------------------------------------
   Fallback Push-to-Talk (Direct 16 kHz Mono PCM Capture)
   -------------------------------------------------------------------------- */
async function startPushToTalk() {
  if (state.pttActive || !state.llmReady || !state.ttsReady) return;
  if (state.liveMode) {
    await stopLiveVAD();
  }

  audioScheduler.ensureContext();
  interruptPipeline('Push-to-talk started');

  try {
    await ensureMicStream();
    pttChunks = [];
    pttInputRate = micAudioCtx.sampleRate;

    // Lightweight inline ScriptProcessor fallback only for manual PTT hold
    // (Hands-free mode uses @ricky0123/vad-web AudioWorklet).
    const bufferSize = 4096;
    pttProcessorNode = micAudioCtx.createScriptProcessor(bufferSize, 1, 1);
    const silentGain = micAudioCtx.createGain();
    silentGain.gain.value = 0;

    pttProcessorNode.onaudioprocess = (ev) => {
      if (!state.pttActive) return;
      const input = ev.inputBuffer.getChannelData(0);
      pttChunks.push(new Float32Array(input));
    };

    micSourceNode.connect(pttProcessorNode);
    pttProcessorNode.connect(silentGain);
    silentGain.connect(micAudioCtx.destination);

    state.pttActive = true;
    el.pttBtn.setAttribute('aria-pressed', 'true');
    el.pttBtn.textContent = 'Recording… Release to Send';
    el.visualizerCaption.textContent = 'Recording Push-to-Talk…';
    setAppState('listening');
  } catch (err) {
    setWorkerStatus(`Microphone error: ${err?.message || err}`);
  }
}

function stopPushToTalk() {
  if (!state.pttActive) return;
  state.pttActive = false;
  el.pttBtn.setAttribute('aria-pressed', 'false');
  el.pttBtn.textContent = 'Hold to Talk (Space)';

  if (pttProcessorNode) {
    try { pttProcessorNode.disconnect(); } catch {}
    pttProcessorNode = null;
  }

  const totalLen = pttChunks.reduce((acc, c) => acc + c.length, 0);
  if (totalLen < pttInputRate * 0.2) {
    el.visualizerCaption.textContent = 'Push-to-talk too short';
    releaseMicStream();
    setAppState('idle');
    return;
  }

  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const chunk of pttChunks) {
    merged.set(chunk, offset);
    offset += chunk.length;
  }
  pttChunks = [];
  releaseMicStream();

  const pcm16k = resampleTo16k(merged, pttInputRate);
  submitAudioTurn(pcm16k);
}

/* --------------------------------------------------------------------------
   Turn Dispatch & Barge-In Cancellation
   -------------------------------------------------------------------------- */
function interruptPipeline(reason = 'Interrupted') {
  const prevTurnId = state.activeTurnId;
  const wasBusy = !state.llmDoneForTurn || state.turnPendingSentences > 0 || audioScheduler.isPlaying;

  audioScheduler.stopAll();
  state.activeTurnId = ++state.turnCounter;
  state.llmDoneForTurn = true;
  state.turnPendingSentences = 0;

  llmWorker.postMessage({ type: 'abort', turnId: prevTurnId });
  ttsWorker.postMessage({ type: 'cancel', turnId: prevTurnId });

  if (wasBusy && state.activeAssistantMeta) {
    const tag = document.createElement('span');
    tag.className = 'turn-interrupted';
    tag.textContent = ` · ${reason}`;
    state.activeAssistantMeta.appendChild(tag);
  }

  state.activeAssistantNode = null;
  state.activeAssistantMeta = null;
  el.interruptBtn.disabled = true;

  if (state.liveMode) {
    setAppState('listening');
  } else {
    setAppState('idle');
  }
}

function submitAudioTurn(audio16kFloat32) {
  audioScheduler.ensureContext();
  interruptPipeline('Superseded');

  const turnId = state.activeTurnId;
  state.turnStartMs = performance.now();
  state.turnFirstTokenMs = null;
  state.turnFirstAudioMs = null;
  state.turnLastTps = 0;
  state.turnPendingSentences = 0;
  state.llmDoneForTurn = false;

  const durationSec = (audio16kFloat32.length / TARGET_INPUT_RATE).toFixed(2);
  appendTurn('user', `Spoken audio (${durationSec}s · ${audio16kFloat32.length.toLocaleString()} samples @ 16 kHz)`);
  createAssistantPlaceholder();

  resetTurnTelemetry();
  setAppState('thinking');
  el.interruptBtn.disabled = false;

  // Transfer PCM buffer zero-copy to Gemma 4 E2B worker
  const transferable = new Float32Array(audio16kFloat32);
  llmWorker.postMessage(
    {
      type: 'generate',
      turnId,
      audio: transferable,
      maxNewTokens: 160,
    },
    [transferable.buffer],
  );
}

function submitTextTurn(text) {
  const clean = text.trim();
  if (!clean || !state.llmReady || !state.ttsReady) return;

  audioScheduler.ensureContext();
  interruptPipeline('Superseded');

  const turnId = state.activeTurnId;
  state.turnStartMs = performance.now();
  state.turnFirstTokenMs = null;
  state.turnFirstAudioMs = null;
  state.turnLastTps = 0;
  state.turnPendingSentences = 0;
  state.llmDoneForTurn = false;

  appendTurn('user', clean);
  createAssistantPlaceholder();

  resetTurnTelemetry();
  setAppState('thinking');
  el.interruptBtn.disabled = false;

  llmWorker.postMessage({
    type: 'generate',
    turnId,
    text: clean,
    maxNewTokens: 160,
  });
}

/**
 * Generates a short 16 kHz spoken-band synthetic test waveform (or submits a quick
 * verification prompt) so users can test the end-to-end audio pipeline without a mic.
 */
function runSyntheticAudioLoopTest() {
  if (!state.llmReady || !state.ttsReady) return;
  submitTextTurn('Say hello in two short sentences and confirm local WebGPU voice streaming works.');
}

/* --------------------------------------------------------------------------
   Worker Message Handlers
   -------------------------------------------------------------------------- */
llmWorker.onmessage = (event) => {
  const msg = event.data || {};
  switch (msg.type) {
    case 'progress':
      updateFileProgress('llm', msg);
      break;

    case 'status':
      setWorkerStatus(msg.message);
      break;

    case 'ready':
      state.llmReady = true;
      el.llmReadyBadge.textContent = 'WebGPU Ready (q4f16)';
      el.llmReadyBadge.className = 'pill pill-ok';
      checkAllModelsReady();
      refreshCacheStatus();
      break;

    case 'token': {
      if (msg.turnId !== state.activeTurnId) return;
      if (state.turnFirstTokenMs === null) {
        state.turnFirstTokenMs = performance.now() - state.turnStartMs;
        el.metricTtft.textContent = `${Math.round(state.turnFirstTokenMs)} ms`;
      }
      if (msg.tokensPerSec > 0) {
        state.turnLastTps = msg.tokensPerSec;
        el.metricTps.textContent = `${msg.tokensPerSec.toFixed(1)} tok/s`;
      }
      if (state.activeAssistantNode) {
        state.activeAssistantNode.textContent = msg.fullText;
        scrollTranscriptToBottom();
      }
      break;
    }

    case 'sentence': {
      if (msg.turnId !== state.activeTurnId) return;
      state.turnPendingSentences += 1;
      ttsWorker.postMessage({
        type: 'synthesize',
        turnId: msg.turnId,
        seq: msg.seq,
        text: msg.text,
        voice: el.voiceSelect.value,
        speed: parseFloat(el.speedRange.value) || 1.0,
      });
      break;
    }

    case 'complete': {
      if (msg.turnId !== state.activeTurnId) return;
      state.llmDoneForTurn = true;
      if (msg.tokensPerSec > 0) {
        state.turnLastTps = msg.tokensPerSec;
        el.metricTps.textContent = `${msg.tokensPerSec.toFixed(1)} tok/s`;
      }
      if (state.activeAssistantNode && msg.text) {
        state.activeAssistantNode.textContent = msg.text;
      }
      updateAssistantTurnStats();
      if (state.turnPendingSentences <= 0 && !audioScheduler.isPlaying) {
        setAppState(state.liveMode ? 'listening' : 'idle');
        el.interruptBtn.disabled = true;
      }
      break;
    }

    case 'aborted':
      break;

    case 'error':
      setWorkerStatus(`Gemma 4 error (${msg.phase || 'runtime'}): ${msg.message}`);
      if (msg.phase === 'init') {
        el.llmReadyBadge.textContent = 'Error';
        el.llmReadyBadge.className = 'pill pill-error';
        state.initializing = false;
        el.initModelsBtn.disabled = false;
        setAppState('idle');
      } else if (msg.turnId === state.activeTurnId) {
        state.llmDoneForTurn = true;
        if (state.activeAssistantNode) {
          state.activeAssistantNode.textContent = `[Error: ${msg.message}]`;
        }
        setAppState(state.liveMode ? 'listening' : 'idle');
      }
      break;
  }
};

ttsWorker.onmessage = (event) => {
  const msg = event.data || {};
  switch (msg.type) {
    case 'progress':
      updateFileProgress('tts', msg);
      break;

    case 'status':
      setWorkerStatus(msg.message);
      break;

    case 'ready':
      state.ttsReady = true;
      el.ttsReadyBadge.textContent = 'WebGPU Ready (fp32)';
      el.ttsReadyBadge.className = 'pill pill-ok';
      checkAllModelsReady();
      refreshCacheStatus();
      break;

    case 'audio': {
      if (msg.turnId !== state.activeTurnId) return;
      state.turnPendingSentences = Math.max(0, state.turnPendingSentences - 1);

      const pcm = msg.pcm instanceof Float32Array ? msg.pcm : new Float32Array(msg.pcm);
      const { startDelayMs } = audioScheduler.schedule(pcm, msg.sampleRate || OUTPUT_PLAYBACK_RATE);

      if (state.turnFirstAudioMs === null) {
        state.turnFirstAudioMs = performance.now() - state.turnStartMs + startDelayMs;
        el.metricTtfa.textContent = `${Math.round(state.turnFirstAudioMs)} ms`;
      }

      setAppState('speaking');
      el.interruptBtn.disabled = false;
      updateAssistantTurnStats();
      break;
    }

    case 'chunk_skipped':
      if (msg.turnId === state.activeTurnId) {
        state.turnPendingSentences = Math.max(0, state.turnPendingSentences - 1);
      }
      break;

    case 'error':
      setWorkerStatus(`Kokoro-82M error (${msg.phase || 'runtime'}): ${msg.message}`);
      if (msg.phase === 'init') {
        el.ttsReadyBadge.textContent = 'Error';
        el.ttsReadyBadge.className = 'pill pill-error';
        state.initializing = false;
        el.initModelsBtn.disabled = false;
        setAppState('idle');
      } else if (msg.turnId === state.activeTurnId) {
        state.turnPendingSentences = Math.max(0, state.turnPendingSentences - 1);
      }
      break;
  }
};

/* --------------------------------------------------------------------------
   UI Helpers & Progress / Cache Management
   -------------------------------------------------------------------------- */
function setAppState(nextState) {
  state.appState = nextState;
  el.stateBadge.dataset.state = nextState;
  const labels = {
    idle: 'Idle',
    loading: 'Loading',
    listening: 'Listening',
    thinking: 'Thinking',
    speaking: 'Speaking',
  };
  el.stateLabel.textContent = labels[nextState] || nextState;
}

function setWorkerStatus(text) {
  el.workerStatusLine.textContent = text;
}

function resetTurnTelemetry() {
  el.metricTtft.textContent = '…';
  el.metricTtfa.textContent = '…';
  el.metricTps.textContent = '…';
  updateQueueTelemetry();
}

function updateQueueTelemetry() {
  el.metricQueue.textContent = `${audioScheduler.getQueuedMs()} ms`;
}

function checkAllModelsReady() {
  if (state.llmReady && state.ttsReady) {
    state.initializing = false;
    el.initModelsBtn.textContent = 'Models Ready';
    el.initModelsBtn.disabled = true;
    el.liveToggleBtn.disabled = false;
    el.pttBtn.disabled = false;
    el.textPromptInput.disabled = false;
    el.textSendBtn.disabled = false;
    el.testToneBtn.disabled = false;
    setWorkerStatus('Gemma 4 E2B (q4f16) and Kokoro-82M (fp32) are loaded on WebGPU. Start Live Conversation or Hold to Talk.');
    setAppState('idle');
  }
}

function updateFileProgress(source, info) {
  const fileMap = source === 'llm' ? state.llmFiles : state.ttsFiles;
  const listEl = source === 'llm' ? el.llmProgressList : el.ttsProgressList;
  const fileKey = info.file || 'model';

  if (fileMap.size === 0) {
    listEl.innerHTML = '';
  }

  let row = fileMap.get(fileKey);
  if (!row) {
    const wrap = document.createElement('div');
    wrap.className = 'file-row';

    const meta = document.createElement('div');
    meta.className = 'file-row-meta';

    const nameSpan = document.createElement('span');
    nameSpan.className = 'file-name';
    nameSpan.textContent = fileKey;

    const pctSpan = document.createElement('span');
    pctSpan.textContent = '0%';

    meta.append(nameSpan, pctSpan);

    const bar = document.createElement('div');
    bar.className = 'file-bar';
    const fill = document.createElement('div');
    fill.className = 'file-bar-fill';
    bar.appendChild(fill);

    wrap.append(meta, bar);
    listEl.appendChild(wrap);

    row = { pctSpan, fill };
    fileMap.set(fileKey, row);
  }

  if (info.status === 'done' || info.status === 'ready') {
    row.fill.style.width = '100%';
    row.fill.classList.add('done');
    row.pctSpan.textContent = '100%';
  } else if (typeof info.progress === 'number') {
    const pct = Math.min(100, Math.max(0, info.progress));
    row.fill.style.width = `${pct.toFixed(1)}%`;
    const sizeText =
      info.loaded && info.total
        ? `${formatBytes(info.loaded)} / ${formatBytes(info.total)}`
        : `${Math.round(pct)}%`;
    row.pctSpan.textContent = sizeText;
  } else if (info.status === 'initiate') {
    row.pctSpan.textContent = 'Fetching…';
  }
}

function formatBytes(bytes) {
  if (!bytes || bytes < 1024) return `${bytes || 0} B`;
  const units = ['KB', 'MB', 'GB'];
  let val = bytes / 1024;
  let u = 0;
  while (val >= 1024 && u < units.length - 1) {
    val /= 1024;
    u += 1;
  }
  return `${val.toFixed(val >= 100 ? 0 : 1)} ${units[u]}`;
}

async function refreshCacheStatus() {
  if (!('caches' in window)) {
    el.cacheStatus.textContent = 'Cache API unavailable';
    el.cacheStatus.className = 'pill pill-warn';
    return;
  }

  try {
    const names = await caches.keys();
    let fileCount = 0;
    let totalBytes = 0;

    for (const name of names) {
      if (!name.includes('transformers') && !name.includes('kokoro')) continue;
      const cache = await caches.open(name);
      const reqs = await cache.keys();
      fileCount += reqs.length;
      for (const req of reqs) {
        const res = await cache.match(req);
        const len = Number(res?.headers?.get('content-length') || 0);
        if (len > 0) totalBytes += len;
      }
    }

    if (fileCount === 0) {
      el.cacheStatus.textContent = 'Cache: Empty';
      el.cacheStatus.className = 'pill pill-muted';
    } else {
      const sizeStr = totalBytes > 0 ? ` · ${formatBytes(totalBytes)}` : '';
      el.cacheStatus.textContent = `Cached: ${fileCount} files${sizeStr}`;
      el.cacheStatus.className = 'pill pill-ok';
    }
  } catch {
    el.cacheStatus.textContent = 'Cache: Unknown';
    el.cacheStatus.className = 'pill pill-muted';
  }
}

async function clearModelCaches() {
  if (!('caches' in window)) return;
  const names = await caches.keys();
  let removed = 0;
  for (const name of names) {
    if (name.includes('transformers') || name.includes('kokoro')) {
      await caches.delete(name);
      removed += 1;
    }
  }
  setWorkerStatus(
    removed > 0
      ? `Cleared ${removed} Cache Storage bucket(s). Models will re-download on next initialization.`
      : 'No cached model buckets found.',
  );
  await refreshCacheStatus();
}

function appendTurn(role, text) {
  const empty = el.transcriptLog.querySelector('.empty-transcript');
  if (empty) empty.remove();

  const wrap = document.createElement('article');
  wrap.className = `turn turn-${role}`;

  const meta = document.createElement('div');
  meta.className = 'turn-meta';
  meta.textContent = role === 'user' ? 'You' : 'Gemma 4 E2B → Kokoro-82M';

  const body = document.createElement('p');
  body.className = 'turn-body';
  body.textContent = text;

  wrap.append(meta, body);
  el.transcriptLog.appendChild(wrap);
  scrollTranscriptToBottom();
  return { wrap, meta, body };
}

function createAssistantPlaceholder() {
  const { meta, body } = appendTurn('assistant', 'Thinking…');
  state.activeAssistantNode = body;
  state.activeAssistantMeta = meta;
}

function updateAssistantTurnStats() {
  if (!state.activeAssistantMeta) return;
  const parts = ['Gemma 4 E2B → Kokoro-82M'];
  if (state.turnFirstTokenMs !== null) parts.push(`TTFT ${Math.round(state.turnFirstTokenMs)} ms`);
  if (state.turnFirstAudioMs !== null) parts.push(`TTFA ${Math.round(state.turnFirstAudioMs)} ms`);
  if (state.turnLastTps > 0) parts.push(`${state.turnLastTps.toFixed(1)} tok/s`);
  state.activeAssistantMeta.textContent = parts.join(' · ');
}

function scrollTranscriptToBottom() {
  el.transcriptLog.scrollTop = el.transcriptLog.scrollHeight;
}

/* --------------------------------------------------------------------------
   WebGPU Probe & Modern Dialog Fallbacks
   -------------------------------------------------------------------------- */
async function probeWebGPU() {
  if (!('gpu' in navigator) || !navigator.gpu) {
    el.webgpuPill.textContent = 'WebGPU Unavailable';
    el.webgpuPill.className = 'pill pill-error';
    setWorkerStatus('WebGPU is required for local Gemma 4 E2B & Kokoro-82M inference. Open this page in Chrome 121+ or Edge 121+.');
    el.initModelsBtn.disabled = true;
    return false;
  }

  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      el.webgpuPill.textContent = 'No GPU Adapter';
      el.webgpuPill.className = 'pill pill-error';
      el.initModelsBtn.disabled = true;
      return false;
    }
    const f16 = adapter.features?.has?.('shader-f16');
    el.webgpuPill.textContent = f16 ? 'WebGPU + FP16 Ready' : 'WebGPU Ready';
    el.webgpuPill.className = 'pill pill-ok';
    return true;
  } catch {
    el.webgpuPill.textContent = 'WebGPU Error';
    el.webgpuPill.className = 'pill pill-error';
    return false;
  }
}

function installDialogFallbacks() {
  // Fallback for browsers without Invoker Commands (command="show-modal" / commandfor)
  if (!('commandForElement' in HTMLButtonElement.prototype)) {
    for (const btn of document.querySelectorAll('button[command="show-modal"][commandfor]')) {
      btn.addEventListener('click', () => {
        const target = document.getElementById(btn.getAttribute('commandfor'));
        if (target && typeof target.showModal === 'function' && !target.open) {
          target.showModal();
        }
      });
    }
  }

  // Fallback for browsers without <dialog closedby="any"> light-dismiss
  if (!('closedBy' in HTMLDialogElement.prototype)) {
    const isOutside = (e, dialog) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    for (const dialog of document.querySelectorAll('dialog[closedby="any"]')) {
      let pressedOutside = false;
      dialog.addEventListener('pointerdown', (e) => {
        pressedOutside = isOutside(e, dialog);
      });
      dialog.addEventListener('pointerup', (e) => {
        if (pressedOutside && isOutside(e, dialog)) dialog.close();
      });
    }
  }
}

/* --------------------------------------------------------------------------
   Event Wiring & Bootstrap
   -------------------------------------------------------------------------- */
el.initModelsBtn.addEventListener('click', () => {
  if (state.initializing) return;
  state.initializing = true;
  el.initModelsBtn.disabled = true;
  el.initModelsBtn.textContent = 'Initializing Workers…';
  setAppState('loading');
  el.llmReadyBadge.textContent = 'Loading…';
  el.llmReadyBadge.className = 'pill pill-warn';
  el.ttsReadyBadge.textContent = 'Loading…';
  el.ttsReadyBadge.className = 'pill pill-warn';

  audioScheduler.ensureContext();
  llmWorker.postMessage({ type: 'init' });
  ttsWorker.postMessage({ type: 'init' });
});

el.clearCacheBtn.addEventListener('click', clearModelCaches);

el.liveToggleBtn.addEventListener('click', async () => {
  if (state.liveMode) {
    await stopLiveVAD();
  } else {
    await startLiveVAD();
  }
});

el.pttBtn.addEventListener('pointerdown', (e) => {
  e.preventDefault();
  startPushToTalk();
});
el.pttBtn.addEventListener('pointerup', stopPushToTalk);
el.pttBtn.addEventListener('pointerleave', () => {
  if (state.pttActive) stopPushToTalk();
});
el.pttBtn.addEventListener('pointercancel', stopPushToTalk);

window.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && !e.repeat) {
    const tag = document.activeElement?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || tag === 'BUTTON') return;
    if (el.manifestDialog?.open) return;
    if (!state.llmReady || !state.ttsReady || state.liveMode) return;
    e.preventDefault();
    startPushToTalk();
  }
});

window.addEventListener('keyup', (e) => {
  if (e.code === 'Space' && state.pttActive) {
    e.preventDefault();
    stopPushToTalk();
  }
});

el.interruptBtn.addEventListener('click', () => interruptPipeline('Stopped by user'));
el.testToneBtn.addEventListener('click', runSyntheticAudioLoopTest);

el.speedRange.addEventListener('input', () => {
  el.speedValue.textContent = `${parseFloat(el.speedRange.value).toFixed(2)}×`;
});

el.applyPromptBtn.addEventListener('click', () => {
  llmWorker.postMessage({ type: 'set_system_prompt', prompt: el.systemPromptInput.value });
  setWorkerStatus('Updated Gemma 4 system prompt for subsequent turns.');
});

el.clearHistoryBtn.addEventListener('click', () => {
  llmWorker.postMessage({ type: 'reset_history' });
  el.transcriptLog.innerHTML =
    '<div class="empty-transcript"><p><strong>Conversation context cleared.</strong></p></div>';
  setWorkerStatus('Conversation history cleared.');
});

el.textPromptForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const value = el.textPromptInput.value;
  if (!value.trim()) return;
  el.textPromptInput.value = '';
  submitTextTurn(value);
});

// Expose lightweight debug hooks for automated browser verification without polluting logic
window.__realtimeVoiceDebug = {
  getState: () => ({ ...state, queuedMs: audioScheduler.getQueuedMs() }),
  submitAudioTurn,
  submitTextTurn,
  interruptPipeline,
};

// Bootstrap
installDialogFallbacks();
probeWebGPU();
refreshCacheStatus();
startVisualizerLoop();
