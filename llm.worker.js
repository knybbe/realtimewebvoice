/**
 * llm.worker.js — Dedicated Web Worker for Gemma 4 E2B (Audio-In + Reasoning)
 *
 * Stack:
 *   - @huggingface/transformers (v4+, Apache-2.0)
 *   - onnx-community/gemma-4-E2B-it-ONNX (Apache-2.0, dtype: "q4f16", device: "webgpu")
 *
 * Runs shader compilation and autoregressive decoding off the main thread so UI
 * rendering, VAD capture, and 24 kHz AudioContext scheduling never stutter.
 */

import * as Transformers from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js';

const {
  AutoProcessor,
  TextStreamer,
  InterruptableStoppingCriteria,
  env,
} = Transformers;

// Prefer AutoModelForMultimodalLM when exported, falling back to Gemma4ForConditionalGeneration / AutoModelForImageTextToText.
const AutoModelForMultimodalLM =
  Transformers.AutoModelForMultimodalLM ??
  Transformers.Gemma4ForConditionalGeneration ??
  Transformers.AutoModelForImageTextToText;

const MODEL_ID = 'onnx-community/gemma-4-E2B-it-ONNX';

// GitHub Pages compatibility: no COOP/COEP headers -> disable multi-threaded SharedArrayBuffer WASM proxy.
env.allowLocalModels = false;
env.useBrowserCache = true;
if (env.backends?.onnx?.wasm) {
  env.backends.onnx.wasm.numThreads = 1;
  env.backends.onnx.wasm.proxy = false;
}

const DEFAULT_SYSTEM_PROMPT =
  'You are a fast, friendly, concise voice assistant running 100% locally in the user\'s browser on WebGPU. ' +
  'Respond in natural spoken English using 1 to 3 short sentences. Avoid markdown, bullet points, code blocks, or emojis.';

const AUDIO_USER_INSTRUCTION =
  'Listen to the user\'s spoken audio and reply directly and concisely in natural spoken English.';

let processor = null;
let model = null;
let isLoading = false;
let isGenerating = false;
let activeTurnId = 0;
let stoppingCriteria = null;
let conversationHistory = [];
let systemPrompt = DEFAULT_SYSTEM_PROMPT;

const MAX_HISTORY_TURNS = 6; // Keep recent turns bounded for low latency and WebGPU VRAM stability

/**
 * Splits a streaming text buffer into complete sentences while avoiding
 * false splits on common abbreviations (Dr., Mr., e.g.) or decimal numbers (3.14).
 */
class SentenceStreamSplitter {
  constructor() {
    this.buffer = '';
    this.emittedCount = 0;
  }

  push(chunk) {
    this.buffer += chunk;
    const ready = [];

    // Match sentence-ending punctuation followed by whitespace (or closing quote + whitespace)
    const boundaryRe = /([.!?]["')\]]?)(\s+)/g;
    let lastCut = 0;
    let match;

    while ((match = boundaryRe.exec(this.buffer)) !== null) {
      const endIdx = match.index + match[1].length;
      const candidate = this.buffer.slice(lastCut, endIdx).trim();

      if (!candidate) continue;

      // Avoid splitting on decimals (e.g., "3.14") or short abbreviations ("Dr.", "Mr.", "e.g.", "U.S.")
      const endsWithPeriod = match[1].endsWith('.');
      if (endsWithPeriod) {
        const abbrevRe = /(?:^|\s)(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e|U\.S|U\.K|[A-Z])\.$/i;
        if (abbrevRe.test(candidate)) {
          continue;
        }
        // Avoid splitting on numbered list prefixes like "1."
        if (/^\d+\.$/.test(candidate)) {
          continue;
        }
      }

      // Require at least a few characters before emitting to avoid awkward micro-clips
      if (candidate.length >= 6 || this.emittedCount === 0) {
        ready.push(candidate);
        this.emittedCount += 1;
        lastCut = endIdx + match[2].length;
      }
    }

    if (lastCut > 0) {
      this.buffer = this.buffer.slice(lastCut);
    }

    return ready;
  }

  flush() {
    const tail = this.buffer.trim();
    this.buffer = '';
    return tail ? [tail] : [];
  }
}

async function checkWebGPU() {
  if (!('gpu' in navigator) || !navigator.gpu) {
    throw new Error('WebGPU is not available in this browser. Use Chrome 121+, Edge 121+, or a WebGPU-enabled browser.');
  }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) {
    throw new Error('No compatible WebGPU adapter was found on this device.');
  }
  const hasF16 = adapter.features?.has?.('shader-f16') ?? false;
  return { hasF16 };
}

async function initModel() {
  if (model && processor) {
    self.postMessage({ type: 'ready', modelId: MODEL_ID });
    return;
  }
  if (isLoading) return;
  isLoading = true;

  try {
    const { hasF16 } = await checkWebGPU();
    self.postMessage({
      type: 'status',
      phase: 'loading',
      message: hasF16
        ? 'Loading Gemma 4 E2B (q4f16 on WebGPU with shader-f16)...'
        : 'Loading Gemma 4 E2B (q4f16 on WebGPU)...',
    });

    const progress_callback = (info) => {
      self.postMessage({
        type: 'progress',
        source: 'llm',
        status: info.status,
        file: info.file ?? info.name ?? 'model',
        progress: typeof info.progress === 'number' ? info.progress : null,
        loaded: typeof info.loaded === 'number' ? info.loaded : null,
        total: typeof info.total === 'number' ? info.total : null,
      });
    };

    processor = await AutoProcessor.from_pretrained(MODEL_ID, {
      progress_callback,
    });

    model = await AutoModelForMultimodalLM.from_pretrained(MODEL_ID, {
      dtype: 'q4f16',
      device: 'webgpu',
      progress_callback,
    });

    self.postMessage({
      type: 'ready',
      modelId: MODEL_ID,
      dtype: 'q4f16',
      device: 'webgpu',
      hasF16,
    });
  } catch (err) {
    self.postMessage({
      type: 'error',
      phase: 'init',
      message: err?.message || String(err),
    });
  } finally {
    isLoading = false;
  }
}

async function runGeneration({ turnId, audio = null, text = null, maxNewTokens = 160 }) {
  if (!model || !processor) {
    self.postMessage({
      type: 'error',
      turnId,
      phase: 'generate',
      message: 'Gemma 4 E2B is not initialized yet.',
    });
    return;
  }

  // If another turn was still running, interrupt it first
  if (stoppingCriteria) {
    stoppingCriteria.interrupt();
  }

  activeTurnId = turnId;
  isGenerating = true;
  stoppingCriteria = new InterruptableStoppingCriteria();

  const genStartMs = performance.now();
  let firstTokenMs = null;
  let tokenCount = 0;
  let fullResponse = '';
  let sentenceSeq = 0;
  const splitter = new SentenceStreamSplitter();

  try {
    // Build chat messages: system prompt + bounded history + user turn
    // Audio turns strictly follow: text instruction FIRST, audio SECOND in content array.
    const userMessage = audio
      ? {
          role: 'user',
          content: [
            { type: 'text', text: text || AUDIO_USER_INSTRUCTION },
            { type: 'audio' },
          ],
        }
      : {
          role: 'user',
          content: [{ type: 'text', text: text || 'Hello!' }],
        };

    const messages = [
      { role: 'system', content: systemPrompt },
      ...conversationHistory.slice(-MAX_HISTORY_TURNS * 2),
      userMessage,
    ];

    const prompt = processor.apply_chat_template(messages, {
      enable_thinking: false,
      add_generation_prompt: true,
    });

    // Gemma4Processor signature: processor(text, images = null, audio = null, options = {})
    const audioPcm = audio instanceof Float32Array ? audio : audio ? new Float32Array(audio) : null;
    const inputs = await processor(prompt, null, audioPcm, {
      add_special_tokens: false,
    });

    if (activeTurnId !== turnId) {
      return;
    }

    const streamer = new TextStreamer(processor.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      token_callback_function: () => {
        if (activeTurnId !== turnId) return;
        const now = performance.now();
        if (firstTokenMs === null) {
          firstTokenMs = now;
        }
        tokenCount += 1;
      },
      callback_function: (chunk) => {
        if (activeTurnId !== turnId || !chunk) return;
        const now = performance.now();
        if (firstTokenMs === null) {
          firstTokenMs = now;
        }

        fullResponse += chunk;

        const decodeElapsedSec = Math.max((now - firstTokenMs) / 1000, 0.001);
        const tokensPerSec = tokenCount > 1 ? (tokenCount - 1) / decodeElapsedSec : 0;

        self.postMessage({
          type: 'token',
          turnId,
          chunk,
          fullText: fullResponse,
          ttftMs: firstTokenMs - genStartMs,
          tokenCount,
          tokensPerSec,
        });

        const completedSentences = splitter.push(chunk);
        for (const sentence of completedSentences) {
          self.postMessage({
            type: 'sentence',
            turnId,
            seq: sentenceSeq++,
            text: sentence,
          });
        }
      },
    });

    await model.generate({
      ...inputs,
      max_new_tokens: maxNewTokens,
      do_sample: false,
      streamer,
      stopping_criteria: stoppingCriteria,
    });

    const aborted = activeTurnId !== turnId || Boolean(stoppingCriteria?.interrupted);

    if (!aborted) {
      const remaining = splitter.flush();
      for (const sentence of remaining) {
        self.postMessage({
          type: 'sentence',
          turnId,
          seq: sentenceSeq++,
          text: sentence,
        });
      }

      const endMs = performance.now();
      const ttftMs = firstTokenMs !== null ? firstTokenMs - genStartMs : endMs - genStartMs;
      const decodeSec = firstTokenMs !== null ? Math.max((endMs - firstTokenMs) / 1000, 0.001) : 0.001;
      const tokensPerSec = tokenCount > 1 ? (tokenCount - 1) / decodeSec : tokenCount / decodeSec;

      const trimmedResponse = fullResponse.trim();
      if (trimmedResponse) {
        conversationHistory.push(
          {
            role: 'user',
            content: audio ? '[Spoken voice message]' : (text || ''),
          },
          {
            role: 'assistant',
            content: trimmedResponse,
          },
        );
      }

      self.postMessage({
        type: 'complete',
        turnId,
        text: trimmedResponse,
        ttftMs,
        totalMs: endMs - genStartMs,
        tokenCount,
        tokensPerSec,
        sentenceCount: sentenceSeq,
      });
    } else {
      self.postMessage({
        type: 'aborted',
        turnId,
        partialText: fullResponse.trim(),
      });
    }
  } catch (err) {
    const aborted = activeTurnId !== turnId || Boolean(stoppingCriteria?.interrupted);
    if (aborted || err?.name === 'AbortError') {
      self.postMessage({
        type: 'aborted',
        turnId,
        partialText: fullResponse.trim(),
      });
    } else {
      self.postMessage({
        type: 'error',
        turnId,
        phase: 'generate',
        message: err?.message || String(err),
      });
    }
  } finally {
    if (activeTurnId === turnId) {
      isGenerating = false;
    }
  }
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  switch (msg.type) {
    case 'init':
      await initModel();
      break;

    case 'generate':
      await runGeneration({
        turnId: msg.turnId,
        audio: msg.audio ?? null,
        text: msg.text ?? null,
        maxNewTokens: msg.maxNewTokens ?? 160,
      });
      break;

    case 'abort':
      if (typeof msg.turnId === 'number') {
        activeTurnId = Math.max(activeTurnId, msg.turnId) + 0.5;
      } else {
        activeTurnId += 0.5;
      }
      if (stoppingCriteria) {
        stoppingCriteria.interrupt();
      }
      break;

    case 'set_system_prompt':
      if (typeof msg.prompt === 'string' && msg.prompt.trim()) {
        systemPrompt = msg.prompt.trim();
      }
      break;

    case 'reset_history':
      conversationHistory = [];
      self.postMessage({ type: 'history_reset' });
      break;

    default:
      break;
  }
};
