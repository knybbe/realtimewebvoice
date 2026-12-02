/**
 * tts.worker.js — Dedicated Web Worker for Kokoro-82M Neural Speech Synthesis
 *
 * Stack:
 *   - kokoro-js (Apache-2.0)
 *   - onnx-community/Kokoro-82M-v1.0-ONNX (Apache-2.0, dtype: "fp32", device: "webgpu")
 *
 * NOTE: fp32 precision is required on WebGPU to prevent vocoder ConvTranspose
 * clipping / distortion artifacts.
 *
 * Features a turn-aware cancellable FIFO queue so barge-in immediately drops
 * pending sentences and suppresses stale audio transfer.
 */

import { KokoroTTS } from 'https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/dist/kokoro.web.js';

const MODEL_ID = 'onnx-community/Kokoro-82M-v1.0-ONNX';

let tts = null;
let isLoading = false;
let isProcessing = false;
let cancelledTurnFloor = -1;
const queue = [];

/**
 * Strips markdown formatting that sounds unnatural when spoken aloud.
 */
function sanitizeForSpeech(raw) {
  return String(raw || '')
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\*\*([^*]+)\*\*/g, '$1')
    .replace(/\*([^*]+)\*/g, '$1')
    .replace(/__([^_]+)__/g, '$1')
    .replace(/_([^_]+)_/g, '$1')
    .replace(/^#{1,6}\s+/gm, '')
    .replace(/^\s*[-*•]\s+/gm, '')
    .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
    .replace(/\s+/g, ' ')
    .trim();
}

async function initModel() {
  if (tts) {
    self.postMessage({
      type: 'ready',
      modelId: MODEL_ID,
      voices: extractVoiceList(tts.voices),
    });
    return;
  }
  if (isLoading) return;
  isLoading = true;

  try {
    if (!('gpu' in navigator) || !navigator.gpu) {
      throw new Error('WebGPU is not available in this browser for Kokoro-82M.');
    }

    self.postMessage({
      type: 'status',
      phase: 'loading',
      message: 'Loading Kokoro-82M (fp32 on WebGPU)...',
    });

    const progress_callback = (info) => {
      self.postMessage({
        type: 'progress',
        source: 'tts',
        status: info.status,
        file: info.file ?? info.name ?? 'model',
        progress: typeof info.progress === 'number' ? info.progress : null,
        loaded: typeof info.loaded === 'number' ? info.loaded : null,
        total: typeof info.total === 'number' ? info.total : null,
      });
    };

    tts = await KokoroTTS.from_pretrained(MODEL_ID, {
      dtype: 'fp32',
      device: 'webgpu',
      progress_callback,
    });

    self.postMessage({
      type: 'ready',
      modelId: MODEL_ID,
      dtype: 'fp32',
      device: 'webgpu',
      voices: extractVoiceList(tts.voices),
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

function extractVoiceList(voicesObj) {
  if (!voicesObj || typeof voicesObj !== 'object') return [];
  return Object.entries(voicesObj).map(([id, meta]) => ({
    id,
    name: meta?.name || id,
    language: meta?.language || 'en-us',
    gender: meta?.gender || '',
    grade: meta?.overallGrade || '',
  }));
}

async function drainQueue() {
  if (isProcessing) return;
  isProcessing = true;

  try {
    while (queue.length > 0) {
      const job = queue.shift();
      if (!job) continue;

      if (job.turnId <= cancelledTurnFloor) {
        continue;
      }

      if (!tts) {
        await initModel();
        if (!tts || job.turnId <= cancelledTurnFloor) continue;
      }

      const cleanText = sanitizeForSpeech(job.text);
      if (!cleanText) {
        self.postMessage({
          type: 'chunk_skipped',
          turnId: job.turnId,
          seq: job.seq,
        });
        continue;
      }

      const startMs = performance.now();
      try {
        const result = await tts.generate(cleanText, {
          voice: job.voice || 'af_heart',
          speed: typeof job.speed === 'number' ? job.speed : 1.0,
        });

        // Drop result immediately if the user barged in while Kokoro was synthesizing
        if (job.turnId <= cancelledTurnFloor) {
          continue;
        }

        const pcm =
          result.audio instanceof Float32Array
            ? result.audio
            : new Float32Array(result.audio);

        // Soft peak guard just in case (keeps fp32 pristine while preventing digital > 1.0 clipping)
        let peak = 0;
        for (let i = 0; i < pcm.length; i++) {
          const abs = Math.abs(pcm[i]);
          if (abs > peak) peak = abs;
        }
        if (peak > 0.99) {
          const scale = 0.98 / peak;
          for (let i = 0; i < pcm.length; i++) {
            pcm[i] *= scale;
          }
        }

        const sampleRate = result.sampling_rate || 24000;
        const synthMs = performance.now() - startMs;

        self.postMessage(
          {
            type: 'audio',
            turnId: job.turnId,
            seq: job.seq,
            text: cleanText,
            pcm,
            sampleRate,
            synthMs,
          },
          [pcm.buffer],
        );
      } catch (err) {
        if (job.turnId > cancelledTurnFloor) {
          self.postMessage({
            type: 'error',
            turnId: job.turnId,
            seq: job.seq,
            phase: 'synthesize',
            message: err?.message || String(err),
          });
        }
      }
    }
  } finally {
    isProcessing = false;
  }
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  switch (msg.type) {
    case 'init':
      await initModel();
      break;

    case 'synthesize':
      if (typeof msg.turnId === 'number' && msg.turnId <= cancelledTurnFloor) {
        return;
      }
      queue.push({
        turnId: msg.turnId ?? 0,
        seq: msg.seq ?? 0,
        text: msg.text ?? '',
        voice: msg.voice ?? 'af_heart',
        speed: msg.speed ?? 1.0,
      });
      drainQueue();
      break;

    case 'cancel':
      if (typeof msg.turnId === 'number') {
        cancelledTurnFloor = Math.max(cancelledTurnFloor, msg.turnId);
      }
      queue.length = 0;
      self.postMessage({ type: 'cancelled', turnId: msg.turnId ?? null });
      break;

    default:
      break;
  }
};
