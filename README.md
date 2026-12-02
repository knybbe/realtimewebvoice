# Realtime Web Voice

Zero-backend, static-hostable (GitHub Pages compatible) realtime browser voice assistant running **100% locally on WebGPU** with a strictly commercially permissive open-weight stack.

- **Live Demo:** https://knybbe.github.io/realtimewebvoice/
- **Newborg Labs Hub:** https://knybbe.github.io/newborg-labs/

## Approved Stack & SPDX License Manifest

Every model and runtime package is commercially permissive (**Apache-2.0**, **MIT**, or **ISC**). No GPL/AGPL libraries and no non-commercial weights are used.

| Component | Role & Runtime Configuration | SPDX License |
| :--- | :--- | :--- |
| [`onnx-community/gemma-4-E2B-it-ONNX`](https://huggingface.co/onnx-community/gemma-4-E2B-it-ONNX) | Direct 16 kHz Audio-In + Reasoning (`dtype: "q4f16"`, `device: "webgpu"`) | `Apache-2.0` |
| [`onnx-community/Kokoro-82M-v1.0-ONNX`](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) | 24 kHz Neural Speech Synthesis (`dtype: "fp32"`, `device: "webgpu"` — `fp32` prevents WebGPU vocoder clipping) | `Apache-2.0` |
| [`@huggingface/transformers` v4](https://www.npmjs.com/package/@huggingface/transformers) | Browser ONNX multimodal pipeline, `TextStreamer`, `InterruptableStoppingCriteria` | `Apache-2.0` |
| [`kokoro-js`](https://www.npmjs.com/package/kokoro-js) | Kokoro-82M WebGPU runtime + `phonemizer.js` (`Apache-2.0`) | `Apache-2.0` |
| [Silero VAD v5](https://github.com/snakers4/silero-vad) | 16 kHz speech start/end detection & barge-in | `MIT` |
| [`@ricky0123/vad-web`](https://www.npmjs.com/package/@ricky0123/vad-web) | `AudioWorklet` 16 kHz PCM capture & Silero VAD harness | `ISC` |
| [`onnxruntime-web`](https://www.npmjs.com/package/onnxruntime-web) | WebGPU + single-threaded WASM (`numThreads = 1`) execution backend | `MIT` |

## Architecture

```text
Mic (16 kHz Mono PCM via @ricky0123/vad-web AudioWorklet + Silero VAD v5)
  │
  ├─ onSpeechStart (Barge-In) ──► 15 ms Gain Fade + Stop AudioBufferSourceNodes
  │                               + llm.worker.js abort (InterruptableStoppingCriteria)
  │                               + tts.worker.js cancel queue
  │
  └─ onSpeechEnd (Float32Array 16 kHz PCM)
        │  zero-copy ArrayBuffer transfer
        ▼
  [llm.worker.js]  Gemma 4 E2B (q4f16 · WebGPU)
        │  messages: system + user [text first, audio second]
        │  TextStreamer → sentence boundary splitter (., ?, !)
        ▼
  [tts.worker.js]  Kokoro-82M (fp32 · WebGPU)
        │  24 kHz Float32Array PCM (zero-copy transfer)
        ▼
  [app.js]  Single AudioContext 24 kHz Gapless Scheduler (AudioBufferSourceNode timeline)
```

### Static Hosting & GitHub Pages Compatibility

- **Zero build step required:** Pure static ES modules (`index.html`, `app.js`, `llm.worker.js`, `tts.worker.js`, `styles.css`).
- **No COOP/COEP or `SharedArrayBuffer` dependency:** Both `llm.worker.js` and `app.js` configure `numThreads = 1` and `proxy = false` on ONNX Runtime WASM before session creation, so standard GitHub Pages headers work without cross-origin isolation.
- **Persistent browser caching:** Weights are cached automatically via Cache Storage (`transformers-cache` and `kokoro-voices`), with a live Cache Storage indicator and one-click clear button in the UI.

## Local Development

Serve the directory over any static HTTP server (no special headers needed):

```bash
python -m http.server 8080
```

Then open `http://localhost:8080` in a WebGPU-enabled browser (Chrome 121+, Edge 121+, or Safari 26+ with WebGPU).

## License

Application source code is released under the [MIT License](LICENSE).
