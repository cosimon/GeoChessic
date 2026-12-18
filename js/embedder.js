// Browser-side LCZero ONNX inference via onnxruntime-web (WebGPU with WASM fallback).

import { MODEL_META_URL, MODEL_URL } from "./config.js";

const ORT_WASM_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const CACHE_NAME = "geochessic-models-v1";
const PLANE_ELEMS = 112 * 64;

function softmaxRows(logits, rows) {
  const out = new Float32Array(rows * 3);
  for (let i = 0; i < rows; i++) {
    const base = i * 3;
    const m = Math.max(logits[base], logits[base + 1], logits[base + 2]);
    const e0 = Math.exp(logits[base] - m);
    const e1 = Math.exp(logits[base + 1] - m);
    const e2 = Math.exp(logits[base + 2] - m);
    const s = e0 + e1 + e2;
    out[base] = e0 / s;
    out[base + 1] = e1 / s;
    out[base + 2] = e2 / s;
  }
  return out;
}

async function fetchModelBytesWithCache(url, expectedBytes, onProgress, signal) {
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached) {
        const buf = await cached.arrayBuffer();
        if (!expectedBytes || buf.byteLength === expectedBytes) {
          onProgress?.(buf.byteLength, buf.byteLength, true);
          return new Uint8Array(buf);
        }
      }
    } catch {
      // Ignore cache read failures (e.g., private mode)
    }
  }

  const resp = await fetch(url, { signal });
  if (!resp.ok) {
    throw new Error(`Failed to fetch ONNX model (${resp.status}): ${url}`);
  }

  const total = Number(resp.headers.get("content-length")) || expectedBytes || 0;
  const reader = resp.body?.getReader();
  let bytes;

  if (!reader) {
    const buf = await resp.arrayBuffer();
    bytes = new Uint8Array(buf);
    onProgress?.(bytes.byteLength, bytes.byteLength, false);
  } else {
    const chunks = [];
    let loaded = 0;
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.byteLength;
      onProgress?.(loaded, total || loaded, false);
    }
    bytes = new Uint8Array(loaded);
    let offset = 0;
    for (const c of chunks) {
      bytes.set(c, offset);
      offset += c.byteLength;
    }
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(
        url,
        new Response(bytes, {
          headers: { "Content-Type": "application/octet-stream" },
        })
      );
    } catch {
      // Ignore cache write failures
    }
  }

  return bytes;
}

class BrowserLc0Embedder {
  constructor() {
    this.session = null;
    this.meta = null;
    this.provider = null;
    this.initPromise = null;
  }

  async ensureInitialized({ onProgress = null, signal = null } = {}) {
    if (this.session && this.meta) {
      return { provider: this.provider, meta: this.meta };
    }
    if (this.initPromise) {
      return this.initPromise;
    }

    this.initPromise = this._initInternal({ onProgress, signal }).catch((err) => {
      this.initPromise = null;
      throw err;
    });
    return this.initPromise;
  }

  async _initInternal({ onProgress, signal }) {
    const ort = window.ort;
    if (!ort) {
      throw new Error("onnxruntime-web failed to load from CDN.");
    }

    ort.env.wasm.wasmPaths = ORT_WASM_CDN;
    // Single-threaded WASM avoids COOP/COEP SharedArrayBuffer requirements on GitHub Pages.
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.simd = true;

    const metaResp = await fetch(MODEL_META_URL, { signal });
    if (!metaResp.ok) {
      throw new Error(`Failed to fetch model metadata: HTTP ${metaResp.status}`);
    }
    const meta = await metaResp.json();

    const modelBytes = await fetchModelBytesWithCache(
      MODEL_URL,
      meta.size_bytes,
      (loaded, total, fromCache) => {
        const mbDone = (loaded / 1e6).toFixed(1);
        const mbTot = (total / 1e6).toFixed(1);
        const msg = fromCache
          ? `Loaded cached neural net (${mbTot} MB)...`
          : `Downloading neural net (${mbDone} / ${mbTot} MB)...`;
        onProgress?.(loaded, total, msg);
      },
      signal
    );

    if (signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }

    const candidates = [];
    if (typeof navigator !== "undefined" && navigator.gpu) {
      candidates.push("webgpu");
    }
    candidates.push("wasm");

    let lastErr = null;
    for (const ep of candidates) {
      let sess = null;
      try {
        onProgress?.(1, 1, `Initializing ${ep.toUpperCase()} inference session...`);
        sess = await ort.InferenceSession.create(modelBytes, {
          executionProviders: [ep],
          graphOptimizationLevel: "all",
        });

        // 1-position warmup smoke test to catch WebGPU shader failures early
        const dummyData = new Float32Array(PLANE_ELEMS);
        dummyData.fill(1.0, 111 * 64, 112 * 64);
        const inp = new ort.Tensor("float32", dummyData, [1, 112, 8, 8]);
        const outputs = await sess.run({ [meta.input_name]: inp });
        const wdlT = outputs[meta.wdl_output];
        const embT = outputs[meta.embedding_output];
        const wdlData = await wdlT.getData();
        const embData = await embT.getData();

        const finite =
          wdlData.length === 3 &&
          embData.length === meta.embedding_dim &&
          Number.isFinite(wdlData[0]) &&
          Number.isFinite(embData[0]);

        inp.dispose?.();
        wdlT.dispose?.();
        embT.dispose?.();

        if (!finite) {
          throw new Error(`Warmup produced non-finite output on ${ep}`);
        }

        this.session = sess;
        this.meta = meta;
        this.provider = ep;
        return { provider: ep, meta };
      } catch (err) {
        lastErr = err;
        try {
          await sess?.release?.();
        } catch {
          // ignore
        }
        console.warn(`[GeoChessic] ${ep} init failed, trying fallback:`, err);
      }
    }

    throw new Error(`Could not initialize ONNX Runtime Web: ${lastErr?.message || lastErr}`);
  }

  async inferBatch(
    planesFlat,
    count,
    { batchSize = null, onProgress = null, signal = null } = {}
  ) {
    await this.ensureInitialized({ signal });
    const ort = window.ort;
    const dim = this.meta.embedding_dim;

    if (count === 0) {
      return {
        embeddings: new Float32Array(0),
        wdl: new Float32Array(0),
      };
    }

    const effBatch = batchSize || (this.provider === "webgpu" ? 16 : 4);
    const embeddings = new Float32Array(count * dim);
    const wdl = new Float32Array(count * 3);

    for (let start = 0; start < count; start += effBatch) {
      if (signal?.aborted) {
        throw new DOMException("Aborted", "AbortError");
      }

      const curBatch = Math.min(effBatch, count - start);
      const slice = planesFlat.subarray(start * PLANE_ELEMS, (start + curBatch) * PLANE_ELEMS);
      // Copy slice if needed so ort.Tensor owns a tight buffer
      const chunk = new Float32Array(slice);
      const inpTensor = new ort.Tensor("float32", chunk, [curBatch, 112, 8, 8]);

      const outputs = await this.session.run({ [this.meta.input_name]: inpTensor });
      const wdlTensor = outputs[this.meta.wdl_output];
      const embTensor = outputs[this.meta.embedding_output];

      const wdlRaw = await wdlTensor.getData();
      const embRaw = await embTensor.getData();

      const wdlBatch = this.meta.wdl_is_softmax
        ? wdlRaw
        : softmaxRows(wdlRaw, curBatch);

      wdl.set(wdlBatch, start * 3);
      embeddings.set(embRaw, start * dim);

      inpTensor.dispose?.();
      wdlTensor.dispose?.();
      embTensor.dispose?.();

      onProgress?.(Math.min(count, start + curBatch), count);
      // Yield between batches so UI stays responsive and Cancel clicks register
      await new Promise((r) => setTimeout(r, 0));
    }

    return { embeddings, wdl };
  }
}

export const embedder = new BrowserLc0Embedder();
