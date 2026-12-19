// Compact dataset codec (IEEE 754 Float16 base64), gzip IndexedDB persistence, and deduplicated game union.

import { DATA_INDEX_URL, METRICS } from "./config.js";
import { buildAdjacencyFromEdges } from "./manifold.js";
import { annotateDatasetTags } from "./tags.js";

const DB_NAME = "geochessic-spa-db";
const DB_VERSION = 2;
const STORE_DATASETS = "datasets";
const STORE_GAMES = "games";

function roundN(v, decimals) {
  const f = Math.pow(10, decimals);
  return Math.round(v * f) / f;
}

// IEEE 754 binary16 -> float32
function float16BitsToFloat32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;

  if (e === 0) {
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  }
  if (e === 0x1f) {
    return f ? NaN : (s ? -Infinity : Infinity);
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

// float32 -> IEEE 754 binary16
const _f32View = new Float32Array(1);
const _u32View = new Uint32Array(_f32View.buffer);

function float32ToFloat16Bits(val) {
  _f32View[0] = val;
  const x = _u32View[0];
  const sign = (x >> 16) & 0x8000;
  let mant = x & 0x007fffff;
  let exp = (x >> 23) & 0xff;

  if (exp === 0xff) {
    return sign | 0x7c00 | (mant ? 1 : 0);
  }
  exp = exp - 127 + 15;
  if (exp >= 31) {
    return sign | 0x7c00;
  }
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >> (1 - exp);
    if (mant & 0x00001000) mant += 0x00002000;
    return sign | (mant >> 13);
  }
  if (mant & 0x00001000) {
    mant += 0x00002000;
    if (mant & 0x00800000) {
      mant = 0;
      exp += 1;
    }
  }
  if (exp >= 31) return sign | 0x7c00;
  return sign | (exp << 10) | (mant >> 13);
}

export function encodeFloat16Base64(float32Arr) {
  const bytes = new Uint8Array(float32Arr.length * 2);
  const dv = new DataView(bytes.buffer);
  for (let i = 0; i < float32Arr.length; i++) {
    dv.setUint16(i * 2, float32ToFloat16Bits(float32Arr[i]), true);
  }
  let bin = "";
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    bin += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(bin);
}

export function decodeFloat16Base64(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  const count = bytes.length >> 1;
  const out = new Float32Array(count);
  const dv = new DataView(bytes.buffer);
  for (let i = 0; i < count; i++) {
    out[i] = float16BitsToFloat32(dv.getUint16(i * 2, true));
  }
  return out;
}

// Native gzip compression helpers (browser + Node 18+)
async function readAllChunks(readable) {
  const reader = readable.getReader();
  const chunks = [];
  let total = 0;
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    chunks.push(value);
    total += value.byteLength;
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out;
}

export async function compressJson(obj) {
  const rawBytes = new TextEncoder().encode(JSON.stringify(obj));
  if (typeof CompressionStream !== "undefined") {
    try {
      const cs = new CompressionStream("gzip");
      const writer = cs.writable.getWriter();
      writer.write(rawBytes);
      writer.close();
      const gzBytes = await readAllChunks(cs.readable);
      return { codec: "gzip", compressed: gzBytes, rawBytesLength: rawBytes.byteLength };
    } catch {
      // Fall back to raw UTF-8 if gzip stream is unavailable
    }
  }
  return { codec: "raw", compressed: rawBytes, rawBytesLength: rawBytes.byteLength };
}

export async function decompressJson(codec, bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  if (codec === "gzip") {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("DecompressionStream('gzip') is not supported in this runtime");
    }
    const ds = new DecompressionStream("gzip");
    const writer = ds.writable.getWriter();
    writer.write(u8);
    writer.close();
    const out = await readAllChunks(ds.readable);
    return JSON.parse(new TextDecoder().decode(out));
  }
  return JSON.parse(new TextDecoder().decode(u8));
}

// Canonical user/platform keys & deduplicated game union helpers
export function normalizeUserKey(username) {
  return (username || "").trim().toLowerCase();
}

export function normalizePlatform(platform) {
  return platform === "chesscom" ? "chesscom" : "lichess";
}

export function normalizeDatasetKey(username, platform = "lichess") {
  const userKey = normalizeUserKey(username);
  return normalizePlatform(platform) === "chesscom" ? `chesscom:${userKey}` : userKey;
}

export function compactLichessGame(game) {
  const players = game.players || {};
  const compactPlayer = (p) => ({
    rating: p?.rating ?? null,
    user: p?.user?.name ? { name: p.user.name } : undefined,
  });

  const out = {
    id: game.id || "",
    createdAt: game.createdAt || 0,
    perf: game.perf || "",
    variant: game.variant || "standard",
    players: {
      white: compactPlayer(players.white),
      black: compactPlayer(players.black),
    },
    moves: (game.moves || "").trim(),
  };
  if (game.source) out.source = game.source;
  if (game.url) out.url = game.url;
  if (game.winner) out.winner = game.winner;
  if (game.initialFen && game.initialFen !== "startpos") out.initialFen = game.initialFen;
  if (game.opening) {
    out.opening = {
      eco: game.opening.eco || "",
      name: game.opening.name || "Unknown Opening",
    };
  }
  return out;
}

export const compactGame = compactLichessGame;

export function gameUniqueKey(game) {
  if (game?.id) return String(game.id);
  const w = game?.players?.white?.user?.name || "";
  const b = game?.players?.black?.user?.name || "";
  const prefix = (game?.moves || "").slice(0, 24);
  return `${game?.createdAt || 0}:${w}:${b}:${prefix}`;
}

/**
 * Union existing and incoming games without duplicating any game by ID.
 */
export function mergeGamesById(existingGames = [], incomingGames = []) {
  const byId = new Map();
  for (const g of existingGames) {
    if (!g || !g.moves) continue;
    const compacted = compactLichessGame(g);
    byId.set(gameUniqueKey(compacted), compacted);
  }
  const existingCount = byId.size;

  let addedCount = 0;
  let duplicateCount = 0;
  let fetchedCount = 0;

  for (const g of incomingGames) {
    if (!g || !g.moves) continue;
    fetchedCount++;
    const compacted = compactLichessGame(g);
    const key = gameUniqueKey(compacted);
    if (byId.has(key)) {
      duplicateCount++;
    } else {
      byId.set(key, compacted);
      addedCount++;
    }
  }

  const games = Array.from(byId.values()).sort((a, b) => (b.createdAt || 0) - (a.createdAt || 0));
  return {
    games,
    addedCount,
    duplicateCount,
    existingCount,
    fetchedCount,
  };
}

/**
 * Hydrate a compact JSON dataset into ready-to-query in-memory structures.
 */
export function hydrateDataset(raw, source = "prebaked") {
  annotateDatasetTags(raw);
  const n = raw.positions.length;
  const embeddingDim = raw.summary.embedding_dim;
  const unitEmbeddings = decodeFloat16Base64(raw.unit_embeddings_f16_b64);
  const adj = buildAdjacencyFromEdges(n, raw.edges);
  const bridgeEdgeSet = new Set(
    (raw.bridge_edges || []).map(([u, v]) => (u < v ? `${u},${v}` : `${v},${u}`))
  );
  const clusterTitleMap = new Map();
  const clusterById = new Map();
  for (const c of raw.clusters || []) {
    clusterTitleMap.set(c.cluster_id, c.title || `Cluster ${c.cluster_id}`);
    clusterById.set(c.cluster_id, c);
  }

  return {
    source,
    summary: raw.summary,
    positions: raw.positions,
    coords: raw.coords,
    clusterLabels: raw.cluster_labels,
    hotspotScores: raw.hotspot_scores,
    hotspots: raw.hotspots,
    clusters: raw.clusters,
    clusterTitleMap,
    clusterById,
    edges: raw.edges,
    bridgeEdges: raw.bridge_edges || [],
    bridgeEdgeSet,
    adj,
    unitEmbeddings,
    embeddingDim,
  };
}

/**
 * Build overview payload matching the UI expectations for a given metric.
 */
export function buildOverviewView(dataset, metric = "wdl_drop_3") {
  const hotspotMetric = METRICS.includes(metric) ? metric : "wdl_drop_3";
  const hsScores = dataset.hotspotScores[hotspotMetric];
  const { umap_2d, isomap_2d, umap_3d, isomap_3d } = dataset.coords;
  const positions = dataset.positions;

  const points = new Array(positions.length);
  for (let i = 0; i < positions.length; i++) {
    const p = positions[i];
    points[i] = {
      id: i,
      umap_x: umap_2d[i][0],
      umap_y: umap_2d[i][1],
      iso_x: isomap_2d[i][0],
      iso_y: isomap_2d[i][1],
      umap_3d_x: umap_3d[i][0],
      umap_3d_y: umap_3d[i][1],
      umap_3d_z: umap_3d[i][2],
      iso_3d_x: isomap_3d[i][0],
      iso_3d_y: isomap_3d[i][1],
      iso_3d_z: isomap_3d[i][2],
      metric_value: p[metric],
      hotspot_score: hsScores[i],
      cluster_id: dataset.clusterLabels[i],
      cluster_title: dataset.clusterTitleMap?.get(dataset.clusterLabels[i]) || null,
      domain_tags: p.domain_tags || [],
      opening: p.opening_name,
      ply: p.ply,
      move_number: p.move_number,
      player_color: p.player_color,
      expected_before: p.expected_before,
      wdl_drop_3: p.wdl_drop_3,
      outcome_residual: p.outcome_residual,
      wdl_drop_1: p.wdl_drop_1,
      is_decided: p.is_decided,
      actual_score: p.actual_score,
    };
  }

  const hotspots = (dataset.hotspots[hotspotMetric] || []).map((h) => {
    const pos = positions[h.prototype_idx];
    return {
      ...h,
      fen: pos.fen,
      player_color: pos.player_color,
      played_move_uci: pos.played_move_uci,
      played_move_san: pos.played_move_san,
      ply: pos.ply,
      move_number: pos.move_number,
      game_id: pos.game_id,
    };
  });

  const clusters = (dataset.clusters || []).map((c) => {
    const pos = positions[c.medoid_idx];
    return {
      ...c,
      medoid_fen: pos.fen,
      medoid_color: pos.player_color,
    };
  });

  return {
    source: dataset.source,
    summary: dataset.summary,
    metric,
    hotspot_metric: hotspotMetric,
    points,
    edges: dataset.edges,
    hotspots,
    clusters,
  };
}

/**
 * Convert typed-array manifold fit output into compact JSON-serializable schema.
 */
export function dehydrateDataset({
  summary,
  positions,
  manifold,
  hotspotScores,
  hotspotsByMetric,
}) {
  const n = positions.length;
  const toPairs = (arr, dim) => {
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
      const row = new Array(dim);
      for (let d = 0; d < dim; d++) row[d] = roundN(arr[i * dim + d], 4);
      out[i] = row;
    }
    return out;
  };

  const hsOut = {};
  for (const m of METRICS) {
    const src = hotspotScores[m];
    const arr = new Array(n);
    for (let i = 0; i < n; i++) arr[i] = roundN(src[i], 4);
    hsOut[m] = arr;
  }

  return {
    format_version: 1,
    summary,
    positions,
    coords: {
      umap_2d: toPairs(manifold.umap2d, 2),
      isomap_2d: toPairs(manifold.isomap2d, 2),
      umap_3d: toPairs(manifold.umap3d, 3),
      isomap_3d: toPairs(manifold.isomap3d, 3),
    },
    cluster_labels: Array.from(manifold.clusterLabels),
    hotspot_scores: hsOut,
    hotspots: hotspotsByMetric,
    clusters: manifold.clusters,
    edges: manifold.edges.map(([u, v, w]) => [u, v, roundN(w, 5)]),
    bridge_edges: manifold.bridgeEdges,
    unit_embeddings_f16_b64: encodeFloat16Base64(manifold.unitEmbeddings),
  };
}

export async function loadPrebakedIndex() {
  const resp = await fetch(DATA_INDEX_URL);
  if (!resp.ok) return [];
  const data = await resp.json();
  return data.datasets || [];
}

export async function loadPrebakedDataset(username, fileHint = null) {
  const file = fileHint || `${encodeURIComponent(username)}.json`;
  const resp = await fetch(`./data/${file}`);
  if (!resp.ok) {
    throw new Error(`Could not load dataset for '${username}' (HTTP ${resp.status})`);
  }
  const raw = await resp.json();
  return hydrateDataset(raw, "prebaked");
}

// IndexedDB v2 local compressed dataset & games archive storage
function openDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === "undefined") {
      reject(new Error("IndexedDB unavailable"));
      return;
    }
    const req = indexedDB.open(DB_NAME, DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(STORE_DATASETS)) {
        db.createObjectStore(STORE_DATASETS, { keyPath: "username" });
      }
      if (!db.objectStoreNames.contains(STORE_GAMES)) {
        db.createObjectStore(STORE_GAMES, { keyPath: "userKey" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

function getRecordByKey(store, key) {
  return new Promise((resolve, reject) => {
    const req = store.get(key);
    req.onsuccess = () => resolve(req.result || null);
    req.onerror = () => reject(req.error);
  });
}

export async function loadLocalGamesArchive(username, platform = "lichess") {
  try {
    const db = await openDb();
    const plat = normalizePlatform(platform);
    const userKey = normalizeDatasetKey(username, plat);
    const rec = await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_GAMES, "readonly");
      const store = tx.objectStore(STORE_GAMES);
      getRecordByKey(store, userKey).then(resolve, reject);
    });
    if (!rec) return null;
    const payload = await decompressJson(rec.codec, rec.compressed);
    return {
      userKey: rec.userKey,
      username: rec.username,
      platform: rec.platform || plat,
      games: payload.games || [],
      positionCache: payload.positionCache || {},
      modelName: rec.modelName || null,
      gameCount: rec.gameCount || (payload.games ? payload.games.length : 0),
      compressedBytes: rec.compressed?.byteLength || 0,
      codec: rec.codec,
      updatedAt: rec.updatedAt || 0,
    };
  } catch {
    return null;
  }
}

export async function saveLocalGamesArchive(
  username,
  { games, positionCache, modelName, platform = "lichess" }
) {
  const db = await openDb();
  const plat = normalizePlatform(platform);
  const userKey = normalizeDatasetKey(username, plat);
  const { codec, compressed, rawBytesLength } = await compressJson({ games, positionCache });
  await new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_GAMES, "readwrite");
    const store = tx.objectStore(STORE_GAMES);
    const req = store.put({
      userKey,
      username: username.trim(),
      platform: plat,
      codec,
      compressed,
      gameCount: games.length,
      modelName,
      updatedAt: Math.floor(Date.now() / 1000),
    });
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
  return { codec, compressedBytes: compressed.byteLength, rawBytes: rawBytesLength };
}

export async function loadLocalDenseArchive(username, platform = "lichess") {
  try {
    const db = await openDb();
    const plat = normalizePlatform(platform);
    const userKey = `dense:${normalizeDatasetKey(username, plat)}`;
    const rec = await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_GAMES, "readonly");
      const store = tx.objectStore(STORE_GAMES);
      getRecordByKey(store, userKey).then(resolve, reject);
    });
    if (!rec) return null;
    const payload = await decompressJson(rec.codec, rec.compressed);
    return {
      ...payload,
      compressedBytes: rec.compressed?.byteLength || 0,
      codec: rec.codec,
      updatedAt: rec.updatedAt || 0,
    };
  } catch {
    return null;
  }
}

export async function saveLocalDenseArchive(username, platform = "lichess", densePayload) {
  const db = await openDb();
  const plat = normalizePlatform(platform);
  const userKey = `dense:${normalizeDatasetKey(username, plat)}`;
  const { codec, compressed, rawBytesLength } = await compressJson(densePayload);
  await new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_GAMES, "readwrite");
    const store = tx.objectStore(STORE_GAMES);
    const req = store.put({
      userKey,
      username: username.trim(),
      platform: plat,
      codec,
      compressed,
      gameCount: densePayload?.summary?.games_extracted || 0,
      modelName: densePayload?.summary?.model || null,
      updatedAt: Math.floor(Date.now() / 1000),
    });
    req.onsuccess = () => resolve();
    req.onerror = () => reject(req.error);
  });
  return { codec, compressedBytes: compressed.byteLength, rawBytes: rawBytesLength };
}

export async function listLocalDatasets() {
  try {
    const db = await openDb();
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE_DATASETS, "readonly");
      const store = tx.objectStore(STORE_DATASETS);
      const req = store.getAll();
      req.onsuccess = () => {
        const deduped = new Map();
        for (const rec of req.result || []) {
          const s = rec.summary || rec.data?.summary;
          if (!s) continue;
          const platform = normalizePlatform(s.platform);
          const uKey = normalizeDatasetKey(s.username, platform);
          const item = {
            username: s.username,
            platform,
            num_positions: s.num_positions,
            games_with_middlegames: s.games_with_middlegames,
            games_fetched: s.games_fetched || s.games_with_middlegames,
            num_clusters: s.num_clusters,
            avg_wdl_drop_3: s.avg_wdl_drop_3,
            avg_outcome_residual: s.avg_outcome_residual,
            analyzed_at: s.analyzed_at || 0,
            source: "local",
          };
          const prev = deduped.get(uKey);
          if (!prev || item.analyzed_at >= prev.analyzed_at) {
            deduped.set(uKey, item);
          }
        }
        const items = Array.from(deduped.values());
        items.sort((a, b) => b.analyzed_at - a.analyzed_at);
        resolve(items);
      };
      req.onerror = () => reject(req.error);
    });
  } catch {
    return [];
  }
}

export async function saveLocalDataset(rawDataset) {
  const db = await openDb();
  const platform = normalizePlatform(rawDataset.summary.platform);
  const datasetKey = normalizeDatasetKey(rawDataset.summary.username, platform);
  const { codec, compressed } = await compressJson(rawDataset);
  return await new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_DATASETS, "readwrite");
    const store = tx.objectStore(STORE_DATASETS);
    // Remove any legacy mixed-case key if present so each user has one canonical record
    if (platform === "lichess" && rawDataset.summary.username !== datasetKey) {
      store.delete(rawDataset.summary.username);
    }
    const req = store.put({
      username: datasetKey,
      summary: rawDataset.summary,
      codec,
      compressed,
    });
    req.onsuccess = () => resolve({ codec, compressedBytes: compressed.byteLength });
    req.onerror = () => reject(req.error);
  });
}

export async function loadLocalDataset(username, platform = "lichess") {
  const db = await openDb();
  const plat = normalizePlatform(platform);
  const datasetKey = normalizeDatasetKey(username, plat);
  const rec = await new Promise((resolve, reject) => {
    const tx = db.transaction(STORE_DATASETS, "readonly");
    const store = tx.objectStore(STORE_DATASETS);
    getRecordByKey(store, datasetKey).then(async (found) => {
      if (found) {
        resolve(found);
      } else if (plat === "lichess") {
        resolve(await getRecordByKey(store, username));
      } else {
        resolve(null);
      }
    }, reject);
  });

  if (!rec) {
    throw new Error(`No local dataset found for '${username}'`);
  }

  const rawDataset = rec.compressed
    ? await decompressJson(rec.codec, rec.compressed)
    : rec.data;
  return hydrateDataset(rawDataset, "local");
}

export async function deleteLocalDataset(username, platform = "lichess") {
  const db = await openDb();
  const plat = normalizePlatform(platform);
  const datasetKey = normalizeDatasetKey(username, plat);
  return await new Promise((resolve, reject) => {
    const tx = db.transaction([STORE_DATASETS, STORE_GAMES], "readwrite");
    const dsStore = tx.objectStore(STORE_DATASETS);
    const gmStore = tx.objectStore(STORE_GAMES);
    dsStore.delete(datasetKey);
    if (plat === "lichess" && username !== datasetKey) {
      dsStore.delete(username);
    }
    gmStore.delete(datasetKey);
    gmStore.delete(`dense:${datasetKey}`);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}
