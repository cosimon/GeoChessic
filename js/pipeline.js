// End-to-end browser-side GeoChessic analysis pipeline with compressed deduplicated local sync.

import { fetchChessComGames } from "./chesscom.js";
import { KNN_K, METRICS } from "./config.js";
import { embedder } from "./embedder.js";
import { attachEvaluations, extractPositionsFromGames } from "./extractor.js";
import { fetchLichessGames } from "./lichess.js";
import { computeHotspots, fitManifold } from "./manifold.js";
import {
  decodeFloat16Base64,
  dehydrateDataset,
  encodeFloat16Base64,
  gameUniqueKey,
  hydrateDataset,
  loadLocalDataset,
  loadLocalGamesArchive,
  mergeGamesById,
  normalizePlatform,
  saveLocalDataset,
  saveLocalGamesArchive,
} from "./storage.js";

function round4(v) {
  return Math.round(v * 10000) / 10000;
}

export async function analyzePlayerInBrowser({
  username,
  platform = "lichess",
  maxGames = 100,
  perfTypes = "blitz,rapid,classical",
  onProgress = null,
  signal = null,
}) {
  const plat = normalizePlatform(platform);
  const platformLabel = plat === "chesscom" ? "Chess.com" : "Lichess";
  const cleanUser = (username || "").trim();
  if (!cleanUser) {
    throw new Error(`Please enter a ${platformLabel} username.`);
  }

  const notify = (stage, cur, tot, msg) =>
    onProgress?.({ stage, current: cur, total: Math.max(tot, 1), message: msg });

  // 1. Initialize ONNX model (WebGPU or WASM)
  notify("model", 0, 1, "Preparing LCZero 192x15 neural network...");
  const { provider, meta } = await embedder.ensureInitialized({
    signal,
    onProgress: (loaded, total, msg) => notify("model", loaded, total, msg),
  });
  notify("model", 1, 1, `Neural net ready (${provider.toUpperCase()})`);

  // 2. Load any existing compressed local games archive and fetch games from selected platform
  const archive = await loadLocalGamesArchive(cleanUser, plat);
  const existingGames = archive?.games || [];

  notify(
    "fetching",
    0,
    maxGames,
    `Syncing up to ${maxGames} ${platformLabel} games for ${cleanUser}...`
  );
  const fetchGamesFn = plat === "chesscom" ? fetchChessComGames : fetchLichessGames;
  const fetchedGames = await fetchGamesFn(cleanUser, {
    maxGames,
    perfTypes,
    signal,
    onProgress: (cur, tot, customMsg) =>
      notify("fetching", cur, tot, customMsg || `Fetched ${cur} / ${tot} games...`),
  });

  if (!fetchedGames.length && !existingGames.length) {
    throw new Error(`No standard rated games found for ${platformLabel} user '${cleanUser}'.`);
  }

  // 3. Union existing & newly fetched games without duplicates
  const merged = mergeGamesById(existingGames, fetchedGames);
  const unionedGames = merged.games;
  const sameModel = archive?.modelName === meta.model_name;

  // Short-circuit if repeat sync added zero new games and cached dataset is already up to date
  if (merged.addedCount === 0 && existingGames.length > 0 && sameModel) {
    try {
      const existingDs = await loadLocalDataset(cleanUser, plat);
      notify(
        "done",
        1,
        1,
        `Already up to date (${unionedGames.length} unique games, ${merged.duplicateCount} duplicates skipped)`
      );
      return existingDs;
    } catch {
      // Dataset record missing; fall through to rebuild from cached embeddings
    }
  }

  // 4. Partition unioned games into cached vs. uncached for incremental inference
  const tStart = performance.now();
  const nextCache = sameModel && archive?.positionCache ? { ...archive.positionCache } : {};
  const uncachedGames = [];
  for (const g of unionedGames) {
    const key = gameUniqueKey(g);
    if (!nextCache[key]) {
      uncachedGames.push(g);
    }
  }

  if (uncachedGames.length > 0) {
    notify(
      "extracting",
      0,
      uncachedGames.length,
      `Replaying ${uncachedGames.length} new games (${merged.duplicateCount} duplicates skipped)...`
    );
    const extracted = await extractPositionsFromGames(uncachedGames, cleanUser, {
      signal,
      onProgress: (cur, tot) =>
        notify("extracting", cur, tot, `Extracting new middlegames (${cur} / ${tot} games)...`),
    });

    if (extracted.positions.length > 0) {
      const totalInferences = extracted.countT + extracted.countT1 + extracted.countT6;
      let completedInf = 0;

      notify(
        "embedding",
        0,
        totalInferences,
        `Evaluating ${totalInferences} new board states (${provider.toUpperCase()})...`
      );

      const resT = await embedder.inferBatch(extracted.planesT, extracted.countT, {
        signal,
        onProgress: (done) => {
          notify(
            "embedding",
            done,
            totalInferences,
            `Embedding snapshots (${done} / ${totalInferences} evals)...`
          );
        },
      });
      completedInf += extracted.countT;

      const resT1 = await embedder.inferBatch(extracted.planesT1, extracted.countT1, {
        signal,
        onProgress: (done) => {
          const cur = completedInf + done;
          notify(
            "embedding",
            cur,
            totalInferences,
            `Evaluating 1-move lookaheads (${cur} / ${totalInferences} evals)...`
          );
        },
      });
      completedInf += extracted.countT1;

      const resT6 = await embedder.inferBatch(extracted.planesT6, extracted.countT6, {
        signal,
        onProgress: (done) => {
          const cur = completedInf + done;
          notify(
            "embedding",
            cur,
            totalInferences,
            `Evaluating 3-move lookaheads (${cur} / ${totalInferences} evals)...`
          );
        },
      });

      const newPositions = attachEvaluations(extracted.positions, {
        wdlT: resT.wdl,
        wdlT1: resT1.wdl,
        wdlT6: resT6.wdl,
        t1Map: extracted.t1Map,
        t1TerminalScore: extracted.t1TerminalScore,
        t6Map: extracted.t6Map,
      });

      // Group newly evaluated positions & embeddings by game_id into cache
      const dim = meta.embedding_dim;
      const byGame = new Map();
      for (let i = 0; i < newPositions.length; i++) {
        const pos = newPositions[i];
        const gid = pos.game_id;
        if (!byGame.has(gid)) byGame.set(gid, { posList: [], idxList: [] });
        const bucket = byGame.get(gid);
        bucket.posList.push(pos);
        bucket.idxList.push(i);
      }

      for (const g of uncachedGames) {
        const gKey = gameUniqueKey(g);
        const bucket = byGame.get(gKey);
        if (!bucket) {
          nextCache[gKey] = { positions: [], rawEmbeddingsF16B64: "" };
          continue;
        }
        const gameEmb = new Float32Array(bucket.idxList.length * dim);
        for (let k = 0; k < bucket.idxList.length; k++) {
          const srcOff = bucket.idxList[k] * dim;
          gameEmb.set(resT.embeddings.subarray(srcOff, srcOff + dim), k * dim);
        }
        nextCache[gKey] = {
          positions: bucket.posList,
          rawEmbeddingsF16B64: encodeFloat16Base64(gameEmb),
        };
      }
    } else {
      for (const g of uncachedGames) {
        nextCache[gameUniqueKey(g)] = { positions: [], rawEmbeddingsF16B64: "" };
      }
    }
  }

  // 5. Assemble deduplicated union of positions + raw embeddings across unionedGames
  const dim = meta.embedding_dim;
  const positions = [];
  const embChunks = [];
  const seenGameIds = new Set();

  for (const g of unionedGames) {
    const gKey = gameUniqueKey(g);
    if (seenGameIds.has(gKey)) continue;
    seenGameIds.add(gKey);
    const cached = nextCache[gKey];
    if (!cached || !cached.positions || cached.positions.length === 0) continue;

    const embArr = decodeFloat16Base64(cached.rawEmbeddingsF16B64);
    for (let k = 0; k < cached.positions.length; k++) {
      const posCopy = { ...cached.positions[k], id: positions.length };
      positions.push(posCopy);
    }
    embChunks.push(embArr);
  }

  const nPos = positions.length;
  if (nPos < 5) {
    throw new Error(`Only found ${nPos} middlegame positions for '${cleanUser}' (need at least 5).`);
  }

  const combinedEmbeddings = new Float32Array(nPos * dim);
  let embOffset = 0;
  for (const chunk of embChunks) {
    combinedEmbeddings.set(chunk, embOffset);
    embOffset += chunk.length;
  }

  // 6. Persist compressed games archive (gzip)
  let archiveMeta = { compressedBytes: 0, codec: "raw" };
  try {
    archiveMeta = await saveLocalGamesArchive(cleanUser, {
      games: unionedGames,
      positionCache: nextCache,
      modelName: meta.model_name,
      platform: plat,
    });
  } catch (err) {
    console.warn("[GeoChessic] Failed to save compressed games archive:", err);
  }

  // 7. Build spherical k-NN manifold, UMAP, Isomap, HDBSCAN, and hotspots
  notify("manifold", 0, 1, `Building geodesic manifold over ${nPos} positions...`);
  await new Promise((r) => setTimeout(r, 0));

  const manifold = fitManifold(combinedEmbeddings, positions, dim, KNN_K);

  const hotspotScores = {};
  const hotspotsByMetric = {};
  for (const metric of METRICS) {
    const vals = new Float64Array(nPos);
    for (let i = 0; i < nPos; i++) vals[i] = positions[i][metric];
    const { scores, prototypes } = computeHotspots(manifold.dGeodesic, nPos, positions, vals, {
      tagData: manifold.tagData,
    });
    hotspotScores[metric] = scores;
    hotspotsByMetric[metric] = prototypes;
  }

  const elapsedS = Math.round(((performance.now() - tStart) / 1000) * 100) / 100;
  const distinctGames = new Set(positions.map((p) => p.game_id)).size;
  let sumEb = 0;
  let sumDrop3 = 0;
  let sumRes = 0;
  for (const p of positions) {
    sumEb += p.expected_before;
    sumDrop3 += p.wdl_drop_3;
    sumRes += p.outcome_residual;
  }

  const summary = {
    username: cleanUser,
    platform: plat,
    games_fetched: unionedGames.length,
    games_with_middlegames: distinctGames,
    num_positions: nPos,
    embedding_dim: dim,
    model: meta.model_name,
    provider,
    diagnostics: manifold.diagnostics,
    num_edges: manifold.edges.length,
    num_bridge_edges: manifold.bridgeEdges.length,
    num_clusters: manifold.clusters.length,
    avg_expected_before: round4(sumEb / nPos),
    avg_wdl_drop_3: round4(sumDrop3 / nPos),
    avg_outcome_residual: round4(sumRes / nPos),
    elapsed_seconds: elapsedS,
    perf_types: perfTypes,
    analyzed_at: Math.floor(Date.now() / 1000),
    storage_codec: archiveMeta.codec,
    games_saved_compressed_kb: Math.round((archiveMeta.compressedBytes / 1024) * 10) / 10,
    last_sync_added: merged.addedCount,
    last_sync_duplicates: merged.duplicateCount,
  };

  const rawDataset = dehydrateDataset({
    summary,
    positions,
    manifold,
    hotspotScores,
    hotspotsByMetric,
  });

  try {
    await saveLocalDataset(rawDataset);
  } catch (err) {
    console.warn("[GeoChessic] Failed to save compressed dataset to IndexedDB:", err);
  }

  notify(
    "done",
    1,
    1,
    `Synced ${unionedGames.length} unique games (+${merged.addedCount} new, ${merged.duplicateCount} skipped) · ${nPos} positions`
  );
  return hydrateDataset(rawDataset, "local");
}
