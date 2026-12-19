// Pure-math 5D Game Trajectory Space optimizer.
// Groups positions into chronological per-game polylines and evaluates all
// C(D, 2) neural-encoding dimension pairs by exact total line length.

import { getTagLabel } from "./tags.js";

function pearsonFromCentered(coords, n, dim, a, b, normA, normB) {
  const denom = normA * normB;
  if (denom <= 1e-12) return 0;
  let dot = 0;
  for (let i = 0; i < n; i++) {
    const off = i * dim;
    dot += coords[off + a] * coords[off + b];
  }
  return dot / denom;
}

function pearsonWithVector(coords, n, dim, d, vec, vecMean, vecNorm, dimNorm) {
  const denom = dimNorm * vecNorm;
  if (denom <= 1e-12) return 0;
  let dot = 0;
  for (let i = 0; i < n; i++) {
    dot += coords[i * dim + d] * (vec[i] - vecMean);
  }
  return dot / denom;
}

function buildGameUrl(pos) {
  if (pos.game_url) return pos.game_url;
  if (pos.game_id && pos.game_id.startsWith("chesscom:")) {
    return `https://www.chess.com/game/${pos.game_id.slice("chesscom:".length)}`;
  }
  if (pos.game_id) {
    return `https://lichess.org/${pos.game_id}`;
  }
  return "";
}

function computeSegmentLengths(deltaSq, moveNorm, segFrom, segTo, M, a, b) {
  const offA = a * M;
  const offB = b * M;
  let sum2d = 0;
  let sum3d = 0;
  for (let s = 0; s < M; s++) {
    const d2 = deltaSq[offA + s] + deltaSq[offB + s];
    sum2d += Math.sqrt(d2);
    const dy = moveNorm[segTo[s]] - moveNorm[segFrom[s]];
    sum3d += Math.sqrt(d2 + dy * dy);
  }
  return {
    totalLength2d: sum2d,
    avgStep2d: M > 0 ? sum2d / M : 0,
    totalLength3d: sum3d,
  };
}

/**
 * Analyze a GeoChessic dataset (standard or dense) to find the optimal
 * lateral plane (d1, d2) and secondary 4D/5D navigator plane (d4, d5)
 * minimizing total intra-game polyline length.
 */
export function analyzeTrajectorySpace(dataset, options = {}) {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const {
    standardized = true,
    decorrelate = true,
    maxCorr = 0.65,
    topK = 40,
    worstK = 10,
  } = options;

  const positions = dataset?.positions || [];
  const unitEmb = dataset?.unitEmbeddings;
  const n = positions.length;
  const dim = dataset?.embeddingDim || (n > 0 && unitEmb ? Math.floor(unitEmb.length / n) : 0);

  if (n < 2 || !unitEmb || dim < 4) {
    return {
      hasTrajectories: false,
      n,
      dim,
      games: [],
      segCount: 0,
    };
  }

  // 1. Group positions by game_id and sort chronologically by ply ascending
  const grouped = new Map();
  for (let i = 0; i < n; i++) {
    const gid = positions[i].game_id || `game_${i}`;
    let arr = grouped.get(gid);
    if (!arr) {
      arr = [];
      grouped.set(gid, arr);
    }
    arr.push(i);
  }

  const games = [];
  const segFromList = [];
  const segToList = [];
  const segGameIdxList = [];
  const segDeltaMoveList = [];

  let minMove = Infinity;
  let maxMove = -Infinity;

  for (const [gameId, indices] of grouped.entries()) {
    if (indices.length < 2) continue;
    indices.sort((a, b) => {
      const pa = positions[a].ply ?? 0;
      const pb = positions[b].ply ?? 0;
      if (pa !== pb) return pa - pb;
      return (positions[a].id ?? a) - (positions[b].id ?? b);
    });

    const gameIdx = games.length;
    const first = positions[indices[0]];
    const last = positions[indices[indices.length - 1]];
    let sumMetric = 0;
    let gMinMove = Infinity;
    let gMaxMove = -Infinity;

    for (let k = 0; k < indices.length; k++) {
      const p = positions[indices[k]];
      const mv = p.move_number ?? Math.floor((p.ply ?? 0) / 2) + 1;
      if (mv < gMinMove) gMinMove = mv;
      if (mv > gMaxMove) gMaxMove = mv;
      if (mv < minMove) minMove = mv;
      if (mv > maxMove) maxMove = mv;
      sumMetric += p.wdl_drop_3 ?? 0;

      if (k > 0) {
        const u = indices[k - 1];
        const v = indices[k];
        const mu = positions[u].move_number ?? Math.floor((positions[u].ply ?? 0) / 2) + 1;
        const mvNum = p.move_number ?? Math.floor((p.ply ?? 0) / 2) + 1;
        segFromList.push(u);
        segToList.push(v);
        segGameIdxList.push(gameIdx);
        segDeltaMoveList.push(mvNum - mu);
      }
    }

    games.push({
      gameIdx,
      gameId,
      indices,
      openingName: first.opening_name || "Unknown Opening",
      playerColor: first.player_color || "white",
      actualScore: first.actual_score ?? 0.5,
      minMove: gMinMove,
      maxMove: gMaxMove,
      plySpan: Math.max(0, (last.ply ?? 0) - (first.ply ?? 0)),
      avgMetric: sumMetric / indices.length,
      gameUrl: buildGameUrl(first),
    });
  }

  const M = segFromList.length;
  if (M === 0) {
    return {
      hasTrajectories: false,
      n,
      dim,
      games,
      segCount: 0,
    };
  }

  // Sort games list by newest/largest ply span for browsing readability
  const segFrom = new Int32Array(segFromList);
  const segTo = new Int32Array(segToList);
  const segGameIdx = new Int32Array(segGameIdxList);
  const segDeltaMove = new Float32Array(segDeltaMoveList);

  if (!Number.isFinite(minMove) || !Number.isFinite(maxMove)) {
    minMove = 1;
    maxMove = 40;
  }
  const moveSpan = Math.max(1e-6, maxMove - minMove);
  const moveNorm = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const mv = positions[i].move_number ?? Math.floor((positions[i].ply ?? 0) / 2) + 1;
    moveNorm[i] = maxMove > minMove ? ((mv - minMove) / moveSpan) * 2 - 1 : 0;
  }

  // 2. Compute per-dimension mean, std, and active mask
  const mean = new Float64Array(dim);
  const std = new Float64Array(dim);
  const active = new Uint8Array(dim);
  const activeDims = [];

  for (let d = 0; d < dim; d++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += unitEmb[i * dim + d];
    mean[d] = s / n;
  }

  for (let d = 0; d < dim; d++) {
    const mu = mean[d];
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const diff = unitEmb[i * dim + d] - mu;
      sq += diff * diff;
    }
    const sd = Math.sqrt(sq / n);
    std[d] = sd;
    if (sd >= 1e-5) {
      active[d] = 1;
      activeDims.push(d);
    }
  }

  if (activeDims.length < 4) {
    return {
      hasTrajectories: false,
      n,
      dim,
      activeDims,
      games,
      segCount: M,
    };
  }

  // 3. Build centered (and optionally z-score standardized) matrix
  const coordsMatrix = new Float32Array(n * dim);
  const colNorms = new Float64Array(dim);
  for (let d = 0; d < dim; d++) {
    if (!active[d]) continue;
    const mu = mean[d];
    const inv = standardized ? 1 / std[d] : 1;
    let sq = 0;
    for (let i = 0; i < n; i++) {
      const val = (unitEmb[i * dim + d] - mu) * inv;
      coordsMatrix[i * dim + d] = val;
      sq += val * val;
    }
    colNorms[d] = Math.sqrt(sq);
  }

  // 4. Precompute contiguous segment deltas and squared deltas [d * M + s]
  const deltas = new Float32Array(dim * M);
  const deltaSq = new Float32Array(dim * M);
  const rmsStep = new Float64Array(dim);

  for (let aIdx = 0; aIdx < activeDims.length; aIdx++) {
    const d = activeDims[aIdx];
    const off = d * M;
    let sumSq = 0;
    for (let s = 0; s < M; s++) {
      const u = segFrom[s];
      const v = segTo[s];
      const dv = coordsMatrix[v * dim + d] - coordsMatrix[u * dim + d];
      const dv2 = dv * dv;
      deltas[off + s] = dv;
      deltaSq[off + s] = dv2;
      sumSq += dv2;
    }
    rmsStep[d] = Math.sqrt(sumSq / M);
  }

  // 5. Evaluate exact total 2D line length across all active dimension pairs
  const A = activeDims.length;
  const totalPairs = (A * (A - 1)) / 2;
  const pairA = new Uint16Array(totalPairs);
  const pairB = new Uint16Array(totalPairs);
  const pairLen2d = new Float64Array(totalPairs);

  let pIdx = 0;
  for (let i = 0; i < A; i++) {
    const d1 = activeDims[i];
    const off1 = d1 * M;
    for (let j = i + 1; j < A; j++) {
      const d2 = activeDims[j];
      const off2 = d2 * M;
      let sumLen = 0;
      for (let s = 0; s < M; s++) {
        sumLen += Math.sqrt(deltaSq[off1 + s] + deltaSq[off2 + s]);
      }
      pairA[pIdx] = d1;
      pairB[pIdx] = d2;
      pairLen2d[pIdx] = sumLen;
      pIdx++;
    }
  }

  const order = new Int32Array(totalPairs);
  for (let i = 0; i < totalPairs; i++) order[i] = i;
  order.sort((x, y) => pairLen2d[x] - pairLen2d[y]);

  const minLength2d = pairLen2d[order[0]];
  const maxLength2d = pairLen2d[order[totalPairs - 1]];
  const medianLength2d = pairLen2d[order[Math.floor(totalPairs / 2)]];

  // 6. Compute semantic hints per dimension (eval, move #, 3m drop, domain tags)
  const evalVec = new Float64Array(n);
  const moveVec = new Float64Array(n);
  const dropVec = new Float64Array(n);
  let evalSum = 0, moveSum = 0, dropSum = 0;
  const tagCounts = new Map();

  for (let i = 0; i < n; i++) {
    const p = positions[i];
    const ev = p.expected_before ?? 0.5;
    const mv = p.move_number ?? Math.floor((p.ply ?? 0) / 2) + 1;
    const dr = p.wdl_drop_3 ?? 0;
    evalVec[i] = ev;
    moveVec[i] = mv;
    dropVec[i] = dr;
    evalSum += ev;
    moveSum += mv;
    dropSum += dr;
    if (p.domain_tags) {
      for (const tid of p.domain_tags) {
        tagCounts.set(tid, (tagCounts.get(tid) || 0) + 1);
      }
    }
  }

  const evalMean = evalSum / n;
  const moveMean = moveSum / n;
  const dropMean = dropSum / n;
  let evalNormSq = 0, moveNormSq = 0, dropNormSq = 0;
  for (let i = 0; i < n; i++) {
    evalNormSq += (evalVec[i] - evalMean) ** 2;
    moveNormSq += (moveVec[i] - moveMean) ** 2;
    dropNormSq += (dropVec[i] - dropMean) ** 2;
  }
  const evalNorm = Math.sqrt(evalNormSq);
  const moveNormLen = Math.sqrt(moveNormSq);
  const dropNorm = Math.sqrt(dropNormSq);

  // Filter informative domain tags (5% to 95% prevalence)
  const minTag = Math.max(2, Math.floor(n * 0.05));
  const maxTag = Math.min(n - 2, Math.ceil(n * 0.95));
  const tagSpecs = [];
  for (const [tid, cnt] of tagCounts.entries()) {
    if (cnt >= minTag && cnt <= maxTag) {
      const pRate = cnt / n;
      tagSpecs.push({
        id: tid,
        label: getTagLabel(tid),
        pRate,
        vecNorm: Math.sqrt(n * pRate * (1 - pRate)),
      });
    }
  }

  // Build tag membership index lists for fast dot products
  const tagMemberLists = new Map();
  for (const ts of tagSpecs) tagMemberLists.set(ts.id, []);
  for (let i = 0; i < n; i++) {
    const dt = positions[i].domain_tags;
    if (!dt) continue;
    for (const tid of dt) {
      const list = tagMemberLists.get(tid);
      if (list) list.push(i);
    }
  }

  const dimMeta = new Array(dim);
  for (let d = 0; d < dim; d++) {
    if (!active[d]) {
      dimMeta[d] = {
        dim: d,
        std: std[d],
        active: false,
        rmsStep: 0,
        evalCorr: 0,
        moveCorr: 0,
        dropCorr: 0,
        topTag: null,
        hint: "Constant / dead",
      };
      continue;
    }

    const dNorm = colNorms[d];
    const evalCorr = pearsonWithVector(coordsMatrix, n, dim, d, evalVec, evalMean, evalNorm, dNorm);
    const moveCorr = pearsonWithVector(coordsMatrix, n, dim, d, moveVec, moveMean, moveNormLen, dNorm);
    const dropCorr = pearsonWithVector(coordsMatrix, n, dim, d, dropVec, dropMean, dropNorm, dNorm);

    let bestTag = null;
    let bestTagAbs = 0;
    for (const ts of tagSpecs) {
      const members = tagMemberLists.get(ts.id);
      let sumMember = 0;
      for (let k = 0; k < members.length; k++) {
        sumMember += coordsMatrix[members[k] * dim + d];
      }
      // Since column is zero-mean, dot(col, I_tag - p) = sum_{i in tag} col[i]
      const r = sumMember / (dNorm * ts.vecNorm);
      const ar = Math.abs(r);
      if (ar > bestTagAbs) {
        bestTagAbs = ar;
        bestTag = { id: ts.id, label: ts.label, corr: r };
      }
    }

    // Choose clearest human-readable hint
    const candidates = [
      { abs: Math.abs(evalCorr), text: evalCorr >= 0 ? "Lc0 eval (+)" : "Lc0 eval (-)" },
      { abs: Math.abs(moveCorr), text: moveCorr >= 0 ? "Move # (+)" : "Move # (-)" },
      { abs: Math.abs(dropCorr), text: dropCorr >= 0 ? "3m drop (+)" : "3m drop (-)" },
    ];
    if (bestTag) {
      candidates.push({ abs: bestTagAbs, text: bestTag.label });
    }
    candidates.sort((x, y) => y.abs - x.abs);
    const hint = candidates[0].abs >= 0.18 ? candidates[0].text : "Latent motif";

    dimMeta[d] = {
      dim: d,
      std: std[d],
      active: true,
      rmsStep: rmsStep[d],
      evalCorr,
      moveCorr,
      dropCorr,
      topTag: bestTag && bestTagAbs >= 0.18 ? bestTag : null,
      hint,
    };
  }

  // 7. Build topPlanes & worstPlanes lists
  const makePlaneEntry = (pairSlot, rank) => {
    const a = pairA[pairSlot];
    const b = pairB[pairSlot];
    const stats = computeSegmentLengths(deltaSq, moveNorm, segFrom, segTo, M, a, b);
    return {
      rank,
      d1: a,
      d2: b,
      totalLength2d: stats.totalLength2d,
      avgStep2d: stats.avgStep2d,
      totalLength3d: stats.totalLength3d,
      hint1: dimMeta[a].hint,
      hint2: dimMeta[b].hint,
    };
  };

  const effTop = Math.min(topK, totalPairs);
  const topPlanes = new Array(effTop);
  for (let r = 0; r < effTop; r++) {
    topPlanes[r] = makePlaneEntry(order[r], r + 1);
  }

  const effWorst = Math.min(worstK, totalPairs);
  const worstPlanes = new Array(effWorst);
  for (let k = 0; k < effWorst; k++) {
    const pos = totalPairs - 1 - k;
    worstPlanes[k] = makePlaneEntry(order[pos], pos + 1);
  }

  // 8. Select primary (d1, d2) and secondary disjoint (d4, d5)
  const bestD1 = topPlanes[0].d1;
  const bestD2 = topPlanes[0].d2;

  let bestD4 = -1;
  let bestD5 = -1;
  let fallbackD4 = -1;
  let fallbackD5 = -1;

  for (let r = 1; r < totalPairs; r++) {
    const slot = order[r];
    const a = pairA[slot];
    const b = pairB[slot];
    if (a === bestD1 || a === bestD2 || b === bestD1 || b === bestD2) continue;

    if (fallbackD4 === -1) {
      fallbackD4 = a;
      fallbackD5 = b;
      if (!decorrelate) {
        bestD4 = a;
        bestD5 = b;
        break;
      }
    }

    const r1a = Math.abs(pearsonFromCentered(coordsMatrix, n, dim, bestD1, a, colNorms[bestD1], colNorms[a]));
    if (r1a >= maxCorr) continue;
    const r2a = Math.abs(pearsonFromCentered(coordsMatrix, n, dim, bestD2, a, colNorms[bestD2], colNorms[a]));
    if (r2a >= maxCorr) continue;
    const r1b = Math.abs(pearsonFromCentered(coordsMatrix, n, dim, bestD1, b, colNorms[bestD1], colNorms[b]));
    if (r1b >= maxCorr) continue;
    const r2b = Math.abs(pearsonFromCentered(coordsMatrix, n, dim, bestD2, b, colNorms[bestD2], colNorms[b]));
    if (r2b >= maxCorr) continue;
    const rab = Math.abs(pearsonFromCentered(coordsMatrix, n, dim, a, b, colNorms[a], colNorms[b]));
    if (rab >= maxCorr) continue;

    bestD4 = a;
    bestD5 = b;
    break;
  }

  if (bestD4 === -1) {
    bestD4 = fallbackD4 >= 0 ? fallbackD4 : activeDims.find((d) => d !== bestD1 && d !== bestD2) ?? 0;
    bestD5 =
      fallbackD5 >= 0
        ? fallbackD5
        : activeDims.find((d) => d !== bestD1 && d !== bestD2 && d !== bestD4) ?? 1;
  }

  const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();

  return {
    hasTrajectories: true,
    n,
    dim,
    activeDims,
    games,
    segFrom,
    segTo,
    segGameIdx,
    segDeltaMove,
    segCount: M,
    minMove,
    maxMove,
    moveNorm,
    coordsMatrix,
    deltas,
    deltaSq,
    pairLen2d,
    dimMeta,
    topPlanes,
    worstPlanes,
    bestD1,
    bestD2,
    bestD4,
    bestD5,
    totalPairsEvaluated: totalPairs,
    medianLength2d,
    minLength2d,
    maxLength2d,
    standardized,
    decorrelate,
    computeMs: Math.round((t1 - t0) * 100) / 100,
  };
}

/**
 * Compute exact total line length and rank for any pair of dimensions (d1, d2).
 */
export function computePairStats(space, d1, d2) {
  if (!space || !space.hasTrajectories) {
    return { d1, d2, totalLength2d: 0, avgStep2d: 0, totalLength3d: 0, rank: null };
  }
  const { deltaSq, moveNorm, segFrom, segTo, segCount, pairLen2d } = space;
  const stats = computeSegmentLengths(deltaSq, moveNorm, segFrom, segTo, segCount, d1, d2);

  let rank = null;
  if (d1 !== d2 && pairLen2d && pairLen2d.length > 0) {
    let better = 0;
    const eps = 1e-6;
    for (let i = 0; i < pairLen2d.length; i++) {
      if (pairLen2d[i] < stats.totalLength2d - eps) better++;
    }
    rank = better + 1;
  }

  return {
    d1,
    d2,
    totalLength2d: stats.totalLength2d,
    avgStep2d: stats.avgStep2d,
    totalLength3d: stats.totalLength3d,
    rank,
  };
}

/**
 * Given lateral dimensions (d1, d2), find the active third dimension d3
 * (d3 !== d1 && d3 !== d2) that minimizes exact total 3D polyline length.
 */
export function findBestThirdDim(space, d1, d2) {
  if (!space || !space.hasTrajectories) return null;
  const { activeDims, deltaSq, segCount: M, dimMeta } = space;
  if (!activeDims || activeDims.length === 0 || M === 0) return null;

  const baseSq = new Float64Array(M);
  const off1 = d1 * M;
  const off2 = d2 * M;
  for (let s = 0; s < M; s++) {
    baseSq[s] = deltaSq[off1 + s] + deltaSq[off2 + s];
  }

  let bestD3 = -1;
  let bestLen3d = Infinity;

  for (let i = 0; i < activeDims.length; i++) {
    const d = activeDims[i];
    if (d === d1 || d === d2) continue;
    const offD = d * M;
    let sumLen = 0;
    for (let s = 0; s < M; s++) {
      sumLen += Math.sqrt(baseSq[s] + deltaSq[offD + s]);
    }
    if (sumLen < bestLen3d) {
      bestLen3d = sumLen;
      bestD3 = d;
    }
  }

  if (bestD3 < 0) return null;
  return {
    d3: bestD3,
    totalLength3d: bestLen3d,
    avgStep3d: M > 0 ? bestLen3d / M : 0,
    hint: dimMeta?.[bestD3]?.hint || "Latent motif",
  };
}
