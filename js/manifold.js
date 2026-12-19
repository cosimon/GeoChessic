// Pure-JS geodesic manifold engine (exact port of geochessic/manifold.py).

import {
  HOTSPOT_NEIGHBORS_M,
  HOTSPOT_NMS_OVERLAP,
  HOTSPOT_PRIOR_N,
  HOTSPOT_TOP_K,
  KNN_K,
} from "./config.js";
import { computeTagEnrichment, tagAllPositions } from "./tags.js";

function roundN(v, decimals) {
  const f = Math.pow(10, decimals);
  return Math.round(v * f) / f;
}

function makeRng(seed = 42) {
  let state = seed >>> 0 || 1;
  return () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) / 4294967296;
  };
}

/**
 * Center embeddings across samples and L2-normalize onto unit hypersphere S^(D-1).
 */
export function projectToHypersphere(embeddings, n, d) {
  if (n <= 0 || d <= 0) {
    throw new Error(`Expected non-empty embeddings, got n=${n}, d=${d}`);
  }

  const x = new Float64Array(n * d);
  if (n > 1) {
    const mean = new Float64Array(d);
    for (let i = 0; i < n; i++) {
      const off = i * d;
      for (let k = 0; k < d; k++) {
        mean[k] += embeddings[off + k];
      }
    }
    for (let k = 0; k < d; k++) {
      mean[k] /= n;
    }
    for (let i = 0; i < n; i++) {
      const off = i * d;
      for (let k = 0; k < d; k++) {
        x[off + k] = embeddings[off + k] - mean[k];
      }
    }
  } else {
    for (let k = 0; k < d; k++) {
      x[k] = embeddings[k];
    }
  }

  const unit = new Float32Array(n * d);
  for (let i = 0; i < n; i++) {
    const off = i * d;
    let sq = 0;
    for (let k = 0; k < d; k++) {
      const v = x[off + k];
      sq += v * v;
    }
    const norm = Math.max(Math.sqrt(sq), 1e-12);
    for (let k = 0; k < d; k++) {
      unit[off + k] = x[off + k] / norm;
    }
  }

  let diagnostics;
  if (n >= 2) {
    const numPairs = (n * (n - 1)) / 2;
    const angles = new Float32Array(numPairs);
    let idx = 0;
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const offI = i * d;
      for (let j = i + 1; j < n; j++) {
        const offJ = j * d;
        let dot = 0;
        for (let k = 0; k < d; k++) {
          dot += unit[offI + k] * unit[offJ + k];
        }
        if (dot > 1) dot = 1;
        else if (dot < -1) dot = -1;
        const ang = Math.acos(dot);
        angles[idx++] = ang;
        sum += ang;
      }
    }
    angles.sort();
    const p10Idx = Math.min(numPairs - 1, Math.floor(0.1 * (numPairs - 1)));
    const p90Idx = Math.min(numPairs - 1, Math.floor(0.9 * (numPairs - 1)));
    diagnostics = {
      mean_angle_rad: roundN(sum / numPairs, 4),
      p10_angle_rad: roundN(angles[p10Idx], 4),
      p90_angle_rad: roundN(angles[p90Idx], 4),
    };
  } else {
    diagnostics = { mean_angle_rad: 0, p10_angle_rad: 0, p90_angle_rad: 0 };
  }

  return { unitEmbeddings: unit, diagnostics };
}

/**
 * Compute exact pairwise spherical geodesic distances arccos(u_i . u_j).
 */
export function sphericalDistanceMatrix(unitEmb, n, d) {
  const ds = new Float32Array(n * n);
  for (let i = 0; i < n; i++) {
    ds[i * n + i] = 0;
    const offI = i * d;
    for (let j = i + 1; j < n; j++) {
      const offJ = j * d;
      let dot = 0;
      for (let k = 0; k < d; k++) {
        dot += unitEmb[offI + k] * unitEmb[offJ + k];
      }
      if (dot > 1) dot = 1;
      else if (dot < -1) dot = -1;
      const ang = Math.acos(dot);
      ds[i * n + j] = ang;
      ds[j * n + i] = ang;
    }
  }
  return ds;
}

export function sphericalDistancePair(unitEmb, d, i, j) {
  if (i === j) return 0;
  const offI = i * d;
  const offJ = j * d;
  let dot = 0;
  for (let k = 0; k < d; k++) {
    dot += unitEmb[offI + k] * unitEmb[offJ + k];
  }
  if (dot > 1) dot = 1;
  else if (dot < -1) dot = -1;
  return Math.acos(dot);
}

/**
 * Build sparse adjacency list from edge list [[u, v, w], ...].
 */
export function buildAdjacencyFromEdges(n, edges) {
  const adj = Array.from({ length: n }, () => []);
  for (let e = 0; e < edges.length; e++) {
    const [u, v, w] = edges[e];
    const weight = Math.max(w, 1e-6);
    adj[u].push([v, weight]);
    adj[v].push([u, weight]);
  }
  return adj;
}

/**
 * Build symmetric cross-game k-NN graph and bridge any disconnected components via MST.
 */
export function buildCrossGameKnnGraph(dSphere, n, gameIds, k = KNN_K) {
  if (n <= 1) {
    return { adj: Array.from({ length: n }, () => []), edges: [], bridgeEdges: [] };
  }

  const kEff = Math.min(k, n - 1);
  const edgeMap = new Map(); // "u,v" -> [u, v, w]
  const indices = new Int32Array(n);
  for (let i = 0; i < n; i++) indices[i] = i;

  for (let i = 0; i < n; i++) {
    const rowOff = i * n;
    const sorted = Array.from(indices).sort((a, b) => dSphere[rowOff + a] - dSphere[rowOff + b]);
    const crossPicked = [];
    const sameFallback = [];
    const gi = gameIds[i];

    for (let s = 0; s < sorted.length; s++) {
      const j = sorted[s];
      if (j === i) continue;
      if (gameIds[j] !== gi) {
        crossPicked.push(j);
        if (crossPicked.length >= kEff) break;
      } else {
        sameFallback.push(j);
      }
    }

    const chosen =
      crossPicked.length >= kEff
        ? crossPicked
        : crossPicked.concat(sameFallback.slice(0, kEff - crossPicked.length));

    for (let c = 0; c < chosen.length; c++) {
      const j = chosen[c];
      const u = i < j ? i : j;
      const v = i < j ? j : i;
      const key = `${u},${v}`;
      if (!edgeMap.has(key)) {
        edgeMap.set(key, [u, v, Math.max(dSphere[rowOff + j], 1e-6)]);
      }
    }
  }

  let edges = Array.from(edgeMap.values());
  let adj = buildAdjacencyFromEdges(n, edges);

  // Connected components via BFS
  const compLabels = new Int32Array(n).fill(-1);
  const compNodes = [];
  let nComp = 0;
  const queue = new Int32Array(n);

  for (let start = 0; start < n; start++) {
    if (compLabels[start] !== -1) continue;
    const cid = nComp++;
    const nodes = [];
    let qh = 0;
    let qt = 0;
    queue[qt++] = start;
    compLabels[start] = cid;
    while (qh < qt) {
      const u = queue[qh++];
      nodes.push(u);
      const nbrs = adj[u];
      for (let t = 0; t < nbrs.length; t++) {
        const v = nbrs[t][0];
        if (compLabels[v] === -1) {
          compLabels[v] = cid;
          queue[qt++] = v;
        }
      }
    }
    compNodes.push(nodes);
  }

  const bridgeEdges = [];
  if (nComp > 1) {
    // Prim's MST across components using exact minimum spherical distance between component pairs
    const compDist = new Float64Array(nComp * nComp).fill(Infinity);
    const bestPair = new Map();
    for (let c1 = 0; c1 < nComp; c1++) {
      const nodes1 = compNodes[c1];
      for (let c2 = c1 + 1; c2 < nComp; c2++) {
        const nodes2 = compNodes[c2];
        let bestD = Infinity;
        let bestU = -1;
        let bestV = -1;
        for (let a = 0; a < nodes1.length; a++) {
          const u = nodes1[a];
          const uOff = u * n;
          for (let b = 0; b < nodes2.length; b++) {
            const v = nodes2[b];
            const dist = dSphere[uOff + v];
            if (dist < bestD) {
              bestD = dist;
              bestU = u;
              bestV = v;
            }
          }
        }
        compDist[c1 * nComp + c2] = bestD;
        compDist[c2 * nComp + c1] = bestD;
        bestPair.set(`${c1},${c2}`, [bestU, bestV, Math.max(bestD, 1e-6)]);
      }
    }

    const inTree = new Uint8Array(nComp);
    const minEdge = new Float64Array(nComp).fill(Infinity);
    const parent = new Int32Array(nComp).fill(-1);
    minEdge[0] = 0;

    for (let step = 0; step < nComp; step++) {
      let u = -1;
      let best = Infinity;
      for (let c = 0; c < nComp; c++) {
        if (!inTree[c] && minEdge[c] < best) {
          best = minEdge[c];
          u = c;
        }
      }
      if (u === -1) break;
      inTree[u] = 1;
      if (parent[u] !== -1) {
        const aC = Math.min(u, parent[u]);
        const bC = Math.max(u, parent[u]);
        const [bu, bv, bw] = bestPair.get(`${aC},${bC}`);
        const eu = Math.min(bu, bv);
        const ev = Math.max(bu, bv);
        const key = `${eu},${ev}`;
        if (!edgeMap.has(key)) {
          edgeMap.set(key, [eu, ev, bw]);
        }
        bridgeEdges.push([eu, ev]);
      }
      for (let v = 0; v < nComp; v++) {
        if (!inTree[v]) {
          const w = compDist[u * nComp + v];
          if (w < minEdge[v]) {
            minEdge[v] = w;
            parent[v] = u;
          }
        }
      }
    }

    edges = Array.from(edgeMap.values());
    adj = buildAdjacencyFromEdges(n, edges);
  }

  edges.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  bridgeEdges.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  return { adj, edges, bridgeEdges };
}

class MinHeap {
  constructor() {
    this.nodes = [];
    this.dists = [];
  }
  get size() {
    return this.nodes.length;
  }
  push(node, dist) {
    let i = this.nodes.length;
    this.nodes.push(node);
    this.dists.push(dist);
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.dists[p] <= dist) break;
      this.nodes[i] = this.nodes[p];
      this.dists[i] = this.dists[p];
      i = p;
    }
    this.nodes[i] = node;
    this.dists[i] = dist;
  }
  pop() {
    const topNode = this.nodes[0];
    const topDist = this.dists[0];
    const lastNode = this.nodes.pop();
    const lastDist = this.dists.pop();
    const len = this.nodes.length;
    if (len > 0) {
      let i = 0;
      while (true) {
        const l = i * 2 + 1;
        const r = l + 1;
        if (l >= len) break;
        const best = r < len && this.dists[r] < this.dists[l] ? r : l;
        if (this.dists[best] >= lastDist) break;
        this.nodes[i] = this.nodes[best];
        this.dists[i] = this.dists[best];
        i = best;
      }
      this.nodes[i] = lastNode;
      this.dists[i] = lastDist;
    }
    return [topNode, topDist];
  }
}

export function singleSourceDijkstra(adj, n, source) {
  const dists = new Float64Array(n).fill(Infinity);
  const preds = new Int32Array(n).fill(-1);
  const heap = new MinHeap();
  dists[source] = 0;
  heap.push(source, 0);

  while (heap.size > 0) {
    const [u, d] = heap.pop();
    if (d > dists[u]) continue;
    const nbrs = adj[u];
    for (let i = 0; i < nbrs.length; i++) {
      const v = nbrs[i][0];
      const nd = d + nbrs[i][1];
      if (nd < dists[v]) {
        dists[v] = nd;
        preds[v] = u;
        heap.push(v, nd);
      }
    }
  }
  return { dists, preds };
}

export function allPairsDijkstra(adj, n) {
  const dGeo = new Float32Array(n * n);
  for (let s = 0; s < n; s++) {
    const { dists } = singleSourceDijkstra(adj, n, s);
    const off = s * n;
    for (let t = 0; t < n; t++) {
      dGeo[off + t] = s === t ? 0 : dists[t];
    }
  }
  return dGeo;
}

/**
 * Classical MDS on squared geodesic distances (Isomap) using Gershgorin-shifted power iteration.
 */
export function computeIsomap(dGeodesic, n, nComponents = 2) {
  const coords = new Float32Array(n * nComponents);
  if (n <= 1) return coords;

  // Double-center D^2 -> Gram matrix B
  const d2 = new Float64Array(n * n);
  const rowMean = new Float64Array(n);
  let grandSum = 0;

  for (let i = 0; i < n; i++) {
    const off = i * n;
    let rSum = 0;
    for (let j = 0; j < n; j++) {
      const v = Number.isFinite(dGeodesic[off + j]) ? dGeodesic[off + j] : 0;
      const sq = v * v;
      d2[off + j] = sq;
      rSum += sq;
    }
    rowMean[i] = rSum / n;
    grandSum += rSum;
  }
  const grandMean = grandSum / (n * n);

  const B = new Float64Array(n * n);
  let maxRowAbsSum = 0;
  for (let i = 0; i < n; i++) {
    const off = i * n;
    const rm = rowMean[i];
    let absSum = 0;
    for (let j = 0; j < n; j++) {
      const val = -0.5 * (d2[off + j] - rm - rowMean[j] + grandMean);
      B[off + j] = val;
      absSum += Math.abs(val);
    }
    if (absSum > maxRowAbsSum) maxRowAbsSum = absSum;
  }

  // Gershgorin shift ensures all eigenvalues of B' = B + shift * I are >= 1.0
  const shift = maxRowAbsSum + 1.0;
  for (let i = 0; i < n; i++) {
    B[i * n + i] += shift;
  }

  const rng = makeRng(1337);
  const k = Math.min(nComponents, n - 1);
  const eigVecs = [];
  const v = new Float64Array(n);
  const w = new Float64Array(n);

  for (let comp = 0; comp < k; comp++) {
    let norm = 0;
    for (let i = 0; i < n; i++) {
      v[i] = rng() - 0.5;
      norm += v[i] * v[i];
    }
    norm = Math.sqrt(norm) || 1;
    for (let i = 0; i < n; i++) v[i] /= norm;

    let eigValShifted = 0;
    for (let iter = 0; iter < 160; iter++) {
      // w = B' * v
      for (let i = 0; i < n; i++) {
        const off = i * n;
        let sum = 0;
        for (let j = 0; j < n; j++) {
          sum += B[off + j] * v[j];
        }
        w[i] = sum;
      }

      // Orthogonalize against previously extracted eigenvectors for stability
      for (let prev = 0; prev < eigVecs.length; prev++) {
        const pv = eigVecs[prev];
        let dot = 0;
        for (let i = 0; i < n; i++) dot += w[i] * pv[i];
        for (let i = 0; i < n; i++) w[i] -= dot * pv[i];
      }

      let wNormSq = 0;
      for (let i = 0; i < n; i++) wNormSq += w[i] * w[i];
      const wNorm = Math.sqrt(wNormSq) || 1e-12;

      let diff = 0;
      let rayleigh = 0;
      for (let i = 0; i < n; i++) {
        const nextVal = w[i] / wNorm;
        diff += Math.abs(nextVal - v[i]);
        rayleigh += v[i] * w[i];
        v[i] = nextVal;
      }
      eigValShifted = rayleigh;
      if (diff < 1e-7) break;
    }

    const eigVecCopy = new Float64Array(v);
    eigVecs.push(eigVecCopy);

    // Hotelling deflation on shifted matrix
    for (let i = 0; i < n; i++) {
      const off = i * n;
      const vi = eigValShifted * eigVecCopy[i];
      for (let j = 0; j < n; j++) {
        B[off + j] -= vi * eigVecCopy[j];
      }
    }

    const eigVal = Math.max(0, eigValShifted - shift);
    const scale = Math.sqrt(eigVal);
    for (let i = 0; i < n; i++) {
      coords[i * nComponents + comp] = eigVecCopy[i] * scale;
    }
  }

  return coords;
}

/**
 * UMAP projection on precomputed geodesic distance matrix.
 */
export function computeUmap(dGeodesic, n, nComponents = 2, initCoords = null, seed = 42) {
  if (n < nComponents + 3) {
    return computeIsomap(dGeodesic, n, nComponents);
  }

  const nNeighbors = Math.min(15, n - 1);
  const targetEntropy = Math.log2(nNeighbors);

  // 1. Compute k-NN fuzzy weights p_{j|i}
  const knnIdx = new Int32Array(n * nNeighbors);
  const knnP = new Float32Array(n * nNeighbors);
  const idxBuf = new Int32Array(n);
  for (let i = 0; i < n; i++) idxBuf[i] = i;

  for (let i = 0; i < n; i++) {
    const off = i * n;
    const sorted = Array.from(idxBuf).sort((a, b) => dGeodesic[off + a] - dGeodesic[off + b]);
    const nbrs = [];
    const dists = [];
    for (let s = 0; s < sorted.length && nbrs.length < nNeighbors; s++) {
      const j = sorted[s];
      if (j === i) continue;
      nbrs.push(j);
      dists.push(Number.isFinite(dGeodesic[off + j]) ? dGeodesic[off + j] : 1e3);
    }

    let rho = 0;
    for (let k = 0; k < dists.length; k++) {
      if (dists[k] > 0) {
        rho = dists[k];
        break;
      }
    }

    let lo = 0;
    let hi = Infinity;
    let mid = 1.0;
    for (let iter = 0; iter < 64; iter++) {
      let psum = 0;
      for (let k = 0; k < dists.length; k++) {
        const d = dists[k] - rho;
        psum += d <= 0 ? 1.0 : Math.exp(-d / mid);
      }
      if (Math.abs(psum - targetEntropy) < 1e-5) break;
      if (psum > targetEntropy) {
        hi = mid;
        mid = hi === Infinity ? mid * 2 : (lo + hi) * 0.5;
      } else {
        lo = mid;
        mid = hi === Infinity ? mid * 2 : (lo + hi) * 0.5;
      }
    }

    const base = i * nNeighbors;
    for (let k = 0; k < dists.length; k++) {
      const d = dists[k] - rho;
      knnIdx[base + k] = nbrs[k];
      knnP[base + k] = d <= 0 ? 1.0 : Math.exp(-d / mid);
    }
  }

  // 2. Symmetrize fuzzy simplicial set: w = p_ij + p_ji - p_ij * p_ji
  const edgeWeightMap = new Map();
  for (let i = 0; i < n; i++) {
    const base = i * nNeighbors;
    for (let k = 0; k < nNeighbors; k++) {
      const j = knnIdx[base + k];
      const p = knnP[base + k];
      const u = i < j ? i : j;
      const v = i < j ? j : i;
      const key = `${u},${v}`;
      const prev = edgeWeightMap.get(key);
      if (prev === undefined) {
        edgeWeightMap.set(key, p);
      } else {
        edgeWeightMap.set(key, prev + p - prev * p);
      }
    }
  }

  const head = [];
  const tail = [];
  const weights = [];
  let maxW = 0;
  for (const [key, w] of edgeWeightMap.entries()) {
    const comma = key.indexOf(",");
    const u = Number(key.slice(0, comma));
    const v = Number(key.slice(comma + 1));
    head.push(u);
    tail.push(v);
    weights.push(w);
    if (w > maxW) maxW = w;
  }

  const nEpochs = 200;
  const epochsPerSample = new Float32Array(weights.length);
  const epochNextSample = new Float32Array(weights.length);
  for (let e = 0; e < weights.length; e++) {
    const eps = weights[e] > 0 ? maxW / weights[e] : Infinity;
    epochsPerSample[e] = eps;
    epochNextSample[e] = eps;
  }

  // 3. Initialize embedding from Isomap scaled to [-10, 10]
  const baseInit = initCoords || computeIsomap(dGeodesic, n, nComponents);
  const embedding = new Float32Array(n * nComponents);
  for (let comp = 0; comp < nComponents; comp++) {
    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < n; i++) {
      const val = baseInit[i * nComponents + comp];
      if (val < minV) minV = val;
      if (val > maxV) maxV = val;
    }
    const span = Math.max(maxV - minV, 1e-6);
    for (let i = 0; i < n; i++) {
      embedding[i * nComponents + comp] = 20.0 * ((baseInit[i * nComponents + comp] - minV) / span - 0.5);
    }
  }

  // Exact UMAP curve parameters for spread=1.0, min_dist=0.15
  const a = 1.414;
  const b = 0.948815;
  const negSampleRate = 5;
  const rng = makeRng(seed);

  const clip = (g) => (g > 4 ? 4 : g < -4 ? -4 : g);

  // 4. Optimize layout via SGD
  for (let epoch = 0; epoch < nEpochs; epoch++) {
    const alpha = 1.0 * (1.0 - epoch / nEpochs);
    for (let e = 0; e < weights.length; e++) {
      if (epochNextSample[e] > epoch) continue;
      const i = head[e];
      const j = tail[e];
      const offI = i * nComponents;
      const offJ = j * nComponents;

      let distSq = 0;
      for (let d = 0; d < nComponents; d++) {
        const diff = embedding[offI + d] - embedding[offJ + d];
        distSq += diff * diff;
      }

      if (distSq > 0) {
        const gradCoeff = (-2.0 * a * b * Math.pow(distSq, b - 1.0)) / (1.0 + a * Math.pow(distSq, b));
        for (let d = 0; d < nComponents; d++) {
          const gd = clip(gradCoeff * (embedding[offI + d] - embedding[offJ + d])) * alpha;
          embedding[offI + d] += gd;
          embedding[offJ + d] -= gd;
        }
      }

      // Negative sampling
      for (let nIdx = 0; nIdx < negSampleRate; nIdx++) {
        const k = Math.floor(rng() * n);
        if (k === i) continue;
        const offK = k * nComponents;
        let nDistSq = 0;
        for (let d = 0; d < nComponents; d++) {
          const diff = embedding[offI + d] - embedding[offK + d];
          nDistSq += diff * diff;
        }
        const repGrad = (2.0 * b) / ((0.001 + nDistSq) * (1.0 + a * Math.pow(nDistSq, b)));
        for (let d = 0; d < nComponents; d++) {
          const gd = clip(repGrad * (embedding[offI + d] - embedding[offK + d])) * alpha;
          embedding[offI + d] += gd;
        }
      }

      epochNextSample[e] += epochsPerSample[e];
    }
  }

  return embedding;
}

/**
 * Compute shrinkage-weighted geodesic weakness hotspots and NMS prototypes.
 */
export function computeHotspots(
  dGeodesic,
  n,
  positions,
  metricValues,
  {
    mNeighbors = HOTSPOT_NEIGHBORS_M,
    priorN = HOTSPOT_PRIOR_N,
    nmsOverlap = HOTSPOT_NMS_OVERLAP,
    topK = HOTSPOT_TOP_K,
    tagData = null,
  } = {}
) {
  const hotspotScores = new Float32Array(n);
  if (n === 0) return { scores: hotspotScores, prototypes: [] };
  const resolvedTagData = tagData || tagAllPositions(positions);

  const gameIds = positions.map((p) => p.game_id);
  const isDecided = positions.map((p) => Boolean(p.is_decided));
  const neighborSets = Array.from({ length: n }, () => []);
  const perNodeStats = new Map();

  // Median 5th nearest neighbor distance as bandwidth sigma
  const kthIdx = Math.min(5, Math.max(1, n - 1));
  const kthDists = [];
  const rowCopy = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    rowCopy.set(dGeodesic.subarray(i * n, (i + 1) * n));
    rowCopy.sort();
    const kd = rowCopy[kthIdx];
    if (Number.isFinite(kd) && kd > 0) kthDists.push(kd);
  }
  kthDists.sort((a, b) => a - b);
  const sigma = Math.max(
    kthDists.length > 0 ? kthDists[Math.floor(kthDists.length / 2)] : 1.0,
    1e-3
  );

  const idxBuf = Array.from({ length: n }, (_, idx) => idx);

  for (let i = 0; i < n; i++) {
    const off = i * n;
    const order = idxBuf.slice().sort((a, b) => dGeodesic[off + a] - dGeodesic[off + b]);
    const seenGames = new Set([gameIds[i]]);
    const picked = [];
    const pickedDists = [];

    for (let s = 0; s < order.length; s++) {
      const j = order[s];
      const dj = dGeodesic[off + j];
      if (j === i || !Number.isFinite(dj)) continue;
      if (isDecided[j]) continue;
      const gj = gameIds[j];
      if (seenGames.has(gj)) continue;
      seenGames.add(gj);
      picked.push(j);
      pickedDists.push(dj);
      if (picked.length >= mNeighbors) break;
    }

    if (picked.length === 0) continue;

    let wSum = 0;
    let weightedSum = 0;
    const denom = 2.0 * sigma * sigma;
    for (let k = 0; k < picked.length; k++) {
      const d = pickedDists[k];
      const w = Math.exp(-(d * d) / denom);
      wSum += w;
      weightedSum += w * metricValues[picked[k]];
    }
    if (wSum < 1e-9) continue;

    const meanR = weightedSum / wSum;
    const score = (wSum / (wSum + priorN)) * meanR;

    hotspotScores[i] = score;
    neighborSets[i] = [i, ...picked];
    perNodeStats.set(i, {
      n_eff: wSum,
      n_games: picked.length + (isDecided[i] ? 0 : 1),
      mean_residual: meanR,
      score,
    });
  }

  const distinctGamesTotal = new Set(gameIds).size;
  const minGamesReq = Math.min(3, distinctGamesTotal);
  const candidates = [];
  for (let i = 0; i < n; i++) {
    const st = perNodeStats.get(i);
    if (!isDecided[i] && st && st.n_games >= minGamesReq) {
      candidates.push(i);
    }
  }
  candidates.sort((a, b) => hotspotScores[a] - hotspotScores[b]);

  const prototypes = [];
  const selectedSets = [];

  for (const idx of candidates) {
    const nbrs = neighborSets[idx];
    if (!nbrs.length) continue;
    const curSet = new Set(nbrs);

    let overlaps = false;
    for (const prevSet of selectedSets) {
      let inter = 0;
      for (const item of curSet) {
        if (prevSet.has(item)) inter++;
      }
      if (inter / Math.max(curSet.size, 1) > nmsOverlap) {
        overlaps = true;
        break;
      }
    }
    if (overlaps) continue;

    selectedSets.push(curSet);

    const openingsCount = new Map();
    let sumEb = 0;
    let sumWin = 0;
    for (const j of nbrs) {
      const op = positions[j].opening_name || "Unknown";
      openingsCount.set(op, (openingsCount.get(op) || 0) + 1);
      sumEb += positions[j].expected_before;
      sumWin += positions[j].actual_score;
    }
    const topOpenings = Array.from(openingsCount.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3)
      .map(([name, count]) => ({ name, count }));

    const st = perNodeStats.get(idx);
    const enrich = computeTagEnrichment(nbrs, resolvedTagData);
    prototypes.push({
      rank: prototypes.length + 1,
      prototype_idx: idx,
      title: enrich.title,
      title_tags: enrich.title_tags,
      enriched_tags: enrich.enriched_tags,
      hotspot_score: roundN(st.score, 4),
      mean_residual: roundN(st.mean_residual, 4),
      n_eff: roundN(st.n_eff, 2),
      n_games: st.n_games,
      avg_expected_before: roundN(sumEb / nbrs.length, 4),
      win_rate: roundN(sumWin / nbrs.length, 4),
      top_openings: topOpenings,
      neighbor_indices: nbrs,
    });
    if (prototypes.length >= topK) break;
  }

  return { scores: hotspotScores, prototypes };
}

/**
 * HDBSCAN on precomputed geodesic distance matrix (MST -> Condensed Tree -> EOM).
 */
export function computeHdbscanClusters(dGeodesic, n, positions, tagData = null) {
  const labels = new Int32Array(n).fill(-1);
  if (n < 8) return { labels, clusters: [] };
  const resolvedTagData = tagData || tagAllPositions(positions);

  const minClusterSize = Math.max(6, Math.min(25, Math.floor(n / 35)));
  const minSamples = Math.min(4, Math.max(2, Math.floor(minClusterSize / 2)));

  // 1. Core distances: distance to minSamples-th nearest neighbor (including self at idx 0)
  const coreDist = new Float64Array(n);
  const rowBuf = new Float32Array(n);
  const coreIdx = Math.min(minSamples, n - 1);
  for (let i = 0; i < n; i++) {
    rowBuf.set(dGeodesic.subarray(i * n, (i + 1) * n));
    rowBuf.sort();
    coreDist[i] = Number.isFinite(rowBuf[coreIdx]) ? rowBuf[coreIdx] : 1e6;
  }

  // 2. Prim's MST on mutual reachability distance
  const inTree = new Uint8Array(n);
  const minD = new Float64Array(n).fill(Infinity);
  const parent = new Int32Array(n).fill(-1);
  minD[0] = 0;
  const mstEdges = [];

  for (let step = 0; step < n; step++) {
    let u = -1;
    let best = Infinity;
    for (let i = 0; i < n; i++) {
      if (!inTree[i] && minD[i] < best) {
        best = minD[i];
        u = i;
      }
    }
    if (u === -1) break;
    inTree[u] = 1;
    if (parent[u] !== -1) {
      mstEdges.push({ u: parent[u], v: u, w: best });
    }
    const cu = coreDist[u];
    const offU = u * n;
    for (let v = 0; v < n; v++) {
      if (inTree[v]) continue;
      const dg = Number.isFinite(dGeodesic[offU + v]) ? dGeodesic[offU + v] : 1e6;
      const mr = Math.max(cu, coreDist[v], dg);
      if (mr < minD[v]) {
        minD[v] = mr;
        parent[v] = u;
      }
    }
  }

  // 3. Single-linkage dendrogram via Union-Find
  mstEdges.sort((a, b) => a.w - b.w);
  const ufParent = new Int32Array(2 * n - 1);
  const ufSize = new Int32Array(2 * n - 1);
  for (let i = 0; i < 2 * n - 1; i++) {
    ufParent[i] = i;
    ufSize[i] = i < n ? 1 : 0;
  }
  const find = (x) => {
    while (ufParent[x] !== x) {
      ufParent[x] = ufParent[ufParent[x]];
      x = ufParent[x];
    }
    return x;
  };

  // Dendrogram nodes: n .. 2n-2
  const leftChild = new Int32Array(2 * n - 1).fill(-1);
  const rightChild = new Int32Array(2 * n - 1).fill(-1);
  const mergeDist = new Float64Array(2 * n - 1);
  const nodeSize = new Int32Array(2 * n - 1);
  for (let i = 0; i < n; i++) nodeSize[i] = 1;

  for (let m = 0; m < mstEdges.length; m++) {
    const { u, v, w } = mstEdges[m];
    const ru = find(u);
    const rv = find(v);
    const newNode = n + m;
    leftChild[newNode] = ru;
    rightChild[newNode] = rv;
    mergeDist[newNode] = w;
    nodeSize[newNode] = ufSize[ru] + ufSize[rv];
    ufParent[ru] = newNode;
    ufParent[rv] = newNode;
    ufSize[newNode] = nodeSize[newNode];
  }

  const rootNode = n + mstEdges.length - 1;
  if (rootNode < n) return { labels, clusters: [] };

  // 4. Condense tree with minClusterSize
  const relabel = new Int32Array(2 * n - 1).fill(-1);
  let nextCluster = n;
  const condensedEdges = []; // { parent, child, lambdaVal, childSize }

  const getLeaves = (start) => {
    const out = [];
    const stack = [start];
    while (stack.length) {
      const cur = stack.pop();
      if (cur < n) out.push(cur);
      else {
        stack.push(leftChild[cur], rightChild[cur]);
      }
    }
    return out;
  };

  relabel[rootNode] = nextCluster++;
  const bfs = [rootNode];
  let bIdx = 0;
  while (bIdx < bfs.length) {
    const cur = bfs[bIdx++];
    if (cur < n) continue;
    const lc = leftChild[cur];
    const rc = rightChild[cur];
    const lambdaVal = mergeDist[cur] > 0 ? 1.0 / mergeDist[cur] : 1e9;
    const parentCluster = relabel[cur];
    const lBig = nodeSize[lc] >= minClusterSize;
    const rBig = nodeSize[rc] >= minClusterSize;

    if (lBig && rBig) {
      const lCid = nextCluster++;
      const rCid = nextCluster++;
      relabel[lc] = lCid;
      relabel[rc] = rCid;
      condensedEdges.push({ parent: parentCluster, child: lCid, lambdaVal, childSize: nodeSize[lc] });
      condensedEdges.push({ parent: parentCluster, child: rCid, lambdaVal, childSize: nodeSize[rc] });
      bfs.push(lc, rc);
    } else if (!lBig && !rBig) {
      for (const leaf of getLeaves(lc)) {
        condensedEdges.push({ parent: parentCluster, child: leaf, lambdaVal, childSize: 1 });
      }
      for (const leaf of getLeaves(rc)) {
        condensedEdges.push({ parent: parentCluster, child: leaf, lambdaVal, childSize: 1 });
      }
    } else {
      const big = lBig ? lc : rc;
      const small = lBig ? rc : lc;
      relabel[big] = parentCluster;
      for (const leaf of getLeaves(small)) {
        condensedEdges.push({ parent: parentCluster, child: leaf, lambdaVal, childSize: 1 });
      }
      bfs.push(big);
    }
  }

  // 5. EOM stability extraction
  const numClustersTotal = nextCluster - n;
  if (numClustersTotal <= 1) return { labels, clusters: [] };

  const birthLambda = new Float64Array(nextCluster).fill(0);
  const stability = new Float64Array(nextCluster).fill(0);
  const childClusters = new Map();
  const clusterPoints = new Map();

  for (const e of condensedEdges) {
    if (e.child >= n) {
      birthLambda[e.child] = e.lambdaVal;
      if (!childClusters.has(e.parent)) childClusters.set(e.parent, []);
      childClusters.get(e.parent).push(e.child);
    } else {
      if (!clusterPoints.has(e.parent)) clusterPoints.set(e.parent, []);
      clusterPoints.get(e.parent).push(e.child);
    }
  }

  for (const e of condensedEdges) {
    const pBirth = birthLambda[e.parent];
    stability[e.parent] += Math.max(0, e.lambdaVal - pBirth) * e.childSize;
  }

  const selected = new Set();
  for (let cid = nextCluster - 1; cid >= n + 1; cid--) {
    const children = childClusters.get(cid);
    if (!children || children.length === 0) {
      selected.add(cid);
      continue;
    }
    let subtreeStab = 0;
    for (const ch of children) subtreeStab += stability[ch];
    if (subtreeStab > stability[cid]) {
      stability[cid] = subtreeStab;
    } else {
      // Deselect descendants and select cid
      const q = [...children];
      while (q.length) {
        const sub = q.pop();
        selected.delete(sub);
        const subCh = childClusters.get(sub);
        if (subCh) q.push(...subCh);
      }
      selected.add(cid);
    }
  }

  // Assign flat labels from selected clusters
  const sortedSel = Array.from(selected).sort((a, b) => a - b);
  sortedSel.forEach((cid, outId) => {
    const stack = [cid];
    while (stack.length) {
      const cur = stack.pop();
      const pts = clusterPoints.get(cur);
      if (pts) {
        for (const p of pts) labels[p] = outId;
      }
      const ch = childClusters.get(cur);
      if (ch) stack.push(...ch);
    }
  });

  // 6. Build cluster summaries matching geochessic/manifold.py
  const clusters = [];
  for (let cid = 0; cid < sortedSel.length; cid++) {
    const members = [];
    for (let i = 0; i < n; i++) {
      if (labels[i] === cid) members.push(i);
    }
    if (members.length === 0) continue;

    let medoidIdx = members[0];
    let bestDistSum = Infinity;
    for (let a = 0; a < members.length; a++) {
      const u = members[a];
      const offU = u * n;
      let dSum = 0;
      for (let b = 0; b < members.length; b++) {
        dSum += dGeodesic[offU + members[b]];
      }
      if (dSum < bestDistSum) {
        bestDistSum = dSum;
        medoidIdx = u;
      }
    }

    const distinctGames = new Set(members.map((m) => positions[m].game_id)).size;
    const opCounts = new Map();
    let sDrop3 = 0;
    let sRes = 0;
    let sDrop1 = 0;
    let sEb = 0;
    let sWin = 0;

    for (const m of members) {
      const p = positions[m];
      const op = p.opening_name || "Unknown";
      opCounts.set(op, (opCounts.get(op) || 0) + 1);
      sDrop3 += p.wdl_drop_3;
      sRes += p.outcome_residual;
      sDrop1 += p.wdl_drop_1;
      sEb += p.expected_before;
      sWin += p.actual_score;
    }

    const topOpenings = Array.from(opCounts.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3)
      .map(([name, count]) => ({ name, count }));

    const len = members.length;
    const enrich = computeTagEnrichment(members, resolvedTagData);
    clusters.push({
      cluster_id: cid,
      title: enrich.title,
      title_tags: enrich.title_tags,
      enriched_tags: enrich.enriched_tags,
      size: len,
      n_games: distinctGames,
      medoid_idx: medoidIdx,
      mean_wdl_drop_3: roundN(sDrop3 / len, 4),
      mean_outcome_residual: roundN(sRes / len, 4),
      mean_wdl_drop_1: roundN(sDrop1 / len, 4),
      avg_expected_before: roundN(sEb / len, 4),
      win_rate: roundN(sWin / len, 4),
      top_openings: topOpenings,
      member_indices: members,
    });
  }

  clusters.sort((a, b) => a.mean_wdl_drop_3 - b.mean_wdl_drop_3);
  return { labels, clusters };
}

/**
 * Full manifold fit on raw embeddings and position metadata.
 */
export function fitManifold(embeddings, positions, dim, k = KNN_K) {
  const n = positions.length;
  const { unitEmbeddings, diagnostics } = projectToHypersphere(embeddings, n, dim);
  const dSphere = sphericalDistanceMatrix(unitEmbeddings, n, dim);
  const gameIds = positions.map((p) => p.game_id);
  const { adj, edges, bridgeEdges } = buildCrossGameKnnGraph(dSphere, n, gameIds, k);
  const dGeodesic = allPairsDijkstra(adj, n);

  const isomap2d = computeIsomap(dGeodesic, n, 2);
  const isomap3d = computeIsomap(dGeodesic, n, 3);
  const umap2d = computeUmap(dGeodesic, n, 2, isomap2d, 42);
  const umap3d = computeUmap(dGeodesic, n, 3, isomap3d, 42);
  const tagData = tagAllPositions(positions);
  for (let i = 0; i < n; i++) {
    positions[i].domain_tags = tagData.positionTags[i];
  }
  const { labels: clusterLabels, clusters } = computeHdbscanClusters(
    dGeodesic,
    n,
    positions,
    tagData
  );

  return {
    unitEmbeddings,
    diagnostics,
    dSphere,
    dGeodesic,
    adj,
    edges,
    bridgeEdges,
    umap2d,
    isomap2d,
    umap3d,
    isomap3d,
    clusterLabels,
    clusters,
    tagData,
  };
}

/**
 * Fast on-demand geodesic neighbors query (< 3ms via sparse single-source Dijkstra).
 */
export function queryGeodesicNeighbors(dataset, idx, m = 20) {
  const n = dataset.positions.length;
  if (idx < 0 || idx >= n) {
    throw new Error(`Position index ${idx} out of range [0, ${n})`);
  }

  const { dists, preds } = singleSourceDijkstra(dataset.adj, n, idx);
  const order = [];
  for (let j = 0; j < n; j++) {
    if (j !== idx && Number.isFinite(dists[j])) {
      order.push(j);
    }
  }
  order.sort((a, b) => dists[a] - dists[b]);

  const d = dataset.embeddingDim;
  const uEmb = dataset.unitEmbeddings;
  const results = [];

  for (let i = 0; i < Math.min(m, order.length); i++) {
    const j = order[i];
    const dg = dists[j];
    const ds = sphericalDistancePair(uEmb, d, idx, j);
    let hops = 0;
    let cur = j;
    while (cur !== idx && cur >= 0 && hops <= n) {
      cur = preds[cur];
      hops++;
    }
    const np = dataset.positions[j];
    results.push({
      node_idx: j,
      geodesic_dist: roundN(dg, 4),
      spherical_dist: roundN(ds, 4),
      curvature_ratio: roundN(dg / Math.max(ds, 1e-6), 4),
      hops,
      fen: np.fen,
      player_color: np.player_color,
      opening_name: np.opening_name,
      ply: np.ply,
      move_number: np.move_number,
      played_move_san: np.played_move_san,
      expected_before: np.expected_before,
      wdl_drop_3: np.wdl_drop_3,
      outcome_residual: np.outcome_residual,
      wdl_drop_1: np.wdl_drop_1,
      actual_score: np.actual_score,
      game_id: np.game_id,
    });
  }

  return results;
}

/**
 * Fast on-demand shortest geodesic path query via sparse single-source Dijkstra.
 */
export function queryGeodesicPath(dataset, source, target) {
  const n = dataset.positions.length;
  if (source < 0 || source >= n || target < 0 || target >= n) {
    throw new Error("Source or target position index out of range");
  }

  const { dists, preds } = singleSourceDijkstra(dataset.adj, n, source);
  if (source !== target && preds[target] < 0) {
    throw new Error(`No geodesic path between ${source} and ${target}`);
  }

  const path = [];
  let cur = target;
  while (cur !== source) {
    path.push(cur);
    cur = preds[cur];
    if (cur < 0) throw new Error(`Broken predecessor chain between ${source} and ${target}`);
  }
  path.push(source);
  path.reverse();

  const d = dataset.embeddingDim;
  const uEmb = dataset.unitEmbeddings;
  const steps = [];
  let crossedBridge = false;

  for (let i = 0; i < path.length - 1; i++) {
    const u = path[i];
    const v = path[i + 1];
    const a = u < v ? u : v;
    const b = u < v ? v : u;
    const isBridge = dataset.bridgeEdgeSet.has(`${a},${b}`);
    if (isBridge) crossedBridge = true;
    const stepW = dists[v] - dists[u];
    steps.push({
      from: u,
      to: v,
      step_spherical_dist: roundN(stepW, 4),
      is_bridge: isBridge,
    });
  }

  const totalDg = dists[target];
  const directDs = sphericalDistancePair(uEmb, d, source, target);

  const nodes = [];
  let cumDist = 0;
  for (let k = 0; k < path.length; k++) {
    const nodeIdx = path[k];
    if (k > 0) cumDist += steps[k - 1].step_spherical_dist;
    const p = dataset.positions[nodeIdx];
    nodes.push({
      step: k,
      node_idx: nodeIdx,
      cum_geodesic_dist: roundN(cumDist, 4),
      step_dist: k > 0 ? steps[k - 1].step_spherical_dist : 0,
      is_bridge_step: k > 0 ? steps[k - 1].is_bridge : false,
      fen: p.fen,
      player_color: p.player_color,
      opening_name: p.opening_name,
      ply: p.ply,
      move_number: p.move_number,
      played_move_san: p.played_move_san,
      played_move_uci: p.played_move_uci,
      expected_before: p.expected_before,
      wdl_drop_3: p.wdl_drop_3,
      outcome_residual: p.outcome_residual,
      actual_score: p.actual_score,
      game_id: p.game_id,
    });
  }

  return {
    source,
    target,
    path,
    hops: Math.max(0, path.length - 1),
    steps,
    total_geodesic_dist: roundN(totalDg, 4),
    direct_spherical_dist: roundN(directDs, 4),
    curvature_ratio: source !== target ? roundN(totalDg / Math.max(directDs, 1e-6), 4) : 1.0,
    crossed_bridge: crossedBridge,
    nodes,
  };
}
