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

const PIECE_VALUES = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };

const SUPERSEDED_TAGS = new Set([
  "winning_material",
  "material_edge",
  "down_material",
  "queenless_mg",
  "heavy_piece_mg",
  "early_mg",
  "simplified_mg",
  "no_open_files",
]);

const FLIP_ASYMMETRIC_TAG = {
  player_uncastled: "opp_uncastled",
  opp_uncastled: "player_uncastled",
  exposed_player_king: "exposed_opp_king",
  exposed_opp_king: "exposed_player_king",
  player_king_attacked: "opp_king_attacked",
  opp_king_attacked: "player_king_attacked",
  player_bishop_pair: "opp_bishop_pair",
  opp_bishop_pair: "player_bishop_pair",
  space_advantage: "cramped_position",
  cramped_position: "space_advantage",
};

const STM_TAG_LABELS = {
  player_uncastled: "King in center (to-move)",
  opp_uncastled: "Opp king in center",
  exposed_player_king: "Exposed king (to-move)",
  exposed_opp_king: "Exposed opp king",
  player_king_attacked: "King under attack (to-move)",
  opp_king_attacked: "Opp king under attack",
  player_bishop_pair: "Bishop pair (to-move)",
  opp_bishop_pair: "Opp bishop pair",
  space_advantage: "Space edge (to-move)",
  cramped_position: "Cramped (to-move)",
};

const CONTINUOUS_PROBE_DEFS = [
  // WDL / Evaluation (oriented to side to move)
  { id: "stm_eval", pos: "Eval (to-move +)", neg: "Eval (to-move −)", group: "eval" },
  { id: "stm_win", pos: "Win prob (+)", neg: "Win prob (−)", group: "eval" },
  { id: "stm_loss", pos: "Loss prob (+)", neg: "Loss prob (−)", group: "eval" },
  { id: "draw_prob", pos: "Drawishness (+)", neg: "Decisive / low draw", group: "eval" },
  { id: "decisiveness", pos: "Decisiveness |W−L|", neg: "Balanced / even", group: "eval" },
  { id: "sharpness", pos: "Double-edged (W·L)", neg: "One-sided", group: "eval" },

  // Piece counts & phase
  { id: "total_queens", pos: "Queens on board (+)", neg: "Queenless / fewer Q", group: "piece" },
  { id: "total_rooks", pos: "Rooks on board (+)", neg: "Fewer rooks", group: "piece" },
  { id: "total_bishops", pos: "Bishops on board (+)", neg: "Fewer bishops", group: "piece" },
  { id: "total_knights", pos: "Knights on board (+)", neg: "Fewer knights", group: "piece" },
  { id: "total_minors", pos: "Minor pieces (+)", neg: "Fewer minors", group: "piece" },
  { id: "total_pawns", pos: "Pawn count (+)", neg: "Fewer pawns", group: "piece" },
  { id: "total_non_pawns", pos: "Pieces on board (+)", neg: "Simplified / endgame", group: "phase" },
  { id: "total_material", pos: "Total material (+)", neg: "Low material", group: "phase" },
  { id: "back_rank", pos: "Back-rank / early (+)", neg: "Developed / late", group: "phase" },

  // Material balance (side-to-move oriented)
  { id: "mat_diff", pos: "Material edge (+)", neg: "Material deficit", group: "balance" },
  { id: "mat_imbalance", pos: "Material imbalance (+)", neg: "Equal material", group: "balance" },
  { id: "pawn_diff", pos: "Pawn edge (+)", neg: "Pawn deficit", group: "balance" },
  { id: "bishop_vs_knight", pos: "Bishops > Knights", neg: "Knights > Bishops", group: "balance" },

  // Structure, king & Lc0 input-plane state
  { id: "home_pawns", pos: "Unmoved pawns (+)", neg: "Advanced pawns", group: "structure" },
  { id: "castling_rights", pos: "Castling rights (+)", neg: "No castling rights", group: "king" },
  { id: "open_files", pos: "Open files (+)", neg: "Closed files", group: "structure" },
  { id: "center_pawns", pos: "Center pawns (+)", neg: "Open center", group: "structure" },
  { id: "stm_king_file", pos: "King kingside (to-move)", neg: "King queenside (to-move)", group: "king" },
  { id: "opp_king_file", pos: "Opp king kingside", neg: "Opp king queenside", group: "king" },
  { id: "opp_side_kings", pos: "Opposite-wing kings", neg: "Same-wing kings", group: "king" },
  { id: "stm_king_rank", pos: "Active king (to-move)", neg: "Back-rank king", group: "king" },
  { id: "stm_pawn_push", pos: "Pawn push (to-move)", neg: "Compact pawns (to-move)", group: "structure" },
  { id: "opp_pawn_push", pos: "Opp pawn push", neg: "Opp compact pawns", group: "structure" },
  { id: "stm_piece_adv", pos: "Piece advance (to-move)", neg: "Passive pieces (to-move)", group: "activity" },
  { id: "opp_piece_adv", pos: "Opp piece advance", neg: "Opp passive pieces", group: "activity" },
  { id: "rule50", pos: "Quiet-move clock (+)", neg: "Recent capture/pawn", group: "meta" },
  { id: "black_to_move", pos: "Black to move", neg: "White to move", group: "meta" },
];

function computeRanks(values) {
  const n = values.length;
  const idx = new Int32Array(n);
  for (let i = 0; i < n; i++) idx[i] = i;
  idx.sort((a, b) => values[a] - values[b]);
  const ranks = new Float64Array(n);
  let i = 0;
  while (i < n) {
    let j = i;
    const vi = values[idx[i]];
    while (j + 1 < n && values[idx[j + 1]] === vi) j++;
    const avg = 0.5 * (i + j);
    for (let k = i; k <= j; k++) ranks[idx[k]] = avg;
    i = j + 1;
  }
  return ranks;
}

function normalizeZeroMeanUnit(vec) {
  const n = vec.length;
  if (n === 0) return null;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += vec[i];
  const mean = sum / n;
  const unit = new Float64Array(n);
  let normSq = 0;
  for (let i = 0; i < n; i++) {
    const c = vec[i] - mean;
    unit[i] = c;
    normSq += c * c;
  }
  const norm = Math.sqrt(normSq);
  if (!(norm > 1e-12)) return null;
  const inv = 1 / norm;
  for (let i = 0; i < n; i++) unit[i] *= inv;
  return { unit, norm };
}

function dotUnit(a, b) {
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += a[i] * b[i];
  return dot;
}

function buildContinuousProbes(positions) {
  const n = positions.length;
  const vecs = {};
  for (const def of CONTINUOUS_PROBE_DEFS) {
    vecs[def.id] = new Float64Array(n);
  }
  const moveVec = new Float64Array(n);
  const dropVec = new Float64Array(n);
  const sameSideFlags = new Uint8Array(n);
  const wFileP = new Int8Array(8);
  const bFileP = new Int8Array(8);

  for (let i = 0; i < n; i++) {
    const pos = positions[i];
    const parts = String(pos.fen || "").split(" ");
    const rows = (parts[0] || "").split("/");
    const turn = parts[1] || "w";
    const castling = parts[2] || "-";
    const halfmove = Number(parts[4]) || 0;
    const usW = turn === "w";
    const playerIsW = pos.player_color ? pos.player_color === "white" : usW;
    const sameSide = playerIsW === usW;
    sameSideFlags[i] = sameSide ? 1 : 0;

    wFileP.fill(0);
    bFileP.fill(0);
    let usP = 0, usN = 0, usB = 0, usR = 0, usQ = 0;
    let thP = 0, thN = 0, thB = 0, thR = 0, thQ = 0;
    let usMat = 0, thMat = 0;
    let usKingR = 0, usKingF = 4;
    let thKingF = 4;
    let backRank = 0;
    let homePawns = 0;
    let centerPawns = 0;
    let usPawnAdv = 0, thPawnAdv = 0;
    let usPieceAdv = 0, thPieceAdv = 0;

    for (let r = 0; r < 8 && r < rows.length; r++) {
      const whiteRank = 7 - r;
      let f = 0;
      const row = rows[r];
      for (let c = 0; c < row.length && f < 8; c++) {
        const ch = row[c];
        if (ch >= "1" && ch <= "8") {
          f += Number(ch);
          continue;
        }
        const isW = ch >= "A" && ch <= "Z";
        const t = isW ? ch.toLowerCase() : ch;
        const isUs = usW ? isW : !isW;
        const ownRank = isW ? whiteRank : 7 - whiteRank;
        const v = PIECE_VALUES[t] || 0;

        if (t === "p") {
          if (isW) wFileP[f]++;
          else bFileP[f]++;
          if (ownRank === 1) homePawns++;
          if ((f === 3 || f === 4) && ownRank >= 2 && ownRank <= 4) centerPawns++;
        } else if (t !== "k" && ownRank === 0) {
          backRank++;
        }

        if (isUs) {
          usMat += v;
          if (t === "p") { usP++; usPawnAdv += ownRank; }
          else if (t === "n") { usN++; usPieceAdv += ownRank; }
          else if (t === "b") { usB++; usPieceAdv += ownRank; }
          else if (t === "r") { usR++; usPieceAdv += ownRank; }
          else if (t === "q") { usQ++; usPieceAdv += ownRank; }
          else if (t === "k") { usKingR = ownRank; usKingF = f; }
        } else {
          thMat += v;
          if (t === "p") { thP++; thPawnAdv += ownRank; }
          else if (t === "n") { thN++; thPieceAdv += ownRank; }
          else if (t === "b") { thB++; thPieceAdv += ownRank; }
          else if (t === "r") { thR++; thPieceAdv += ownRank; }
          else if (t === "q") { thQ++; thPieceAdv += ownRank; }
          else if (t === "k") { thKingF = f; }
        }
        f++;
      }
    }

    let openFiles = 0;
    for (let f = 0; f < 8; f++) {
      if (wFileP[f] === 0 && bFileP[f] === 0) openFiles++;
    }

    const wdl = pos.wdl_before;
    let stmW = 0.33, stmD = 0.34, stmL = 0.33;
    if (
      Array.isArray(wdl) &&
      wdl.length >= 3 &&
      Number.isFinite(wdl[0]) &&
      Number.isFinite(wdl[1]) &&
      Number.isFinite(wdl[2])
    ) {
      stmW = sameSide ? wdl[0] : wdl[2];
      stmD = wdl[1];
      stmL = sameSide ? wdl[2] : wdl[0];
    } else if (Number.isFinite(pos.expected_before)) {
      const ev = sameSide ? pos.expected_before : 1 - pos.expected_before;
      stmW = ev;
      stmD = 0;
      stmL = 1 - ev;
    }

    const castlingRights =
      (castling.includes("K") ? 1 : 0) +
      (castling.includes("Q") ? 1 : 0) +
      (castling.includes("k") ? 1 : 0) +
      (castling.includes("q") ? 1 : 0);

    vecs.stm_eval[i] = stmW + 0.5 * stmD;
    vecs.stm_win[i] = stmW;
    vecs.stm_loss[i] = stmL;
    vecs.draw_prob[i] = stmD;
    vecs.decisiveness[i] = Math.abs(stmW - stmL);
    vecs.sharpness[i] = stmW * stmL;

    vecs.total_queens[i] = usQ + thQ;
    vecs.total_rooks[i] = usR + thR;
    vecs.total_bishops[i] = usB + thB;
    vecs.total_knights[i] = usN + thN;
    vecs.total_minors[i] = usN + thN + usB + thB;
    vecs.total_pawns[i] = usP + thP;
    vecs.total_non_pawns[i] = usN + thN + usB + thB + usR + thR + usQ + thQ;
    vecs.total_material[i] = usMat + thMat;
    vecs.back_rank[i] = backRank;

    vecs.mat_diff[i] = usMat - thMat;
    vecs.mat_imbalance[i] = Math.abs(usMat - thMat);
    vecs.pawn_diff[i] = usP - thP;
    vecs.bishop_vs_knight[i] = (usB - usN) - (thB - thN);

    vecs.home_pawns[i] = homePawns;
    vecs.castling_rights[i] = castlingRights;
    vecs.open_files[i] = openFiles;
    vecs.center_pawns[i] = centerPawns;
    vecs.stm_king_file[i] = usKingF;
    vecs.opp_king_file[i] = thKingF;
    vecs.opp_side_kings[i] = Math.abs(usKingF - thKingF);
    vecs.stm_king_rank[i] = usKingR;
    vecs.stm_pawn_push[i] = usP > 0 ? usPawnAdv / usP : 0;
    vecs.opp_pawn_push[i] = thP > 0 ? thPawnAdv / thP : 0;
    vecs.stm_piece_adv[i] = usPieceAdv;
    vecs.opp_piece_adv[i] = thPieceAdv;
    vecs.rule50[i] = halfmove;
    vecs.black_to_move[i] = usW ? 0 : 1;

    moveVec[i] = pos.move_number ?? Math.floor((pos.ply ?? 0) / 2) + 1;
    dropVec[i] = Number.isFinite(pos.wdl_drop_3) ? pos.wdl_drop_3 : 0;
  }

  const probes = [];
  for (const def of CONTINUOUS_PROBE_DEFS) {
    const rawNorm = normalizeZeroMeanUnit(vecs[def.id]);
    if (!rawNorm) continue;
    const rankNorm = normalizeZeroMeanUnit(computeRanks(vecs[def.id]));
    if (!rankNorm) continue;
    probes.push({
      id: def.id,
      pos: def.pos,
      neg: def.neg,
      group: def.group,
      rawUnit: rawNorm.unit,
      rankUnit: rankNorm.unit,
    });
  }

  return { probes, evalVec: vecs.stm_eval, moveVec, dropVec, sameSideFlags };
}

function meanOf(vec) {
  let s = 0;
  for (let i = 0; i < vec.length; i++) s += vec[i];
  return vec.length > 0 ? s / vec.length : 0;
}

function normCentered(vec, mean) {
  let sq = 0;
  for (let i = 0; i < vec.length; i++) {
    const diff = vec[i] - mean;
    sq += diff * diff;
  }
  return Math.sqrt(sq);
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

  // 6. Compute side-to-move-aligned semantic hints per dimension
  //    (Lc0 WDL decomposition, piece counts, material balance, structure/king geometry,
  //     and non-redundant domain tags validated with Pearson + Spearman correlation).
  const { probes, evalVec, moveVec, dropVec, sameSideFlags } = buildContinuousProbes(positions);
  const evalMean = meanOf(evalVec);
  const moveMean = meanOf(moveVec);
  const dropMean = meanOf(dropVec);
  const evalNorm = normCentered(evalVec, evalMean);
  const moveNormLen = normCentered(moveVec, moveMean);
  const dropNorm = normCentered(dropVec, dropMean);

  // Collect non-redundant domain tags oriented to side-to-move (without mutating positions)
  const tagCounts = new Map();
  for (let i = 0; i < n; i++) {
    const dt = positions[i].domain_tags;
    if (!dt) continue;
    const sameSide = sameSideFlags[i] === 1;
    for (let k = 0; k < dt.length; k++) {
      const rawTid = dt[k];
      if (SUPERSEDED_TAGS.has(rawTid)) continue;
      const tid = !sameSide && FLIP_ASYMMETRIC_TAG[rawTid] ? FLIP_ASYMMETRIC_TAG[rawTid] : rawTid;
      tagCounts.set(tid, (tagCounts.get(tid) || 0) + 1);
    }
  }

  // Filter informative domain tags (5% to 95% prevalence)
  const minTag = Math.max(3, Math.floor(n * 0.05));
  const maxTag = Math.min(n - 3, Math.ceil(n * 0.95));
  const tagSpecs = [];
  const tagMemberLists = new Map();
  for (const [tid, cnt] of tagCounts.entries()) {
    if (cnt >= minTag && cnt <= maxTag) {
      const pRate = cnt / n;
      tagSpecs.push({
        id: tid,
        label: STM_TAG_LABELS[tid] || getTagLabel(tid),
        pRate,
        vecNorm: Math.sqrt(n * pRate * (1 - pRate)),
      });
      tagMemberLists.set(tid, []);
    }
  }

  for (let i = 0; i < n; i++) {
    const dt = positions[i].domain_tags;
    if (!dt) continue;
    const sameSide = sameSideFlags[i] === 1;
    for (let k = 0; k < dt.length; k++) {
      const rawTid = dt[k];
      if (SUPERSEDED_TAGS.has(rawTid)) continue;
      const tid = !sameSide && FLIP_ASYMMETRIC_TAG[rawTid] ? FLIP_ASYMMETRIC_TAG[rawTid] : rawTid;
      const list = tagMemberLists.get(tid);
      if (list) list.push(i);
    }
  }

  // Adaptive significance threshold guards against spurious correlations on small n
  const minScore = Math.max(0.28, 3.2 / Math.sqrt(Math.max(10, n - 2)));

  const dimCol = new Float64Array(n);
  const dimRawUnit = new Float64Array(n);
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
        hintCorr: 0,
        hintSpearman: 0,
        hintScore: 0,
        hintId: null,
      };
      continue;
    }

    const dNorm = colNorms[d];
    const invNorm = dNorm > 1e-12 ? 1 / dNorm : 0;
    for (let i = 0; i < n; i++) {
      const v = coordsMatrix[i * dim + d];
      dimCol[i] = v;
      dimRawUnit[i] = v * invNorm;
    }
    const dimRankObj = normalizeZeroMeanUnit(computeRanks(dimCol));
    const dimRankUnit = dimRankObj ? dimRankObj.unit : null;

    const evalCorr = pearsonWithVector(coordsMatrix, n, dim, d, evalVec, evalMean, evalNorm, dNorm);
    const moveCorr = pearsonWithVector(coordsMatrix, n, dim, d, moveVec, moveMean, moveNormLen, dNorm);
    const dropCorr = pearsonWithVector(coordsMatrix, n, dim, d, dropVec, dropMean, dropNorm, dNorm);

    let best = null;
    if (dimRankUnit) {
      for (let p = 0; p < probes.length; p++) {
        const pr = probes[p];
        const rp = dotUnit(dimRawUnit, pr.rawUnit);
        const rs = dotUnit(dimRankUnit, pr.rankUnit);
        if (rp * rs <= 0) continue;
        const score = 0.5 * (Math.abs(rp) + Math.abs(rs));
        if (!best || score > best.score) {
          best = {
            id: pr.id,
            text: rp >= 0 ? pr.pos : pr.neg,
            rp,
            rs,
            score,
          };
        }
      }
    }

    let bestTag = null;
    if (dimRankUnit) {
      for (let t = 0; t < tagSpecs.length; t++) {
        const ts = tagSpecs[t];
        const members = tagMemberLists.get(ts.id);
        let sumRaw = 0;
        let sumRank = 0;
        for (let k = 0; k < members.length; k++) {
          const idx = members[k];
          sumRaw += dimRawUnit[idx];
          sumRank += dimRankUnit[idx];
        }
        // Exact for binary {0,1} tags because tied ranks are a positive affine transform
        const rp = sumRaw / ts.vecNorm;
        const rs = sumRank / ts.vecNorm;
        if (rp * rs <= 0) continue;
        const score = 0.5 * (Math.abs(rp) + Math.abs(rs));
        if (!bestTag || score > bestTag.score) {
          bestTag = { id: ts.id, label: ts.label, corr: rp, spearman: rs, score };
        }
        if (!best || score > best.score) {
          best = {
            id: `tag:${ts.id}`,
            text: rp >= 0 ? `${ts.label} (+)` : `${ts.label} (−)`,
            rp,
            rs,
            score,
          };
        }
      }
    }

    const hasStrongHint = best && best.score >= minScore;
    dimMeta[d] = {
      dim: d,
      std: std[d],
      active: true,
      rmsStep: rmsStep[d],
      evalCorr,
      moveCorr,
      dropCorr,
      topTag: bestTag && bestTag.score >= minScore ? bestTag : null,
      hint: hasStrongHint ? best.text : "Latent motif",
      hintCorr: hasStrongHint ? best.rp : 0,
      hintSpearman: hasStrongHint ? best.rs : 0,
      hintScore: hasStrongHint ? best.score : 0,
      hintId: hasStrongHint ? best.id : null,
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
      hint1Corr: dimMeta[a].hintCorr,
      hint2Corr: dimMeta[b].hintCorr,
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
