// Middlegame position extraction and WDL residual attachment (port of geochessic/extractor.py).

import { Chess } from "../vendor/chess.js";
import {
  DECIDED_HIGH,
  DECIDED_LOW,
  LOOKAHEAD_PLIES,
  MAX_PLY,
  MAX_SAMPLES_PER_GAME,
  MIN_NON_PAWN_MATERIAL,
  MIN_PLY,
  MIN_TOTAL_PIECES,
  SAMPLE_STRIDE_PLIES,
} from "./config.js";
import { encodeBoardHistory, snapshotBoard } from "./encoder.js";

const PLANE_ELEMS = 112 * 64;

function playerColorAndScore(game, username) {
  const players = game.players || {};
  const whiteInfo = players.white || {};
  const blackInfo = players.black || {};
  const whiteName = whiteInfo.user?.name || "";
  const blackName = blackInfo.user?.name || "";
  const target = username.trim().toLowerCase();

  let playerColor;
  let playerRating;
  let oppRating;
  let oppName;

  if (whiteName.toLowerCase() === target) {
    playerColor = "w";
    playerRating = whiteInfo.rating ?? null;
    oppRating = blackInfo.rating ?? null;
    oppName = blackName || "Anonymous";
  } else if (blackName.toLowerCase() === target) {
    playerColor = "b";
    playerRating = blackInfo.rating ?? null;
    oppRating = whiteInfo.rating ?? null;
    oppName = whiteName || "Anonymous";
  } else {
    return null;
  }

  let actualScore;
  const winner = game.winner;
  if (!winner) {
    actualScore = 0.5;
  } else if (
    (winner === "white" && playerColor === "w") ||
    (winner === "black" && playerColor === "b")
  ) {
    actualScore = 1.0;
  } else {
    actualScore = 0.0;
  }

  return { playerColor, actualScore, playerRating, oppRating, oppName };
}

function concatPlanes(list) {
  const out = new Float32Array(list.length * PLANE_ELEMS);
  for (let i = 0; i < list.length; i++) {
    out.set(list[i], i * PLANE_ELEMS);
  }
  return out;
}

/**
 * Replay Lichess games, sample middlegame snapshots, and build batched input tensors.
 */
export async function extractPositionsFromGames(
  games,
  username,
  { onProgress = null, signal = null } = {}
) {
  const positions = [];
  const planesTList = [];
  const planesT1List = [];
  const t1Map = [];
  const t1TerminalScore = new Map();
  const planesT6List = [];
  const t6Map = [];

  const totalGames = games.length;

  for (let gIdx = 0; gIdx < totalGames; gIdx++) {
    if (signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }

    const game = games[gIdx];
    const metaInfo = playerColorAndScore(game, username);
    if (!metaInfo) continue;

    const movesStr = (game.moves || "").trim();
    if (!movesStr) continue;

    const initFen = game.initialFen;
    let chess;
    try {
      chess = initFen && initFen !== "startpos" ? new Chess(initFen) : new Chess();
    } catch {
      continue;
    }

    const boardsHist = [snapshotBoard(chess)];
    const repCounts = new Map([[boardsHist[0].transKey, 1]]);
    const repFlags = [false];
    const isGameOver = [chess.isGameOver()];
    const isCheckmate = [chess.isCheckmate()];
    const isDrawTerm = [chess.isStalemate() || chess.isInsufficientMaterial()];
    const sanMoves = [];
    const uciMoves = [];

    let validGame = true;
    const tokens = movesStr.split(/\s+/);
    for (const tok of tokens) {
      let mv;
      try {
        mv = chess.move(tok);
      } catch {
        validGame = false;
        break;
      }
      if (!mv) {
        validGame = false;
        break;
      }
      sanMoves.push(mv.san);
      uciMoves.push(mv.from + mv.to + (mv.promotion || ""));
      const snap = snapshotBoard(chess);
      boardsHist.push(snap);
      const cnt = (repCounts.get(snap.transKey) || 0) + 1;
      repCounts.set(snap.transKey, cnt);
      repFlags.push(cnt >= 2);
      isGameOver.push(chess.isGameOver());
      isCheckmate.push(chess.isCheckmate());
      isDrawTerm.push(chess.isStalemate() || chess.isInsufficientMaterial());
    }

    if (!validGame || boardsHist.length < MIN_PLY + 2) {
      continue;
    }

    const opening = game.opening || {};
    const openingEco = opening.eco || "";
    const openingName = opening.name || "Unknown Opening";
    const gameId = game.id || `game_${gIdx}`;
    const perf = game.perf || "";
    const playedAt = game.createdAt || 0;

    let lastSampledPly = -999;
    let samplesInGame = 0;
    const maxLoopPly = Math.min(MAX_PLY + 1, boardsHist.length - 1);

    for (let ply = MIN_PLY; ply < maxLoopPly; ply++) {
      if (samplesInGame >= MAX_SAMPLES_PER_GAME) break;
      if (ply - lastSampledPly < SAMPLE_STRIDE_PLIES) continue;

      const b = boardsHist[ply];
      if (b.turn !== metaInfo.playerColor || isGameOver[ply]) continue;
      if (b.nonPawnMaterial < MIN_NON_PAWN_MATERIAL) continue;
      if (b.totalPieces < MIN_TOTAL_PIECES) continue;

      const posIdx = positions.length;
      const startH = Math.max(0, ply - 7);
      planesTList.push(
        encodeBoardHistory(boardsHist.slice(startH, ply + 1), repFlags.slice(startH, ply + 1))
      );

      // 1-ply lookahead (opponent's turn after player's move)
      if (ply + 1 < boardsHist.length) {
        if (isCheckmate[ply + 1]) {
          t1Map.push(-1);
          t1TerminalScore.set(posIdx, 1.0);
        } else if (isDrawTerm[ply + 1]) {
          t1Map.push(-1);
          t1TerminalScore.set(posIdx, 0.5);
        } else {
          const s1 = Math.max(0, ply + 1 - 7);
          planesT1List.push(
            encodeBoardHistory(boardsHist.slice(s1, ply + 2), repFlags.slice(s1, ply + 2))
          );
          t1Map.push(planesT1List.length - 1);
        }
      } else {
        t1Map.push(-1);
        t1TerminalScore.set(posIdx, metaInfo.actualScore);
      }

      // 6-ply (3-move) lookahead (player's turn again)
      const targetPly = ply + LOOKAHEAD_PLIES;
      if (targetPly < boardsHist.length && !isGameOver[targetPly]) {
        const s6 = Math.max(0, targetPly - 7);
        planesT6List.push(
          encodeBoardHistory(boardsHist.slice(s6, targetPly + 1), repFlags.slice(s6, targetPly + 1))
        );
        t6Map.push(planesT6List.length - 1);
      } else {
        t6Map.push(-1);
      }

      const nextEnd = Math.min(sanMoves.length, ply + LOOKAHEAD_PLIES);
      const posObj = {
        id: posIdx,
        game_id: gameId,
        fen: b.fen,
        player_color: metaInfo.playerColor === "w" ? "white" : "black",
        ply,
        move_number: Math.floor(ply / 2) + 1,
        played_move_san: sanMoves[ply],
        played_move_uci: uciMoves[ply],
        next_moves_san: sanMoves.slice(ply, nextEnd),
        next_moves_uci: uciMoves.slice(ply, nextEnd),
        opening_eco: openingEco,
        opening_name: openingName,
        perf,
        player_rating: metaInfo.playerRating,
        opponent_rating: metaInfo.oppRating,
        opponent_name: metaInfo.oppName,
        actual_score: metaInfo.actualScore,
        played_at: playedAt,
      };
      if (game.url) posObj.game_url = game.url;
      positions.push(posObj);

      lastSampledPly = ply;
      samplesInGame++;
    }

    if (onProgress && (gIdx + 1) % 20 === 0) {
      onProgress(gIdx + 1, totalGames);
      // Yield to UI event loop during heavy replay
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  onProgress?.(totalGames, totalGames);

  return {
    positions,
    planesT: concatPlanes(planesTList),
    countT: planesTList.length,
    planesT1: concatPlanes(planesT1List),
    countT1: planesT1List.length,
    t1Map,
    t1TerminalScore,
    planesT6: concatPlanes(planesT6List),
    countT6: planesT6List.length,
    t6Map,
  };
}

function expectedScore(wdl, idx) {
  return wdl[idx * 3] + 0.5 * wdl[idx * 3 + 1];
}

function round4(v) {
  return Math.round(v * 10000) / 10000;
}

export function attachEvaluations(positions, { wdlT, wdlT1, wdlT6, t1Map, t1TerminalScore, t6Map }) {
  for (let idx = 0; idx < positions.length; idx++) {
    const pos = positions[idx];
    const pw = wdlT[idx * 3];
    const pd = wdlT[idx * 3 + 1];
    const pl = wdlT[idx * 3 + 2];
    const eb = pw + 0.5 * pd;

    const t1Idx = t1Map[idx];
    const ea1 = t1Idx >= 0 ? 1.0 - expectedScore(wdlT1, t1Idx) : t1TerminalScore.get(idx);

    const t6Idx = t6Map[idx];
    const ea3 = t6Idx >= 0 ? expectedScore(wdlT6, t6Idx) : pos.actual_score;

    pos.wdl_before = [round4(pw), round4(pd), round4(pl)];
    pos.expected_before = round4(eb);
    pos.expected_after_1 = round4(ea1);
    pos.expected_after_3 = round4(ea3);
    pos.wdl_drop_1 = round4(ea1 - eb);
    pos.wdl_drop_3 = round4(ea3 - eb);
    pos.outcome_residual = round4(pos.actual_score - eb);
    pos.is_decided = eb < DECIDED_LOW || eb > DECIDED_HIGH;
  }
  return positions;
}
