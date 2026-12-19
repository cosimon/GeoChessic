// Optional move-by-move dense trajectory extraction from locally stored IndexedDB games.

import { Chess } from "../vendor/chess.js";
import { fetchChessComGames } from "./chesscom.js";
import { DECIDED_HIGH, DECIDED_LOW } from "./config.js";
import { embedder } from "./embedder.js";
import { encodeBoardHistory, snapshotBoard } from "./encoder.js";
import { fetchLichessGames } from "./lichess.js";
import { projectToHypersphere } from "./manifold.js";
import {
  decodeFloat16Base64,
  encodeFloat16Base64,
  loadLocalDenseArchive,
  loadLocalGamesArchive,
  normalizePlatform,
  saveLocalDenseArchive,
} from "./storage.js";
import { extractPositionTags } from "./tags.js";

const PLANE_ELEMS = 112 * 64;

function round4(v) {
  return Math.round(v * 10000) / 10000;
}

function playerMeta(game, username) {
  const players = game.players || {};
  const whiteInfo = players.white || {};
  const blackInfo = players.black || {};
  const whiteName = whiteInfo.user?.name || "";
  const blackName = blackInfo.user?.name || "";
  const target = (username || "").trim().toLowerCase();

  let playerColor;
  let oppName;
  if (whiteName.toLowerCase() === target) {
    playerColor = "w";
    oppName = blackName || "Anonymous";
  } else if (blackName.toLowerCase() === target) {
    playerColor = "b";
    oppName = whiteName || "Anonymous";
  } else {
    return null;
  }

  let actualScore = 0.5;
  if (game.winner === "white") actualScore = playerColor === "w" ? 1.0 : 0.0;
  else if (game.winner === "black") actualScore = playerColor === "b" ? 1.0 : 0.0;

  return { playerColor, actualScore, oppName };
}

function hydrateDensePayload(raw) {
  if (!raw || !raw.positions || !raw.unit_embeddings_f16_b64) return null;
  const unitEmbeddings = decodeFloat16Base64(raw.unit_embeddings_f16_b64);
  const embeddingDim = raw.summary?.embedding_dim || 192;
  return {
    isDense: true,
    summary: raw.summary,
    positions: raw.positions,
    unitEmbeddings,
    embeddingDim,
  };
}

export async function loadCachedDenseTrajectories(username, platform = "lichess") {
  if (!username) return null;
  const raw = await loadLocalDenseArchive(username, normalizePlatform(platform));
  if (!raw) return null;
  return hydrateDensePayload(raw);
}

/**
 * Replay locally archived games from ply 0 to end, sample every `stridePlies`,
 * run 1x LCZero embedding inference per sample, and cache Float16 curves in IndexedDB.
 */
export async function extractDenseTrajectories({
  username,
  platform = "lichess",
  stridePlies = 1,
  maxGames = 25,
  onProgress = null,
  signal = null,
}) {
  const plat = normalizePlatform(platform);
  const cleanUser = (username || "").trim();
  const notify = (stage, current, total, message) =>
    onProgress?.({ stage, current, total: Math.max(1, total), message });

  const archive = await loadLocalGamesArchive(cleanUser, plat);
  let games = archive?.games || [];

  if (games.length === 0) {
    const platformLabel = plat === "chesscom" ? "Chess.com" : "Lichess";
    notify(
      "fetching",
      0,
      maxGames,
      `Fetching up to ${maxGames} full games for ${cleanUser} from ${platformLabel}...`
    );
    const fetchFn = plat === "chesscom" ? fetchChessComGames : fetchLichessGames;
    games = await fetchFn(cleanUser, {
      maxGames,
      perfTypes: "blitz,rapid,classical",
      signal,
      onProgress: (cur, tot, customMsg) =>
        notify("fetching", cur, tot, customMsg || `Fetched ${cur} / ${tot} games...`),
    });
    if (!games.length) {
      throw new Error(`No standard rated games found for ${platformLabel} user '${cleanUser}'.`);
    }
  } else {
    games = games.slice(0, maxGames);
  }

  notify("model", 0, 1, "Preparing LCZero neural network for full-game curves...");
  const { provider, meta } = await embedder.ensureInitialized({
    signal,
    onProgress: (loaded, total, msg) => notify("model", loaded, total, msg),
  });

  const planesList = [];
  const positions = [];
  const gameRanges = [];

  for (let gIdx = 0; gIdx < games.length; gIdx++) {
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const game = games[gIdx];
    const info = playerMeta(game, username);
    if (!info) continue;

    const movesStr = (game.moves || "").trim();
    if (!movesStr) continue;

    let chess;
    try {
      chess =
        game.initialFen && game.initialFen !== "startpos"
          ? new Chess(game.initialFen)
          : new Chess();
    } catch {
      continue;
    }

    const boardsHist = [snapshotBoard(chess)];
    const repCounts = new Map([[boardsHist[0].transKey, 1]]);
    const repFlags = [false];
    const isGameOver = [chess.isGameOver()];
    const sanMoves = [];
    const uciMoves = [];

    let valid = true;
    const tokens = movesStr.split(/\s+/);
    for (const tok of tokens) {
      let mv;
      try {
        mv = chess.move(tok);
      } catch {
        valid = false;
        break;
      }
      if (!mv) {
        valid = false;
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
    }

    if (!valid || boardsHist.length < 4) continue;

    const sampledPlies = [];
    for (let ply = 0; ply < boardsHist.length; ply += stridePlies) {
      if (!isGameOver[ply]) sampledPlies.push(ply);
    }
    const lastNonTerm = (() => {
      for (let ply = boardsHist.length - 1; ply >= 0; ply--) {
        if (!isGameOver[ply]) return ply;
      }
      return -1;
    })();
    if (lastNonTerm >= 0 && sampledPlies[sampledPlies.length - 1] !== lastNonTerm) {
      sampledPlies.push(lastNonTerm);
    }
    if (sampledPlies.length < 2) continue;

    const startIdx = positions.length;
    const gameId = game.id || `dense_game_${gIdx}`;
    const openingName = game.opening?.name || "Unknown Opening";

    for (let k = 0; k < sampledPlies.length; k++) {
      const ply = sampledPlies[k];
      const b = boardsHist[ply];
      const startH = Math.max(0, ply - 7);
      planesList.push(
        encodeBoardHistory(boardsHist.slice(startH, ply + 1), repFlags.slice(startH, ply + 1))
      );

      const nextEnd = Math.min(sanMoves.length, ply + 6);
      const posObj = {
        id: positions.length,
        game_id: gameId,
        fen: b.fen,
        player_color: info.playerColor === "w" ? "white" : "black",
        turn: b.turn === "w" ? "white" : "black",
        ply,
        move_number: Math.floor(ply / 2) + 1,
        played_move_san: sanMoves[ply] || "",
        played_move_uci: uciMoves[ply] || "",
        next_moves_san: sanMoves.slice(ply, nextEnd),
        next_moves_uci: uciMoves.slice(ply, nextEnd),
        opening_name: openingName,
        opponent_name: info.oppName,
        actual_score: info.actualScore,
        perf: game.perf || "",
        played_at: game.createdAt || 0,
      };
      if (game.url) posObj.game_url = game.url;
      posObj.domain_tags = extractPositionTags(posObj);
      positions.push(posObj);
    }
    gameRanges.push({ start: startIdx, end: positions.length, playerColor: info.playerColor });

    if ((gIdx + 1) % 10 === 0) {
      notify("extracting", gIdx + 1, games.length, `Replaying games (${gIdx + 1} / ${games.length})...`);
      await new Promise((r) => setTimeout(r, 0));
    }
  }

  const count = positions.length;
  if (count < 4) {
    throw new Error("Could not extract enough full-game positions from the local archive.");
  }

  const planesFlat = new Float32Array(count * PLANE_ELEMS);
  for (let i = 0; i < count; i++) {
    planesFlat.set(planesList[i], i * PLANE_ELEMS);
  }

  notify("embedding", 0, count, `Embedding ${count} full-game positions (${provider.toUpperCase()})...`);
  const { embeddings, wdl } = await embedder.inferBatch(planesFlat, count, {
    signal,
    onProgress: (done) =>
      notify("embedding", done, count, `Embedding full-game curves (${done} / ${count})...`),
  });

  // Orient WDL and expected score consistently to the analyzed player's perspective
  const playerExpected = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    const p = positions[i];
    const sideMatches = p.turn === p.player_color;
    const rawW = wdl[i * 3];
    const rawD = wdl[i * 3 + 1];
    const rawL = wdl[i * 3 + 2];
    const pw = sideMatches ? rawW : rawL;
    const pd = rawD;
    const pl = sideMatches ? rawL : rawW;
    const eb = pw + 0.5 * pd;
    playerExpected[i] = eb;
    p.wdl_before = [round4(pw), round4(pd), round4(pl)];
    p.expected_before = round4(eb);
    p.outcome_residual = round4(p.actual_score - eb);
    p.is_decided = eb < DECIDED_LOW || eb > DECIDED_HIGH;
    p.wdl_drop_1 = 0;
    p.wdl_drop_3 = 0;
  }

  // Approximate 1-step and ~3-move (6-ply) WDL deltas along each curve without extra inferences
  for (const gr of gameRanges) {
    for (let i = gr.start; i < gr.end; i++) {
      if (i + 1 < gr.end) {
        positions[i].wdl_drop_1 = round4(playerExpected[i + 1] - playerExpected[i]);
      }
      const targetPly = positions[i].ply + 6;
      let j = i;
      while (j + 1 < gr.end && positions[j].ply < targetPly) j++;
      if (j > i) {
        positions[i].wdl_drop_3 = round4(playerExpected[j] - playerExpected[i]);
      }
    }
  }

  const dim = meta.embedding_dim;
  const { unitEmbeddings, diagnostics } = projectToHypersphere(embeddings, count, dim);

  const summary = {
    username: username.trim(),
    platform: plat,
    is_dense: true,
    stride_plies: stridePlies,
    games_extracted: gameRanges.length,
    num_positions: count,
    embedding_dim: dim,
    model: meta.model_name,
    provider,
    diagnostics,
    extracted_at: Math.floor(Date.now() / 1000),
  };

  const payload = {
    format_version: 1,
    summary,
    positions,
    unit_embeddings_f16_b64: encodeFloat16Base64(unitEmbeddings),
  };

  try {
    await saveLocalDenseArchive(username, plat, payload);
  } catch (err) {
    console.warn("[GeoChessic] Failed to cache dense curves:", err);
  }

  notify("done", count, count, `Extracted ${gameRanges.length} full-game curves (${count} positions)`);
  return {
    isDense: true,
    summary,
    positions,
    unitEmbeddings,
    embeddingDim: dim,
  };
}
