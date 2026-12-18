// Chess.com Published Data API client & PGN normalizer (CORS-enabled browser fetch).

const STANDARD_START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const RESULT_TOKENS = new Set(["1-0", "0-1", "1/2-1/2", "*"]);

function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("Aborted", "AbortError"));
      return;
    }
    const id = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(id);
        reject(new DOMException("Aborted", "AbortError"));
      },
      { once: true }
    );
  });
}

/**
 * Parse a Chess.com PGN string into headers and a clean space-separated SAN move string.
 */
export function parseChessComPgn(pgn) {
  const headers = {};
  if (!pgn || typeof pgn !== "string") {
    return { headers, moves: "" };
  }

  const lines = pgn.replace(/\r\n?/g, "\n").split("\n");
  const moveLines = [];
  let inHeaders = true;

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (inHeaders) {
      if (!trimmed) continue;
      const match = trimmed.match(/^\[([A-Za-z0-9_]+)\s+"((?:\\.|[^"])*)"\]$/);
      if (match) {
        headers[match[1]] = match[2].replace(/\\"/g, '"').replace(/\\\\/g, "\\");
        continue;
      }
      inHeaders = false;
    }
    moveLines.push(rawLine);
  }

  let body = moveLines.join(" ");
  // Strip { ... } comments (e.g. {[%clk 0:02:59.9]}) and ; line comments
  body = body.replace(/\{[^}]*\}/g, " ");
  body = body.replace(/;[^\n]*/g, " ");

  // Strip nested (...) RAV variations if present
  let prevBody;
  do {
    prevBody = body;
    body = body.replace(/\([^()]*\)/g, " ");
  } while (body !== prevBody);

  // Strip NAGs ($1, $14, etc.) and move numbers (1., 1...)
  body = body.replace(/\$\d+/g, " ");
  body = body.replace(/\b\d+\.+/g, " ");

  const tokens = [];
  for (const rawTok of body.split(/\s+/)) {
    if (!rawTok) continue;
    if (RESULT_TOKENS.has(rawTok)) continue;
    const cleanTok = rawTok.replace(/[!?]+$/g, "");
    if (!cleanTok || RESULT_TOKENS.has(cleanTok)) continue;
    tokens.push(cleanTok);
  }

  return { headers, moves: tokens.join(" ") };
}

/**
 * Format a human-readable opening name from a Chess.com ECOUrl or fallback header.
 */
export function parseOpeningFromEcoUrl(ecoUrl, fallbackName = "") {
  if (ecoUrl && typeof ecoUrl === "string") {
    const m = ecoUrl.match(/\/openings\/([^?#]+)/i);
    if (m && m[1]) {
      let decoded;
      try {
        decoded = decodeURIComponent(m[1]);
      } catch {
        decoded = m[1];
      }
      const spaced = decoded.replace(/-/g, " ").replace(/\s+/g, " ").trim();
      const withoutMoves = spaced.replace(/\s+\d+\..*$/, "").trim();
      if (withoutMoves) {
        return withoutMoves;
      }
      if (spaced && !/^\d+\./.test(spaced)) {
        return spaced;
      }
    }
  }
  return (fallbackName || "").trim() || "Unknown Opening";
}

/**
 * Extract a deterministic canonical game ID for a Chess.com game.
 */
export function extractChessComGameId(game) {
  const url = game?.url || "";
  const m = url.match(/\/game\/(live|daily)\/(\d+)/i);
  if (m) {
    return `chesscom:${m[1].toLowerCase()}/${m[2]}`;
  }
  if (game?.uuid) {
    return `chesscom:${game.uuid}`;
  }
  return "";
}

/**
 * Normalize a Chess.com monthly archive game object into GeoChessic's canonical game schema.
 */
export function normalizeChessComGame(game) {
  const { headers, moves } = parseChessComPgn(game?.pgn || "");
  const white = game?.white || {};
  const black = game?.black || {};

  let winner;
  if (white.result === "win") {
    winner = "white";
  } else if (black.result === "win") {
    winner = "black";
  }

  const rawInitialFen = (headers.FEN || game?.initial_setup || "").trim();
  const initialFen =
    rawInitialFen && rawInitialFen !== STANDARD_START_FEN ? rawInitialFen : undefined;

  const out = {
    id: extractChessComGameId(game),
    source: "chesscom",
    url: game?.url || "",
    createdAt: (game?.end_time || 0) * 1000,
    perf: game?.time_class || "",
    variant: "standard",
    players: {
      white: {
        rating: white.rating ?? null,
        user: { name: white.username || "" },
      },
      black: {
        rating: black.rating ?? null,
        user: { name: black.username || "" },
      },
    },
    opening: {
      eco: headers.ECO || "",
      name: parseOpeningFromEcoUrl(game?.eco || headers.ECOUrl, headers.Opening),
    },
    moves,
  };

  if (winner) out.winner = winner;
  if (initialFen) out.initialFen = initialFen;

  return out;
}

function buildAllowedTimeClasses(perfTypes) {
  const allowed = new Set();
  for (const raw of (perfTypes || "blitz,rapid,classical").split(",")) {
    const t = raw.trim().toLowerCase();
    if (!t) continue;
    if (t === "classical") {
      allowed.add("daily");
    } else {
      allowed.add(t);
    }
  }
  if (allowed.size === 0) {
    allowed.add("blitz");
    allowed.add("rapid");
    allowed.add("daily");
  }
  return allowed;
}

async function fetchJsonWithRetry(
  url,
  { signal = null, onProgress = null, cur = 0, total = 1, notFoundMessage = null } = {}
) {
  for (let attempt = 0; attempt < 4; attempt++) {
    if (signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }

    const resp = await fetch(url, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal,
    });

    if (resp.status === 429) {
      const waitMs = Math.min(30000, 4000 * (attempt + 1));
      onProgress?.(cur, total, `Chess.com rate limit hit; retrying in ${waitMs / 1000}s...`);
      await sleep(waitMs, signal);
      continue;
    }

    if ((resp.status === 404 || resp.status === 410) && notFoundMessage) {
      throw new Error(notFoundMessage);
    }

    if (!resp.ok) {
      throw new Error(`Chess.com API error (HTTP ${resp.status}).`);
    }

    return await resp.json();
  }

  throw new Error("Chess.com API rate limit exceeded after multiple retries.");
}

export async function fetchChessComGames(
  username,
  {
    maxGames = 100,
    perfTypes = "blitz,rapid,classical",
    signal = null,
    onProgress = null,
  } = {}
) {
  const cleanUser = (username || "").trim();
  if (!cleanUser) {
    throw new Error("Please enter a Chess.com username.");
  }

  const lowerUser = cleanUser.toLowerCase();
  const allowedClasses = buildAllowedTimeClasses(perfTypes);
  const archivesUrl = `https://api.chess.com/pub/player/${encodeURIComponent(lowerUser)}/games/archives`;

  const archivesData = await fetchJsonWithRetry(archivesUrl, {
    signal,
    onProgress,
    cur: 0,
    total: maxGames,
    notFoundMessage: `Chess.com user '${cleanUser}' not found.`,
  });

  const archives = Array.isArray(archivesData?.archives) ? archivesData.archives : [];
  const games = [];

  for (let aIdx = archives.length - 1; aIdx >= 0 && games.length < maxGames; aIdx--) {
    if (signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }

    const monthUrl = archives[aIdx];
    const monthData = await fetchJsonWithRetry(monthUrl, {
      signal,
      onProgress,
      cur: games.length,
      total: maxGames,
    });

    const monthGames = Array.isArray(monthData?.games) ? monthData.games : [];
    for (let gIdx = monthGames.length - 1; gIdx >= 0 && games.length < maxGames; gIdx--) {
      const g = monthGames[gIdx];
      if (!g || g.rules !== "chess" || g.rated !== true) continue;
      if (!allowedClasses.has(g.time_class)) continue;
      if (!g.pgn) continue;

      const norm = normalizeChessComGame(g);
      if (!norm.moves) continue;

      games.push(norm);
      if (games.length % 10 === 0) {
        onProgress?.(games.length, maxGames);
      }
    }
  }

  onProgress?.(games.length, maxGames);
  return games;
}
