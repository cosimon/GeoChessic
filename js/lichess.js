// Streaming Lichess public API client (CORS-enabled browser fetch).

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

export async function fetchLichessGames(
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
    throw new Error("Please enter a Lichess username.");
  }

  const params = new URLSearchParams({
    max: String(maxGames),
    perfType: perfTypes,
    rated: "true",
    opening: "true",
    moves: "true",
    clocks: "false",
    evals: "false",
  });
  const url = `https://lichess.org/api/games/user/${encodeURIComponent(cleanUser)}?${params.toString()}`;

  for (let attempt = 0; attempt < 4; attempt++) {
    if (signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }

    const resp = await fetch(url, {
      method: "GET",
      headers: { Accept: "application/x-ndjson" },
      signal,
    });

    if (resp.status === 429) {
      const waitMs = Math.min(30000, 4000 * (attempt + 1));
      onProgress?.(0, maxGames, `Lichess rate limit hit; retrying in ${waitMs / 1000}s...`);
      await sleep(waitMs, signal);
      continue;
    }

    if (resp.status === 404) {
      throw new Error(`Lichess user '${cleanUser}' not found.`);
    }

    if (!resp.ok) {
      throw new Error(`Lichess API error (HTTP ${resp.status}).`);
    }

    const games = [];
    const reader = resp.body?.getReader();
    if (!reader) {
      const text = await resp.text();
      for (const rawLine of text.split("\n")) {
        const line = rawLine.trim();
        if (!line) continue;
        const obj = JSON.parse(line);
        if ((obj.variant || "standard") === "standard" && obj.moves) {
          games.push(obj);
        }
      }
      onProgress?.(games.length, maxGames);
      return games;
    }

    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let nlIdx;
      while ((nlIdx = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, nlIdx).trim();
        buffer = buffer.slice(nlIdx + 1);
        if (!line) continue;
        const obj = JSON.parse(line);
        if ((obj.variant || "standard") === "standard" && obj.moves) {
          games.push(obj);
          if (games.length % 10 === 0) {
            onProgress?.(games.length, maxGames);
          }
        }
      }
    }

    buffer += decoder.decode();
    const tail = buffer.trim();
    if (tail) {
      const obj = JSON.parse(tail);
      if ((obj.variant || "standard") === "standard" && obj.moves) {
        games.push(obj);
      }
    }

    onProgress?.(games.length, maxGames);
    return games;
  }

  throw new Error("Lichess API rate limit exceeded after multiple retries.");
}
