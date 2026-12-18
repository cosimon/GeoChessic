// LCZero INPUT_CLASSICAL_112_PLANE board encoder (exact port of geochessic/encoder.py).

import { Chess } from "../vendor/chess.js";

const PIECE_INDEX = {
  p: 0,
  n: 1,
  b: 2,
  r: 3,
  q: 4,
  k: 5,
};

/**
 * Capture a lightweight board snapshot for 8-ply history encoding.
 * pieces[sq] stores signed piece code:
 *   White: +(1..6) for P,N,B,R,Q,K
 *   Black: -(1..6) for p,n,b,r,q,k
 *   Empty: 0
 * where sq = rank * 8 + file (rank 0 = rank 1, file 0 = a-file).
 */
export function snapshotBoard(chess) {
  const pieces = new Int8Array(64);
  const grid = chess.board();
  let nonPawnMaterial = 0;
  let totalPieces = 0;

  for (let row = 0; row < 8; row++) {
    const rank = 7 - row;
    const gridRow = grid[row];
    for (let col = 0; col < 8; col++) {
      const cell = gridRow[col];
      if (!cell) continue;
      totalPieces++;
      const pIdx = PIECE_INDEX[cell.type];
      const code = cell.color === "w" ? pIdx + 1 : -(pIdx + 1);
      pieces[(rank << 3) | col] = code;
      if (cell.type === "n" || cell.type === "b") nonPawnMaterial += 3;
      else if (cell.type === "r") nonPawnMaterial += 5;
      else if (cell.type === "q") nonPawnMaterial += 9;
    }
  }

  const fen = chess.fen();
  const parts = fen.split(" ");
  const transKey = `${parts[0]} ${parts[1]} ${parts[2]} ${parts[3]}`;
  const halfmoveClock = Number(parts[4]) || 0;
  const wCastle = chess.getCastlingRights("w");
  const bCastle = chess.getCastlingRights("b");

  return {
    fen,
    turn: chess.turn(), // 'w' or 'b'
    pieces,
    wCastleK: Boolean(wCastle.k) && pieces[4] === 6 && pieces[7] === 4,
    wCastleQ: Boolean(wCastle.q) && pieces[4] === 6 && pieces[0] === 4,
    bCastleK: Boolean(bCastle.k) && pieces[60] === -6 && pieces[63] === -4,
    bCastleQ: Boolean(bCastle.q) && pieces[60] === -6 && pieces[56] === -4,
    halfmoveClock,
    transKey,
    nonPawnMaterial,
    totalPieces,
  };
}

/**
 * Encode up to 8 plies of board history into a Float32Array(112 * 64) tensor.
 * @param {Array} snapshots Chronological snapshots where snapshots[snapshots.length - 1] is current.
 * @param {Array<boolean>|null} repetitionFlags Optional boolean flags aligned with snapshots.
 * @returns {Float32Array}
 */
export function encodeBoardHistory(snapshots, repetitionFlags = null) {
  if (!snapshots || snapshots.length === 0) {
    throw new Error("snapshots must contain at least one board snapshot");
  }

  const planes = new Float32Array(112 * 64);
  const current = snapshots[snapshots.length - 1];
  const usWhite = current.turn === "w";
  const flip = !usWhite;

  let reps = repetitionFlags;
  if (!reps) {
    const seen = new Map();
    reps = new Array(snapshots.length);
    for (let i = 0; i < snapshots.length; i++) {
      const k = snapshots[i].transKey;
      const cnt = (seen.get(k) || 0) + 1;
      seen.set(k, cnt);
      reps[i] = cnt >= 2;
    }
  }

  const numHist = Math.min(8, snapshots.length);
  for (let t = 0; t < numHist; t++) {
    const idx = snapshots.length - 1 - t;
    const snap = snapshots[idx];
    const base = 13 * t;
    const pieces = snap.pieces;

    for (let sq = 0; sq < 64; sq++) {
      const code = pieces[sq];
      if (code === 0) continue;
      const isWhitePiece = code > 0;
      const pIdx = Math.abs(code) - 1;
      const isUs = usWhite ? isWhitePiece : !isWhitePiece;
      const planeOffset = isUs ? base + pIdx : base + 6 + pIdx;
      const mapped = flip ? sq ^ 56 : sq;
      planes[planeOffset * 64 + mapped] = 1.0;
    }

    if (reps[idx]) {
      planes.fill(1.0, (base + 12) * 64, (base + 13) * 64);
    }
  }

  // Auxiliary planes 104..111
  const usQ = usWhite ? current.wCastleQ : current.bCastleQ;
  const usK = usWhite ? current.wCastleK : current.bCastleK;
  const themQ = usWhite ? current.bCastleQ : current.wCastleQ;
  const themK = usWhite ? current.bCastleK : current.wCastleK;

  if (usQ) planes.fill(1.0, 104 * 64, 105 * 64);
  if (usK) planes.fill(1.0, 105 * 64, 106 * 64);
  if (themQ) planes.fill(1.0, 106 * 64, 107 * 64);
  if (themK) planes.fill(1.0, 107 * 64, 108 * 64);
  if (!usWhite) planes.fill(1.0, 108 * 64, 109 * 64);

  const rule50 = Math.min(current.halfmoveClock, 99) / 99.0;
  planes.fill(rule50, 109 * 64, 110 * 64);
  // plane 110 remains 0.0
  planes.fill(1.0, 111 * 64, 112 * 64);

  return planes;
}

/**
 * Convenience helper to encode a single FEN position (1-ply history).
 */
export function encodeFen(fen) {
  const chess = new Chess(fen);
  return encodeBoardHistory([snapshotBoard(chess)], [false]);
}
