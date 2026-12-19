// Lightweight pure-FEN chess domain tagger and hypergeometric enrichment auto-titler.
// NOTE: All manifold distances, k-NN geometry, UMAP/Isomap projections, and HDBSCAN clustering
// remain strictly driven by the pretrained LCZero 192-D CNN embedding vector.

export const TAG_DEFS = {
  // Castling & king placement
  opposite_castling:    { label: "Opposite-side castling", category: "castling", tier: 1.0 },
  same_ks_castling:     { label: "Same-side kingside castling", category: "castling", tier: 1.0 },
  same_qs_castling:     { label: "Same-side queenside castling", category: "castling", tier: 1.0 },
  player_uncastled:     { label: "Your king in center", category: "castling", tier: 1.0 },
  opp_uncastled:        { label: "Opponent king in center", category: "castling", tier: 1.0 },
  both_uncastled:       { label: "Both kings uncastled", category: "castling", tier: 1.0 },
  qs_castling:          { label: "Queenside castling", category: "castling", tier: 1.0 },

  // King safety & wing storms
  exposed_player_king:  { label: "Exposed king (yours)", category: "king_safety", tier: 1.0 },
  exposed_opp_king:     { label: "Exposed opponent king", category: "king_safety", tier: 1.0 },
  player_king_attacked: { label: "King-zone pressure", category: "king_safety", tier: 1.0 },
  opp_king_attacked:    { label: "King-zone attack", category: "king_safety", tier: 1.0 },
  kingside_pawn_storm:  { label: "Kingside pawn storm", category: "king_safety", tier: 1.0 },
  queenside_pawn_storm: { label: "Queenside pawn storm", category: "king_safety", tier: 1.0 },

  // Open & half-open files
  open_d_file:          { label: "Open d-file", category: "files", tier: 1.0 },
  open_e_file:          { label: "Open e-file", category: "files", tier: 1.0 },
  open_c_file:          { label: "Open c-file", category: "files", tier: 1.0 },
  open_f_file:          { label: "Open f-file", category: "files", tier: 1.0 },
  open_ab_file:         { label: "Open a/b-file", category: "files", tier: 1.0 },
  open_gh_file:         { label: "Open g/h-file", category: "files", tier: 1.0 },
  half_open_c_file:     { label: "Half-open c-file", category: "files", tier: 1.0 },
  half_open_d_file:     { label: "Half-open d-file", category: "files", tier: 1.0 },
  half_open_e_file:     { label: "Half-open e-file", category: "files", tier: 1.0 },
  no_open_files:        { label: "Closed files", category: "files", tier: 0.7 },

  // Center character & space
  locked_center:        { label: "Locked pawn center", category: "center", tier: 1.0 },
  open_center:          { label: "Open center", category: "center", tier: 1.0 },
  central_tension:      { label: "Central pawn tension", category: "center", tier: 1.0 },
  space_advantage:      { label: "Space advantage", category: "center", tier: 1.0 },
  cramped_position:     { label: "Cramped position", category: "center", tier: 1.0 },

  // Pawn structures
  iqp:                  { label: "IQP", category: "pawns", tier: 1.0 },
  hanging_pawns:        { label: "Hanging pawns", category: "pawns", tier: 1.0 },
  doubled_pawns:        { label: "Doubled pawns", category: "pawns", tier: 1.0 },
  passed_pawn:          { label: "Passed pawn", category: "pawns", tier: 1.0 },
  asymmetric_pawns:     { label: "Asymmetric pawns", category: "pawns", tier: 0.85 },

  // Piece configurations
  double_fianchetto:    { label: "Double fianchetto", category: "pieces", tier: 1.0 },
  ks_fianchetto:        { label: "Kingside fianchetto", category: "pieces", tier: 1.0 },
  qs_fianchetto:        { label: "Queenside fianchetto", category: "pieces", tier: 1.0 },
  player_bishop_pair:   { label: "Bishop pair (yours)", category: "pieces", tier: 1.0 },
  opp_bishop_pair:      { label: "Opponent bishop pair", category: "pieces", tier: 1.0 },
  opp_colored_bishops:  { label: "Opposite-colored bishops", category: "pieces", tier: 1.0 },
  knight_outpost:       { label: "Central knight outpost", category: "pieces", tier: 1.0 },
  rook_open_file:       { label: "Rook on open file", category: "pieces", tier: 0.9 },
  doubled_rooks:        { label: "Doubled rooks", category: "pieces", tier: 1.0 },
  rook_7th:             { label: "Rook on 7th rank", category: "pieces", tier: 1.0 },

  // Tactical tension & activity
  in_check:             { label: "In check", category: "tactics", tier: 1.0 },
  piece_tension:        { label: "Tactical tension", category: "tactics", tier: 1.0 },
  deep_invasion:        { label: "Deep piece intrusion", category: "tactics", tier: 1.0 },

  // Material balance & imbalances
  winning_material:     { label: "Winning material", category: "material", tier: 1.0 },
  material_edge:        { label: "Material edge", category: "material", tier: 0.95 },
  down_material:        { label: "Down material", category: "material", tier: 1.0 },
  exchange_imbalance:   { label: "Exchange imbalance", category: "material", tier: 1.0 },
  queen_imbalance:      { label: "Queen vs pieces", category: "material", tier: 1.0 },

  // Phase
  queenless_mg:         { label: "Queenless middlegame", category: "phase", tier: 1.0 },
  heavy_piece_mg:       { label: "Heavy-piece middlegame", category: "phase", tier: 1.0 },
  early_mg:             { label: "Early middlegame", category: "phase", tier: 0.7 },
  simplified_mg:        { label: "Simplified middlegame", category: "phase", tier: 0.9 },
};

const REDUNDANT_PAIRS = [
  ["double_fianchetto", "ks_fianchetto"],
  ["double_fianchetto", "qs_fianchetto"],
  ["open_d_file", "open_center"],
  ["open_e_file", "open_center"],
  ["open_d_file", "rook_open_file"],
  ["open_e_file", "rook_open_file"],
  ["open_c_file", "rook_open_file"],
  ["open_f_file", "rook_open_file"],
  ["no_open_files", "locked_center"],
  ["player_uncastled", "exposed_player_king"],
  ["opp_uncastled", "exposed_opp_king"],
];

export function getTagLabel(tagId) {
  return TAG_DEFS[tagId]?.label || tagId;
}

function isRedundantPair(a, b) {
  const defA = TAG_DEFS[a];
  const defB = TAG_DEFS[b];
  if (defA && defB && defA.category === defB.category) return true;
  for (let i = 0; i < REDUNDANT_PAIRS.length; i++) {
    const [x, y] = REDUNDANT_PAIRS[i];
    if ((a === x && b === y) || (a === y && b === x)) return true;
  }
  return false;
}

function parseFenBoard(fen) {
  const parts = String(fen || "").split(" ");
  const rows = (parts[0] || "").split("/");
  const board = new Array(64).fill(null); // rank 0 = rank 1, file 0 = a-file
  for (let r = 0; r < 8 && r < rows.length; r++) {
    const rank = 7 - r;
    let f = 0;
    const row = rows[r];
    for (let i = 0; i < row.length && f < 8; i++) {
      const ch = row[i];
      if (ch >= "1" && ch <= "8") {
        f += Number(ch);
      } else {
        board[(rank << 3) | f] = ch;
        f++;
      }
    }
  }
  return {
    board,
    turn: parts[1] || "w",
    castling: parts[2] || "-",
  };
}

const KNIGHT_DELTAS = [
  [-2, -1], [-2, 1], [-1, -2], [-1, 2],
  [1, -2], [1, 2], [2, -1], [2, 1],
];
const ORTHO_DIRS = [[1, 0], [-1, 0], [0, 1], [0, -1]];
const DIAG_DIRS = [[1, 1], [1, -1], [-1, 1], [-1, -1]];

function hasRayAttacker(board, r, f, dirs, pieceA, pieceB) {
  for (let d = 0; d < dirs.length; d++) {
    const dr = dirs[d][0];
    const df = dirs[d][1];
    let nr = r + dr;
    let nf = f + df;
    while (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
      const p = board[(nr << 3) | nf];
      if (p) {
        if (p === pieceA || p === pieceB) return true;
        break;
      }
      nr += dr;
      nf += df;
    }
  }
  return false;
}

function addRayAttackersToSet(board, r, f, dirs, pieceA, pieceB, seen) {
  for (let d = 0; d < dirs.length; d++) {
    const dr = dirs[d][0];
    const df = dirs[d][1];
    let nr = r + dr;
    let nf = f + df;
    while (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
      const sq = (nr << 3) | nf;
      const p = board[sq];
      if (p) {
        if (p === pieceA || p === pieceB) seen.add(sq);
        break;
      }
      nr += dr;
      nf += df;
    }
  }
}

function isSquareAttacked(board, sq, byWhite) {
  const r = sq >> 3;
  const f = sq & 7;

  // Pawn attacks
  const pRank = byWhite ? r - 1 : r + 1;
  const pCh = byWhite ? "P" : "p";
  if (pRank >= 0 && pRank < 8) {
    if (f > 0 && board[(pRank << 3) | (f - 1)] === pCh) return true;
    if (f < 7 && board[(pRank << 3) | (f + 1)] === pCh) return true;
  }

  // Knight attacks
  const nCh = byWhite ? "N" : "n";
  for (let i = 0; i < KNIGHT_DELTAS.length; i++) {
    const nr = r + KNIGHT_DELTAS[i][0];
    const nf = f + KNIGHT_DELTAS[i][1];
    if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8 && board[(nr << 3) | nf] === nCh) return true;
  }

  // King attacks
  const kCh = byWhite ? "K" : "k";
  for (let dr = -1; dr <= 1; dr++) {
    for (let df = -1; df <= 1; df++) {
      if (dr === 0 && df === 0) continue;
      const nr = r + dr;
      const nf = f + df;
      if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8 && board[(nr << 3) | nf] === kCh) return true;
    }
  }

  // Sliding attacks
  const rCh = byWhite ? "R" : "r";
  const bCh = byWhite ? "B" : "b";
  const qCh = byWhite ? "Q" : "q";
  if (hasRayAttacker(board, r, f, ORTHO_DIRS, rCh, qCh)) return true;
  if (hasRayAttacker(board, r, f, DIAG_DIRS, bCh, qCh)) return true;
  return false;
}

function countKingZoneAttackers(board, kSq, byWhite) {
  if (kSq < 0) return 0;
  const kr = kSq >> 3;
  const kf = kSq & 7;
  const seen = new Set();
  const nCh = byWhite ? "N" : "n";
  const rCh = byWhite ? "R" : "r";
  const bCh = byWhite ? "B" : "b";
  const qCh = byWhite ? "Q" : "q";

  for (let dr = -1; dr <= 1; dr++) {
    for (let df = -1; df <= 1; df++) {
      const r = kr + dr;
      const f = kf + df;
      if (r < 0 || r > 7 || f < 0 || f > 7) continue;

      for (let i = 0; i < KNIGHT_DELTAS.length; i++) {
        const nr = r + KNIGHT_DELTAS[i][0];
        const nf = f + KNIGHT_DELTAS[i][1];
        if (nr >= 0 && nr < 8 && nf >= 0 && nf < 8) {
          const sq = (nr << 3) | nf;
          if (board[sq] === nCh) seen.add(sq);
        }
      }
      addRayAttackersToSet(board, r, f, ORTHO_DIRS, rCh, qCh, seen);
      addRayAttackersToSet(board, r, f, DIAG_DIRS, bCh, qCh, seen);
    }
  }
  return seen.size;
}

function pawnShieldCount(board, kSq, isWhite) {
  if (kSq < 0) return 0;
  const kr = kSq >> 3;
  const kf = kSq & 7;
  if (isWhite && kr > 1) return 0;
  if (!isWhite && kr < 6) return 0;
  const pCh = isWhite ? "P" : "p";
  let cnt = 0;
  for (let df = -1; df <= 1; df++) {
    const f = kf + df;
    if (f < 0 || f > 7) continue;
    const r1 = isWhite ? kr + 1 : kr - 1;
    const r2 = isWhite ? kr + 2 : kr - 2;
    if (
      (r1 >= 0 && r1 < 8 && board[(r1 << 3) | f] === pCh) ||
      (r2 >= 0 && r2 < 8 && board[(r2 << 3) | f] === pCh)
    ) {
      cnt++;
    }
  }
  return cnt;
}

const MAT_VAL = { P: 1, N: 3, B: 3, R: 5, Q: 9, K: 0 };

/**
 * Extract lightweight structural & tactical domain tags directly from a position's FEN.
 * Perspective tags (e.g. "Your king in center", "Material edge") orient to `position.player_color`.
 */
export function extractPositionTags(position) {
  const { board, turn, castling } = parseFenBoard(position.fen);
  const usW = position.player_color ? position.player_color === "white" : turn === "w";
  const tags = new Set();

  let wK = -1;
  let bK = -1;
  const wPawnsFile = new Int8Array(8);
  const bPawnsFile = new Int8Array(8);
  const wPawns = [];
  const bPawns = [];
  const wBishops = [];
  const bBishops = [];
  const wRooks = [];
  const bRooks = [];
  const wKnights = [];
  const bKnights = [];
  const wNonPawn = [];
  const bNonPawn = [];
  let wQ = 0;
  let bQ = 0;
  let totalPieces = 0;
  let wMat = 0;
  let bMat = 0;

  for (let sq = 0; sq < 64; sq++) {
    const ch = board[sq];
    if (!ch) continue;
    totalPieces++;
    const isW = ch === ch.toUpperCase();
    const upper = ch.toUpperCase();
    const f = sq & 7;
    if (isW) wMat += MAT_VAL[upper] || 0;
    else bMat += MAT_VAL[upper] || 0;

    if (ch === "K") wK = sq;
    else if (ch === "k") bK = sq;
    else if (ch === "P") {
      wPawnsFile[f]++;
      wPawns.push(sq);
    } else if (ch === "p") {
      bPawnsFile[f]++;
      bPawns.push(sq);
    } else {
      if (isW) wNonPawn.push(sq);
      else bNonPawn.push(sq);
      if (ch === "B") wBishops.push(sq);
      else if (ch === "b") bBishops.push(sq);
      else if (ch === "R") wRooks.push(sq);
      else if (ch === "r") bRooks.push(sq);
      else if (ch === "N") wKnights.push(sq);
      else if (ch === "n") bKnights.push(sq);
      else if (ch === "Q") wQ++;
      else if (ch === "q") bQ++;
    }
  }

  // 1. Castling & king placement
  const wKr = wK >> 3;
  const wKf = wK & 7;
  const bKr = bK >> 3;
  const bKf = bK & 7;
  const wKS = wK >= 0 && wKr <= 1 && wKf >= 6 && !castling.includes("K");
  const wQS = wK >= 0 && wKr <= 1 && wKf <= 2 && !castling.includes("Q") && !(wKf === 2 && board[0] === "R");
  const bKS = bK >= 0 && bKr >= 6 && bKf >= 6 && !castling.includes("k");
  const bQS = bK >= 0 && bKr >= 6 && bKf <= 2 && !castling.includes("q") && !(bKf === 2 && board[56] === "r");
  const wCenter = !wKS && !wQS;
  const bCenter = !bKS && !bQS;

  if ((wKS && bQS) || (wQS && bKS)) tags.add("opposite_castling");
  else if (wKS && bKS) tags.add("same_ks_castling");
  else if (wQS && bQS) tags.add("same_qs_castling");
  else if (wQS || bQS) tags.add("qs_castling");

  const usCenter = usW ? wCenter : bCenter;
  const themCenter = usW ? bCenter : wCenter;
  if (usCenter && themCenter) tags.add("both_uncastled");
  else if (usCenter) tags.add("player_uncastled");
  else if (themCenter) tags.add("opp_uncastled");

  // 2. King safety & wing pawn storms
  const usShield = usW ? pawnShieldCount(board, wK, true) : pawnShieldCount(board, bK, false);
  const themShield = usW ? pawnShieldCount(board, bK, false) : pawnShieldCount(board, wK, true);
  if (usShield <= 1 && (usW ? bQ > 0 : wQ > 0)) tags.add("exposed_player_king");
  if (themShield <= 1 && (usW ? wQ > 0 : bQ > 0)) tags.add("exposed_opp_king");

  const usK = usW ? wK : bK;
  const themK = usW ? bK : wK;
  if (countKingZoneAttackers(board, usK, !usW) >= 2) tags.add("player_king_attacked");
  if (countKingZoneAttackers(board, themK, usW) >= 2) tags.add("opp_king_attacked");

  const wKsStorm = bKS && wPawns.filter((sq) => (sq & 7) >= 5 && (sq >> 3) >= 3).length >= 2;
  const bKsStorm = wKS && bPawns.filter((sq) => (sq & 7) >= 5 && (sq >> 3) <= 4).length >= 2;
  if (wKsStorm || bKsStorm) tags.add("kingside_pawn_storm");

  const wQsStorm = bQS && wPawns.filter((sq) => (sq & 7) <= 2 && (sq >> 3) >= 3).length >= 2;
  const bQsStorm = wQS && bPawns.filter((sq) => (sq & 7) <= 2 && (sq >> 3) <= 4).length >= 2;
  if (wQsStorm || bQsStorm) tags.add("queenside_pawn_storm");

  // 3. Open & half-open files
  let openFileCount = 0;
  let asymFiles = 0;
  for (let f = 0; f < 8; f++) {
    if (wPawnsFile[f] === 0 && bPawnsFile[f] === 0) openFileCount++;
    if ((wPawnsFile[f] > 0) !== (bPawnsFile[f] > 0)) asymFiles++;
  }
  if (wPawnsFile[3] === 0 && bPawnsFile[3] === 0) tags.add("open_d_file");
  else if (wPawnsFile[3] === 0 || bPawnsFile[3] === 0) tags.add("half_open_d_file");

  if (wPawnsFile[4] === 0 && bPawnsFile[4] === 0) tags.add("open_e_file");
  else if (wPawnsFile[4] === 0 || bPawnsFile[4] === 0) tags.add("half_open_e_file");

  if (wPawnsFile[2] === 0 && bPawnsFile[2] === 0) tags.add("open_c_file");
  else if (wPawnsFile[2] === 0 || bPawnsFile[2] === 0) tags.add("half_open_c_file");

  if (wPawnsFile[5] === 0 && bPawnsFile[5] === 0) tags.add("open_f_file");
  if ((wPawnsFile[0] === 0 && bPawnsFile[0] === 0) || (wPawnsFile[1] === 0 && bPawnsFile[1] === 0)) {
    tags.add("open_ab_file");
  }
  if ((wPawnsFile[6] === 0 && bPawnsFile[6] === 0) || (wPawnsFile[7] === 0 && bPawnsFile[7] === 0)) {
    tags.add("open_gh_file");
  }
  if (openFileCount === 0) tags.add("no_open_files");
  if (asymFiles >= 3) tags.add("asymmetric_pawns");

  // 4. Center character & space
  let rammedCenter = 0;
  for (let f = 2; f <= 5; f++) {
    for (let r = 2; r <= 4; r++) {
      if (board[(r << 3) | f] === "P" && board[((r + 1) << 3) | f] === "p") rammedCenter++;
    }
  }
  let centerTension = false;
  for (let i = 0; i < wPawns.length; i++) {
    const sq = wPawns[i];
    const r = sq >> 3;
    const f = sq & 7;
    if (f >= 2 && f <= 5 && r >= 2 && r <= 4) {
      if (
        (f > 0 && board[((r + 1) << 3) | (f - 1)] === "p") ||
        (f < 7 && board[((r + 1) << 3) | (f + 1)] === "p")
      ) {
        centerTension = true;
        break;
      }
    }
  }
  if (rammedCenter >= 2 && wPawnsFile[3] > 0 && bPawnsFile[3] > 0) tags.add("locked_center");
  if (centerTension) tags.add("central_tension");
  if (wPawnsFile[3] + bPawnsFile[3] + wPawnsFile[4] + bPawnsFile[4] <= 1) tags.add("open_center");

  const wAdvC = wPawns.filter((sq) => (sq & 7) >= 2 && (sq & 7) <= 5 && (sq >> 3) >= 3).length;
  const bAdvC = bPawns.filter((sq) => (sq & 7) >= 2 && (sq & 7) <= 5 && (sq >> 3) <= 4).length;
  const usAdv = usW ? wAdvC : bAdvC;
  const themAdv = usW ? bAdvC : wAdvC;
  if (usAdv >= 2 && themAdv <= 1) tags.add("space_advantage");
  else if (themAdv >= 2 && usAdv <= 1) tags.add("cramped_position");

  // 5. Pawn structures
  const wIqp = wPawnsFile[3] > 0 && wPawnsFile[2] === 0 && wPawnsFile[4] === 0;
  const bIqp = bPawnsFile[3] > 0 && bPawnsFile[2] === 0 && bPawnsFile[4] === 0;
  if (wIqp || bIqp) tags.add("iqp");

  const wHang = wPawnsFile[2] > 0 && wPawnsFile[3] > 0 && wPawnsFile[1] === 0 && wPawnsFile[4] === 0;
  const bHang = bPawnsFile[2] > 0 && bPawnsFile[3] > 0 && bPawnsFile[1] === 0 && bPawnsFile[4] === 0;
  if (wHang || bHang) tags.add("hanging_pawns");

  for (let f = 0; f < 8; f++) {
    if (wPawnsFile[f] >= 2 || bPawnsFile[f] >= 2) {
      tags.add("doubled_pawns");
      break;
    }
  }

  let hasPassed = false;
  for (let i = 0; i < wPawns.length; i++) {
    const sq = wPawns[i];
    const r = sq >> 3;
    const f = sq & 7;
    if (!bPawns.some((bsq) => (bsq >> 3) > r && Math.abs((bsq & 7) - f) <= 1)) {
      hasPassed = true;
      break;
    }
  }
  if (!hasPassed) {
    for (let i = 0; i < bPawns.length; i++) {
      const sq = bPawns[i];
      const r = sq >> 3;
      const f = sq & 7;
      if (!wPawns.some((wsq) => (wsq >> 3) < r && Math.abs((wsq & 7) - f) <= 1)) {
        hasPassed = true;
        break;
      }
    }
  }
  if (hasPassed) tags.add("passed_pawn");

  // 6. Piece configurations
  const wKsFian = board[(1 << 3) | 6] === "B" && board[(2 << 3) | 6] === "P";
  const bKsFian = board[(6 << 3) | 6] === "b" && board[(5 << 3) | 6] === "p";
  const wQsFian = board[(1 << 3) | 1] === "B" && board[(2 << 3) | 1] === "P";
  const bQsFian = board[(6 << 3) | 1] === "b" && board[(5 << 3) | 1] === "p";
  if (
    (wKsFian && wQsFian) ||
    (bKsFian && bQsFian) ||
    ((wKsFian || wQsFian) && (bKsFian || bQsFian))
  ) {
    tags.add("double_fianchetto");
  }
  if (wKsFian || bKsFian) tags.add("ks_fianchetto");
  if (wQsFian || bQsFian) tags.add("qs_fianchetto");

  const usB = usW ? wBishops.length : bBishops.length;
  const themB = usW ? bBishops.length : wBishops.length;
  if (usB >= 2 && themB <= 1) tags.add("player_bishop_pair");
  if (themB >= 2 && usB <= 1) tags.add("opp_bishop_pair");
  if (wBishops.length === 1 && bBishops.length === 1) {
    const wc = ((wBishops[0] >> 3) + (wBishops[0] & 7)) & 1;
    const bc = ((bBishops[0] >> 3) + (bBishops[0] & 7)) & 1;
    if (wc !== bc) tags.add("opp_colored_bishops");
  }

  const isOutpost = (sq, isW) => {
    const r = sq >> 3;
    const f = sq & 7;
    if (f < 2 || f > 5) return false;
    if (isW && (r < 3 || r > 5)) return false;
    if (!isW && (r < 2 || r > 4)) return false;
    const pCh = isW ? "P" : "p";
    const backR = isW ? r - 1 : r + 1;
    const supported =
      (f > 0 && board[(backR << 3) | (f - 1)] === pCh) ||
      (f < 7 && board[(backR << 3) | (f + 1)] === pCh);
    if (!supported) return false;
    const enemyPawns = isW ? bPawns : wPawns;
    return !enemyPawns.some(
      (ep) => Math.abs((ep & 7) - f) === 1 && (isW ? (ep >> 3) > r : (ep >> 3) < r)
    );
  };
  if (wKnights.some((sq) => isOutpost(sq, true)) || bKnights.some((sq) => isOutpost(sq, false))) {
    tags.add("knight_outpost");
  }

  if (
    wRooks.some((sq) => wPawnsFile[sq & 7] === 0 && bPawnsFile[sq & 7] === 0) ||
    bRooks.some((sq) => wPawnsFile[sq & 7] === 0 && bPawnsFile[sq & 7] === 0)
  ) {
    tags.add("rook_open_file");
  }
  if (
    (wRooks.length >= 2 && (wRooks[0] & 7) === (wRooks[1] & 7)) ||
    (bRooks.length >= 2 && (bRooks[0] & 7) === (bRooks[1] & 7))
  ) {
    tags.add("doubled_rooks");
  }
  if (wRooks.some((sq) => (sq >> 3) === 6) || bRooks.some((sq) => (sq >> 3) === 1)) {
    tags.add("rook_7th");
  }

  // 7. Tactical tension & piece intrusion
  if (usK >= 0 && isSquareAttacked(board, usK, !usW)) tags.add("in_check");

  const usNP = usW ? wNonPawn : bNonPawn;
  const themNP = usW ? bNonPawn : wNonPawn;
  let attackedUs = 0;
  for (let i = 0; i < usNP.length; i++) {
    if (isSquareAttacked(board, usNP[i], !usW)) attackedUs++;
  }
  if (attackedUs >= 2) tags.add("piece_tension");

  const deepEnemy = themNP.filter((sq) => (usW ? (sq >> 3) <= 2 : (sq >> 3) >= 5)).length;
  const deepUs = usNP.filter((sq) => (usW ? (sq >> 3) >= 5 : (sq >> 3) <= 2)).length;
  if (deepEnemy >= 2 || deepUs >= 2) tags.add("deep_invasion");

  // 8. Material balance & imbalances
  const diff = usW ? wMat - bMat : bMat - wMat;
  if (diff >= 3) tags.add("winning_material");
  else if (diff >= 1) tags.add("material_edge");
  else if (diff <= -2) tags.add("down_material");

  const wMinors = wBishops.length + wKnights.length;
  const bMinors = bBishops.length + bKnights.length;
  if (
    Math.abs(diff) <= 2 &&
    ((wRooks.length > bRooks.length && bMinors > wMinors) ||
      (bRooks.length > wRooks.length && wMinors > bMinors))
  ) {
    tags.add("exchange_imbalance");
  }
  if (wQ === 0 && bQ === 0) tags.add("queenless_mg");
  else if (wQ !== bQ) tags.add("queen_imbalance");

  // 9. Game phase
  if (totalPieces >= 28) tags.add("early_mg");
  else if (totalPieces <= 20) tags.add("simplified_mg");
  if (wQ > 0 && bQ > 0 && wMinors + bMinors <= 2) tags.add("heavy_piece_mg");

  return Array.from(tags);
}

function buildLogFactorials(n) {
  const logFact = new Float64Array(n + 2);
  for (let i = 2; i <= n; i++) {
    logFact[i] = logFact[i - 1] + Math.log(i);
  }
  return logFact;
}

function logChoose(logFact, n, k) {
  if (k < 0 || k > n) return -Infinity;
  return logFact[n] - logFact[k] - logFact[n - k];
}

function hypergeomRightTail(logFact, N, K, n, k) {
  const maxX = Math.min(n, K);
  if (k <= 0) return 1.0;
  if (k > maxX) return 0.0;
  const denom = logChoose(logFact, N, n);
  let sum = 0;
  for (let x = k; x <= maxX; x++) {
    sum += Math.exp(logChoose(logFact, K, x) + logChoose(logFact, N - K, n - x) - denom);
  }
  return Math.min(1.0, Math.max(0.0, sum));
}

/**
 * Tag all positions (reusing existing `domain_tags` arrays when present) and build
 * background tag frequencies + log-factorials for exact hypergeometric enrichment.
 */
export function tagAllPositions(positions) {
  const totalN = positions ? positions.length : 0;
  const positionTags = new Array(totalN);
  const bgCounts = new Map();

  for (let i = 0; i < totalN; i++) {
    const pos = positions[i];
    const tags = Array.isArray(pos.domain_tags) ? pos.domain_tags : extractPositionTags(pos);
    positionTags[i] = tags;
    for (let j = 0; j < tags.length; j++) {
      const t = tags[j];
      bgCounts.set(t, (bgCounts.get(t) || 0) + 1);
    }
  }

  return {
    positionTags,
    bgCounts,
    totalN,
    logFact: buildLogFactorials(totalN),
  };
}

function lowerFirstUnlessAcronym(label) {
  if (/^[A-Z]{2,}/.test(label)) return label;
  return label.charAt(0).toLowerCase() + label.slice(1);
}

function roundN(v, decimals) {
  const f = Math.pow(10, decimals);
  return Math.round(v * f) / f;
}

/**
 * Compute statistically enriched domain tags (hypergeometric test vs. dataset background)
 * and synthesize a concise auto-title for a cluster or hotspot neighborhood.
 */
export function computeTagEnrichment(memberIndices, tagData) {
  const n = memberIndices ? memberIndices.length : 0;
  const N = tagData ? tagData.totalN : 0;
  if (n === 0 || N === 0) {
    return { title: "Mixed middlegame", title_tags: [], enriched_tags: [] };
  }

  const { positionTags, bgCounts, logFact } = tagData;
  const counts = new Map();
  for (let i = 0; i < n; i++) {
    const idx = memberIndices[i];
    const tags = positionTags[idx];
    if (!tags) continue;
    for (let j = 0; j < tags.length; j++) {
      const t = tags[j];
      counts.set(t, (counts.get(t) || 0) + 1);
    }
  }

  const primaryMinK = n >= 10 ? 3 : 2;
  const primary = [];
  const secondary = [];

  for (const [id, k] of counts.entries()) {
    const def = TAG_DEFS[id];
    if (!def) continue;
    const K = bgCounts.get(id) || k;
    const pc = k / n;
    const p0 = K / N;
    const deltaP = pc - p0;
    const lift = ((k + 0.5) / (n + 1)) / ((K + 0.5) / (N + 1));
    const pVal = hypergeomRightTail(logFact, N, K, n, k);

    if (k >= 2 && pc >= 0.25 && deltaP > 0.05 && lift >= 1.25 && pVal <= 0.15) {
      const score =
        -Math.log10(Math.max(pVal, 1e-12)) *
        Math.sqrt(Math.max(deltaP, 0)) *
        Math.log2(Math.max(lift, 1.0)) *
        def.tier;

      const entry = {
        id,
        label: def.label,
        count: k,
        pct: Math.round(pc * 100),
        bg_pct: Math.round(p0 * 100),
        lift: roundN(lift, 2),
        p_value: roundN(pVal, 4),
        _score: score,
        _tier: def.tier,
      };

      if (k >= primaryMinK && pc >= 0.30 && deltaP > 0.06 && pVal <= 0.05) {
        primary.push(entry);
      } else {
        secondary.push(entry);
      }
    }
  }

  primary.sort((a, b) => b._score - a._score);
  secondary.sort((a, b) => b._score - a._score);
  const combined = primary.concat(secondary);

  const pickNonRedundant = (pool, existing, limit) => {
    for (let i = 0; i < pool.length && existing.length < limit; i++) {
      const cand = pool[i];
      if (existing.some((prev) => prev.id === cand.id || isRedundantPair(prev.id, cand.id))) {
        continue;
      }
      existing.push(cand);
    }
  };

  const chosen = [];
  pickNonRedundant(primary, chosen, 2);
  if (chosen.length < 2) {
    pickNonRedundant(secondary, chosen, 2);
  }

  if (chosen.length === 2 && chosen[0]._tier < 1.0 && chosen[1]._tier === 1.0) {
    const tmp = chosen[0];
    chosen[0] = chosen[1];
    chosen[1] = tmp;
  }

  let title;
  if (chosen.length >= 2) {
    title = `${chosen[0].label} + ${lowerFirstUnlessAcronym(chosen[1].label)}`;
  } else if (chosen.length === 1) {
    title = chosen[0].label;
  } else {
    const fallback = [];
    for (const [id, k] of counts.entries()) {
      const def = TAG_DEFS[id];
      if (!def) continue;
      const K = bgCounts.get(id) || k;
      const pc = k / n;
      const p0 = K / N;
      const deltaP = pc - p0;
      if (pc >= 0.35 && deltaP > 0.03) {
        fallback.push({ id, label: def.label, weight: deltaP * def.tier });
      }
    }
    fallback.sort((a, b) => b.weight - a.weight);
    title = fallback.length > 0 ? `${fallback[0].label} (mixed)` : "Mixed middlegame";
  }

  const stripInternal = (e) => ({
    id: e.id,
    label: e.label,
    count: e.count,
    pct: e.pct,
    bg_pct: e.bg_pct,
    lift: e.lift,
    p_value: e.p_value,
  });

  return {
    title,
    title_tags: chosen.map((e) => e.id),
    enriched_tags: combined.slice(0, 5).map(stripInternal),
  };
}

/**
 * Lazily annotate a raw dataset object in-place with position `domain_tags` and
 * statistically enriched `title` / `title_tags` / `enriched_tags` on clusters and hotspots.
 */
export function annotateDatasetTags(raw) {
  if (!raw || !Array.isArray(raw.positions) || raw.positions.length === 0) return raw;

  const positions = raw.positions;
  let needTagData = false;
  for (let i = 0; i < positions.length; i++) {
    if (!Array.isArray(positions[i].domain_tags)) {
      positions[i].domain_tags = extractPositionTags(positions[i]);
    }
  }

  const clusters = raw.clusters || [];
  for (const c of clusters) {
    if (!c.title || !Array.isArray(c.enriched_tags)) {
      needTagData = true;
      break;
    }
  }

  const hotspots = raw.hotspots || {};
  if (!needTagData) {
    for (const metricKey of Object.keys(hotspots)) {
      for (const h of hotspots[metricKey] || []) {
        if (!h.title || !Array.isArray(h.enriched_tags)) {
          needTagData = true;
          break;
        }
      }
      if (needTagData) break;
    }
  }

  if (!needTagData) return raw;

  const tagData = tagAllPositions(positions);

  for (const c of clusters) {
    if (!c.title || !Array.isArray(c.enriched_tags)) {
      const enrich = computeTagEnrichment(c.member_indices, tagData);
      c.title = enrich.title;
      c.title_tags = enrich.title_tags;
      c.enriched_tags = enrich.enriched_tags;
    }
  }

  for (const metricKey of Object.keys(hotspots)) {
    for (const h of hotspots[metricKey] || []) {
      if (!h.title || !Array.isArray(h.enriched_tags)) {
        const enrich = computeTagEnrichment(h.neighbor_indices, tagData);
        h.title = enrich.title;
        h.title_tags = enrich.title_tags;
        h.enriched_tags = enrich.enriched_tags;
      }
    }
  }

  return raw;
}
