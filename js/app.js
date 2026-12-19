/* GeoChessic — Neural Geodesic Position Explorer */

import { METRICS } from "./config.js";
import { extractDenseTrajectories, loadCachedDenseTrajectories } from "./dense_extractor.js";
import { embedder } from "./embedder.js";
import { queryGeodesicNeighbors, queryGeodesicPath } from "./manifold.js";
import { analyzePlayerInBrowser } from "./pipeline.js";
import {
  buildOverviewView,
  deleteLocalDataset,
  listLocalDatasets,
  loadLocalDataset,
  loadPrebakedDataset,
  loadPrebakedIndex,
} from "./storage.js";
import { getTagLabel } from "./tags.js";
import { createTrajectoryView } from "./trajectory_view.js";

const state = {
  appMode: "manifold", // "manifold" | "5d"
  username: null,
  platform: "lichess",
  source: null, // "prebaked" | "local"
  dataset: null,
  overview: null,
  prebakedCatalog: [],
  localCatalog: [],
  metric: "wdl_drop_3",
  projection: "umap",
  viewMode: "2d",
  showEdges: false,
  hideDecided: false,
  selectedIdx: null,
  selectedDetail: null,
  selectedNeighborsSet: new Set(),
  highlightedClusterIndices: null,
  walkMode: false,
  pathData: null,
  pathStepIdx: 0,
  boardFlip: false,
  scrubPly: 0,
  hoverIdx: null,
  cam: { x: 0, y: 0, scale: 1 },
  cam3d: { yaw: 0.65, pitch: 0.45, zoom: 1.0, panX: 0, panY: 0 },
  norm3dCache: { key: null, coords: null },
  lastScreen: [],
  dragging: false,
  dragButton: 0,
  dragMoved: false,
  dragStart: { x: 0, y: 0 },
  activeAbort: null,
  denseLoadPromise: null,
  denseAutoAttemptedKeys: new Set(),
};

const els = {
  modeManifoldBtn: document.getElementById("modeManifoldBtn"),
  mode5dBtn: document.getElementById("mode5dBtn"),
  datasetSelect: document.getElementById("datasetSelect"),
  deleteLocalBtn: document.getElementById("deleteLocalBtn"),
  platformSelect: document.getElementById("platformSelect"),
  usernameInput: document.getElementById("usernameInput"),
  maxGamesSelect: document.getElementById("maxGamesSelect"),
  analyzeBtn: document.getElementById("analyzeBtn"),
  metricSelect: document.getElementById("metricSelect"),
  projSelect: document.getElementById("projSelect"),
  viewModeSelect: document.getElementById("viewModeSelect"),
  edgesToggle: document.getElementById("edgesToggle"),
  decidedToggle: document.getElementById("decidedToggle"),
  canvasHint: document.getElementById("canvasHint"),
  jobBanner: document.getElementById("jobBanner"),
  jobMessage: document.getElementById("jobMessage"),
  jobProgress: document.getElementById("jobProgress"),
  cancelBtn: document.getElementById("cancelBtn"),
  statsStrip: document.getElementById("statsStrip"),
  hotspotsPane: document.getElementById("hotspotsPane"),
  clustersPane: document.getElementById("clustersPane"),
  canvas: document.getElementById("manifoldCanvas"),
  tooltip: document.getElementById("mapTooltip"),
  fitBtn: document.getElementById("fitBtn"),
  walkModeBtn: document.getElementById("walkModeBtn"),
  inspectorEmpty: document.getElementById("inspectorEmpty"),
  inspectorBody: document.getElementById("inspectorBody"),
  posOpening: document.getElementById("posOpening"),
  posSub: document.getElementById("posSub"),
  flipBoardBtn: document.getElementById("flipBoardBtn"),
  gameLink: document.getElementById("gameLink"),
  mainBoardWrap: document.getElementById("mainBoardWrap"),
  scrubFirst: document.getElementById("scrubFirst"),
  scrubPrev: document.getElementById("scrubPrev"),
  scrubNext: document.getElementById("scrubNext"),
  scrubLast: document.getElementById("scrubLast"),
  scrubLabel: document.getElementById("scrubLabel"),
  wdlWin: document.getElementById("wdlWin"),
  wdlDraw: document.getElementById("wdlDraw"),
  wdlLoss: document.getElementById("wdlLoss"),
  wdlText: document.getElementById("wdlText"),
  posMetrics: document.getElementById("posMetrics"),
  posTags: document.getElementById("posTags"),
  neighborsCount: document.getElementById("neighborsCount"),
  neighborsList: document.getElementById("neighborsList"),
  pathDrawer: document.getElementById("pathDrawer"),
  pathMetrics: document.getElementById("pathMetrics"),
  pathStrip: document.getElementById("pathStrip"),
  pathPrevBtn: document.getElementById("pathPrevBtn"),
  pathNextBtn: document.getElementById("pathNextBtn"),
  pathCloseBtn: document.getElementById("pathCloseBtn"),
  planesPane: document.getElementById("planesPane"),
  gamesPane: document.getElementById("gamesPane"),
  trajFitBtn: document.getElementById("trajFitBtn"),
  trajColorSelect: document.getElementById("trajColorSelect"),
  trajNormSelect: document.getElementById("trajNormSelect"),
  trajYAxisSelect: document.getElementById("trajYAxisSelect"),
  trajDenseBtn: document.getElementById("trajDenseBtn"),
  trajUseDenseWrap: document.getElementById("trajUseDenseWrap"),
  trajUseDenseToggle: document.getElementById("trajUseDenseToggle"),
  trajTraceBar: document.getElementById("trajTraceBar"),
  trajTraceFirst: document.getElementById("trajTraceFirst"),
  trajTracePrev: document.getElementById("trajTracePrev"),
  trajTracePlay: document.getElementById("trajTracePlay"),
  trajTraceNext: document.getElementById("trajTraceNext"),
  trajTraceLast: document.getElementById("trajTraceLast"),
  trajTraceSlider: document.getElementById("trajTraceSlider"),
  trajTraceLabel: document.getElementById("trajTraceLabel"),
  trajTraceClose: document.getElementById("trajTraceClose"),
  traj3dCanvas: document.getElementById("traj3dCanvas"),
  trajNavCanvas: document.getElementById("trajNavCanvas"),
  trajNavBadge: document.getElementById("trajNavBadge"),
  trajNavHint: document.getElementById("trajNavHint"),
  trajNavResetBtn: document.getElementById("trajNavResetBtn"),
  trajAxisBadge: document.getElementById("trajAxisBadge"),
  trajLoadingOverlay: document.getElementById("trajLoadingOverlay"),
  trajLoadingText: document.getElementById("trajLoadingText"),
  trajTooltip: document.getElementById("trajTooltip"),
  trajResetDimsBtn: document.getElementById("trajResetDimsBtn"),
  trajD1Select: document.getElementById("trajD1Select"),
  trajD2Select: document.getElementById("trajD2Select"),
  trajD4Select: document.getElementById("trajD4Select"),
  trajD5Select: document.getElementById("trajD5Select"),
  trajHardSliceToggle: document.getElementById("trajHardSliceToggle"),
};

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// Crisp vector SVG paths for chess pieces (45x45 viewBox) — Cburnett set by Colin M. L. Burnett (BSD-3-Clause; see ../THIRD_PARTY_LICENSES.md)
const PIECE_SVGS = {
  P: `<path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#fff" stroke="#111" stroke-width="1.6"/>`,
  p: `<path d="M22.5 9c-2.21 0-4 1.79-4 4 0 .89.29 1.71.78 2.38C17.33 16.5 16 18.59 16 21c0 2.03.94 3.84 2.41 5.03-3 1.06-7.41 5.55-7.41 13.47h23c0-7.92-4.41-12.41-7.41-13.47 1.47-1.19 2.41-3 2.41-5.03 0-2.41-1.33-4.5-3.28-5.62.49-.67.78-1.49.78-2.38 0-2.21-1.79-4-4-4z" fill="#181c24" stroke="#000" stroke-width="1.6"/>`,
  R: `<g fill="#fff" stroke="#111" stroke-width="1.6" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12 36v-4h21v4H12zM11 14V9h4v2h5V9h5v2h5V9h4v5"/><path d="M34 14l-3 3H14l-3-3"/><path d="M31 17v12.5H14V17"/><path d="M31 29.5l1.5 2.5h-20l1.5-2.5"/><path d="M11 14h23" fill="none"/></g>`,
  r: `<g fill="#181c24" stroke="#000" stroke-width="1.6" stroke-linejoin="round"><path d="M9 39h27v-3H9v3zM12.5 32l1.5-2.5h17l1.5 2.5h-20zM12 36v-4h21v4H12z"/><path d="M14 29.5v-13h17v13H14z"/><path d="M14 16.5L11 14h23l-3 2.5H14zM11 14V9h4v2h5V9h5v2h5V9h4v5H11z"/><path d="M12 35.5h21M13 31.5h19M14 29.5h17M14 16.5h17M11 14h23" stroke="#ccc" stroke-width="1" fill="none"/></g>`,
  N: `<g fill="#fff" stroke="#111" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3"/></g>`,
  n: `<g fill="#181c24" stroke="#000" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10c10.5 1 16.5 8 16 29H15c0-9 10-6.5 8-21"/><path d="M24 18c.38 2.91-5.55 7.37-8 9-3 2-2.82 4.34-5 4-1.042-.94 1.41-3.04 0-3-1 0 .19 1.23-1 2-1 0-4.003 1-4-4 0-2 6-12 6-12s1.89-1.9 2-3.5c-.73-.994-.5-2-.5-3 1-1 3 2.5 3 2.5h2s.78-1.992 2.5-3c1 0 1 3 1 3"/><circle cx="15" cy="15.5" r="1" fill="#ccc" stroke="none"/></g>`,
  B: `<g fill="#fff" stroke="#111" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><circle cx="22.5" cy="8" r="2.5"/><path d="M17.5 26h10M15 30h15m-7.5-14.5v5M20 18h5" fill="none"/></g>`,
  b: `<g fill="#181c24" stroke="#000" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M9 36c3.39-.97 10.11.43 13.5-2 3.39 2.43 10.11 1.03 13.5 2 0 0 1.65.54 3 2-.68.97-1.65.99-3 .5-3.39-.97-10.11.46-13.5-1-3.39 1.46-10.11.03-13.5 1-1.354.49-2.323.47-3-.5 1.354-1.94 3-2 3-2z"/><path d="M15 32c2.5 2.5 12.5 2.5 15 0 .5-1.5 0-2 0-2 0-2.5-2.5-4-2.5-4 5.5-1.5 6-11.5-5-15.5-11 4-10.5 14-5 15.5 0 0-2.5 1.5-2.5 4 0 0-.5.5 0 2z"/><circle cx="22.5" cy="8" r="2.5"/><path d="M17.5 26h10M15 30h15m-7.5-14.5v5M20 18h5" stroke="#ccc" fill="none"/></g>`,
  Q: `<g fill="#fff" stroke="#111" stroke-width="1.6" stroke-linejoin="round"><circle cx="6" cy="12" r="2.5"/><circle cx="14" cy="9" r="2.5"/><circle cx="22.5" cy="8" r="2.5"/><circle cx="31" cy="9" r="2.5"/><circle cx="39" cy="12" r="2.5"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2-12-7 11V11l-5.5 13.5-3-15-3 15-5.5-13.5V25L7 14l2 12z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/></g>`,
  q: `<g fill="#181c24" stroke="#000" stroke-width="1.6" stroke-linejoin="round"><circle cx="6" cy="12" r="2.5"/><circle cx="14" cy="9" r="2.5"/><circle cx="22.5" cy="8" r="2.5"/><circle cx="31" cy="9" r="2.5"/><circle cx="39" cy="12" r="2.5"/><path d="M9 26c8.5-1.5 21-1.5 27 0l2.5-12.5L31 25l-3.5-14-5 14-5-14-3.5 14-7.5-11.5L9 26z"/><path d="M9 26c0 2 1.5 2 2.5 4 1 1.5 1 1 .5 3.5-1.5 1-1.5 2.5-1.5 2.5-1.5 1.5.5 2.5.5 2.5 6.5 1 16.5 1 23 0 0 0 1.5-1 0-2.5 0 0 .5-1.5-1-2.5-.5-2.5-.5-2 .5-3.5 1-2 2.5-2 2.5-4-8.5-1.5-18.5-1.5-27 0z"/><path d="M11.5 30c3.5-1 18.5-1 22 0M12 33.5c6-1 15-1 21 0" stroke="#ccc" stroke-width="1" fill="none"/></g>`,
  K: `<g fill="#fff" stroke="#111" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6M20 8h5" fill="none"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/><path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/><path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0M11.5 37c5.5-3 15.5-3 21 0" fill="none"/></g>`,
  k: `<g fill="#181c24" stroke="#000" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M22.5 11.63V6M20 8h5"/><path d="M22.5 25s4.5-7.5 3-10.5c0 0-1-2.5-3-2.5s-3 2.5-3 2.5c-1.5 3 3 10.5 3 10.5"/><path d="M11.5 37c5.5 3.5 15.5 3.5 21 0v-7s9-4.5 6-10.5c-4-6.5-13.5-3.5-16 4V27v-3.5c-3.5-7.5-13-10.5-16-4-3 6 5 10 5 10V37z"/><path d="M11.5 30c5.5-3 15.5-3 21 0M11.5 33.5c5.5-3 15.5-3 21 0M11.5 37c5.5-3 15.5-3 21 0" stroke="#ccc" stroke-width="1" fill="none"/></g>`,
};

function parseFenBoard(fen) {
  const parts = fen.split(" ");
  const rows = parts[0].split("/");
  const grid = Array.from({ length: 8 }, () => Array(8).fill(null));
  for (let r = 0; r < 8; r++) {
    let c = 0;
    for (const ch of rows[r]) {
      if (ch >= "1" && ch <= "8") {
        c += Number(ch);
      } else {
        grid[r][c++] = ch;
      }
    }
  }
  return { grid, turn: parts[1] || "w" };
}

function applyUciSequence(startFen, uciList, count) {
  const { grid, turn } = parseFenBoard(startFen);
  let curTurn = turn;
  const g = grid.map((row) => row.slice());

  const sqToRC = (sq) => [8 - Number(sq[1]), sq.charCodeAt(0) - 97];
  for (let i = 0; i < Math.min(count, uciList.length); i++) {
    const uci = uciList[i];
    const [r1, c1] = sqToRC(uci.slice(0, 2));
    const [r2, c2] = sqToRC(uci.slice(2, 4));
    const promo = uci.length > 4 ? uci[4] : null;
    const piece = g[r1][c1];
    if (!piece) continue;

    if ((piece === "P" || piece === "p") && c1 !== c2 && !g[r2][c2]) {
      g[r1][c2] = null;
    }
    if ((piece === "K" || piece === "k") && Math.abs(c2 - c1) === 2) {
      if (c2 === 6) {
        g[r1][5] = g[r1][7];
        g[r1][7] = null;
      } else if (c2 === 2) {
        g[r1][3] = g[r1][0];
        g[r1][0] = null;
      }
    }
    g[r1][c1] = null;
    if (promo) {
      g[r2][c2] = curTurn === "w" ? promo.toUpperCase() : promo.toLowerCase();
    } else {
      g[r2][c2] = piece;
    }
    curTurn = curTurn === "w" ? "b" : "w";
  }
  return { grid: g, turn: curTurn };
}

function renderBoardSvg(fen, playerColor = "white", arrowUci = null, uciSequence = null, scrubCount = 0) {
  const { grid } = uciSequence ? applyUciSequence(fen, uciSequence, scrubCount) : parseFenBoard(fen);
  const flip = playerColor === "black";
  const sqSize = 45;
  let out = `<svg viewBox="0 0 360 360" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">`;

  for (let dr = 0; dr < 8; dr++) {
    for (let dc = 0; dc < 8; dc++) {
      const r = flip ? 7 - dr : dr;
      const c = flip ? 7 - dc : dc;
      const isLight = (r + c) % 2 === 0;
      const x = dc * sqSize;
      const y = dr * sqSize;
      out += `<rect x="${x}" y="${y}" width="${sqSize}" height="${sqSize}" fill="${isLight ? "#d7dee8" : "#7488a3"}" />`;
      const p = grid[r][c];
      if (p && PIECE_SVGS[p]) {
        out += `<g transform="translate(${x},${y})">${PIECE_SVGS[p]}</g>`;
      }
    }
  }

  if (arrowUci && arrowUci.length >= 4) {
    const sqCenter = (sq) => {
      const r = 8 - Number(sq[1]);
      const c = sq.charCodeAt(0) - 97;
      const dr = flip ? 7 - r : r;
      const dc = flip ? 7 - c : c;
      return [dc * sqSize + sqSize / 2, dr * sqSize + sqSize / 2];
    };
    const [x1, y1] = sqCenter(arrowUci.slice(0, 2));
    const [x2, y2] = sqCenter(arrowUci.slice(2, 4));
    out += `
      <defs>
        <marker id="mvArrow" markerWidth="4" markerHeight="4" refX="2.5" refY="2" orient="auto">
          <path d="M0,0 L4,2 L0,4 Z" fill="rgba(79,140,255,0.88)" />
        </marker>
      </defs>
      <line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="rgba(79,140,255,0.88)" stroke-width="6" stroke-linecap="round" marker-end="url(#mvArrow)" />
    `;
  }

  out += `</svg>`;
  return out;
}

function fmtSigned(v) {
  const n = Number(v);
  return (n >= 0 ? "+" : "") + n.toFixed(3);
}

function badgeClass(v) {
  if (v <= -0.05) return "badge-weak";
  if (v >= 0.05) return "badge-strong";
  return "badge-neutral";
}

function valueToColor(v, isExpected = false) {
  let t;
  if (isExpected) {
    t = Math.max(-1, Math.min(1, (v - 0.5) / 0.35));
  } else {
    t = Math.max(-1, Math.min(1, v / 0.32));
  }
  const lerp = (a, b, f) => Math.round(a + (b - a) * f);
  const red = [242, 95, 92];
  const mid = [148, 163, 184];
  const teal = [46, 196, 182];
  const c =
    t < 0
      ? [lerp(mid[0], red[0], -t), lerp(mid[1], red[1], -t), lerp(mid[2], red[2], -t)]
      : [lerp(mid[0], teal[0], t), lerp(mid[1], teal[1], t), lerp(mid[2], teal[2], t)];
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}

function syncUrlHash() {
  const params = new URLSearchParams();
  if (state.username) params.set("player", state.username);
  if (state.platform === "chesscom") params.set("platform", "chesscom");
  if (state.metric !== "wdl_drop_3") params.set("metric", state.metric);
  if (state.projection !== "umap") params.set("proj", state.projection);
  if (state.viewMode !== "2d") params.set("view", state.viewMode);
  if (state.appMode === "5d") {
    params.set("mode", "5d");
    const dims = trajView?.getDims?.();
    if (dims && dims.length >= 2) {
      params.set("dims", dims.slice(0, 4).join(","));
    }
    if (trajView?.getYMode?.() === "best3d") {
      params.set("y", "best3d");
    }
  }
  const next = params.toString();
  history.replaceState(null, "", next ? `#${next}` : "#");
}

function readUrlHash() {
  const raw = window.location.hash.replace(/^#/, "");
  const params = new URLSearchParams(raw);
  return {
    player: params.get("player"),
    platform: params.get("platform"),
    metric: params.get("metric"),
    proj: params.get("proj"),
    view: params.get("view"),
    mode: params.get("mode"),
    dims: params.get("dims"),
    y: params.get("y"),
  };
}

function makeSelectKey(source, username, platform = "lichess") {
  return `${source}:${platform}:${username}`;
}

function parseSelectKey(val) {
  const parts = String(val || "").split(":");
  if (parts.length >= 3) {
    return {
      source: parts[0],
      platform: parts[1] || "lichess",
      username: parts.slice(2).join(":"),
    };
  }
  if (parts.length === 2) {
    return { source: parts[0], platform: "lichess", username: parts[1] };
  }
  return { source: "prebaked", platform: "lichess", username: val };
}

async function refreshDatasetsList(selectTarget = null) {
  const [prebaked, local] = await Promise.all([
    loadPrebakedIndex().catch(() => []),
    listLocalDatasets().catch(() => []),
  ]);
  state.prebakedCatalog = prebaked;
  state.localCatalog = local;

  els.datasetSelect.innerHTML = "";
  if (local.length === 0 && prebaked.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No datasets — analyze a player";
    els.datasetSelect.appendChild(opt);
    els.deleteLocalBtn.classList.add("hidden");
    return;
  }

  if (local.length > 0) {
    const grp = document.createElement("optgroup");
    grp.label = "Saved in Browser";
    for (const item of local) {
      const plat = item.platform || "lichess";
      const platLabel = plat === "chesscom" ? "Chess.com" : "Lichess";
      const opt = document.createElement("option");
      opt.value = makeSelectKey("local", item.username, plat);
      opt.textContent = `${item.username} · ${platLabel} (${item.num_positions} pos)`;
      grp.appendChild(opt);
    }
    els.datasetSelect.appendChild(grp);
  }

  if (prebaked.length > 0) {
    const grp = document.createElement("optgroup");
    grp.label = "Preloaded Examples";
    for (const item of prebaked) {
      const plat = item.platform || "lichess";
      const opt = document.createElement("option");
      opt.value = makeSelectKey("prebaked", item.username, plat);
      opt.textContent = `${item.username} (${item.num_positions} pos)`;
      grp.appendChild(opt);
    }
    els.datasetSelect.appendChild(grp);
  }

  let chosen = null;
  if (selectTarget) {
    const targetLower = selectTarget.username.toLowerCase();
    const targetPlat = selectTarget.platform || null;
    const localMatch = local.find(
      (d) =>
        d.username.toLowerCase() === targetLower &&
        (!targetPlat || (d.platform || "lichess") === targetPlat)
    );
    const preMatch = prebaked.find(
      (d) =>
        d.username.toLowerCase() === targetLower &&
        (!targetPlat || (d.platform || "lichess") === targetPlat)
    );
    if (selectTarget.source === "local" && localMatch) {
      chosen = {
        source: "local",
        username: localMatch.username,
        platform: localMatch.platform || "lichess",
      };
    } else if (selectTarget.source === "prebaked" && preMatch) {
      chosen = {
        source: "prebaked",
        username: preMatch.username,
        platform: preMatch.platform || "lichess",
      };
    } else if (localMatch) {
      chosen = {
        source: "local",
        username: localMatch.username,
        platform: localMatch.platform || "lichess",
      };
    } else if (preMatch) {
      chosen = {
        source: "prebaked",
        username: preMatch.username,
        platform: preMatch.platform || "lichess",
      };
    }
  }

  if (!chosen) {
    if (local.length > 0) {
      chosen = {
        source: "local",
        username: local[0].username,
        platform: local[0].platform || "lichess",
      };
    } else {
      chosen = {
        source: "prebaked",
        username: prebaked[0].username,
        platform: prebaked[0].platform || "lichess",
      };
    }
  }

  els.datasetSelect.value = makeSelectKey(chosen.source, chosen.username, chosen.platform);
  await loadPlayerDataset(chosen.username, chosen.source, null, chosen.platform);
}

async function loadPlayerDataset(
  username,
  source = "prebaked",
  preloadedDataset = null,
  platform = "lichess"
) {
  if (!username) return;

  let ds = preloadedDataset;
  if (!ds) {
    if (source === "local") {
      ds = await loadLocalDataset(username, platform);
    } else {
      const item = state.prebakedCatalog.find((d) => d.username === username);
      ds = await loadPrebakedDataset(username, item?.file || null);
    }
  }

  state.username = ds.summary.username;
  state.platform = ds.summary.platform || platform || "lichess";
  state.source = source;
  state.dataset = ds;
  state.selectedIdx = null;
  state.selectedDetail = null;
  state.selectedNeighborsSet.clear();
  state.highlightedClusterIndices = null;
  state.pathData = null;
  els.pathDrawer.classList.add("hidden");
  els.inspectorBody.classList.add("hidden");
  els.inspectorEmpty.classList.remove("hidden");
  els.deleteLocalBtn.classList.toggle("hidden", source !== "local");

  applyOverviewForMetric(true);
  trajView.setDataset(ds, null);
  state.denseLoadPromise = null;
  if (ds?.summary?.username) {
    const reqUser = ds.summary.username;
    const reqPlat = state.platform;
    const reqSource = source;
    const p = loadCachedDenseTrajectories(reqUser, reqPlat)
      .then((dense) => {
        if (
          dense &&
          state.source === reqSource &&
          state.username === reqUser &&
          state.platform === reqPlat
        ) {
          trajView.setDenseDataset(dense, true);
        }
        return dense;
      })
      .catch(() => null)
      .finally(() => {
        if (state.denseLoadPromise === p) {
          state.denseLoadPromise = null;
        }
      });
    state.denseLoadPromise = p;
    if (state.appMode === "5d" && source === "local") {
      maybeAutoExtractDense();
    }
  }
  syncUrlHash();
}

function applyOverviewForMetric(shouldFitCamera = false) {
  if (!state.dataset) return;
  const data = buildOverviewView(state.dataset, state.metric);
  state.overview = data;
  state.norm3dCache = { key: null, coords: null };
  renderStatsStrip(data.summary);
  renderHotspots(data.hotspots);
  renderClusters(data.clusters);
  if (state.selectedIdx !== null) {
    selectPosition(state.selectedIdx, true);
  }
  if (shouldFitCamera) fitCamera();
  drawManifold();
}

function renderStatsStrip(s) {
  const backendLabel = s.provider
    ? `791556 (192×15) · ${s.provider.toUpperCase()}`
    : embedder.provider
    ? `791556 (192×15) · ${embedder.provider.toUpperCase()}`
    : typeof navigator !== "undefined" && navigator.gpu
    ? "791556 (192×15) · WebGPU ready"
    : "791556 (192×15) · WASM";

  const archivePill =
    s.games_saved_compressed_kb != null
      ? `<span class="stat-pill">Archive <strong>${s.games_saved_compressed_kb} KB</strong> (${esc(s.storage_codec || "gzip")})</span>`
      : "";

  const platLabel = s.platform === "chesscom" ? "Chess.com" : "Lichess";

  els.statsStrip.innerHTML = `
    <span class="stat-pill">Player <strong>${esc(s.username)}</strong> (${platLabel})</span>
    <span class="stat-pill">Positions <strong>${s.num_positions}</strong> (${s.games_with_middlegames} games)</span>
    <span class="stat-pill">Sphere Angle μ <strong>${s.diagnostics.mean_angle_rad} rad</strong> (p10 ${s.diagnostics.p10_angle_rad} / p90 ${s.diagnostics.p90_angle_rad})</span>
    <span class="stat-pill">Clusters <strong>${s.num_clusters}</strong> · Bridges <strong>${s.num_bridge_edges}</strong></span>
    <span class="stat-pill">Avg 3-Move Drop <strong>${fmtSigned(s.avg_wdl_drop_3)}</strong></span>
    <span class="stat-pill">Avg Residual <strong>${fmtSigned(s.avg_outcome_residual)}</strong></span>
    ${archivePill}
    <span class="stat-pill">Model <strong>${esc(backendLabel)}</strong></span>
  `;
}

function renderEnrichedTagChips(enrichedTags, maxChips = 3) {
  if (!enrichedTags || !enrichedTags.length) return "";
  const chips = enrichedTags
    .slice(0, maxChips)
    .map(
      (t) =>
        `<span class="tag-chip tag-chip-enriched" title="${esc(
          `${t.pct}% here vs ${t.bg_pct}% overall (${t.lift.toFixed(2)}×, p=${t.p_value})`
        )}">${esc(t.label)} <span class="tag-lift">${t.lift.toFixed(1)}×</span></span>`
    )
    .join("");
  return `<div class="tag-chips">${chips}</div>`;
}

function renderHotspots(hotspots) {
  els.hotspotsPane.innerHTML = "";
  if (!hotspots.length) {
    els.hotspotsPane.innerHTML = `<div class="empty-state">No recurring weakness hotspots found.</div>`;
    return;
  }
  for (const h of hotspots) {
    const card = document.createElement("div");
    card.className = "card" + (state.selectedIdx === h.prototype_idx ? " active" : "");
    const opStr = (h.top_openings || []).map((o) => `${o.name} (${o.count})`).join(", ");
    const displayTitle = h.title || h.top_openings[0]?.name || "Structure";
    const chipsHtml = renderEnrichedTagChips(h.enriched_tags, 3);
    card.innerHTML = `
      <div class="mini-board">${renderBoardSvg(h.fen, h.player_color, h.played_move_uci)}</div>
      <div class="card-body">
        <div class="card-top">
          <span class="card-title" title="${esc(displayTitle)}">#${h.rank} · ${esc(displayTitle)}</span>
          <span class="badge ${badgeClass(h.mean_residual)}">${fmtSigned(h.mean_residual)}</span>
        </div>
        <div class="card-meta">${h.n_games} games · Lc0 eval ${(h.avg_expected_before * 100).toFixed(0)}% · Win ${(h.win_rate * 100).toFixed(0)}%</div>
        ${chipsHtml}
        <div class="card-meta" title="${esc(opStr)}">${esc(opStr)}</div>
      </div>
    `;
    card.addEventListener("click", () => {
      state.highlightedClusterIndices = new Set(h.neighbor_indices);
      selectPosition(h.prototype_idx);
    });
    els.hotspotsPane.appendChild(card);
  }
}

function renderClusters(clusters) {
  els.clustersPane.innerHTML = "";
  if (!clusters.length) {
    els.clustersPane.innerHTML = `<div class="empty-state">No dense HDBSCAN clusters formed on this sample.</div>`;
    return;
  }
  for (const c of clusters) {
    const card = document.createElement("div");
    card.className = "card";
    const opStr = (c.top_openings || []).map((o) => `${o.name} (${o.count})`).join(", ");
    const displayTitle = c.title || `Cluster ${c.cluster_id}`;
    const chipsHtml = renderEnrichedTagChips(c.enriched_tags, 3);
    card.innerHTML = `
      <div class="mini-board">${renderBoardSvg(c.medoid_fen, c.medoid_color)}</div>
      <div class="card-body">
        <div class="card-top">
          <span class="card-title" title="${esc(displayTitle)}">${esc(displayTitle)}</span>
          <span class="badge ${badgeClass(c.mean_wdl_drop_3)}">${fmtSigned(c.mean_wdl_drop_3)}</span>
        </div>
        <div class="card-meta">Cluster ${c.cluster_id} · ${c.size} pos · ${c.n_games} games · Res ${fmtSigned(c.mean_outcome_residual)} · Win ${(c.win_rate * 100).toFixed(0)}%</div>
        ${chipsHtml}
        <div class="card-meta" title="${esc(opStr)}">${esc(opStr)}</div>
      </div>
    `;
    card.addEventListener("click", () => {
      state.highlightedClusterIndices = new Set(c.member_indices);
      selectPosition(c.medoid_idx);
    });
    els.clustersPane.appendChild(card);
  }
}

function getPointCoords(pt) {
  return state.projection === "umap" ? [pt.umap_x, pt.umap_y] : [pt.iso_x, pt.iso_y];
}

function getNormalized3DCoords() {
  if (!state.overview || !state.overview.points.length) return [];
  const pts = state.overview.points;
  const cacheKey = `${state.username}|${state.platform}|${state.viewMode}|${state.projection}|${state.metric}|${pts.length}`;
  if (state.norm3dCache.key === cacheKey && state.norm3dCache.coords) {
    return state.norm3dCache.coords;
  }

  const coords = new Array(pts.length);
  if (state.viewMode === "3d") {
    let sx = 0, sy = 0, sz = 0;
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const x = state.projection === "umap" ? (p.umap_3d_x ?? p.umap_x) : (p.iso_3d_x ?? p.iso_x);
      const y = state.projection === "umap" ? (p.umap_3d_y ?? p.umap_y) : (p.iso_3d_y ?? p.iso_y);
      const z = state.projection === "umap" ? (p.umap_3d_z ?? 0) : (p.iso_3d_z ?? 0);
      sx += x; sy += y; sz += z;
      coords[i] = [x, y, z];
    }
    const cx = sx / pts.length, cy = sy / pts.length, cz = sz / pts.length;
    let maxR = 1e-6;
    for (let i = 0; i < pts.length; i++) {
      coords[i][0] -= cx;
      coords[i][1] -= cy;
      coords[i][2] -= cz;
      const r = Math.hypot(coords[i][0], coords[i][1], coords[i][2]);
      if (r > maxR) maxR = r;
    }
    for (let i = 0; i < pts.length; i++) {
      coords[i][0] /= maxR;
      coords[i][1] /= maxR;
      coords[i][2] /= maxR;
    }
  } else {
    let sx = 0, sz = 0;
    for (let i = 0; i < pts.length; i++) {
      const [px, pz] = getPointCoords(pts[i]);
      sx += px; sz += pz;
      coords[i] = [px, 0, pz];
    }
    const cx = sx / pts.length, cz = sz / pts.length;
    let maxR = 1e-6;
    for (let i = 0; i < pts.length; i++) {
      coords[i][0] -= cx;
      coords[i][2] -= cz;
      const r = Math.hypot(coords[i][0], coords[i][2]);
      if (r > maxR) maxR = r;
    }
    const isExpected = state.metric === "expected_before";
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      coords[i][0] /= maxR;
      coords[i][2] /= maxR;
      const rawElev = isExpected
        ? Math.max(-1, Math.min(1, (p.expected_before - 0.5) / 0.35))
        : Math.max(-1, Math.min(1, (p.hotspot_score ?? p.metric_value) / 0.22));
      coords[i][1] = rawElev * 0.75;
    }
  }

  state.norm3dCache = { key: cacheKey, coords };
  return coords;
}

function project3D(x, y, z, w, h) {
  const { yaw, pitch, zoom, panX, panY } = state.cam3d;
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);

  const x1 = x * cy - z * sy;
  const z1 = x * sy + z * cy;
  const y2 = y * cp - z1 * sp;
  const z2 = y * sp + z1 * cp;

  const camDist = 3.2;
  const persp = camDist / Math.max(0.35, camDist - z2);
  const baseScale = Math.min(w, h) * 0.36 * zoom * persp;
  return {
    sx: w / 2 + panX + x1 * baseScale,
    sy: h / 2 + panY - y2 * baseScale,
    depth: z2,
    persp,
  };
}

function fitCamera() {
  if (state.viewMode !== "2d") {
    state.cam3d = { yaw: 0.65, pitch: 0.45, zoom: 1.0, panX: 0, panY: 0 };
    return;
  }
  if (!state.overview || !state.overview.points.length) return;
  const pts = state.overview.points;
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  for (const p of pts) {
    const [x, y] = getPointCoords(p);
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const rect = els.canvas.getBoundingClientRect();
  const w = Math.max(rect.width, 200);
  const h = Math.max(rect.height, 200);
  const spanX = Math.max(maxX - minX, 1e-3);
  const spanY = Math.max(maxY - minY, 1e-3);
  const scale = 0.82 * Math.min(w / spanX, h / spanY);
  state.cam.scale = scale;
  state.cam.x = w / 2 - ((minX + maxX) / 2) * scale;
  state.cam.y = h / 2 + ((minY + maxY) / 2) * scale;
}

function worldToScreen(wx, wy) {
  return [wx * state.cam.scale + state.cam.x, -wy * state.cam.scale + state.cam.y];
}

function drawManifold() {
  const canvas = els.canvas;
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);

  if (!state.overview) return;
  if (state.viewMode === "2d") {
    drawManifold2D(ctx, rect.width, rect.height);
  } else {
    drawManifold3D(ctx, rect.width, rect.height);
  }
}

function drawManifold2D(ctx, w, h) {
  const pts = state.overview.points;
  const isExpected = state.metric === "expected_before";

  state.lastScreen = new Array(pts.length);
  const sx = new Float32Array(pts.length);
  const sy = new Float32Array(pts.length);
  for (let i = 0; i < pts.length; i++) {
    const [wx, wy] = getPointCoords(pts[i]);
    const [x, y] = worldToScreen(wx, wy);
    sx[i] = x;
    sy[i] = y;
    state.lastScreen[i] = { x, y, depth: 0, visible: !(state.hideDecided && pts[i].is_decided) };
  }

  if (state.showEdges && state.overview.edges) {
    ctx.strokeStyle = "rgba(139, 155, 180, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const [u, v] of state.overview.edges) {
      if (state.hideDecided && (pts[u].is_decided || pts[v].is_decided)) continue;
      ctx.moveTo(sx[u], sy[u]);
      ctx.lineTo(sx[v], sy[v]);
    }
    ctx.stroke();
  }

  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    if (state.hideDecided && p.is_decided) continue;
    const isSel = i === state.selectedIdx;
    const isNbr = state.selectedNeighborsSet.has(i);
    const inHighlight = state.highlightedClusterIndices ? state.highlightedClusterIndices.has(i) : true;

    let alpha = p.is_decided ? 0.25 : 0.86;
    if (state.highlightedClusterIndices && !inHighlight && !isSel && !isNbr) {
      alpha = 0.14;
    }
    const r = isSel ? 7 : isNbr ? 5 : 3.6;

    ctx.globalAlpha = alpha;
    ctx.fillStyle = valueToColor(p.metric_value, isExpected);
    ctx.beginPath();
    ctx.arc(sx[i], sy[i], r, 0, Math.PI * 2);
    ctx.fill();

    if (isNbr) {
      ctx.globalAlpha = 0.9;
      ctx.strokeStyle = "#4f8cff";
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;

  drawGeodesicPathOverlay(ctx, sx, sy);
}

function drawManifold3D(ctx, w, h) {
  const pts = state.overview.points;
  const isExpected = state.metric === "expected_before";
  const isTerrain = state.viewMode === "terrain";
  const coords = getNormalized3DCoords();

  ctx.strokeStyle = isTerrain ? "rgba(139, 155, 180, 0.18)" : "rgba(139, 155, 180, 0.10)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let g = -1; g <= 1.001; g += 0.5) {
    const a = project3D(g, 0, -1, w, h);
    const b = project3D(g, 0, 1, w, h);
    ctx.moveTo(a.sx, a.sy);
    ctx.lineTo(b.sx, b.sy);
    const c = project3D(-1, 0, g, w, h);
    const d = project3D(1, 0, g, w, h);
    ctx.moveTo(c.sx, c.sy);
    ctx.lineTo(d.sx, d.sy);
  }
  ctx.stroke();

  const ax0 = project3D(0, 0, 0, w, h);
  const axY = project3D(0, 0.9, 0, w, h);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.30)";
  ctx.beginPath();
  ctx.moveTo(ax0.sx, ax0.sy);
  ctx.lineTo(axY.sx, axY.sy);
  ctx.stroke();
  if (isTerrain) {
    ctx.fillStyle = "rgba(139, 155, 180, 0.65)";
    ctx.font = "10px sans-serif";
    ctx.fillText(isExpected ? "Strong (+)" : "Strong (+0.2)", axY.sx + 4, axY.sy);
    const axNeg = project3D(0, -0.85, 0, w, h);
    ctx.fillText(isExpected ? "Weak (-)" : "Crater (-0.2)", axNeg.sx + 4, axNeg.sy);
  }

  state.lastScreen = new Array(pts.length);
  const sx = new Float32Array(pts.length);
  const sy = new Float32Array(pts.length);
  const persp = new Float32Array(pts.length);
  const order = [];
  const floorY = new Float32Array(pts.length);

  for (let i = 0; i < pts.length; i++) {
    const [x, y, z] = coords[i];
    const pr = project3D(x, y, z, w, h);
    sx[i] = pr.sx;
    sy[i] = pr.sy;
    persp[i] = pr.persp;
    if (isTerrain) {
      floorY[i] = project3D(x, 0, z, w, h).sy;
    }
    const vis = !(state.hideDecided && pts[i].is_decided);
    state.lastScreen[i] = { x: pr.sx, y: pr.sy, depth: pr.depth, visible: vis };
    if (vis) order.push(i);
  }

  if (state.showEdges && state.overview.edges) {
    ctx.strokeStyle = "rgba(139, 155, 180, 0.13)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const [u, v] of state.overview.edges) {
      if (state.hideDecided && (pts[u].is_decided || pts[v].is_decided)) continue;
      ctx.moveTo(sx[u], sy[u]);
      ctx.lineTo(sx[v], sy[v]);
    }
    ctx.stroke();
  }

  order.sort((a, b) => state.lastScreen[a].depth - state.lastScreen[b].depth);

  for (const i of order) {
    const p = pts[i];
    const isSel = i === state.selectedIdx;
    const isNbr = state.selectedNeighborsSet.has(i);
    const inHighlight = state.highlightedClusterIndices ? state.highlightedClusterIndices.has(i) : true;

    let alpha = p.is_decided ? 0.25 : 0.88;
    if (state.highlightedClusterIndices && !inHighlight && !isSel && !isNbr) {
      alpha = 0.14;
    }
    const depthScale = Math.max(0.65, Math.min(1.45, persp[i]));
    const r = (isSel ? 7.2 : isNbr ? 5.0 : 3.6) * depthScale;
    const color = valueToColor(p.metric_value, isExpected);

    if (isTerrain && Math.abs(sy[i] - floorY[i]) > 2) {
      ctx.globalAlpha = alpha * 0.35;
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sx[i], floorY[i]);
      ctx.lineTo(sx[i], sy[i]);
      ctx.stroke();
    }

    ctx.globalAlpha = alpha;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(sx[i], sy[i], r, 0, Math.PI * 2);
    ctx.fill();

    if (isNbr) {
      ctx.globalAlpha = 0.92;
      ctx.strokeStyle = "#4f8cff";
      ctx.lineWidth = 1.4;
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;

  drawGeodesicPathOverlay(ctx, sx, sy);
}

function drawGeodesicPathOverlay(ctx, sx, sy) {
  const pts = state.overview.points;
  if (state.pathData && state.pathData.nodes && state.pathData.nodes.length >= 2) {
    const nodes = state.pathData.nodes;
    ctx.lineWidth = 3;
    for (let k = 0; k < nodes.length - 1; k++) {
      const a = nodes[k].node_idx;
      const b = nodes[k + 1].node_idx;
      ctx.strokeStyle = nodes[k + 1].is_bridge_step ? "#f4a261" : "#60a5fa";
      ctx.beginPath();
      ctx.moveTo(sx[a], sy[a]);
      ctx.lineTo(sx[b], sy[b]);
      ctx.stroke();
    }
    for (let k = 0; k < nodes.length; k++) {
      const ni = nodes[k].node_idx;
      const isCurStep = k === state.pathStepIdx;
      ctx.fillStyle = isCurStep ? "#fbbf24" : "#ffffff";
      ctx.strokeStyle = "#0c1017";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sx[ni], sy[ni], isCurStep ? 7.5 : 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }

  if (state.selectedIdx !== null && state.selectedIdx < pts.length) {
    const i = state.selectedIdx;
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(sx[i], sy[i], 8.5, 0, Math.PI * 2);
    ctx.stroke();
  }
}

function findPointAt(clientX, clientY) {
  if (!state.overview || !state.lastScreen.length) return null;
  const rect = els.canvas.getBoundingClientRect();
  const mx = clientX - rect.left;
  const my = clientY - rect.top;
  let best = null;
  let bestScore = Infinity;
  const maxR2 = 12 * 12;
  for (let i = 0; i < state.lastScreen.length; i++) {
    const sc = state.lastScreen[i];
    if (!sc || !sc.visible) continue;
    const dx = sc.x - mx;
    const dy = sc.y - my;
    const d2 = dx * dx + dy * dy;
    if (d2 < maxR2) {
      const score = d2 - sc.depth * 8;
      if (score < bestScore) {
        bestScore = score;
        best = i;
      }
    }
  }
  return best;
}

function selectPosition(idx, keepHighlight = false) {
  if (!state.dataset || idx === null) return;
  if (!keepHighlight) {
    if (state.highlightedClusterIndices && !state.highlightedClusterIndices.has(idx)) {
      state.highlightedClusterIndices = null;
    }
  }
  state.selectedIdx = idx;
  state.scrubPly = 0;

  const hotspotMetric = METRICS.includes(state.metric) ? state.metric : "wdl_drop_3";
  const pos = state.dataset.positions[idx];
  const neighbors = queryGeodesicNeighbors(state.dataset, idx, 20);

  state.selectedDetail = {
    position: {
      ...pos,
      cluster_id: state.dataset.clusterLabels[idx],
      hotspot_score: state.dataset.hotspotScores[hotspotMetric][idx],
    },
    neighbors,
  };
  state.boardFlip = pos.player_color === "black";
  state.selectedNeighborsSet = new Set(neighbors.map((n) => n.node_idx));

  renderInspector();
  drawManifold();
}

function selectDensePosition(denseDs, idx) {
  if (!denseDs || idx === null || !denseDs.positions[idx]) return;
  const pos = denseDs.positions[idx];
  const n = denseDs.positions.length;
  const dim = denseDs.embeddingDim || 192;
  const emb = denseDs.unitEmbeddings;

  // Compute nearest spherical neighbors directly from unit embeddings
  const offI = idx * dim;
  const dists = [];
  for (let j = 0; j < n; j++) {
    if (j === idx) continue;
    const offJ = j * dim;
    let dot = 0;
    for (let k = 0; k < dim; k++) dot += emb[offI + k] * emb[offJ + k];
    if (dot > 1) dot = 1;
    else if (dot < -1) dot = -1;
    const ang = Math.acos(dot);
    dists.push({ j, ang });
  }
  dists.sort((a, b) => a.ang - b.ang);
  const neighbors = dists.slice(0, 12).map(({ j, ang }) => {
    const np = denseDs.positions[j];
    return {
      node_idx: j,
      fen: np.fen,
      player_color: np.player_color,
      opening_name: np.opening_name,
      move_number: np.move_number,
      geodesic_dist: ang,
      spherical_dist: ang,
      hops: 1,
      wdl_drop_3: np.wdl_drop_3 ?? 0,
    };
  });

  state.selectedIdx = null;
  state.scrubPly = 0;
  state.selectedDetail = {
    isDense: true,
    denseDataset: denseDs,
    position: {
      ...pos,
      cluster_id: -1,
      hotspot_score: 0,
    },
    neighbors,
  };
  state.boardFlip = pos.player_color === "black";
  state.selectedNeighborsSet.clear();
  renderInspector();
}

function renderInspector() {
  const detail = state.selectedDetail;
  if (!detail) return;
  const p = detail.position;

  els.inspectorEmpty.classList.add("hidden");
  els.inspectorBody.classList.remove("hidden");

  const clusterObj =
    !detail.isDense && p.cluster_id >= 0 ? state.dataset?.clusterById?.get(p.cluster_id) : null;
  const clusterStr = detail.isDense
    ? "Full-Game Curve"
    : p.cluster_id >= 0
    ? clusterObj?.title
      ? `Cluster ${p.cluster_id}: ${clusterObj.title}`
      : `Cluster ${p.cluster_id}`
    : "Unclustered";

  els.posOpening.textContent = p.opening_name || "Unknown Opening";
  els.posSub.textContent = `Move ${p.move_number} (${p.player_color}) · Played ${p.played_move_san} · ${clusterStr}`;
  if (p.game_url) {
    els.gameLink.href = p.game_url;
    els.gameLink.textContent = p.game_url.includes("chess.com") ? "Chess.com ↗" : "Lichess ↗";
  } else if (state.platform === "chesscom" && p.game_id?.startsWith("chesscom:")) {
    els.gameLink.href = `https://www.chess.com/game/${p.game_id.slice("chesscom:".length)}`;
    els.gameLink.textContent = "Chess.com ↗";
  } else {
    els.gameLink.href = `https://lichess.org/${p.game_id}#${p.ply}`;
    els.gameLink.textContent = "Lichess ↗";
  }

  renderScrubbedBoard();

  const [pw, pd, pl] = p.wdl_before;
  els.wdlWin.style.width = `${(pw * 100).toFixed(1)}%`;
  els.wdlDraw.style.width = `${(pd * 100).toFixed(1)}%`;
  els.wdlLoss.style.width = `${(pl * 100).toFixed(1)}%`;
  els.wdlText.textContent = `Lc0 Eval: W ${(pw * 100).toFixed(1)}% · D ${(pd * 100).toFixed(1)}% · L ${(pl * 100).toFixed(1)}%`;

  const resultStr = p.actual_score === 1 ? "Win (1.0)" : p.actual_score === 0.5 ? "Draw (0.5)" : "Loss (0.0)";
  els.posMetrics.innerHTML = `
    <div class="metric-box"><div class="metric-k">Lc0 Expected</div><div class="metric-v">${(p.expected_before * 100).toFixed(1)}%</div></div>
    <div class="metric-box"><div class="metric-k">3-Move Drop</div><div class="metric-v">${fmtSigned(p.wdl_drop_3)}</div></div>
    <div class="metric-box"><div class="metric-k">Outcome Res.</div><div class="metric-v">${fmtSigned(p.outcome_residual)}</div></div>
    <div class="metric-box"><div class="metric-k">1-Move Drop</div><div class="metric-v">${fmtSigned(p.wdl_drop_1)}</div></div>
    <div class="metric-box"><div class="metric-k">Game Result</div><div class="metric-v">${resultStr}</div></div>
    <div class="metric-box"><div class="metric-k">Hotspot Score</div><div class="metric-v">${fmtSigned(p.hotspot_score)}</div></div>
  `;

  const posDomainTags = p.domain_tags || [];
  if (posDomainTags.length > 0) {
    const clusterEnrichedMap = new Map(
      (clusterObj?.enriched_tags || []).map((t) => [t.id, t])
    );
    els.posTags.innerHTML = posDomainTags
      .map((tagId) => {
        const enriched = clusterEnrichedMap.get(tagId);
        if (enriched) {
          return `<span class="tag-chip tag-chip-enriched" title="${esc(
            `Enriched in Cluster ${p.cluster_id}: ${enriched.pct}% vs ${enriched.bg_pct}% overall (${enriched.lift.toFixed(2)}×, p=${enriched.p_value})`
          )}">${esc(getTagLabel(tagId))}</span>`;
        }
        return `<span class="tag-chip">${esc(getTagLabel(tagId))}</span>`;
      })
      .join("");
    els.posTags.classList.remove("hidden");
  } else {
    els.posTags.innerHTML = "";
    els.posTags.classList.add("hidden");
  }

  els.neighborsCount.textContent = detail.isDense
    ? `${detail.neighbors.length} closest (spherical)`
    : `${detail.neighbors.length} closest on manifold`;
  els.neighborsList.innerHTML = "";
  for (const n of detail.neighbors) {
    const row = document.createElement("div");
    row.className = "nbr-row";
    const pathBtnHtml = detail.isDense
      ? ""
      : `<button class="btn btn-sm walk-nbr-btn" title="Walk geodesic path from current position">Path</button>`;
    row.innerHTML = `
      <div class="nbr-board">${renderBoardSvg(n.fen, n.player_color)}</div>
      <div class="nbr-info">
        <div class="nbr-title">${esc(n.opening_name)} (Move ${n.move_number})</div>
        <div class="nbr-sub">d_G ${n.geodesic_dist.toFixed(3)} · d_S ${n.spherical_dist.toFixed(3)} · ${n.hops} hop · 3m ${fmtSigned(n.wdl_drop_3)}</div>
      </div>
      ${pathBtnHtml}
    `;
    row.addEventListener("click", (ev) => {
      if (!detail.isDense && ev.target.classList.contains("walk-nbr-btn")) {
        ev.stopPropagation();
        loadGeodesicPath(p.id, n.node_idx);
      } else if (detail.isDense) {
        selectDensePosition(detail.denseDataset, n.node_idx);
        trajView.setSelectedIdx(n.node_idx);
      } else {
        selectPosition(n.node_idx, true);
        if (state.appMode === "5d") trajView.setSelectedIdx(n.node_idx);
      }
    });
    els.neighborsList.appendChild(row);
  }
}

function renderScrubbedBoard() {
  if (!state.selectedDetail) return;
  const p = state.selectedDetail.position;
  const orientation = state.boardFlip ? "black" : "white";
  const seq = p.next_moves_uci || [];
  const san = p.next_moves_san || [];
  const arrow = state.scrubPly === 0 ? p.played_move_uci : null;
  els.mainBoardWrap.innerHTML = renderBoardSvg(p.fen, orientation, arrow, seq, state.scrubPly);
  const moveText = state.scrubPly === 0 ? "Snapshot" : `${san.slice(0, state.scrubPly).join(" ")}`;
  els.scrubLabel.textContent = `Ply +${state.scrubPly} / ${seq.length} · ${moveText}`;
}

function loadGeodesicPath(sourceIdx, targetIdx) {
  if (!state.dataset) return;
  state.pathData = queryGeodesicPath(state.dataset, sourceIdx, targetIdx);
  state.pathStepIdx = 0;
  state.walkMode = false;
  els.walkModeBtn.classList.remove("active");
  renderPathDrawer();
  drawManifold();
}

function renderPathDrawer() {
  const pd = state.pathData;
  if (!pd) return;
  els.pathDrawer.classList.remove("hidden");
  const bridgeNote = pd.crossed_bridge ? " · Crossed bridge edge" : "";
  els.pathMetrics.textContent =
    `${pd.hops} hops · Geodesic d_G = ${pd.total_geodesic_dist.toFixed(3)} · Chord d_S = ${pd.direct_spherical_dist.toFixed(3)} · Curvature ${pd.curvature_ratio.toFixed(2)}x${bridgeNote}`;

  els.pathStrip.innerHTML = "";
  pd.nodes.forEach((node, k) => {
    if (k > 0) {
      const arr = document.createElement("div");
      arr.className = "path-arrow" + (node.is_bridge_step ? " bridge" : "");
      arr.innerHTML = `<span>→</span><span>${node.step_dist.toFixed(2)}</span>`;
      els.pathStrip.appendChild(arr);
    }
    const card = document.createElement("div");
    card.className = "path-node" + (k === state.pathStepIdx ? " active" : "");
    card.innerHTML = `
      <div class="path-node-board">${renderBoardSvg(node.fen, node.player_color, node.played_move_uci)}</div>
      <div class="path-node-cap" title="${esc(node.opening_name)}">#${k} · ${esc(node.opening_name)}</div>
      <div class="path-node-cap">3m ${fmtSigned(node.wdl_drop_3)} · ev ${(node.expected_before * 100).toFixed(0)}%</div>
    `;
    card.addEventListener("click", () => jumpToPathStep(k));
    els.pathStrip.appendChild(card);
  });
}

function jumpToPathStep(stepIdx) {
  if (!state.pathData) return;
  const maxStep = state.pathData.nodes.length - 1;
  state.pathStepIdx = Math.max(0, Math.min(maxStep, stepIdx));
  const node = state.pathData.nodes[state.pathStepIdx];
  renderPathDrawer();
  selectPosition(node.node_idx, true);
}

async function triggerAnalysis() {
  const username = els.usernameInput.value.trim();
  if (!username) return;
  const platform = els.platformSelect.value || "lichess";
  const maxGames = Number(els.maxGamesSelect.value) || 100;

  if (state.activeAbort) {
    state.activeAbort.abort();
  }
  const abortCtrl = new AbortController();
  state.activeAbort = abortCtrl;

  els.analyzeBtn.disabled = true;
  els.cancelBtn.disabled = false;
  els.jobBanner.classList.remove("hidden");
  els.jobMessage.textContent = `Starting client-side analysis for ${username}...`;
  els.jobProgress.style.width = "5%";

  try {
    const dataset = await analyzePlayerInBrowser({
      username,
      platform,
      maxGames,
      signal: abortCtrl.signal,
      onProgress: ({ stage, current, total, message }) => {
        els.jobMessage.textContent = message || stage;
        const pct = total > 0 ? Math.min(100, Math.round((current / total) * 100)) : 20;
        els.jobProgress.style.width = `${Math.max(8, pct)}%`;
      },
    });

    els.jobBanner.classList.add("hidden");
    await refreshDatasetsList({
      source: "local",
      username: dataset.summary.username,
      platform: dataset.summary.platform || platform,
    });
  } catch (err) {
    if (err.name === "AbortError") {
      els.jobMessage.textContent = "Analysis cancelled.";
      setTimeout(() => els.jobBanner.classList.add("hidden"), 1200);
    } else {
      els.jobMessage.textContent = `Failed: ${err.message}`;
    }
  } finally {
    if (state.activeAbort === abortCtrl) state.activeAbort = null;
    els.analyzeBtn.disabled = false;
  }
}

async function maybeAutoExtractDense() {
  if (state.appMode !== "5d" || state.source !== "local" || !state.username) return;
  const targetUser = state.username;
  const targetPlat = state.platform;
  if (state.denseLoadPromise) {
    await state.denseLoadPromise;
  }
  if (
    state.appMode !== "5d" ||
    state.source !== "local" ||
    state.username !== targetUser ||
    state.platform !== targetPlat ||
    trajView.hasDenseDataset() ||
    state.activeAbort
  ) {
    return;
  }
  const key = `${targetPlat}:${targetUser.toLowerCase()}`;
  if (state.denseAutoAttemptedKeys.has(key)) return;
  state.denseAutoAttemptedKeys.add(key);
  await triggerDenseExtract();
}

async function triggerDenseExtract() {
  if (!state.username) return;
  state.denseAutoAttemptedKeys.add(`${state.platform}:${state.username.toLowerCase()}`);
  if (state.activeAbort) {
    state.activeAbort.abort();
  }
  const abortCtrl = new AbortController();
  state.activeAbort = abortCtrl;

  els.trajDenseBtn.disabled = true;
  els.cancelBtn.disabled = false;
  els.jobBanner.classList.remove("hidden");
  els.jobMessage.textContent = `Extracting ply-by-ply full games for ${state.username}...`;
  els.jobProgress.style.width = "5%";

  try {
    const denseDs = await extractDenseTrajectories({
      username: state.username,
      platform: state.platform,
      stridePlies: 1,
      maxGames: 25,
      signal: abortCtrl.signal,
      onProgress: ({ stage, current, total, message }) => {
        els.jobMessage.textContent = message || stage;
        const pct = total > 0 ? Math.min(100, Math.round((current / total) * 100)) : 20;
        els.jobProgress.style.width = `${Math.max(8, pct)}%`;
      },
    });
    els.jobBanner.classList.add("hidden");
    trajView.setDenseDataset(denseDs, true);
  } catch (err) {
    if (err.name === "AbortError") {
      els.jobMessage.textContent = "Full-game extraction cancelled.";
      setTimeout(() => els.jobBanner.classList.add("hidden"), 1200);
    } else {
      els.jobMessage.textContent = `Failed: ${err.message}`;
    }
  } finally {
    if (state.activeAbort === abortCtrl) state.activeAbort = null;
    els.trajDenseBtn.disabled = false;
  }
}

const trajView = createTrajectoryView({
  els: {
    canvas3d: els.traj3dCanvas,
    navCanvas: els.trajNavCanvas,
    navBadge: els.trajNavBadge,
    navHint: els.trajNavHint,
    navResetBtn: els.trajNavResetBtn,
    tooltip: els.trajTooltip,
    planesPane: els.planesPane,
    gamesPane: els.gamesPane,
    axisBadge: els.trajAxisBadge,
    loadingOverlay: els.trajLoadingOverlay,
    loadingText: els.trajLoadingText,
    d1Select: els.trajD1Select,
    d2Select: els.trajD2Select,
    d4Select: els.trajD4Select,
    d5Select: els.trajD5Select,
    hardSliceToggle: els.trajHardSliceToggle,
    resetDimsBtn: els.trajResetDimsBtn,
    colorModeSelect: els.trajColorSelect,
    normSelect: els.trajNormSelect,
    yAxisSelect: els.trajYAxisSelect,
    denseBtn: els.trajDenseBtn,
    denseToggleLabel: els.trajUseDenseWrap,
    denseToggle: els.trajUseDenseToggle,
    traceBar: els.trajTraceBar,
    traceFirstBtn: els.trajTraceFirst,
    tracePrevBtn: els.trajTracePrev,
    tracePlayBtn: els.trajTracePlay,
    traceNextBtn: els.trajTraceNext,
    traceLastBtn: els.trajTraceLast,
    traceSlider: els.trajTraceSlider,
    traceLabel: els.trajTraceLabel,
    traceCloseBtn: els.trajTraceClose,
  },
  onSelectPosition: (idx, activeDs) => {
    if (activeDs?.isDense) {
      selectDensePosition(activeDs, idx);
    } else {
      selectPosition(idx, true);
    }
  },
  onParamsChange: () => syncUrlHash(),
  onRequestDenseExtract: triggerDenseExtract,
  getMetric: () => state.metric,
  valueToColor,
  esc,
  fmtSigned,
});

function setAppMode(mode) {
  const nextMode = mode === "5d" ? "5d" : "manifold";
  state.appMode = nextMode;
  const is5d = nextMode === "5d";

  els.modeManifoldBtn.classList.toggle("active", !is5d);
  els.modeManifoldBtn.setAttribute("aria-selected", String(!is5d));
  els.mode5dBtn.classList.toggle("active", is5d);
  els.mode5dBtn.setAttribute("aria-selected", String(is5d));

  document.querySelectorAll(".manifold-only").forEach((el) => el.classList.toggle("hidden", is5d));
  document.querySelectorAll(".mode5d-only").forEach((el) => el.classList.toggle("hidden", !is5d));

  // Preserve active left-panel sub-tab within each mode
  if (!is5d) {
    const activeTab = document.querySelector(".tab-btn.active")?.dataset.tab || "hotspots";
    els.hotspotsPane.classList.toggle("hidden", activeTab !== "hotspots");
    els.clustersPane.classList.toggle("hidden", activeTab !== "clusters");
    if (state.pathData) els.pathDrawer.classList.remove("hidden");
  } else {
    els.pathDrawer.classList.add("hidden");
    const activeTab5d = document.querySelector(".tab-btn-5d.active")?.dataset.tab5d || "planes";
    els.planesPane.classList.toggle("hidden", activeTab5d !== "planes");
    els.gamesPane.classList.toggle("hidden", activeTab5d !== "games");
  }

  trajView.setActive(is5d);
  if (is5d) {
    maybeAutoExtractDense();
  } else {
    requestAnimationFrame(() => drawManifold());
  }
  syncUrlHash();
}

// Event bindings
els.modeManifoldBtn.addEventListener("click", () => setAppMode("manifold"));
els.mode5dBtn.addEventListener("click", () => setAppMode("5d"));
els.trajFitBtn.addEventListener("click", () => trajView.fitCamera());

document.querySelectorAll(".tab-btn-5d").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn-5d").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const tab = btn.dataset.tab5d;
    els.planesPane.classList.toggle("hidden", tab !== "planes");
    els.gamesPane.classList.toggle("hidden", tab !== "games");
  });
});

els.platformSelect.addEventListener("change", () => {
  const isChessCom = els.platformSelect.value === "chesscom";
  els.usernameInput.placeholder = isChessCom ? "Chess.com username" : "Lichess username";
});

els.datasetSelect.addEventListener("change", () => {
  const { source, platform, username } = parseSelectKey(els.datasetSelect.value);
  loadPlayerDataset(username, source, null, platform);
});

els.deleteLocalBtn.addEventListener("click", async () => {
  if (state.source !== "local" || !state.username) return;
  await deleteLocalDataset(state.username, state.platform);
  await refreshDatasetsList();
});

els.analyzeBtn.addEventListener("click", triggerAnalysis);
els.cancelBtn.addEventListener("click", () => {
  state.activeAbort?.abort();
});
els.usernameInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") triggerAnalysis();
});

els.metricSelect.addEventListener("change", () => {
  state.metric = els.metricSelect.value;
  applyOverviewForMetric(false);
  if (state.appMode === "5d") trajView.redraw();
  syncUrlHash();
});
els.projSelect.addEventListener("change", () => {
  state.projection = els.projSelect.value;
  state.norm3dCache = { key: null, coords: null };
  fitCamera();
  drawManifold();
  syncUrlHash();
});
els.viewModeSelect.addEventListener("change", () => {
  state.viewMode = els.viewModeSelect.value;
  state.norm3dCache = { key: null, coords: null };
  if (els.canvasHint) {
    els.canvasHint.textContent =
      state.viewMode === "2d"
        ? "Click: inspect · Shift+Click: walk geodesic · Scroll: zoom · Drag: pan"
        : "Click: inspect · Shift+Click: walk geodesic · Scroll: zoom · Drag: orbit · Right-drag: pan";
  }
  fitCamera();
  drawManifold();
  syncUrlHash();
});
els.edgesToggle.addEventListener("change", () => {
  state.showEdges = els.edgesToggle.checked;
  drawManifold();
});
els.decidedToggle.addEventListener("change", () => {
  state.hideDecided = els.decidedToggle.checked;
  drawManifold();
});
els.fitBtn.addEventListener("click", () => {
  fitCamera();
  drawManifold();
});
els.walkModeBtn.addEventListener("click", () => {
  state.walkMode = !state.walkMode;
  els.walkModeBtn.classList.toggle("active", state.walkMode);
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const tab = btn.dataset.tab;
    els.hotspotsPane.classList.toggle("hidden", tab !== "hotspots");
    els.clustersPane.classList.toggle("hidden", tab !== "clusters");
  });
});

els.flipBoardBtn.addEventListener("click", () => {
  state.boardFlip = !state.boardFlip;
  renderScrubbedBoard();
});
els.scrubFirst.addEventListener("click", () => { state.scrubPly = 0; renderScrubbedBoard(); });
els.scrubPrev.addEventListener("click", () => { state.scrubPly = Math.max(0, state.scrubPly - 1); renderScrubbedBoard(); });
els.scrubNext.addEventListener("click", () => {
  const max = state.selectedDetail?.position?.next_moves_uci?.length || 0;
  state.scrubPly = Math.min(max, state.scrubPly + 1);
  renderScrubbedBoard();
});
els.scrubLast.addEventListener("click", () => {
  state.scrubPly = state.selectedDetail?.position?.next_moves_uci?.length || 0;
  renderScrubbedBoard();
});

els.pathPrevBtn.addEventListener("click", () => jumpToPathStep(state.pathStepIdx - 1));
els.pathNextBtn.addEventListener("click", () => jumpToPathStep(state.pathStepIdx + 1));
els.pathCloseBtn.addEventListener("click", () => {
  state.pathData = null;
  els.pathDrawer.classList.add("hidden");
  drawManifold();
});

window.addEventListener("keydown", (e) => {
  if (document.activeElement === els.usernameInput) return;
  if (state.pathData) {
    if (e.key === "ArrowLeft") jumpToPathStep(state.pathStepIdx - 1);
    if (e.key === "ArrowRight") jumpToPathStep(state.pathStepIdx + 1);
  }
});

// Canvas interactions
els.canvas.addEventListener("contextmenu", (e) => {
  if (state.viewMode !== "2d") e.preventDefault();
});

els.canvas.addEventListener("mousedown", (e) => {
  state.dragging = true;
  state.dragButton = e.button;
  state.dragMoved = false;
  state.dragStart = { x: e.clientX, y: e.clientY };
});

window.addEventListener("mousemove", (e) => {
  if (state.dragging) {
    const dx = e.clientX - state.dragStart.x;
    const dy = e.clientY - state.dragStart.y;
    if (Math.hypot(dx, dy) > 3) state.dragMoved = true;
    if (state.viewMode === "2d") {
      state.cam.x += dx;
      state.cam.y += dy;
    } else if (state.dragButton === 2 || e.altKey) {
      state.cam3d.panX += dx;
      state.cam3d.panY += dy;
    } else {
      state.cam3d.yaw += dx * 0.008;
      state.cam3d.pitch = Math.max(-1.45, Math.min(1.45, state.cam3d.pitch + dy * 0.008));
    }
    state.dragStart = { x: e.clientX, y: e.clientY };
    drawManifold();
    return;
  }
  if (e.target === els.canvas && state.overview) {
    const hit = findPointAt(e.clientX, e.clientY);
    state.hoverIdx = hit;
    if (hit !== null) {
      const p = state.overview.points[hit];
      const rect = els.canvas.getBoundingClientRect();
      els.tooltip.style.left = `${Math.min(rect.width - 220, e.clientX - rect.left + 12)}px`;
      els.tooltip.style.top = `${Math.min(rect.height - 80, e.clientY - rect.top + 12)}px`;
      const clusterLine =
        p.cluster_id >= 0
          ? p.cluster_title
            ? `Cluster ${p.cluster_id}: ${esc(p.cluster_title)}`
            : `Cluster ${p.cluster_id}`
          : "Unclustered";
      els.tooltip.innerHTML = `
        <strong>${esc(p.opening)}</strong><br/>
        Move ${p.move_number} (${p.player_color}) · ${clusterLine}<br/>
        Lc0 Eval: ${(p.expected_before * 100).toFixed(0)}% · 3m Drop: ${fmtSigned(p.wdl_drop_3)}<br/>
        Residual: ${fmtSigned(p.outcome_residual)}
      `;
      els.tooltip.classList.remove("hidden");
    } else {
      els.tooltip.classList.add("hidden");
    }
  } else {
    els.tooltip.classList.add("hidden");
  }
});

window.addEventListener("mouseup", (e) => {
  if (!state.dragging) return;
  const wasDrag = state.dragMoved;
  state.dragging = false;
  if (!wasDrag && e.target === els.canvas && state.dragButton === 0) {
    const hit = findPointAt(e.clientX, e.clientY);
    if (hit !== null) {
      if ((e.shiftKey || state.walkMode) && state.selectedIdx !== null && hit !== state.selectedIdx) {
        loadGeodesicPath(state.selectedIdx, hit);
      } else {
        selectPosition(hit);
      }
    }
  }
});

els.canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    if (state.viewMode === "2d") {
      const rect = els.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      state.cam.x = mx - (mx - state.cam.x) * factor;
      state.cam.y = my - (my - state.cam.y) * factor;
      state.cam.scale *= factor;
    } else {
      state.cam3d.zoom = Math.max(0.3, Math.min(6.0, state.cam3d.zoom * factor));
    }
    drawManifold();
  },
  { passive: false }
);

window.addEventListener("resize", () => {
  if (state.appMode === "5d") trajView.redraw();
  else drawManifold();
});

// Expose runtime handles for inspection/smoke testing
window.__geochessic = { state, embedder, trajView };

// Initialize UI from URL hash + load datasets
(async function boot() {
  const hash = readUrlHash();
  if (hash.metric && (METRICS.includes(hash.metric) || hash.metric === "expected_before")) {
    state.metric = hash.metric;
    els.metricSelect.value = hash.metric;
  }
  if (hash.proj === "umap" || hash.proj === "isomap") {
    state.projection = hash.proj;
    els.projSelect.value = hash.proj;
  }
  if (hash.view === "2d" || hash.view === "3d" || hash.view === "terrain") {
    state.viewMode = hash.view;
    els.viewModeSelect.value = hash.view;
  }
  if (hash.dims) {
    const parsedDims = hash.dims.split(",").map((s) => Number(s.trim()));
    if (parsedDims.length >= 4 && parsedDims.slice(0, 4).every((v) => Number.isInteger(v) && v >= 0)) {
      trajView.setDims(parsedDims[0], parsedDims[1], parsedDims[2], parsedDims[3]);
    } else if (parsedDims.length >= 2 && parsedDims.slice(0, 2).every((v) => Number.isInteger(v) && v >= 0)) {
      trajView.setDims(parsedDims[0], parsedDims[1]);
    }
  }
  if (hash.y === "best3d") {
    trajView.setYMode("best3d");
  }
  await refreshDatasetsList(
    hash.player
      ? {
          source: "prebaked",
          username: hash.player,
          platform: hash.platform === "chesscom" ? "chesscom" : "lichess",
        }
      : null
  );
  if (hash.mode === "5d") {
    setAppMode("5d");
  }
})();
