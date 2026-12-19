// Interactive 5D Game Trajectory Space controller:
// - 3D canvas: vertical Y = move ply or best-fitting 3rd NN dim, lateral (X, Z) = chosen NN dimension pair (d1, d2)
// - 2D navigator canvas: secondary NN dimension pair (d4, d5) with live Gaussian / Hard Slice lens

import { analyzeTrajectorySpace, computePairStats, findBestThirdDim } from "./trajectory_space.js";

function quantileAbs(coords, n, dim, d, q = 0.98) {
  const vals = new Float32Array(n);
  for (let i = 0; i < n; i++) vals[i] = Math.abs(coords[i * dim + d]);
  vals.sort();
  const idx = Math.min(n - 1, Math.max(0, Math.floor(q * (n - 1))));
  const qv = vals[idx];
  const mv = vals[n - 1];
  return Math.max(qv, mv * 0.55, 1e-4);
}

function gameColor(gameIdx) {
  const hue = (gameIdx * 137.508) % 360;
  return `hsl(${hue.toFixed(0)}, 72%, 64%)`;
}

function outcomeColor(score) {
  if (score >= 0.99) return "#2ec4b6";
  if (score <= 0.01) return "#f25f5c";
  return "#94a3b8";
}

function chooseMoveStep(span) {
  if (span <= 14) return 2;
  if (span <= 30) return 5;
  if (span <= 70) return 10;
  return 20;
}

export function createTrajectoryView(opts) {
  const {
    els,
    onSelectPosition,
    onParamsChange,
    onRequestDenseExtract,
    getMetric,
    valueToColor,
    esc,
    fmtSigned,
  } = opts;

  const state = {
    active: false,
    baseDataset: null,
    denseDataset: null,
    useDense: false,
    space: null,
    standardized: true,
    decorrelate: true,
    d1: 0,
    d2: 1,
    d4: 2,
    d5: 3,
    yMode: "ply", // "ply" | "best3d"
    bestD3Info: null,
    navActive: false,
    navPinned: false,
    navV4: 0,
    navV5: 0,
    navSigma: 0.48,
    navHardSlice: false,
    colorMode: "metric", // "metric" | "outcome" | "game"
    focusedGameId: null,
    traceStep: 0,
    tracePlaying: false,
    traceTimer: null,
    selectedIdx: null,
    hoverIdx: null,
    showWorstPlanes: false,
    cam3d: { yaw: 0.68, pitch: 0.42, zoom: 1.0, panX: 0, panY: 0 },
    dragging3d: false,
    drag3dButton: 0,
    drag3dMoved: false,
    drag3dStart: { x: 0, y: 0 },
    lastScreen3d: [],
    rafId: null,
    posToGameIdx: new Int32Array(0),
    planeStats12: null,
    planeStats45: null,
    spaceCache: new Map(),
    pendingDims: null,
    loadingSeq: 0,
    loadingHideTimer: null,
  };

  function showLoading(label = "Updating graph…") {
    if (state.loadingHideTimer !== null) {
      clearTimeout(state.loadingHideTimer);
      state.loadingHideTimer = null;
    }
    if (els.loadingText) els.loadingText.textContent = label;
    els.loadingOverlay?.classList.remove("hidden");
  }

  function hideLoading(seq) {
    if (seq !== state.loadingSeq) return;
    els.loadingOverlay?.classList.add("hidden");
  }

  function runWithLoading(label, work, minVisibleMs = 180) {
    const seq = ++state.loadingSeq;
    if (!state.active) {
      work();
      return;
    }
    showLoading(label);
    const startedAt = performance.now();
    requestAnimationFrame(() => {
      requestAnimationFrame(() => {
        if (seq !== state.loadingSeq) return;
        try {
          work();
        } finally {
          if (seq === state.loadingSeq) {
            const remaining = Math.max(0, minVisibleMs - (performance.now() - startedAt));
            if (remaining > 0) {
              state.loadingHideTimer = setTimeout(() => {
                state.loadingHideTimer = null;
                hideLoading(seq);
              }, remaining);
            } else {
              hideLoading(seq);
            }
          }
        }
      });
    });
  }

  function getActiveDataset() {
    return state.useDense && state.denseDataset ? state.denseDataset : state.baseDataset;
  }

  function recomputeSpace(keepUserDims = false) {
    const ds = getActiveDataset();
    if (!ds) {
      state.space = null;
      renderSidebars();
      scheduleRedraw();
      return;
    }

    const cacheKey = `${ds.isDense ? "dense" : "base"}|${ds.summary?.username || ""}|${
      ds.summary?.platform || ""
    }|${ds.positions.length}|${state.standardized ? 1 : 0}|${state.decorrelate ? 1 : 0}`;

    let sp = state.spaceCache.get(cacheKey);
    if (!sp) {
      sp = analyzeTrajectorySpace(ds, {
        standardized: state.standardized,
        decorrelate: state.decorrelate,
      });
      state.spaceCache.set(cacheKey, sp);
    }
    state.space = sp;

    if (!sp.hasTrajectories) {
      state.posToGameIdx = new Int32Array(0);
      renderSidebars();
      scheduleRedraw();
      return;
    }

    // Build fast posIdx -> gameIdx lookup
    const p2g = new Int32Array(sp.n);
    p2g.fill(-1);
    for (const g of sp.games) {
      for (const idx of g.indices) p2g[idx] = g.gameIdx;
    }
    state.posToGameIdx = p2g;

    if (state.pendingDims) {
      const [pd1, pd2, pd4, pd5] = state.pendingDims;
      state.pendingDims = null;
      if (isValidDim(pd1) && isValidDim(pd2)) {
        state.d1 = pd1;
        state.d2 = pd2;
      } else {
        state.d1 = sp.bestD1;
        state.d2 = sp.bestD2;
      }
      if (isValidDim(pd4) && isValidDim(pd5)) {
        state.d4 = pd4;
        state.d5 = pd5;
      } else {
        state.d4 = sp.bestD4;
        state.d5 = sp.bestD5;
      }
    } else if (
      !keepUserDims ||
      !isValidDim(state.d1) ||
      !isValidDim(state.d2) ||
      !isValidDim(state.d4) ||
      !isValidDim(state.d5)
    ) {
      state.d1 = sp.bestD1;
      state.d2 = sp.bestD2;
      state.d4 = sp.bestD4;
      state.d5 = sp.bestD5;
    }

    state.navPinned = false;
    state.navActive = false;
    state.navV4 = 0;
    state.navV5 = 0;

    updatePairStats();
    populateDimSelects();
    renderSidebars();
    scheduleRedraw();
  }

  function isValidDim(d) {
    return (
      state.space &&
      Number.isInteger(d) &&
      d >= 0 &&
      d < state.space.dim &&
      state.space.dimMeta[d]?.active
    );
  }

  function updatePairStats() {
    if (!state.space || !state.space.hasTrajectories) {
      state.planeStats12 = null;
      state.planeStats45 = null;
      state.bestD3Info = null;
      return;
    }
    state.planeStats12 = computePairStats(state.space, state.d1, state.d2);
    state.planeStats45 = computePairStats(state.space, state.d4, state.d5);
    state.bestD3Info = findBestThirdDim(state.space, state.d1, state.d2);
  }

  function formatDimOption(d) {
    const meta = state.space?.dimMeta?.[d];
    const hint = meta?.hint && meta.hint !== "Latent motif" ? ` · ${meta.hint}` : "";
    return `#${d}${hint}`;
  }

  function populateDimSelects() {
    const sp = state.space;
    const selects = [els.d1Select, els.d2Select, els.d4Select, els.d5Select];
    if (!sp || !sp.hasTrajectories) {
      for (const sel of selects) {
        if (sel) sel.innerHTML = `<option value="">—</option>`;
      }
      return;
    }

    const html = sp.activeDims
      .map((d) => `<option value="${d}">${esc(formatDimOption(d))}</option>`)
      .join("");

    for (const sel of selects) {
      if (sel) sel.innerHTML = html;
    }
    if (els.d1Select) els.d1Select.value = String(state.d1);
    if (els.d2Select) els.d2Select.value = String(state.d2);
    if (els.d4Select) els.d4Select.value = String(state.d4);
    if (els.d5Select) els.d5Select.value = String(state.d5);
  }

  function syncDenseControls() {
    const hasDense = Boolean(state.denseDataset);
    const hasBase = Boolean(state.baseDataset);
    const denseStride = state.denseDataset?.summary?.stride_plies ?? 2;
    if (els.denseBtn) {
      els.denseBtn.classList.toggle("hidden", !hasBase);
      if (!hasDense) {
        els.denseBtn.textContent = "Load Full Games";
      } else if (denseStride > 1) {
        els.denseBtn.textContent = "Upgrade to Ply-by-Ply";
      } else {
        els.denseBtn.textContent = "Re-extract Full Games";
      }
    }
    if (els.denseToggleLabel) {
      els.denseToggleLabel.classList.toggle("hidden", !hasDense);
    }
    if (els.denseToggle) {
      els.denseToggle.checked = Boolean(state.useDense && hasDense);
    }
  }

  function getFocusedGame() {
    if (!state.focusedGameId || !state.space?.hasTrajectories) return null;
    return state.space.games.find((g) => g.gameId === state.focusedGameId) || null;
  }

  function stopTracePlayback() {
    if (state.traceTimer !== null) {
      clearInterval(state.traceTimer);
      state.traceTimer = null;
    }
    state.tracePlaying = false;
    if (els.tracePlayBtn) els.tracePlayBtn.textContent = "▶ Play";
  }

  function updateTraceBar() {
    if (!els.traceBar) return;
    const game = getFocusedGame();
    if (!game || !game.indices.length) {
      stopTracePlayback();
      els.traceBar.classList.add("hidden");
      return;
    }
    const ds = getActiveDataset();
    const maxStep = game.indices.length - 1;
    const step = Math.max(0, Math.min(maxStep, state.traceStep));
    state.traceStep = step;
    const posIdx = game.indices[step];
    const pos = ds?.positions?.[posIdx];

    els.traceBar.classList.remove("hidden");
    if (els.traceSlider) {
      els.traceSlider.max = String(maxStep);
      els.traceSlider.value = String(step);
    }
    if (els.traceLabel) {
      const mv = pos?.move_number ?? "?";
      const san = pos?.played_move_san ? ` ${pos.played_move_san}` : "";
      const side = pos?.turn === "black" ? "..." : ".";
      els.traceLabel.textContent = `M${mv}${side}${san} · ${step + 1}/${game.indices.length}`;
    }
    if (els.tracePlayBtn) {
      els.tracePlayBtn.textContent = state.tracePlaying ? "❚❚ Pause" : "▶ Play";
    }
    if (els.traceFirstBtn) els.traceFirstBtn.disabled = step <= 0;
    if (els.tracePrevBtn) els.tracePrevBtn.disabled = step <= 0;
    if (els.traceNextBtn) els.traceNextBtn.disabled = step >= maxStep;
    if (els.traceLastBtn) els.traceLastBtn.disabled = step >= maxStep;
  }

  function setTraceStep(step, syncInspector = true) {
    const game = getFocusedGame();
    if (!game || !game.indices.length) return;
    const clamped = Math.max(0, Math.min(game.indices.length - 1, step));
    state.traceStep = clamped;
    const posIdx = game.indices[clamped];
    state.selectedIdx = posIdx;
    updateTraceBar();
    if (syncInspector) {
      onSelectPosition?.(posIdx, getActiveDataset());
    }
    scheduleRedraw();
  }

  function toggleTracePlayback() {
    const game = getFocusedGame();
    if (!game || game.indices.length < 2) return;
    if (state.tracePlaying) {
      stopTracePlayback();
      return;
    }
    if (state.traceStep >= game.indices.length - 1) {
      setTraceStep(0, true);
    }
    state.tracePlaying = true;
    updateTraceBar();
    state.traceTimer = setInterval(() => {
      const g = getFocusedGame();
      if (!g || !state.active) {
        stopTracePlayback();
        return;
      }
      if (state.traceStep >= g.indices.length - 1) {
        stopTracePlayback();
        return;
      }
      setTraceStep(state.traceStep + 1, true);
    }, 360);
  }

  function focusGame(gameId, initialStep = 0) {
    stopTracePlayback();
    state.focusedGameId = gameId;
    const game = getFocusedGame();
    if (game && game.indices.length > 0) {
      const clamped = Math.max(0, Math.min(game.indices.length - 1, initialStep));
      state.traceStep = clamped;
      state.selectedIdx = game.indices[clamped];
      onSelectPosition?.(state.selectedIdx, getActiveDataset());
    }
    updateTraceBar();
    renderGamesList();
    scheduleRedraw();
  }

  function scheduleRedraw() {
    if (!state.active) return;
    if (state.rafId !== null) return;
    state.rafId = requestAnimationFrame(() => {
      state.rafId = null;
      redrawNow();
    });
  }

  function sizeCanvas(canvas) {
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return null;
    const dpr = window.devicePixelRatio || 1;
    const tw = Math.round(rect.width * dpr);
    const th = Math.round(rect.height * dpr);
    if (canvas.width !== tw || canvas.height !== th) {
      canvas.width = tw;
      canvas.height = th;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);
    return { ctx, w: rect.width, h: rect.height };
  }

  function project3D(x, y, z, w, h) {
    const { yaw, pitch, zoom, panX, panY } = state.cam3d;
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);

    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;

    const camDist = 3.4;
    const persp = camDist / Math.max(0.35, camDist - z2);
    const baseScale = Math.min(w, h) * 0.36 * zoom * persp;
    return {
      sx: w / 2 + panX + x1 * baseScale,
      sy: h / 2 + panY - y2 * baseScale,
      depth: z2,
      persp,
    };
  }

  function colorForPosition(pos, gIdx) {
    if (state.colorMode === "outcome") return outcomeColor(pos.actual_score ?? 0.5);
    if (state.colorMode === "game") return gameColor(gIdx);
    const metric = getMetric ? getMetric() : "wdl_drop_3";
    const isExpected = metric === "expected_before";
    return valueToColor(pos[metric] ?? 0, isExpected);
  }

  function updateAxisBadge() {
    if (!els.axisBadge) return;
    const sp = state.space;
    if (!sp || !sp.hasTrajectories) {
      els.axisBadge.textContent = "Need ≥ 1 game with 2+ positions";
      return;
    }
    const p12 = state.planeStats12;
    const rankStr = p12?.rank ? `rank #${p12.rank}/${sp.totalPairsEvaluated}` : "";
    const lenStr = p12 ? `L=${p12.totalLength2d.toFixed(1)}` : "";
    const curveStr = state.useDense && state.denseDataset ? "Full-game curves · " : "";
    const scaleStr = state.standardized ? "z-score" : "raw";
    const yStr =
      state.yMode === "best3d" && state.bestD3Info
        ? `Y: <strong>#${state.bestD3Info.d3}</strong> (3D L=${state.bestD3Info.totalLength3d.toFixed(1)})`
        : `Y: <strong>Move Ply</strong>`;
    const lensStr = state.navActive
      ? ` · 4D/5D lens ${state.navPinned ? "PIN" : "LIVE"} (σ=${state.navSigma.toFixed(2)})`
      : ` · 4D/5D: <strong>#${state.d4} × #${state.d5}</strong>`;
    els.axisBadge.innerHTML =
      `${esc(curveStr)}Plane: <strong>#${state.d1} × #${state.d2}</strong> (${esc(lenStr)}, ${esc(rankStr)}, ${scaleStr}) · ` +
      `${yStr}${lensStr}`;
    const formatHintTitle = (axisLabel, d) => {
      const m = sp.dimMeta?.[d];
      if (!m) return `${axisLabel} #${d}`;
      const rStr =
        m.hint !== "Latent motif" && m.hintCorr
          ? ` (r=${fmtSigned(m.hintCorr, 2)})`
          : "";
      return `${axisLabel} #${d}: ${m.hint}${rStr}`;
    };
    const titleParts = [
      formatHintTitle("X", state.d1),
      formatHintTitle("Z", state.d2),
    ];
    if (state.yMode === "best3d" && state.bestD3Info) {
      titleParts.push(formatHintTitle("Y", state.bestD3Info.d3));
    }
    titleParts.push(formatHintTitle("4D", state.d4));
    titleParts.push(formatHintTitle("5D", state.d5));
    els.axisBadge.title = titleParts.join(" · ");
  }

  function updateNavBadge() {
    if (!els.navBadge) return;
    if (!state.space?.hasTrajectories) {
      els.navBadge.textContent = "No data";
      els.navBadge.className = "traj-nav-badge";
      return;
    }
    if (state.navPinned) {
      els.navBadge.textContent = `Pinned · σ=${state.navSigma.toFixed(2)}`;
      els.navBadge.className = "traj-nav-badge pinned";
    } else if (state.navActive) {
      els.navBadge.textContent = `Live · σ=${state.navSigma.toFixed(2)}`;
      els.navBadge.className = "traj-nav-badge live";
    } else {
      els.navBadge.textContent = `Hover · σ=${state.navSigma.toFixed(2)}`;
      els.navBadge.className = "traj-nav-badge";
    }
    if (els.navResetBtn) {
      els.navResetBtn.disabled = !state.navActive && !state.navPinned;
    }
  }

  function computeSliceWeights(sp) {
    const n = sp.n;
    const weights = new Float32Array(n);
    if (!state.navActive) {
      weights.fill(1);
      return weights;
    }
    const { coordsMatrix, dim } = sp;
    const scale4 = quantileAbs(coordsMatrix, n, dim, state.d4, 0.98);
    const scale5 = quantileAbs(coordsMatrix, n, dim, state.d5, 0.98);
    const invSigma = 1 / Math.max(0.05, state.navSigma);
    for (let i = 0; i < n; i++) {
      const off = i * dim;
      const n4 = Math.max(-1.35, Math.min(1.35, coordsMatrix[off + state.d4] / scale4));
      const n5 = Math.max(-1.35, Math.min(1.35, coordsMatrix[off + state.d5] / scale5));
      const dist = Math.hypot(n4 - state.navV4, n5 - state.navV5);
      if (state.navHardSlice) {
        weights[i] = dist <= state.navSigma ? 1 : 0;
      } else {
        const z = dist * invSigma;
        weights[i] = Math.exp(-0.5 * z * z);
      }
    }
    return weights;
  }

  function draw3D() {
    const sized = sizeCanvas(els.canvas3d);
    if (!sized) return;
    const { ctx, w, h } = sized;
    const sp = state.space;
    const ds = getActiveDataset();

    if (!sp || !sp.hasTrajectories || !ds) {
      ctx.fillStyle = "rgba(139, 155, 180, 0.7)";
      ctx.font = "13px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Not enough multi-position games to build 3D trajectories.", w / 2, h / 2);
      ctx.textAlign = "left";
      state.lastScreen3d = [];
      return;
    }

    const { coordsMatrix, dim, n, segFrom, segTo, segGameIdx, segCount, minMove, maxMove } = sp;
    const moveSpan = Math.max(1e-5, maxMove - minMove);
    const scaleX = quantileAbs(coordsMatrix, n, dim, state.d1, 0.98);
    const scaleZ = quantileAbs(coordsMatrix, n, dim, state.d2, 0.98);
    const useBest3d = state.yMode === "best3d" && state.bestD3Info !== null;
    const d3 = useBest3d ? state.bestD3Info.d3 : -1;
    const scaleY = useBest3d ? quantileAbs(coordsMatrix, n, dim, d3, 0.98) : 1;
    const yBottom = -0.85;
    const yTop = 0.85;

    const to3D = (i) => {
      const off = i * dim;
      const x = Math.max(-1.35, Math.min(1.35, coordsMatrix[off + state.d1] / scaleX));
      const z = Math.max(-1.35, Math.min(1.35, coordsMatrix[off + state.d2] / scaleZ));
      let y;
      if (useBest3d) {
        y = Math.max(-1.35, Math.min(1.35, coordsMatrix[off + d3] / scaleY)) * (yTop / 1.15);
      } else {
        const mv = ds.positions[i].move_number ?? Math.floor((ds.positions[i].ply ?? 0) / 2) + 1;
        y = yBottom + ((mv - minMove) / moveSpan) * (yTop - yBottom);
      }
      return [x, y, z];
    };

    // Floor grid at Y = yBottom
    ctx.strokeStyle = "rgba(139, 155, 180, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let g = -1; g <= 1.001; g += 0.5) {
      const a = project3D(g, yBottom, -1, w, h);
      const b = project3D(g, yBottom, 1, w, h);
      ctx.moveTo(a.sx, a.sy);
      ctx.lineTo(b.sx, b.sy);
      const c = project3D(-1, yBottom, g, w, h);
      const d = project3D(1, yBottom, g, w, h);
      ctx.moveTo(c.sx, c.sy);
      ctx.lineTo(d.sx, d.sy);
    }
    ctx.stroke();

    // Horizontal reference rings & vertical axis spine
    ctx.font = "10px sans-serif";
    if (useBest3d) {
      const levels = [
        { val: -1, label: `-${scaleY.toFixed(1)}` },
        { val: 0, label: "0" },
        { val: 1, label: `+${scaleY.toFixed(1)}` },
      ];
      for (const lv of levels) {
        const y = lv.val * (yTop / 1.15);
        ctx.strokeStyle = lv.val === 0 ? "rgba(244, 162, 97, 0.18)" : "rgba(79, 140, 255, 0.08)";
        ctx.beginPath();
        const p0 = project3D(-1, y, -1, w, h);
        const p1 = project3D(1, y, -1, w, h);
        const p2 = project3D(1, y, 1, w, h);
        const p3 = project3D(-1, y, 1, w, h);
        ctx.moveTo(p0.sx, p0.sy);
        ctx.lineTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
        ctx.lineTo(p3.sx, p3.sy);
        ctx.closePath();
        ctx.stroke();

        const lblPt = project3D(-1.04, y, -1.04, w, h);
        ctx.fillStyle = "rgba(139, 155, 180, 0.72)";
        ctx.fillText(lv.label, lblPt.sx - 24, lblPt.sy + 3);
      }
    } else {
      const mvStep = chooseMoveStep(maxMove - minMove);
      const firstTick = Math.ceil(minMove / mvStep) * mvStep;
      if (firstTick > minMove) {
        const floorLblPt = project3D(-1.04, yBottom, -1.04, w, h);
        ctx.fillStyle = "rgba(139, 155, 180, 0.72)";
        ctx.fillText(`M${minMove}`, floorLblPt.sx - 20, floorLblPt.sy + 3);
      }
      for (let mv = firstTick; mv <= maxMove; mv += mvStep) {
        const y = yBottom + ((mv - minMove) / moveSpan) * (yTop - yBottom);
        ctx.strokeStyle = "rgba(79, 140, 255, 0.08)";
        ctx.beginPath();
        const p0 = project3D(-1, y, -1, w, h);
        const p1 = project3D(1, y, -1, w, h);
        const p2 = project3D(1, y, 1, w, h);
        const p3 = project3D(-1, y, 1, w, h);
        ctx.moveTo(p0.sx, p0.sy);
        ctx.lineTo(p1.sx, p1.sy);
        ctx.lineTo(p2.sx, p2.sy);
        ctx.lineTo(p3.sx, p3.sy);
        ctx.closePath();
        ctx.stroke();

        const lblPt = project3D(-1.04, y, -1.04, w, h);
        ctx.fillStyle = "rgba(139, 155, 180, 0.72)";
        ctx.fillText(`M${mv}`, lblPt.sx - 20, lblPt.sy + 3);
      }
    }

    // Vertical spine (corner -1, -1)
    const spineBot = project3D(-1, yBottom, -1, w, h);
    const spineTop = project3D(-1, yTop + 0.08, -1, w, h);
    ctx.strokeStyle = useBest3d ? "rgba(244, 162, 97, 0.55)" : "rgba(148, 163, 184, 0.45)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(spineBot.sx, spineBot.sy);
    ctx.lineTo(spineTop.sx, spineTop.sy);
    ctx.stroke();
    ctx.fillStyle = useBest3d ? "#fdba74" : "rgba(230, 236, 245, 0.85)";
    ctx.fillText(useBest3d ? `Y: Dim #${d3} ↑` : "Moves ↑", spineTop.sx - 18, spineTop.sy - 6);

    // X and Z floor axes
    const xA = project3D(-1.05, yBottom, 0, w, h);
    const xB = project3D(1.12, yBottom, 0, w, h);
    ctx.strokeStyle = "rgba(79, 140, 255, 0.48)";
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(xA.sx, xA.sy);
    ctx.lineTo(xB.sx, xB.sy);
    ctx.stroke();
    ctx.fillStyle = "#93c5fd";
    ctx.fillText(`X: Dim #${state.d1}`, xB.sx + 4, xB.sy + 3);

    const zA = project3D(0, yBottom, -1.05, w, h);
    const zB = project3D(0, yBottom, 1.12, w, h);
    ctx.strokeStyle = "rgba(46, 196, 182, 0.48)";
    ctx.beginPath();
    ctx.moveTo(zA.sx, zA.sy);
    ctx.lineTo(zB.sx, zB.sy);
    ctx.stroke();
    ctx.fillStyle = "#5eead4";
    ctx.fillText(`Z: Dim #${state.d2}`, zB.sx + 4, zB.sy + 3);

    // Project all nodes
    const sx = new Float32Array(n);
    const sy = new Float32Array(n);
    const depth = new Float32Array(n);
    const persp = new Float32Array(n);
    const screen = new Array(n);

    for (let i = 0; i < n; i++) {
      const [x, y, z] = to3D(i);
      const pr = project3D(x, y, z, w, h);
      sx[i] = pr.sx;
      sy[i] = pr.sy;
      depth[i] = pr.depth;
      persp[i] = pr.persp;
      screen[i] = { x: pr.sx, y: pr.sy, depth: pr.depth, visible: state.posToGameIdx[i] >= 0 };
    }
    state.lastScreen3d = screen;

    const activeGame = getFocusedGame();
    const activeGameIdx = activeGame ? activeGame.gameIdx : -1;
    const tracedNodeSet = new Set();
    if (activeGame) {
      const upto = Math.min(activeGame.indices.length - 1, state.traceStep);
      for (let k = 0; k <= upto; k++) tracedNodeSet.add(activeGame.indices[k]);
    }
    const selGameIdx =
      state.selectedIdx !== null && state.selectedIdx < n ? state.posToGameIdx[state.selectedIdx] : -1;
    const hovGameIdx =
      state.hoverIdx !== null && state.hoverIdx < n ? state.posToGameIdx[state.hoverIdx] : -1;
    const sliceWeights = computeSliceWeights(sp);

    // Depth-sort game segments back-to-front
    const segOrder = new Int32Array(segCount);
    const segDepth = new Float32Array(segCount);
    for (let s = 0; s < segCount; s++) {
      segOrder[s] = s;
      segDepth[s] = (depth[segFrom[s]] + depth[segTo[s]]) * 0.5;
    }
    segOrder.sort((a, b) => segDepth[a] - segDepth[b]);

    ctx.lineCap = "round";
    for (let idx = 0; idx < segCount; idx++) {
      const s = segOrder[idx];
      const u = segFrom[s];
      const v = segTo[s];
      const gIdx = segGameIdx[s];
      const isFocused = activeGameIdx >= 0 && gIdx === activeGameIdx;
      const isSelGame = selGameIdx >= 0 && gIdx === selGameIdx;
      const isHovGame = hovGameIdx >= 0 && gIdx === hovGameIdx;

      let alpha;
      let lw;
      let isRemaining = false;
      if (isFocused) {
        isRemaining = !tracedNodeSet.has(v);
        alpha = isRemaining ? 0.34 : 0.98;
        lw = isRemaining ? 1.8 : 3.4;
      } else if (isSelGame) {
        alpha = 0.96;
        lw = 2.8;
      } else if (isHovGame) {
        alpha = 0.9;
        lw = 2.4;
      } else if (activeGameIdx >= 0) {
        alpha = 0.05;
        lw = 0.85;
      } else {
        alpha = state.useDense ? 0.42 : 0.52;
        lw = state.useDense ? 1.35 : 1.5;
      }

      if (state.navActive && !isSelGame && !isHovGame) {
        const segW = Math.min(sliceWeights[u], sliceWeights[v]);
        const minAlpha = state.navHardSlice ? 0.025 : 0.04;
        alpha = Math.max(minAlpha, alpha * segW);
        if (segW > 0.65 && !isFocused) lw += 0.5;
      }

      ctx.globalAlpha = alpha;
      ctx.setLineDash(isRemaining ? [5, 5] : []);
      ctx.strokeStyle = isFocused
        ? (isRemaining ? "#94a3b8" : colorForPosition(ds.positions[v], gIdx))
        : isSelGame
          ? "#ffffff"
          : colorForPosition(ds.positions[v], gIdx);
      ctx.lineWidth = lw;
      ctx.beginPath();
      ctx.moveTo(sx[u], sy[u]);
      ctx.lineTo(sx[v], sy[v]);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Draw nodes sorted back-to-front
    const nodeOrder = [];
    for (let i = 0; i < n; i++) {
      if (state.posToGameIdx[i] >= 0) nodeOrder.push(i);
    }
    nodeOrder.sort((a, b) => depth[a] - depth[b]);

    const focusStartIdx = activeGame && activeGame.indices.length > 0 ? activeGame.indices[0] : -1;
    const focusEndIdx =
      activeGame && activeGame.indices.length > 0
        ? activeGame.indices[activeGame.indices.length - 1]
        : -1;

    for (const i of nodeOrder) {
      const gIdx = state.posToGameIdx[i];
      const isSel = i === state.selectedIdx;
      const isHov = i === state.hoverIdx;
      const isFocused = activeGameIdx >= 0 && gIdx === activeGameIdx;
      const isSelGame = selGameIdx >= 0 && gIdx === selGameIdx;
      const isTraced = isFocused && tracedNodeSet.has(i);
      const isStart = i === focusStartIdx;
      const isEnd = i === focusEndIdx;

      let alpha;
      let rBase;
      if (isSel || isHov) {
        alpha = 1;
        rBase = isSel ? 7.0 : 5.6;
      } else if (isFocused) {
        alpha = isTraced ? 0.96 : 0.36;
        rBase = isStart || isEnd ? 4.8 : state.useDense ? (isTraced ? 3.2 : 2.1) : 4.0;
      } else if (isSelGame) {
        alpha = 0.95;
        rBase = state.useDense ? 2.6 : 4.0;
      } else if (activeGameIdx >= 0) {
        alpha = 0.06;
        rBase = 1.9;
      } else {
        alpha = state.useDense ? 0.55 : 0.82;
        rBase = state.useDense ? 2.1 : 3.2;
      }

      if (state.navActive && !isSel && !isHov && !isStart && !isEnd) {
        const nw = sliceWeights[i];
        const minAlpha = state.navHardSlice ? 0.03 : 0.05;
        alpha = Math.max(minAlpha, alpha * nw);
        rBase *= state.navHardSlice ? (nw > 0 ? 1.15 : 0.7) : (0.65 + 0.55 * nw);
      }

      const r = rBase * Math.max(0.65, Math.min(1.4, persp[i]));
      ctx.globalAlpha = alpha;
      ctx.fillStyle = colorForPosition(ds.positions[i], gIdx);
      ctx.beginPath();
      ctx.arc(sx[i], sy[i], r, 0, Math.PI * 2);
      ctx.fill();

      if (isSel || isHov) {
        ctx.globalAlpha = 1;
        ctx.strokeStyle = isSel ? "#ffffff" : "#60a5fa";
        ctx.lineWidth = isSel ? 2.5 : 1.8;
        ctx.stroke();
      } else if (isStart || isEnd) {
        ctx.globalAlpha = 0.95;
        ctx.strokeStyle = isStart ? "#2ec4b6" : "#f4a261";
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.fillStyle = isStart ? "#5eead4" : "#fdba74";
        ctx.font = "bold 10px sans-serif";
        ctx.fillText(isStart ? "START" : "END", sx[i] + r + 4, sy[i] + 3);
      }
    }
    ctx.globalAlpha = 1;
  }

  function getNavLayout(w, h) {
    const pad = 28;
    const plotSize = Math.max(40, Math.min(w - pad * 2, h - pad * 2));
    const left = (w - plotSize) / 2;
    const top = (h - plotSize) / 2;
    return { left, top, size: plotSize, cx: left + plotSize / 2, cy: top + plotSize / 2 };
  }

  function navNormToCanvas(nv, layout) {
    const range = 1.25;
    return {
      x: layout.cx + (nv.v4 / range) * (layout.size / 2),
      y: layout.cy - (nv.v5 / range) * (layout.size / 2),
    };
  }

  function navCanvasToNorm(clientX, clientY) {
    if (!els.navCanvas) return null;
    const rect = els.navCanvas.getBoundingClientRect();
    const layout = getNavLayout(rect.width, rect.height);
    const range = 1.25;
    const v4 = ((clientX - rect.left - layout.cx) / (layout.size / 2)) * range;
    const v5 = -((clientY - rect.top - layout.cy) / (layout.size / 2)) * range;
    return {
      v4: Math.max(-1.25, Math.min(1.25, v4)),
      v5: Math.max(-1.25, Math.min(1.25, v5)),
    };
  }

  function drawNavigator() {
    const sized = sizeCanvas(els.navCanvas);
    if (!sized) return;
    const { ctx, w, h } = sized;
    const sp = state.space;
    const ds = getActiveDataset();

    if (!sp || !sp.hasTrajectories || !ds) {
      ctx.fillStyle = "rgba(139, 155, 180, 0.7)";
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Need multi-position games", w / 2, h / 2);
      ctx.textAlign = "left";
      return;
    }

    const layout = getNavLayout(w, h);
    const { coordsMatrix, dim, n, segFrom, segTo, segGameIdx, segCount } = sp;
    const scale4 = quantileAbs(coordsMatrix, n, dim, state.d4, 0.98);
    const scale5 = quantileAbs(coordsMatrix, n, dim, state.d5, 0.98);

    // Subtle plot box and crosshair axes
    ctx.fillStyle = "rgba(15, 22, 34, 0.65)";
    ctx.fillRect(layout.left, layout.top, layout.size, layout.size);
    ctx.strokeStyle = "rgba(139, 155, 180, 0.16)";
    ctx.lineWidth = 1;
    ctx.strokeRect(layout.left, layout.top, layout.size, layout.size);

    ctx.beginPath();
    ctx.moveTo(layout.cx, layout.top);
    ctx.lineTo(layout.cx, layout.top + layout.size);
    ctx.moveTo(layout.left, layout.cy);
    ctx.lineTo(layout.left + layout.size, layout.cy);
    ctx.stroke();

    // Axis labels
    ctx.font = "10px sans-serif";
    ctx.fillStyle = "#fdba74";
    ctx.textAlign = "center";
    ctx.fillText(`4D: Dim #${state.d4}`, layout.cx, layout.top + layout.size + 15);
    ctx.save();
    ctx.translate(layout.left - 12, layout.cy);
    ctx.rotate(-Math.PI / 2);
    ctx.fillStyle = "#c4b5fd";
    ctx.fillText(`5D: Dim #${state.d5}`, 0, 0);
    ctx.restore();
    ctx.textAlign = "left";

    // Project points into navigator coords
    const px = new Float32Array(n);
    const py = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const off = i * dim;
      const n4 = Math.max(-1.25, Math.min(1.25, coordsMatrix[off + state.d4] / scale4));
      const n5 = Math.max(-1.25, Math.min(1.25, coordsMatrix[off + state.d5] / scale5));
      const pt = navNormToCanvas({ v4: n4, v5: n5 }, layout);
      px[i] = pt.x;
      py[i] = pt.y;
    }

    const sliceWeights = computeSliceWeights(sp);
    const activeGame = getFocusedGame();
    const activeGameIdx = activeGame ? activeGame.gameIdx : -1;

    // Faint game segments
    ctx.lineWidth = 0.9;
    for (let s = 0; s < segCount; s++) {
      const u = segFrom[s];
      const v = segTo[s];
      const gIdx = segGameIdx[s];
      const isFocused = activeGameIdx >= 0 && gIdx === activeGameIdx;
      const wSeg = state.navActive ? Math.min(sliceWeights[u], sliceWeights[v]) : 1;
      ctx.globalAlpha = isFocused ? 0.65 : state.navActive ? Math.max(0.03, 0.22 * wSeg) : 0.16;
      ctx.strokeStyle = colorForPosition(ds.positions[v], gIdx);
      ctx.beginPath();
      ctx.moveTo(px[u], py[u]);
      ctx.lineTo(px[v], py[v]);
      ctx.stroke();
    }

    // Nodes
    for (let i = 0; i < n; i++) {
      const gIdx = state.posToGameIdx[i];
      if (gIdx < 0) continue;
      const isSel = i === state.selectedIdx;
      const isHov = i === state.hoverIdx;
      const isFocused = activeGameIdx >= 0 && gIdx === activeGameIdx;
      const wNode = state.navActive ? sliceWeights[i] : 1;
      let alpha = isSel || isHov ? 1 : isFocused ? 0.92 : state.useDense ? 0.55 : 0.78;
      if (state.navActive && !isSel && !isHov) {
        alpha = Math.max(state.navHardSlice ? 0.08 : 0.12, alpha * wNode);
      }
      const r = isSel ? 4.8 : isHov ? 4.2 : state.useDense ? 1.8 : 2.5;
      ctx.globalAlpha = alpha;
      ctx.fillStyle = colorForPosition(ds.positions[i], gIdx);
      ctx.beginPath();
      ctx.arc(px[i], py[i], r, 0, Math.PI * 2);
      ctx.fill();
      if (isSel || isHov) {
        ctx.globalAlpha = 1;
        ctx.strokeStyle = isSel ? "#ffffff" : "#60a5fa";
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
    }
    ctx.globalAlpha = 1;

    // Active lens overlay
    if (state.navActive) {
      const center = navNormToCanvas({ v4: state.navV4, v5: state.navV5 }, layout);
      const rPx = (state.navSigma / 1.25) * (layout.size / 2);

      ctx.save();
      ctx.beginPath();
      ctx.rect(layout.left, layout.top, layout.size, layout.size);
      ctx.clip();

      if (!state.navHardSlice) {
        ctx.strokeStyle = state.navPinned ? "rgba(244, 162, 97, 0.35)" : "rgba(46, 196, 182, 0.32)";
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.arc(center.x, center.y, rPx * 2, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }

      ctx.strokeStyle = state.navPinned ? "#f4a261" : "#2ec4b6";
      ctx.lineWidth = 1.7;
      ctx.fillStyle = state.navPinned ? "rgba(244, 162, 97, 0.08)" : "rgba(46, 196, 182, 0.08)";
      ctx.beginPath();
      ctx.arc(center.x, center.y, rPx, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();

      // Crosshair at focus center
      ctx.beginPath();
      ctx.moveTo(center.x - 6, center.y);
      ctx.lineTo(center.x + 6, center.y);
      ctx.moveTo(center.x, center.y - 6);
      ctx.lineTo(center.x, center.y + 6);
      ctx.stroke();
      ctx.restore();
    }
  }

  function redrawNow() {
    if (!state.active) return;
    updateAxisBadge();
    updateNavBadge();
    draw3D();
    drawNavigator();
  }

  function renderSidebars() {
    renderPlanesList();
    renderGamesList();
  }

  function renderPlanesList() {
    const pane = els.planesPane;
    if (!pane) return;
    const sp = state.space;
    if (!sp || !sp.hasTrajectories) {
      pane.innerHTML = `<div class="empty-state">Need at least one game with 2+ positions to rank dimension planes.</div>`;
      return;
    }

    const list = state.showWorstPlanes ? sp.worstPlanes : sp.topPlanes;
    pane.innerHTML = `
      <div class="plane-summary">
        <div class="plane-summary-row">
          <span><strong>${sp.totalPairsEvaluated.toLocaleString()}</strong> pairs scored (${sp.computeMs} ms)</span>
          <label class="ctrl-check"><input id="trajShowWorstCb" type="checkbox" ${state.showWorstPlanes ? "checked" : ""}/> Worst</label>
        </div>
        <div class="card-meta">
          Min L: <strong>${sp.minLength2d.toFixed(1)}</strong> · Median: ${sp.medianLength2d.toFixed(1)} · Max: ${sp.maxLength2d.toFixed(1)}
        </div>
      </div>
    `;
    const worstCb = pane.querySelector("#trajShowWorstCb");
    worstCb?.addEventListener("change", () => {
      state.showWorstPlanes = worstCb.checked;
      renderPlanesList();
    });

    for (const pl of list) {
      const isPlane =
        (state.d1 === pl.d1 && state.d2 === pl.d2) || (state.d1 === pl.d2 && state.d2 === pl.d1);
      const isNav =
        (state.d4 === pl.d1 && state.d5 === pl.d2) || (state.d4 === pl.d2 && state.d5 === pl.d1);

      const card = document.createElement("div");
      card.className = "plane-card" + (isPlane ? " active" : isNav ? " active-45" : "");
      const h1Title =
        pl.hint1 !== "Latent motif" && pl.hint1Corr
          ? `Dim #${pl.d1}: ${pl.hint1} (r=${fmtSigned(pl.hint1Corr, 2)})`
          : `Dim #${pl.d1}: ${pl.hint1}`;
      const h2Title =
        pl.hint2 !== "Latent motif" && pl.hint2Corr
          ? `Dim #${pl.d2}: ${pl.hint2} (r=${fmtSigned(pl.hint2Corr, 2)})`
          : `Dim #${pl.d2}: ${pl.hint2}`;
      card.innerHTML = `
        <div class="card-top">
          <span class="card-title">#${pl.rank} · Dim ${pl.d1} × Dim ${pl.d2}</span>
          <span class="badge ${state.showWorstPlanes ? "badge-weak" : "badge-strong"}">L ${pl.totalLength2d.toFixed(1)}</span>
        </div>
        <div class="card-meta">${pl.avgStep2d.toFixed(3)} / seg · 3D L ${pl.totalLength3d.toFixed(1)}</div>
        <div class="card-meta" title="${esc(`${h1Title} · ${h2Title}`)}">${esc(pl.hint1)} · ${esc(pl.hint2)}</div>
        <div class="plane-actions">
          <button class="btn btn-sm set-plane-btn${isPlane ? " active" : ""}">Set (X,Z)</button>
          <button class="btn btn-sm set-nav-btn${isNav ? " active" : ""}">Set (4D,5D)</button>
        </div>
      `;
      card.querySelector(".set-plane-btn")?.addEventListener("click", () => {
        state.d1 = pl.d1;
        state.d2 = pl.d2;
        syncAfterDimChange();
      });
      card.querySelector(".set-nav-btn")?.addEventListener("click", () => {
        state.d4 = pl.d1;
        state.d5 = pl.d2;
        syncAfterDimChange("Updating 4D/5D navigator…");
      });
      pane.appendChild(card);
    }
  }

  function renderGamesList() {
    const pane = els.gamesPane;
    if (!pane) return;
    const sp = state.space;
    if (!sp || !sp.hasTrajectories) {
      pane.innerHTML = `<div class="empty-state">No multi-position games available.</div>`;
      return;
    }

    pane.innerHTML = "";
    const statusBox = document.createElement("div");
    statusBox.className = "traj-games-status";
    const isDense = Boolean(state.useDense && state.denseDataset);
    const stride = state.denseDataset?.summary?.stride_plies ?? 2;
    if (isDense) {
      statusBox.innerHTML = `
        <div><strong>Full-game curves</strong> (${stride === 1 ? "every ply" : `every ${stride} plies`}) · ${sp.games.length} games</div>
        ${stride > 1 ? `<button class="btn btn-sm upgrade-dense-btn">Upgrade to Ply-by-Ply</button>` : ""}
      `;
    } else {
      statusBox.innerHTML = `
        <div><strong>Sparse middlegame snapshots</strong> (up to 6 moves/game). Load full games to trace from move 1 to end.</div>
        <button class="btn btn-sm btn-primary load-dense-btn">${state.denseDataset ? "Switch to Full Games" : "Load Full Games"}</button>
      `;
    }
    statusBox.querySelector(".load-dense-btn")?.addEventListener("click", () => {
      if (state.denseDataset) {
        state.useDense = true;
        syncDenseControls();
        stopTracePlayback();
        state.focusedGameId = null;
        state.selectedIdx = null;
        recomputeSpace(false);
      } else {
        onRequestDenseExtract?.();
      }
    });
    statusBox.querySelector(".upgrade-dense-btn")?.addEventListener("click", () => {
      onRequestDenseExtract?.();
    });
    pane.appendChild(statusBox);

    if (state.focusedGameId !== null) {
      const clearBtn = document.createElement("button");
      clearBtn.className = "btn btn-sm";
      clearBtn.textContent = "Show All Games";
      clearBtn.addEventListener("click", () => {
        focusGame(null);
      });
      pane.appendChild(clearBtn);
    }

    const sortedGames = sp.games.slice().sort((a, b) => b.indices.length - a.indices.length || b.plySpan - a.plySpan);
    for (const g of sortedGames) {
      const isFocused = state.focusedGameId === g.gameId;
      const resLabel = g.actualScore >= 0.99 ? "Win" : g.actualScore <= 0.01 ? "Loss" : "Draw";
      const badgeCls =
        g.actualScore >= 0.99 ? "badge-strong" : g.actualScore <= 0.01 ? "badge-weak" : "badge-neutral";
      const card = document.createElement("div");
      card.className = "game-card" + (isFocused ? " active" : "");
      card.innerHTML = `
        <div class="card-top">
          <span class="card-title" title="${esc(g.openingName)}">${esc(g.openingName)}</span>
          <span class="badge ${badgeCls}">${resLabel}</span>
        </div>
        <div class="card-meta">M${g.minMove}–M${g.maxMove} · ${g.indices.length} pts · ${g.playerColor} · avg 3m ${fmtSigned(g.avgMetric)}</div>
      `;
      card.addEventListener("click", () => {
        if (state.focusedGameId === g.gameId) {
          focusGame(null);
        } else {
          focusGame(g.gameId, 0);
        }
      });
      pane.appendChild(card);
    }
  }

  function getDims() {
    return [state.d1, state.d2, state.d4, state.d5];
  }

  function syncAfterDimChange(label = "Updating graph…") {
    if (els.d1Select) els.d1Select.value = String(state.d1);
    if (els.d2Select) els.d2Select.value = String(state.d2);
    if (els.d4Select) els.d4Select.value = String(state.d4);
    if (els.d5Select) els.d5Select.value = String(state.d5);
    runWithLoading(label, () => {
      updatePairStats();
      renderPlanesList();
      onParamsChange?.(getDims());
      redrawNow();
    });
  }

  function findPoint3DAt(clientX, clientY) {
    if (!state.lastScreen3d.length || !els.canvas3d) return null;
    const rect = els.canvas3d.getBoundingClientRect();
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    let best = null;
    let bestScore = Infinity;
    const maxR2 = 12 * 12;
    for (let i = 0; i < state.lastScreen3d.length; i++) {
      const sc = state.lastScreen3d[i];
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

  // Event bindings: 3D canvas
  els.canvas3d?.addEventListener("contextmenu", (e) => e.preventDefault());
  els.canvas3d?.addEventListener("mousedown", (e) => {
    state.dragging3d = true;
    state.drag3dButton = e.button;
    state.drag3dMoved = false;
    state.drag3dStart = { x: e.clientX, y: e.clientY };
  });

  window.addEventListener("mousemove", (e) => {
    if (!state.active) return;
    if (state.dragging3d) {
      const dx = e.clientX - state.drag3dStart.x;
      const dy = e.clientY - state.drag3dStart.y;
      if (Math.hypot(dx, dy) > 3) state.drag3dMoved = true;
      if (state.drag3dButton === 2 || e.altKey) {
        state.cam3d.panX += dx;
        state.cam3d.panY += dy;
      } else {
        state.cam3d.yaw += dx * 0.008;
        state.cam3d.pitch = Math.max(-1.45, Math.min(1.45, state.cam3d.pitch + dy * 0.008));
      }
      state.drag3dStart = { x: e.clientX, y: e.clientY };
      scheduleRedraw();
      return;
    }

    if (e.target === els.canvas3d && state.space?.hasTrajectories) {
      const hit = findPoint3DAt(e.clientX, e.clientY);
      if (hit !== state.hoverIdx) {
        state.hoverIdx = hit;
        scheduleRedraw();
      }
      if (hit !== null && els.tooltip) {
        const ds = getActiveDataset();
        const p = ds.positions[hit];
        const rect = els.canvas3d.getBoundingClientRect();
        els.tooltip.style.left = `${Math.min(rect.width - 230, e.clientX - rect.left + 12)}px`;
        els.tooltip.style.top = `${Math.min(rect.height - 95, e.clientY - rect.top + 12)}px`;
        const resStr = p.actual_score >= 0.99 ? "Win" : p.actual_score <= 0.01 ? "Loss" : "Draw";
        const cm = state.space.coordsMatrix;
        const off = hit * state.space.dim;
        const d3Line =
          state.yMode === "best3d" && state.bestD3Info
            ? ` · #${state.bestD3Info.d3} (Y): ${fmtSigned(cm[off + state.bestD3Info.d3])}`
            : "";
        els.tooltip.innerHTML = `
          <strong>${esc(p.opening_name || "Unknown")}</strong> (${resStr})<br/>
          Move ${p.move_number} (${p.player_color}) · Lc0 ${(p.expected_before * 100).toFixed(0)}% · 3m ${fmtSigned(p.wdl_drop_3)}<br/>
          #${state.d1}: ${fmtSigned(cm[off + state.d1])} · #${state.d2}: ${fmtSigned(cm[off + state.d2])}${d3Line}
        `;
        els.tooltip.classList.remove("hidden");
      } else if (els.tooltip) {
        els.tooltip.classList.add("hidden");
      }
    } else if (els.tooltip && e.target !== els.canvas3d) {
      els.tooltip.classList.add("hidden");
    }
  });

  window.addEventListener("mouseup", (e) => {
    if (!state.dragging3d) return;
    const wasDrag = state.drag3dMoved;
    state.dragging3d = false;
    if (!wasDrag && state.active && e.target === els.canvas3d && state.drag3dButton === 0) {
      const hit = findPoint3DAt(e.clientX, e.clientY);
      if (hit !== null) {
        const gIdx = state.posToGameIdx[hit];
        const game = gIdx >= 0 ? state.space?.games?.[gIdx] : null;
        if (game) {
          const stepIdx = game.indices.indexOf(hit);
          focusGame(game.gameId, stepIdx >= 0 ? stepIdx : 0);
        } else {
          state.selectedIdx = hit;
          onSelectPosition?.(hit, getActiveDataset());
          scheduleRedraw();
        }
      }
    }
  });

  els.canvas3d?.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
      state.cam3d.zoom = Math.max(0.35, Math.min(6.0, state.cam3d.zoom * factor));
      scheduleRedraw();
    },
    { passive: false }
  );

  // Event bindings: 4D / 5D Navigator canvas
  els.navCanvas?.addEventListener("mousemove", (e) => {
    if (!state.active || !state.space?.hasTrajectories || state.navPinned) return;
    const nv = navCanvasToNorm(e.clientX, e.clientY);
    if (!nv) return;
    state.navV4 = nv.v4;
    state.navV5 = nv.v5;
    state.navActive = true;
    scheduleRedraw();
  });

  els.navCanvas?.addEventListener("mouseleave", () => {
    if (state.navPinned) return;
    if (state.navActive) {
      state.navActive = false;
      scheduleRedraw();
    }
  });

  els.navCanvas?.addEventListener("click", (e) => {
    if (!state.active || !state.space?.hasTrajectories) return;
    if (state.navPinned) {
      state.navPinned = false;
      const nv = navCanvasToNorm(e.clientX, e.clientY);
      if (nv) {
        state.navV4 = nv.v4;
        state.navV5 = nv.v5;
        state.navActive = true;
      }
    } else {
      const nv = navCanvasToNorm(e.clientX, e.clientY);
      if (nv) {
        state.navV4 = nv.v4;
        state.navV5 = nv.v5;
      }
      state.navActive = true;
      state.navPinned = true;
    }
    scheduleRedraw();
  });

  els.navCanvas?.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    state.navPinned = false;
    state.navActive = false;
    scheduleRedraw();
  });

  els.navCanvas?.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const factor = e.deltaY < 0 ? 1 / 1.12 : 1.12;
      state.navSigma = Math.max(0.08, Math.min(2.0, state.navSigma * factor));
      scheduleRedraw();
    },
    { passive: false }
  );

  els.navResetBtn?.addEventListener("click", () => {
    state.navPinned = false;
    state.navActive = false;
    scheduleRedraw();
  });

  els.hardSliceToggle?.addEventListener("change", () => {
    state.navHardSlice = Boolean(els.hardSliceToggle.checked);
    scheduleRedraw();
  });

  // Dimension dropdowns & toolbar controls
  els.d1Select?.addEventListener("change", () => { state.d1 = Number(els.d1Select.value); syncAfterDimChange(); });
  els.d2Select?.addEventListener("change", () => { state.d2 = Number(els.d2Select.value); syncAfterDimChange(); });
  els.d4Select?.addEventListener("change", () => { state.d4 = Number(els.d4Select.value); syncAfterDimChange("Updating 4D/5D navigator…"); });
  els.d5Select?.addEventListener("change", () => { state.d5 = Number(els.d5Select.value); syncAfterDimChange("Updating 4D/5D navigator…"); });

  els.resetDimsBtn?.addEventListener("click", () => {
    if (!state.space?.hasTrajectories) return;
    state.d1 = state.space.bestD1;
    state.d2 = state.space.bestD2;
    state.d4 = state.space.bestD4;
    state.d5 = state.space.bestD5;
    state.navPinned = false;
    state.navActive = false;
    syncAfterDimChange();
  });

  els.colorModeSelect?.addEventListener("change", () => {
    state.colorMode = els.colorModeSelect.value;
    scheduleRedraw();
  });

  els.normSelect?.addEventListener("change", () => {
    state.standardized = els.normSelect.value !== "raw";
    runWithLoading("Updating scale…", () => {
      recomputeSpace(true);
    });
  });

  els.yAxisSelect?.addEventListener("change", () => {
    state.yMode = els.yAxisSelect.value === "best3d" ? "best3d" : "ply";
    runWithLoading("Updating Y axis…", () => {
      onParamsChange?.(getDims());
      redrawNow();
    });
  });

  els.denseBtn?.addEventListener("click", () => {
    onRequestDenseExtract?.();
  });

  els.denseToggle?.addEventListener("change", () => {
    stopTracePlayback();
    state.useDense = Boolean(els.denseToggle.checked && state.denseDataset);
    state.focusedGameId = null;
    state.traceStep = 0;
    state.selectedIdx = null;
    updateTraceBar();
    recomputeSpace(false);
  });

  // Game tracer controls
  els.traceFirstBtn?.addEventListener("click", () => { stopTracePlayback(); setTraceStep(0, true); });
  els.tracePrevBtn?.addEventListener("click", () => { stopTracePlayback(); setTraceStep(state.traceStep - 1, true); });
  els.tracePlayBtn?.addEventListener("click", () => toggleTracePlayback());
  els.traceNextBtn?.addEventListener("click", () => { stopTracePlayback(); setTraceStep(state.traceStep + 1, true); });
  els.traceLastBtn?.addEventListener("click", () => {
    stopTracePlayback();
    const g = getFocusedGame();
    if (g) setTraceStep(g.indices.length - 1, true);
  });
  els.traceSlider?.addEventListener("input", () => {
    stopTracePlayback();
    setTraceStep(Number(els.traceSlider.value), true);
  });
  els.traceCloseBtn?.addEventListener("click", () => focusGame(null));

  window.addEventListener("keydown", (e) => {
    if (!state.active) return;
    const tag = e.target?.tagName;
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (e.key === "Escape" && (state.navPinned || state.navActive)) {
      state.navPinned = false;
      state.navActive = false;
      scheduleRedraw();
      return;
    }
    if (!getFocusedGame()) return;
    if (e.key === "ArrowLeft") {
      e.preventDefault();
      stopTracePlayback();
      setTraceStep(state.traceStep - 1, true);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      stopTracePlayback();
      setTraceStep(state.traceStep + 1, true);
    } else if (e.key === " ") {
      e.preventDefault();
      toggleTracePlayback();
    }
  });

  return {
    setDataset(dataset, cachedDense = null) {
      stopTracePlayback();
      state.baseDataset = dataset;
      state.denseDataset = cachedDense;
      state.useDense = Boolean(cachedDense);
      state.focusedGameId = null;
      state.traceStep = 0;
      state.selectedIdx = null;
      state.hoverIdx = null;
      syncDenseControls();
      updateTraceBar();
      recomputeSpace(false);
    },
    hasDenseDataset() {
      return Boolean(state.denseDataset);
    },
    isUsingDense() {
      return Boolean(state.useDense && state.denseDataset);
    },
    setDenseDataset(denseDataset, autoEnable = true) {
      stopTracePlayback();
      state.denseDataset = denseDataset;
      if (autoEnable && denseDataset) {
        state.useDense = true;
      }
      state.focusedGameId = null;
      state.traceStep = 0;
      state.selectedIdx = null;
      syncDenseControls();
      updateTraceBar();
      recomputeSpace(false);
    },
    setDims(d1, d2, d4, d5) {
      if (state.space?.hasTrajectories) {
        if (isValidDim(d1)) state.d1 = d1;
        if (isValidDim(d2)) state.d2 = d2;
        if (isValidDim(d4)) state.d4 = d4;
        if (isValidDim(d5)) state.d5 = d5;
        syncAfterDimChange();
      } else {
        state.pendingDims = [d1, d2, d4, d5];
      }
    },
    getDims,
    getYMode() {
      return state.yMode;
    },
    setYMode(mode) {
      const next = mode === "best3d" ? "best3d" : "ply";
      state.yMode = next;
      if (els.yAxisSelect) els.yAxisSelect.value = next;
      scheduleRedraw();
    },
    fitCamera() {
      state.cam3d = { yaw: 0.68, pitch: 0.42, zoom: 1.0, panX: 0, panY: 0 };
      scheduleRedraw();
    },
    redraw() {
      scheduleRedraw();
    },
    setSelectedIdx(idx) {
      state.selectedIdx = idx;
      scheduleRedraw();
    },
    isActive() {
      return state.active;
    },
    setActive(bool) {
      state.active = Boolean(bool);
      if (state.active) {
        if (!state.space && state.baseDataset) recomputeSpace(false);
        updateTraceBar();
        requestAnimationFrame(() => redrawNow());
      } else {
        stopTracePlayback();
        state.loadingSeq++;
        if (state.loadingHideTimer !== null) {
          clearTimeout(state.loadingHideTimer);
          state.loadingHideTimer = null;
        }
        els.loadingOverlay?.classList.add("hidden");
        if (els.tooltip) els.tooltip.classList.add("hidden");
      }
    },
    getActiveDataset,
  };
}
