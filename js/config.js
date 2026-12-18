// Configuration constants and relative asset paths for GeoChessic.

export const MODEL_URL = "./models/lc0-791556-spa.onnx";
export const MODEL_META_URL = "./models/model_meta.json";
export const DATA_INDEX_URL = "./data/index.json";

// Middlegame extraction defaults (matched to geochessic/config.py)
export const MIN_PLY = 16;
export const MAX_PLY = 80;
export const MIN_NON_PAWN_MATERIAL = 22;
export const MIN_TOTAL_PIECES = 14;
export const SAMPLE_STRIDE_PLIES = 8;
export const MAX_SAMPLES_PER_GAME = 6;
export const LOOKAHEAD_PLIES = 6; // 3 full moves

// Decision boundary for hotspot filtering
export const DECIDED_LOW = 0.08;
export const DECIDED_HIGH = 0.92;

// Manifold & hotspot geometry defaults
export const KNN_K = 12;
export const HOTSPOT_NEIGHBORS_M = 20;
export const HOTSPOT_PRIOR_N = 5.0;
export const HOTSPOT_NMS_OVERLAP = 0.40;
export const HOTSPOT_TOP_K = 15;

export const METRICS = ["wdl_drop_3", "outcome_residual", "wdl_drop_1"];
