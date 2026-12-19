# GeoChessic

A zero-backend, 100% client-side web application for GeoChessic that runs directly on GitHub Pages.

## Features
- **Preloaded Dataset**: Instant exploration of `DrNykterstein` (269 positions) with 2D Map, 3D Manifold, and 2.5D Weakness Terrain views, Auto-Titled Weakness Hotspots & HDBSCAN Clusters, Position Scrubber, and Geodesic Path Walker.
- **Neural Distance + Statistical Domain Tag Auto-Titling**: Distances, $k$-NN manifold geometry, UMAP/Isomap projections, and HDBSCAN clustering operate strictly on the pretrained LCZero 192-D trunk vector (catching subtle tactical/positional motifs automatically), while lightweight FEN domain tags and exact hypergeometric enrichment auto-title each cluster and hotspot (e.g., *"Opposite-side castling + open d-file"*).
- **Client-Side Lichess & Chess.com Sync & Deduplication**: Choose Lichess or Chess.com and enter any username to fetch rated games directly from the Lichess or Chess.com public APIs (CORS), replay middlegames with `chess.js`, encode 112-plane LCZero tensors, run neural inference in the browser using `onnxruntime-web` (**WebGPU** with automatic **WASM** fallback), build the spherical $k$-NN manifold + Isomap + UMAP + HDBSCAN + Hotspots in pure JavaScript, and persist gzip-compressed games + manifold datasets locally in **IndexedDB** with automatic game-ID deduplication across repeated syncs.
- **Compact WebGPU-Safe Model (`models/lc0-791556-spa.onnx`)**: Derived from LCZero `791556` (192×15 SE-ResNet, 3.1M steps), pruned to only `/output/wdl` and `/output/embedding` (192-D), with Mish `Softplus` decomposed into WebGPU-native ops and weights INT8-packed down to **13.1 MB**.

## Local Preview
Serve the repository root over HTTP (required for ES modules, `fetch`, and Cache API):
```powershell
python -m http.server 8080
```
Then open `http://127.0.0.1:8080/`.
