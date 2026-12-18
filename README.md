# GeoChessic SPA (GitHub Pages Edition)

A zero-backend, 100% client-side Single Page Application (SPA) port of GeoChessic that runs directly on GitHub Pages.

## Features
- **Preloaded Dataset**: Instant exploration of `DrNykterstein` (269 positions) with 2D Map, 3D Manifold, and 2.5D Weakness Terrain views, Weakness Hotspots, HDBSCAN Clusters, Position Scrubber, and Geodesic Path Walker.
- **Client-Side Lichess Sync & Deduplication**: Enter any Lichess username to stream rated games directly from the Lichess public API (CORS), replay middlegames with `chess.js`, encode 112-plane LCZero tensors, run neural inference in the browser using `onnxruntime-web` (**WebGPU** with automatic **WASM** fallback), build the spherical $k$-NN manifold + Isomap + UMAP + HDBSCAN + Hotspots in pure JavaScript, and persist gzip-compressed games + manifold datasets locally in **IndexedDB** with automatic game-ID deduplication across repeated syncs.
- **Compact WebGPU-Safe Model (`models/lc0-791556-spa.onnx`)**: Derived from LCZero `791556` (192×15 SE-ResNet, 3.1M steps), pruned to only `/output/wdl` and `/output/embedding` (192-D), with Mish `Softplus` decomposed into WebGPU-native ops and weights INT8-packed down to **13.1 MB**.

## Deploy to GitHub Pages
1. Push this repository to GitHub.
2. In your repository **Settings → Pages**:
   - **Source**: `Deploy from a branch`
   - **Branch**: `main` (or your default branch)
   - **Folder**: `/ (root)`
3. Open `https://<your-username>.github.io/<repo>/`.

## Local Preview
Serve the repository root over HTTP (required for ES modules, `fetch`, and Cache API):
```powershell
python -m http.server 8080
```
Then open `http://127.0.0.1:8080/`.
