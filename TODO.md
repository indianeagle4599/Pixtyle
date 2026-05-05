# TODO — **pixtyle**

Working task list for **planning**, **ordering**, and **tracking**. Keep steps **Kaizen-sized**—defer anything beyond approved scope (**`AGENTS.md`**, **`docs/CONTEXT.md`**).

- **Next up:** trimmed ordered runway (**`[ ]`**/**`[x]`**); prune after ~1–2 commits when noisy.
- **Tasks:** grouped by area; indented subtasks; prune completed `[x]` items when stable.

Facts live in **`docs/CONTEXT.md`**.

---

## Next up

[ ] Check out Torch Canny vs cv2 Canny on a real cartoon clip; accept or retune thresholds
[ ] Evaluate temporal stability on `fishes.mp4`: centroid-EMA vs full label-map EMA
[ ] Tune `EnhancedClusterTransform` edge mask strength for sharper outlines without haloing
[ ] Add a lightweight benchmark pass (ms/frame + stability metric) for CPU vs GPU on one reference clip

---

## Tasks

### Clustering quality

[ ] Experiment with LAB color space as clustering input
[ ] Compare `euclidean` vs `angular` vs blended metric on the same scene set

### Temporal stability

[ ] Implement EMA over full label maps as an alternative to centroid smoothing
[ ] Verify scene-change reset on hard cuts in `saul.mp4` and one high-motion clip

### Pipeline

[ ] Decide whether to keep or remove `video_processing.py` now that `pixtyle.py` is primary
[ ] Add a quick-verify block in README for `pixtyle.py` + `scripts/test_stylizers.py`

### Super-resolution

[ ] Spike: run EDSR post-clustering on one image and one short clip
[ ] Decide whether SR remains optional post-step vs first-class pipeline mode

### Backlog (not approved)

- GPU-native clustering (remove Python frame loop)
- Replace Torch Canny approximation with `kornia` if we add other kornia ops
- Dedicated benchmark harness and regression snapshots

---

[x] Expand processing config surface
    [x] Rich per-transform parameter sets in `pixtyle_config.py` (kmeans, enhanced, combo, fourier, edge_pop)
    [x] Scene-detector + video pipeline knobs; centralized `build_processor_options()`
    [x] Standardized output routing (`output/styled`, `output/test_stylizers`, `output/videos`)
[x] Refine transforms and pipeline
    [x] Fourier post-IFFT luma stabilization (mean/std remap before posterize, both backends)
    [x] Combined cartoon: Fourier as optional feature extraction only; edge-mask EMA + fade-to-original
    [x] Enhanced cluster: blended distance, downscale-for-clustering, edge overlay, color-pop/contrast finishing
    [x] KMeans: spatial/color weighting, luminance preserve, metric-specific distance kwargs
[x] Extract shared utility cores
    [x] `utils/cluster_utils.py` — pixel prep, init, distances, recompute, population, temporal smoothing, downscale
    [x] `utils/color_utils.py` — contrast clip, posterize, color-pop, YUV conversions, Torch quantile fallback
    [x] `utils/edges_utils.py` — Sobel/Canny/FFT/label-boundary edges (NumPy + Torch)
[x] Add tooling and showcase production
    [x] `scripts/build_showcase.py`, `scripts/test_stylizers.py`
    [x] Committed masters under `assets/original/`; generated tiles under `assets/images/`, `assets/video/`
[x] Cleanup: remove stale modules, apply `black`, align naming to pixtyle
