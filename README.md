# Animated Cartoon Pipeline

This repository contains a modular system for turning photos and videos into
stylised “living wallpapers”.  The core entry point is
`video_processing.py`, which wires up reusable transforms, batching logic, and
audio-safe video processing.

## Features

- **Transform registry** – drop-in transforms including Fourier-based cartooning,
  colour-pop helpers, tuned K-Means clustering, edge enhancers, and the new
  `EnhancedClusterTransform`.
- **Combined cartoon pipeline** – edges ➜ adaptive clustering ➜ luminance restore
  ➜ edge blending ➜ colour finishing, all configurable from one place.
- **Multi-metric clustering** – mix Euclidean, angular, and spatial cues to keep
  faces readable while freezing colour palettes.
- **Safe video writer** – frames render to `.vid_temp/video_processed/*.mp4`,
  audio is extracted/merged with ffmpeg, and atomic renames prevent partially
  written files.
- **Scene detection** – histogram-based cuts reset temporal caches and keep
  animated results stable.
- **Folder processors** – batch entire directories of images or videos using the
  same transform APIs.

## Getting Started

1. Install dependencies (example using conda):
   ```bash
   conda env update -f environment.yml
   conda activate cv
   ```
2. Put your videos inside `videos/` (or point to another folder later).
3. Run the helper script:
   ```bash
   python video_processing.py
   ```
   By default it processes the `videos` list in the `__main__` block.  Set
   `process_folder=True` to process the entire `videos/` directory.

## Configuring `video_processing.py`

The module is intentionally declarative:

- `ACTIVE_TRANSFORM_NAME` – pick a registry key such as
  `"cartoon_combo"`, `"enhanced_cluster"`, `"fourier_animate"`,
  `"kmeans_cluster"`, `"edge_pop"`, etc.
- `KMEANS_DEFAULT_PARAMS`, `EDGE_POP_DEFAULT_PARAMS`,
  `CARTOON_COMBO_DEFAULT_PARAMS`, `ENHANCED_CLUSTER_DEFAULT_PARAMS` – tweak the
  style, e.g. increase `k`, adjust `spatial_weight`, change
  `fade_to_original`, etc.
- `VIDEO_PIPELINE_OPTIONS` – enable/disable audio merging, temp retention, and
  debug artefacts.
- `SCENE_DETECTOR_OPTIONS` – tune histogram sensitivity for scene-reset logic.

Running `video_processing.py` prints the active transform, options, and current
scene/audio pipeline settings via `describe_configuration()`.

### Useful helpers

```python
process_video_frames(Path("videos/fishes.mp4"))
process_video_directory(Path("videos"), recurse=True)
rebuild_frame_processor()  # re-instantiate after editing defaults
```

## Available Transforms (registry keys)

- `fourier_animate`: classic anime/cartoon Fourier filtering with style presets.
- `kmeans_cluster`: vectorised K-Means with spatial/colour weighting and
  luminance restoration.
- `edge_pop`: standalone edge-gap enhancer (ink, glow, FFT, cluster, etc.).
- `cartoon_combo`: the full pipeline (Fourier features + clustering + edge
  blending + colour finishing).
- `enhanced_cluster`: hybrid Euclidean/angular clustering at reduced resolution,
  automatic cluster balancing, and edge-enhanced colour pop.
- `color_pop`, `invert`, `blur`, `sharpen`, `clip`: utility transforms for
  simpler effects.

## Folder and Image Processing

- `process_video_directory(...)` or `process_video_folder(...)` – iterate every
  video file (mp4/mov/avi/webm/mkv) under a folder, mirroring the directory
  structure inside `processed_videos/`.
- `process_image_folder(...)` or `processors.image_processor.ImageProcessor`
  for still images.

Both video and image processors accept either transform names or direct
instances, so you can instantiate custom pipelines and hand them to the
processors.

## Audio & Temp Workspace

- Intermediate assets live in `.vid_temp/`:
  - `audio/` – original audio tracks (Matroska containers for codec neutrality)
  - `video_processed/` – silent videos and merged outputs
  - `video_raw/`, `scene_data/`, `debug_frames/` – optional inspection artefacts
- When `keep_temp=False` (default), `.vid_temp` is cleaned **before** each run
  and after a successful completion to avoid stale files.  Set
  `save_intermediate=True` or `keep_temp=True` to preserve assets for debugging.

## Tips & Tricks

- Increase `KMEANS_DEFAULT_PARAMS["k"]` or `ENHANCED_CLUSTER_DEFAULT_PARAMS["k"]`
  for richer palettes.  Lower `downscale_factor` if you need sharper colour
  segmentation at the cost of speed.
- Set `blend_with_original`/`fade_to_original` to 0 for a flatter cartoon, or
  increase them for a more photographic finish.
- `edge_mask_ema` stabilises edges between frames; reduce it for snappier
  outlines or increase it for smoother animations.
- Use `preview = True` in `__main__` to interactively sample frames before the
  full render.

## Extending the System

- Add new transforms under `transforms/`, register them inside
  `processors/registry.py`, and set `ACTIVE_TRANSFORM_NAME` accordingly.
- Use `EnhancedClusterTransform` as a reference for multi-stage clustering and
  hybrid distance functions.
- The processors are decoupled from specific transforms, so you can plug in
  entirely different pipelines (e.g., super-resolution + cartoon combo).

Happy stylising!
