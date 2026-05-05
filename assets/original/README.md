# Showcase masters

Trimmed originals used by [`scripts/build_showcase.py`](../../scripts/build_showcase.py).
Place files here **or** under `images/` and `videos/` — the script checks both.

## Images (row tags: day1, day2, night1)

Prefer either:

```
assets/original/images/IMG_6418.JPEG   # day1
assets/original/images/2252.JPEG       # day2
assets/original/images/IMG_8520.JPEG   # night1
```

Or the same filenames in this folder (`assets/original/`), or aliases `day1.jpg`, `day2.jpg`, `night1.jpg`.

## Videos (row tags: arch, deer, jungle)

Prefer:

```
assets/original/videos/arch.mp4
assets/original/videos/deer.mp4
assets/original/videos/jungle.mp4
```

Or the same filenames next to this README.

## Outputs

Generated JPEGs → `assets/images/`, GIFs → `assets/video/`. Full clip duration is used (GIF framerate capped in-script for size).
