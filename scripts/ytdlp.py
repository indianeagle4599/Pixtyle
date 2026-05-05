import os
from pathlib import Path
from typing import Optional, Union

import yt_dlp

import pixtyle_config as cfg


def download_video(url: str, output_path: Optional[Union[str, Path]] = None):
    """Download a video from a URL using yt-dlp."""

    output_dir = Path(output_path) if output_path else cfg.INPUT_VIDEOS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    ydl_opts = {
        "outtmpl": os.path.join(str(output_dir), "%(title)s.%(ext)s"),
        "format": "bv*+ba/b",  # Best video + best audio = max quality
        "merge_output_format": "mp4",
        "noplaylist": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        print("Download complete!")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    video_url = input("Enter the video URL: ").strip()
    download_video(video_url)
