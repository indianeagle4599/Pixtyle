import os
import yt_dlp

def download_video(url: str, output_path: str = "videos"):
    """Download a video from a URL using yt-dlp."""

    os.makedirs(output_path, exist_ok=True)

    ydl_opts = {
        "outtmpl": os.path.join(output_path, "%(title)s.%(ext)s"),
        "format": "bv*+ba/b",      # Best video + best audio = max quality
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
