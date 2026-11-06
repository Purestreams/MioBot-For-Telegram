import yt_dlp
import asyncio
import functools
from typing import Optional
import httpx
import re
import os
import hashlib
import json
import math
import subprocess
import logging
from fractions import Fraction
from urllib.parse import parse_qs, unquote, urljoin, urlsplit

TELEGRAM_VIDEO_MAX_SIZE_BYTES = 50 * 1024 * 1024
MAX_FILENAME_BYTES = 240
logger = logging.getLogger(__name__)

DEFAULT_HTTP_HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
        'AppleWebKit/537.36 (KHTML, like Gecko) '
        'Chrome/135.0.0.0 Safari/537.36'
    ),
}

BILIBILI_HTTP_HEADERS = {
    **DEFAULT_HTTP_HEADERS,
    'Referer': 'https://www.bilibili.com/',
    'Origin': 'https://www.bilibili.com',
}

BILIBILI_URL_REGEX = (
    r'(?<![\w@.])(?:https?://)?(?:www\.|m\.)?'
    r'(?:bilibili\.com/(?:video/(?:BV[0-9A-Za-z]{10}|av\d+)|watch\?bvid=(?:BV[0-9A-Za-z]{10}|av\d+))'
    r'|b23\.tv/[A-Za-z0-9_-]{6,32})'
    r'(?![A-Za-z0-9_-])'
    r'(?:[/?#&][^\s]*)?'
)
_BILIBILI_VIDEO_ID_REGEX = re.compile(r'(?i)^(BV[0-9A-Za-z]{10}|av\d+)$')


def _is_bilibili_url(url: str) -> bool:
    return bool(re.match(BILIBILI_URL_REGEX, url or '', flags=re.IGNORECASE))


def _extract_bilibili_video_id(url: str) -> Optional[str]:
    """Extract a BV/AV identifier from canonical and query-style URLs."""
    value = str(url or '').strip()
    if not value:
        return None
    if not re.match(r'https?://', value, flags=re.IGNORECASE):
        value = f'https://{value}'

    parsed = urlsplit(value)
    hostname = (parsed.hostname or '').lower().rstrip('.')
    if hostname not in {'bilibili.com', 'www.bilibili.com', 'm.bilibili.com', 'b23.tv'}:
        return None
    path_parts = [unquote(part) for part in parsed.path.split('/') if part]
    for index, part in enumerate(path_parts[:-1]):
        if part.lower() == 'video':
            candidate = path_parts[index + 1]
            if _BILIBILI_VIDEO_ID_REGEX.fullmatch(candidate):
                return candidate

    query = parse_qs(parsed.query)
    for key in ('bvid', 'aid'):
        candidate = (query.get(key) or [None])[0]
        if candidate:
            normalized = str(candidate)
            if key == 'aid' and normalized.isdigit():
                return f'av{normalized}'
            if _BILIBILI_VIDEO_ID_REGEX.fullmatch(normalized):
                return normalized
    return None


def _extract_bilibili_canonical_url(url: str) -> Optional[str]:
    # Always normalize to a tracking-free canonical format.
    video_id = _extract_bilibili_video_id(url)
    if not video_id:
        return None
    return f'https://www.bilibili.com/video/{video_id}/'


def _build_ydl_base_opts(url: str) -> dict:
    ydl_opts = {
        'quiet': True,
        'no_warnings': True,
        'noprogress': True,
        'noplaylist': True,
        # Network sources can be flaky; keep retries higher than defaults.
        'retries': 8,
        'fragment_retries': 8,
        'extractor_retries': 3,
        'file_access_retries': 3,
        'continuedl': True,
        'concurrent_fragment_downloads': 1,
        'http_chunk_size': 10 * 1024 * 1024,
        'socket_timeout': 30,
        'http_headers': dict(DEFAULT_HTTP_HEADERS),
    }
    if _is_bilibili_url(url):
        ydl_opts['http_headers'] = dict(BILIBILI_HTTP_HEADERS)
    return ydl_opts


def _configure_bilibili_extractor(ydl, url: str) -> None:
    if _is_bilibili_url(url):
        from app.bilibili_compat import BiliBiliCompatIE

        ydl.add_info_extractor(BiliBiliCompatIE())


def _truncate_filename_component(component: str, extension: str = '', *, suffix: str = '') -> str:
    normalized_component = (component or '').strip() or 'video'
    extension = extension or ''
    suffix = suffix or ''

    full_name = f'{normalized_component}{suffix}{extension}'
    if len(os.fsencode(full_name)) <= MAX_FILENAME_BYTES:
        return normalized_component

    digest = hashlib.sha1(os.fsencode(full_name)).hexdigest()[:10]
    marker = f'_{digest}'
    reserved_bytes = len(os.fsencode(f'{suffix}{marker}{extension}'))
    budget = max(16, MAX_FILENAME_BYTES - reserved_bytes)

    encoded = os.fsencode(normalized_component)
    truncated = encoded[:budget]
    while truncated:
        try:
            truncated_component = truncated.decode('utf-8')
            break
        except UnicodeDecodeError:
            truncated = truncated[:-1]
    else:
        truncated_component = 'video'

    truncated_component = truncated_component.rstrip(' ._') or 'video'
    return f'{truncated_component}{marker}'


def _normalize_output_path(output_path: str) -> str:
    if not output_path:
        return output_path

    directory, filename = os.path.split(output_path)
    if directory:
        os.makedirs(directory, exist_ok=True)

    if not filename or '%(' in filename:
        return output_path

    stem, extension = os.path.splitext(filename)
    normalized_stem = _truncate_filename_component(stem, extension)
    if normalized_stem == stem:
        return output_path
    return os.path.join(directory, f'{normalized_stem}{extension}')


def _build_compressed_output_path(input_path: str) -> str:
    directory, filename = os.path.split(input_path)
    stem, _ = os.path.splitext(filename)
    compressed_stem = _truncate_filename_component(stem, '.mp4', suffix='_compressed')
    return os.path.join(directory, f'{compressed_stem}_compressed.mp4')


def _compression_video_filter(max_height: Optional[int] = None) -> str:
    # Bake the display aspect into square pixels. Merely preserving SAR lets
    # clients that infer the shape from width/height display anamorphic video
    # as a square. FFmpeg applies the input rotation before this filter.
    height = 'ih' if max_height is None else f'min(ih,{max_height})'
    return (
        f"scale=w='max(2,trunc(({height})*dar/2)*2)':"
        f"h='max(2,trunc(({height})/2)*2)',setsar=1"
    )


async def get_video_send_metadata(input_path: str) -> dict[str, int]:
    """Read display dimensions for Telegram, including SAR and rotation."""
    def probe():
        try:
            result = subprocess.run(
                [
                    'ffprobe', '-v', 'error', '-select_streams', 'v:0',
                    '-show_entries',
                    'stream=width,height,sample_aspect_ratio,duration:stream_tags=rotate:stream_side_data=rotation:format=duration',
                    '-of', 'json', input_path,
                ],
                check=True, capture_output=True, text=True, timeout=15,
            )
            payload = json.loads(result.stdout)
            stream = payload['streams'][0]
            width, height = int(stream['width']), int(stream['height'])
            if width <= 0 or height <= 0:
                return {}
            try:
                sar = Fraction(str(stream.get('sample_aspect_ratio') or '1:1').replace(':', '/'))
            except (ValueError, ZeroDivisionError):
                sar = Fraction(1)
            if sar <= 0:
                sar = Fraction(1)
            width = max(1, round(width * sar))
            rotation = next(
                (side['rotation'] for side in stream.get('side_data_list', []) if 'rotation' in side),
                (stream.get('tags') or {}).get('rotate', 0),
            )
            if round(float(rotation)) % 360 in {90, 270}:
                width, height = height, width
            metadata = {'width': width, 'height': height}
            duration = (payload.get('format') or {}).get('duration') or stream.get('duration')
            if duration and duration != 'N/A':
                seconds = float(duration)
                if math.isfinite(seconds) and seconds > 0:
                    metadata['duration'] = math.ceil(seconds)
            return metadata
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, IndexError, TypeError):
            logger.debug('Could not probe video metadata for %s', input_path, exc_info=True)
            return {}

    return await asyncio.to_thread(probe)


async def download_video_720p_h264(url, output_path='output/%(title)s.%(ext)s'):
    """
    Downloads a video from a URL to a 720p H.264 MP4 file asynchronously.

    Args:
        url (str): The URL of the video to download.
        output_path (str): The output template for the filename.
                           Defaults to the video's title.
    """
    
    normalized_output_path = _normalize_output_path(output_path)

    ydl_opts = {
        **_build_ydl_base_opts(url),
        # Prefer H.264 when available, but keep a broader fallback so site-side
        # format changes do not turn into hard download failures.
        'format': (
            'bestvideo[height<=720][vcodec^=avc1]+bestaudio/'
            'bestvideo[height<=720][vcodec^=avc]+bestaudio/'
            'bestvideo[height<=720]+bestaudio/'
            'best[height<=720]/best'
        ),
        'merge_output_format': 'mp4',
        'outtmpl': normalized_output_path,
        'postprocessors': [{
            'key': 'FFmpegVideoConvertor',
            'preferedformat': 'mp4',
        }],
        'postprocessor_args': [
            '-c:v', 'libx264',
            '-preset', 'veryfast',
            '-crf', '23',
            '-pix_fmt', 'yuv420p',
            '-c:a', 'aac',
            '-b:a', '128k',
            '-movflags', '+faststart',
        ],
    }

    loop = asyncio.get_running_loop()

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            _configure_bilibili_extractor(ydl, url)
            logger.info("Starting download for: %s", url)
            # Run the synchronous download method in a separate thread
            await loop.run_in_executor(
                None, functools.partial(ydl.download, [url])
            )
            logger.info("Download completed successfully")
    except Exception as e:
        logger.error("Video download failed for %s: %s", url, e)
        raise


async def compress_video_if_needed(input_path: str, max_size_bytes: int = TELEGRAM_VIDEO_MAX_SIZE_BYTES) -> str:
    """
    Compresses a video with ffmpeg when it exceeds Telegram bot size limits.

    Args:
        input_path (str): Source video path.
        max_size_bytes (int): Maximum allowed size in bytes.

    Returns:
        str: Original path if already within limit, otherwise compressed path.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Video file not found: {input_path}")

    if os.path.getsize(input_path) <= max_size_bytes:
        return input_path

    compressed_path = _build_compressed_output_path(input_path)

    compression_attempts = [
        {"preset": "fast", "crf": "30", "audio_bitrate": "96k", "max_height": None},
        {
            "preset": "medium",
            "crf": "34",
            "audio_bitrate": "80k",
            "max_height": 480,
        },
        {
            "preset": "medium",
            "crf": "36",
            "audio_bitrate": "64k",
            "max_height": 360,
        },
    ]

    loop = asyncio.get_running_loop()
    last_size_bytes: Optional[int] = None
    compression_succeeded = False
    try:
        for attempt_number, attempt in enumerate(compression_attempts, start=1):
            cmd = [
                "ffmpeg",
                "-y",
                "-i", input_path,
            ]
            cmd.extend(["-vf", _compression_video_filter(attempt["max_height"])])
            cmd.extend(
                [
                    "-c:v", "libx264",
                    "-preset", str(attempt["preset"]),
                    "-crf", str(attempt["crf"]),
                    "-pix_fmt", "yuv420p",
                    "-c:a", "aac",
                    "-b:a", str(attempt["audio_bitrate"]),
                    "-movflags", "+faststart",
                    "-map_metadata", "-1",
                    "-metadata:s:v:0", "rotate=0",
                    compressed_path,
                ]
            )

            try:
                compression_job = loop.run_in_executor(
                    None,
                    functools.partial(
                        subprocess.run,
                        cmd,
                        check=True,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                    ),
                )
                try:
                    await asyncio.shield(compression_job)
                except asyncio.CancelledError:
                    # Cancelling the await does not stop the executor's ffmpeg.
                    # Wait for its file handle to close before cleaning up.
                    try:
                        await compression_job
                    except Exception:
                        pass
                    raise
            except FileNotFoundError as exc:
                raise RuntimeError("ffmpeg is required to compress oversized videos.") from exc
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"Failed to compress video: {exc.stderr}") from exc

            if not os.path.exists(compressed_path):
                raise RuntimeError("Compressed video file was not created.")

            last_size_bytes = os.path.getsize(compressed_path)
            if last_size_bytes <= max_size_bytes:
                compression_succeeded = True
                return compressed_path

            logger.info(
                "Compression attempt %d still exceeds Telegram size limit: %.2fMB > %.2fMB",
                attempt_number,
                last_size_bytes / (1024 * 1024),
                max_size_bytes / (1024 * 1024),
            )

        size_limit_mb = max_size_bytes / (1024 * 1024)
        current_size_mb = (last_size_bytes or 0) / (1024 * 1024)
        raise RuntimeError(
            f"Compressed video still exceeds the {size_limit_mb:.1f}MB limit after {len(compression_attempts)} attempts "
            f"(current size: {current_size_mb:.1f}MB)."
        )
    finally:
        if not compression_succeeded:
            try:
                os.remove(compressed_path)
            except FileNotFoundError:
                pass
            except OSError:
                logger.exception("Failed to remove incomplete compressed video: %s", compressed_path)


async def get_video_title(url: str) -> Optional[str]:
    """
    Extracts the title of a video from a URL without downloading.

    Args:
        url (str): The URL of the video.

    Returns:
        str: The title of the video, or None if it can't be fetched.
    """
    ydl_opts = _build_ydl_base_opts(url)
    loop = asyncio.get_running_loop()
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            _configure_bilibili_extractor(ydl, url)
            # Use run_in_executor for the synchronous extract_info method
            info_dict = await loop.run_in_executor(
                None, lambda: ydl.extract_info(url, download=False)
            )
            title = (info_dict or {}).get('title')
            if not isinstance(title, str) or not title.strip():
                return None
            title = ''.join(c for c in title if c.isalnum() or c.isspace())
            title = title.replace(' ', '_')
            title = title.strip()
            return title
    except Exception as e:
        logger.warning("Failed to fetch video title for %s: %s", url, e)
        return None


async def resolve_caption_url(video_url: str) -> str:
    """Resolve canonical Bilibili URL for caption display when available."""
    if _is_bilibili_url(video_url):
        permanent_url = await get_bilibili_permanent_url(video_url)
        if permanent_url:
            return permanent_url
    return video_url


async def _resolve_download_candidates(video_url: str) -> list[str]:
    candidates: list[str] = []
    if _is_bilibili_url(video_url):
        canonical_url = await get_bilibili_permanent_url(video_url)
        if canonical_url:
            candidates.append(canonical_url)
    if video_url not in candidates:
        candidates.append(video_url)
    return candidates


def _remove_partial_download_artifacts(output_file_path: str) -> None:
    if not output_file_path:
        return
    for suffix in ('', '.part', '.ytdl'):
        path = f'{output_file_path}{suffix}'
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            logger.warning("Failed to remove partial download artifact: %s", path)


async def download_video_to_file(video_url: str, output_file_path: str) -> str:
    """Download supported video media and return a display title."""
    normalized_output_path = _normalize_output_path(output_file_path)
    candidate_urls = await _resolve_download_candidates(video_url)
    video_title: Optional[str] = None
    last_error: Optional[Exception] = None

    for index, candidate_url in enumerate(candidate_urls, start=1):
        if video_title is None:
            video_title = await get_video_title(candidate_url)

        try:
            await download_video_720p_h264(candidate_url, output_path=normalized_output_path)
            return video_title or "Video"
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Download attempt %d/%d failed for %s via %s: %s",
                index,
                len(candidate_urls),
                video_url,
                candidate_url,
                exc,
            )
            _remove_partial_download_artifacts(normalized_output_path)

    if last_error:
        raise last_error
    raise RuntimeError("Download failed without an explicit error.")
    
async def get_bilibili_permanent_url(url: str) -> Optional[str]:
    """
    Fetches the permanent URL for a Bilibili video.

    Args:
        url (str): The original Bilibili video URL.

    Returns:
        str: The permanent URL of the video, or None if it can't be fetched.
    """
    if not isinstance(url, str) or not url.strip():
        return None

    canonical_from_input = _extract_bilibili_canonical_url(url)
    if canonical_from_input:
        return canonical_from_input

    try:
        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=20.0,
            headers=BILIBILI_HTTP_HEADERS,
        ) as client:
            response = await client.head(url)
            status_code = int(getattr(response, 'status_code', 200) or 0)
            if status_code >= 400:
                logger.warning(
                    "Failed to resolve Bilibili URL %s: HTTP %s",
                    url,
                    status_code,
                )
                return None

            response_headers = getattr(response, 'headers', {}) or {}
            location = response_headers.get('location', '')
            resolved_url = str(response.url)
            if location:
                resolved_url = urljoin(str(response.url), location)

            canonical_url = _extract_bilibili_canonical_url(resolved_url)
            if canonical_url:
                return canonical_url

            # Some b23.tv links do not expose a canonical location in HEAD.
            # Fallback to a normal GET with redirects enabled to read final URL.
            if _is_bilibili_url(url):
                follow_response = await client.get(url, follow_redirects=True)
                follow_status = int(getattr(follow_response, 'status_code', 200) or 0)
                if follow_status < 400:
                    canonical_url = _extract_bilibili_canonical_url(str(follow_response.url))
                    if canonical_url:
                        return canonical_url
    except Exception as e:
        logger.warning("Failed to resolve Bilibili URL %s: %s", url, e)
        return None

    logger.warning("Could not extract Bilibili permanent URL from: %s", url)
    return None


if __name__ == '__main__':
    # Replace with the URL of the video you want to download
    # video_url = 'https://www.youtube.com/watch?v=dQw4w9WgXcQ'
    video_url = 'https://b23.tv/Enqggyo'
    
    async def main():
        # Example of downloading
        # await download_video_720p_h264(video_url)

        # Example of getting just the title
        title = await get_video_title(video_url)
        if title:
            print(f"Video Title: {title}")
        
        await download_video_720p_h264(video_url, output_path=f'output/{title}.mp4')

    async def test_bilibili_url():
        original_url = 'https://b23.tv/Enqggyo'
        permanent_url = await get_bilibili_permanent_url(original_url)
        if permanent_url:
            print(f"Permanent URL: {permanent_url}")
        else:
            print("Failed to fetch permanent URL.")

    #asyncio.run(main())
    asyncio.run(test_bilibili_url())
