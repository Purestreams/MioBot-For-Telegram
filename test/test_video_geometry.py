import asyncio
from io import BytesIO
import json
import os
import re
import shutil
import subprocess
from types import SimpleNamespace

from PIL import Image
import pytest

from app import youtube_dl


@pytest.mark.parametrize(('stream', 'expected'), [
    ({'width': 640, 'height': 360, 'sample_aspect_ratio': '1:1'}, (640, 360)),
    ({'width': 360, 'height': 640, 'sample_aspect_ratio': '1:1'}, (360, 640)),
    ({'width': 360, 'height': 360, 'sample_aspect_ratio': '16:9'}, (640, 360)),
    ({'width': 640, 'height': 360, 'side_data_list': [{'rotation': -90}]}, (360, 640)),
    ({'width': 640, 'height': 360, 'tags': {'rotate': '90'}}, (360, 640)),
    ({'width': 640, 'height': 360, 'sample_aspect_ratio': '0:1'}, (640, 360)),
])
def test_telegram_video_dimensions_use_display_geometry(monkeypatch, stream, expected):
    def fake_probe(*args, **kwargs):
        return SimpleNamespace(stdout=json.dumps({'streams': [stream], 'format': {'duration': '3.01'}}))

    monkeypatch.setattr(youtube_dl.subprocess, 'run', fake_probe)

    metadata = asyncio.run(youtube_dl.get_video_send_metadata('video.mp4'))

    assert (metadata['width'], metadata['height']) == expected
    assert metadata['duration'] == 4


def test_telegram_metadata_is_optional_when_ffprobe_is_unavailable(monkeypatch):
    def missing_probe(*args, **kwargs):
        raise FileNotFoundError('ffprobe')

    monkeypatch.setattr(youtube_dl.subprocess, 'run', missing_probe)
    assert asyncio.run(youtube_dl.get_video_send_metadata('video.mp4')) == {}


@pytest.mark.parametrize(('shape', 'sar', 'rotation', 'expected_ratio'), [
    ('640x360', '1/1', 0, 16 / 9),
    ('360x640', '1/1', 0, 9 / 16),
    ('360x360', '16/9', 0, 16 / 9),
    ('640x360', '1/1', 90, 9 / 16),
    ('360x360', '16/9', 90, 9 / 16),
])
def test_real_compression_preserves_ratio_and_duration(tmp_path, monkeypatch, shape, sar, rotation, expected_ratio):
    ffmpeg = os.getenv('MIOBOT_TEST_FFMPEG') or shutil.which('ffmpeg')
    if not ffmpeg:
        pytest.skip('ffmpeg is required for video geometry regression checks')
    real_run = subprocess.run
    source = tmp_path / 'source.mp4'
    real_run([
        ffmpeg, '-y', '-f', 'lavfi', '-i', f'testsrc2=size={shape}:rate=12',
        '-t', '3', '-vf', f'setsar={sar}', '-c:v', 'libx264', '-crf', '0', str(source),
    ], check=True, capture_output=True)
    if rotation:
        rotated = tmp_path / 'rotated.mp4'
        real_run([
            ffmpeg, '-y', '-i', str(source), '-c', 'copy', '-metadata:s:v:0', f'rotate={rotation}', str(rotated),
        ], check=True, capture_output=True)
        diagnostic = real_run([
            ffmpeg, '-hide_banner', '-noautorotate', '-i', str(rotated), '-frames:v', '1', '-f', 'null', '-',
        ], check=True, capture_output=True).stderr.decode('utf-8', errors='replace')
        # Recent FFmpeg versions no longer create a display matrix from the
        # rotate metadata key. Use their input override when needed.
        if not re.search(r'rotation of 90(?:\.0+)? degrees', diagnostic):
            real_run([
                ffmpeg, '-y', '-display_rotation', str(rotation), '-i', str(source), '-c', 'copy', str(rotated),
            ], check=True, capture_output=True)
            diagnostic = real_run([
                ffmpeg, '-hide_banner', '-noautorotate', '-i', str(rotated), '-frames:v', '1', '-f', 'null', '-',
            ], check=True, capture_output=True).stderr.decode('utf-8', errors='replace')
        assert re.search(r'rotation of 90(?:\.0+)? degrees', diagnostic)
        source = rotated

    def run_with_ffmpeg(cmd, *args, **kwargs):
        return real_run([ffmpeg, *cmd[1:]], *args, **kwargs)

    monkeypatch.setattr(youtube_dl.subprocess, 'run', run_with_ffmpeg)
    output = asyncio.run(youtube_dl.compress_video_if_needed(str(source), max_size_bytes=source.stat().st_size - 1))
    assert output != str(source)

    result = real_run([
        ffmpeg, '-hide_banner', '-noautorotate', '-i', output,
        '-frames:v', '1', '-vcodec', 'png', '-f', 'image2pipe', '-',
    ], check=True, capture_output=True)
    with Image.open(BytesIO(result.stdout)) as frame:
        assert frame.width / frame.height == pytest.approx(expected_ratio, rel=0.01)
    diagnostic = result.stderr.decode('utf-8', errors='replace')
    assert re.search(r'SAR 1:1', diagnostic)
    assert re.search(r'Duration: 00:00:03\.', diagnostic)
    assert all(abs(float(angle)) < 1 for angle in re.findall(r'rotation of (-?[\d.]+) degrees', diagnostic))
