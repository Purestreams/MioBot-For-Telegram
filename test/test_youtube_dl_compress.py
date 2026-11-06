import asyncio
import os
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch

from app.youtube_dl import compress_video_if_needed


class TestCompressVideoIfNeeded(unittest.IsolatedAsyncioTestCase):
    async def test_returns_original_path_when_within_limit(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(b"small-video")
            input_path = tmp.name

        try:
            result = await compress_video_if_needed(input_path, max_size_bytes=1024)
            self.assertEqual(result, input_path)
        finally:
            if os.path.exists(input_path):
                os.remove(input_path)

    async def test_compresses_and_returns_new_path_when_oversized(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(b"x" * 2048)
            input_path = tmp.name

        compressed_path = input_path.replace(".mp4", "_compressed.mp4")

        def _fake_subprocess_run(*args, **kwargs):
            with open(compressed_path, "wb") as f:
                f.write(b"y" * 128)

        try:
            with patch("app.youtube_dl.subprocess.run", side_effect=_fake_subprocess_run):
                result = await compress_video_if_needed(input_path, max_size_bytes=1024)
            self.assertEqual(result, compressed_path)
            self.assertTrue(os.path.exists(compressed_path))
            self.assertLessEqual(os.path.getsize(compressed_path), 1024)
        finally:
            if os.path.exists(input_path):
                os.remove(input_path)
            if os.path.exists(compressed_path):
                os.remove(compressed_path)

    async def test_retries_with_more_aggressive_settings_when_first_attempt_is_still_oversized(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(b"x" * 4096)
            input_path = tmp.name

        compressed_path = input_path.replace(".mp4", "_compressed.mp4")
        commands = []

        def _fake_subprocess_run(cmd, *args, **kwargs):
            commands.append(cmd)
            with open(compressed_path, "wb") as f:
                if len(commands) == 1:
                    f.write(b"y" * 1500)
                else:
                    f.write(b"z" * 800)

        try:
            with patch("app.youtube_dl.subprocess.run", side_effect=_fake_subprocess_run):
                result = await compress_video_if_needed(input_path, max_size_bytes=1024)
            self.assertEqual(result, compressed_path)
            self.assertEqual(len(commands), 2)
            self.assertIn('min(ih,480)', commands[1][commands[1].index('-vf') + 1])
            self.assertIn('setsar=1', commands[1][commands[1].index('-vf') + 1])
            self.assertNotIn('-fs', commands[1])
        finally:
            if os.path.exists(input_path):
                os.remove(input_path)
            if os.path.exists(compressed_path):
                os.remove(compressed_path)

    async def test_raises_after_all_compression_attempts_still_exceed_limit(self):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(b"x" * 4096)
            input_path = tmp.name

        compressed_path = input_path.replace(".mp4", "_compressed.mp4")

        def _fake_subprocess_run(*args, **kwargs):
            with open(compressed_path, "wb") as f:
                f.write(b"y" * 1500)

        try:
            with patch("app.youtube_dl.subprocess.run", side_effect=_fake_subprocess_run):
                with self.assertRaisesRegex(RuntimeError, "still exceeds the 0.0MB limit after 3 attempts"):
                    await compress_video_if_needed(input_path, max_size_bytes=1024)
            self.assertFalse(os.path.exists(compressed_path))
            self.assertEqual(os.path.getsize(input_path), 4096)
        finally:
            if os.path.exists(input_path):
                os.remove(input_path)
            if os.path.exists(compressed_path):
                os.remove(compressed_path)

    async def test_cleans_partial_output_when_ffmpeg_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            input_path = os.path.join(folder, "source.mp4")
            compressed_path = os.path.join(folder, "source_compressed.mp4")
            with open(input_path, "wb") as source:
                source.write(b"s" * 4096)

            def fail_after_writing(cmd, **kwargs):
                with open(cmd[-1], "wb") as output:
                    output.write(b"partial")
                raise subprocess.CalledProcessError(1, cmd, stderr="encoder failed")

            with patch("app.youtube_dl.subprocess.run", side_effect=fail_after_writing):
                with self.assertRaisesRegex(RuntimeError, "Failed to compress video: encoder failed"):
                    await compress_video_if_needed(input_path, max_size_bytes=1024)

            self.assertFalse(os.path.exists(compressed_path))
            self.assertEqual(os.path.getsize(input_path), 4096)

    async def test_cancellation_waits_for_worker_before_removing_output(self):
        with tempfile.TemporaryDirectory() as folder:
            input_path = os.path.join(folder, "source.mp4")
            compressed_path = os.path.join(folder, "source_compressed.mp4")
            with open(input_path, "wb") as source:
                source.write(b"s" * 4096)
            started = asyncio.Event()
            finish = threading.Event()
            loop = asyncio.get_running_loop()
            attempts = []

            def write_after_cancellation(cmd, **kwargs):
                attempts.append(cmd)
                loop.call_soon_threadsafe(started.set)
                if not finish.wait(timeout=5):
                    raise RuntimeError("test worker was not released")
                with open(cmd[-1], "wb") as output:
                    output.write(b"partial")

            with patch("app.youtube_dl.subprocess.run", side_effect=write_after_cancellation):
                task = asyncio.create_task(compress_video_if_needed(input_path, max_size_bytes=1024))
                try:
                    await asyncio.wait_for(started.wait(), timeout=2)
                    task.cancel()
                    await asyncio.sleep(0)
                finally:
                    finish.set()
                with self.assertRaises(asyncio.CancelledError):
                    await task

            self.assertEqual(len(attempts), 1)
            self.assertFalse(os.path.exists(compressed_path))
            self.assertEqual(os.path.getsize(input_path), 4096)


if __name__ == "__main__":
    unittest.main()
