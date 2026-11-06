import asyncio
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

import main


class _FakeProcess:
    def __init__(self):
        self.pid = 4321

    def is_alive(self):
        return False

    def terminate(self):
        return None

    def join(self, timeout=None):
        return None

    def kill(self):
        return None


def test_main_import_without_credentials_logs_missing_configuration():
    result = subprocess.run(
        [sys.executable, "-c", """
import os
from app import runtime_config
runtime_config.ENV_FILES = ()
for key in list(os.environ):
    if key.startswith(('TELEGRAM_', 'LLM_', 'ARK_', 'ZAN_')):
        os.environ.pop(key)
import main
"""],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert "Missing runtime env values at startup" in result.stderr


def test_main_rejects_invalid_webadmin_config_before_starting(monkeypatch):
    monkeypatch.setenv("WEBADMIN_HOST", "0.0.0.0")
    monkeypatch.setenv("WEBADMIN_BASE_URL", "http://example.test")

    async def unexpected_embedder(*args, **kwargs):
        raise AssertionError("startup must stop before model initialization")

    monkeypatch.setattr(main, "ensure_fastembed_ready", unexpected_embedder)
    with pytest.raises(RuntimeError, match="requires an HTTPS"):
        main.main()


def test_main_raises_when_fastembed_check_fails(monkeypatch):
    async def fake_ensure_fastembed_ready(*, model_name=None):
        raise RuntimeError("fastembed startup failure")

    monkeypatch.setattr(main, "ensure_fastembed_ready", fake_ensure_fastembed_ready)
    monkeypatch.setattr(main, "init_db", lambda: None)

    class _UnexpectedApplication:
        @staticmethod
        def builder():
            raise AssertionError("application builder should not run after embedding failure")

    monkeypatch.setattr(main, "Application", _UnexpectedApplication)

    with pytest.raises(RuntimeError, match="fastembed startup failure"):
        main.main()


def test_main_registers_nonblocking_embedding_initializer(monkeypatch):
    calls = {"register": 0, "run_polling": 0, "post_init": None, "post_shutdown": None}

    async def fake_ensure_fastembed_ready(*, model_name=None):
        return None

    def fake_init_db():
        return None

    class _FakeBuiltApplication:
        def add_error_handler(self, handler):
            return None

        def run_polling(self):
            calls["run_polling"] += 1

    class _FakeApplicationBuilder:
        def token(self, token):
            return self

        def read_timeout(self, timeout):
            return self

        def write_timeout(self, timeout):
            return self

        def post_init(self, callback):
            calls["post_init"] = callback
            return self

        def post_shutdown(self, callback):
            calls["post_shutdown"] = callback
            return self

        def build(self):
            return _FakeBuiltApplication()

    class _FakeApplication:
        @staticmethod
        def builder():
            return _FakeApplicationBuilder()

    def fake_register_handlers(application):
        calls["register"] += 1

    monkeypatch.setattr(main, "ensure_fastembed_ready", fake_ensure_fastembed_ready)
    monkeypatch.setattr(main, "init_db", fake_init_db)
    monkeypatch.setattr(main, "_start_webadmin_process", lambda: _FakeProcess())
    monkeypatch.setattr(main, "_stop_webadmin_process", lambda process: None)
    monkeypatch.setattr(main, "register_handlers", fake_register_handlers)
    monkeypatch.setattr(main, "Application", _FakeApplication)

    main.main()

    assert calls == {
        "register": 1,
        "run_polling": 1,
        "post_init": main.prepare_embedding_index,
        "post_shutdown": main._shutdown_shared_browser,
    }


def test_main_starts_and_stops_webadmin_process(monkeypatch):
    calls = {"start": 0, "stop": 0, "register": 0, "run_polling": 0, "close_browser": 0}
    process = _FakeProcess()
    loops = {}
    process_started = threading.Event()

    async def fake_ensure_fastembed_ready(*, model_name=None):
        return None

    class _FakeBuiltApplication:
        def __init__(self, shutdown_callback):
            self.shutdown_callback = shutdown_callback

        def add_error_handler(self, handler):
            return None

        def run_polling(self):
            assert process_started.wait(timeout=2)
            async def polling_lifecycle():
                loops["render"] = asyncio.get_running_loop()
                calls["run_polling"] += 1
                assert callable(self.shutdown_callback)
                await self.shutdown_callback(self)

            asyncio.run(polling_lifecycle())

    class _FakeApplicationBuilder:
        def __init__(self):
            self.shutdown_callback = None

        def token(self, token):
            return self

        def read_timeout(self, timeout):
            return self

        def write_timeout(self, timeout):
            return self

        def post_init(self, callback):
            return self

        def post_shutdown(self, callback):
            self.shutdown_callback = callback
            return self

        def build(self):
            return _FakeBuiltApplication(self.shutdown_callback)

    class _FakeApplication:
        @staticmethod
        def builder():
            return _FakeApplicationBuilder()

    monkeypatch.setattr(main, "ensure_fastembed_ready", fake_ensure_fastembed_ready)
    monkeypatch.setattr(main, "init_db", lambda: None)
    monkeypatch.setattr(main, "register_handlers", lambda application: calls.__setitem__("register", calls["register"] + 1))
    monkeypatch.setattr(main, "Application", _FakeApplication)

    def fake_start_webadmin_process():
        calls["start"] += 1
        process_started.set()
        return process

    def fake_stop_webadmin_process(value):
        calls["stop"] += 1
        assert value is process

    monkeypatch.setattr(main, "_start_webadmin_process", fake_start_webadmin_process)
    monkeypatch.setattr(main, "_stop_webadmin_process", fake_stop_webadmin_process)

    async def fake_close_shared_browser():
        assert asyncio.get_running_loop() is loops["render"]
        calls["close_browser"] += 1

    monkeypatch.setattr(main, "close_shared_browser", fake_close_shared_browser)

    main.main()

    assert calls == {"start": 1, "stop": 1, "register": 1, "run_polling": 1, "close_browser": 1}


class _ScriptedProcess:
    """Fake child whose liveness is driven by the test script."""

    def __init__(self, exitcode=1, alive_checks=1):
        self.pid = 9999
        self.exitcode = exitcode
        self._alive = True
        self._checks_remaining = alive_checks
        self.terminated = False
        self.killed = False

    def is_alive(self):
        if self._alive and self._checks_remaining > 0:
            self._checks_remaining -= 1
            if self._checks_remaining == 0:
                self._alive = False
        return self._alive

    def terminate(self):
        self.terminated = True
        self._alive = False

    def kill(self):
        self.killed = True
        self._alive = False

    def join(self, timeout=None):
        return None


def test_supervisor_restarts_crashed_webadmin_and_stops_on_shutdown(monkeypatch):
    first = _ScriptedProcess(exitcode=1, alive_checks=1)
    second = _ScriptedProcess(exitcode=1, alive_checks=10**6)
    started = []
    stopped_children = []
    stop_event = threading.Event()

    def fake_start():
        process = first if not started else second
        started.append(process)
        if len(started) == 2:
            # Request shutdown shortly after the restart.
            def shutdown_soon():
                time.sleep(0.2)
                stop_event.set()

            threading.Thread(target=shutdown_soon, daemon=True).start()
        return process

    def fake_stop(process):
        stopped_children.append(process)
        process.terminate()

    monkeypatch.setattr(main, "_start_webadmin_process", fake_start)
    monkeypatch.setattr(main, "_stop_webadmin_process", fake_stop)
    # Keep backoff delays negligible for the test.
    monkeypatch.setattr(main, "_WEBADMIN_RESTART_DELAYS", (0.0, 0.0, 0.0))

    main._supervise_webadmin_process(stop_event)

    assert len(started) == 2
    # Both children were cleaned up on exit.
    assert set(stopped_children) == {first, second}
    assert all(p.terminated for p in stopped_children)


def test_supervisor_gives_up_after_restart_ladder(monkeypatch):
    started = []

    def fake_start():
        started.append(_ScriptedProcess(exitcode=1, alive_checks=1))
        return started[-1]

    monkeypatch.setattr(main, "_start_webadmin_process", fake_start)
    monkeypatch.setattr(main, "_stop_webadmin_process", lambda process: process.terminate())
    monkeypatch.setattr(main, "_WEBADMIN_RESTART_DELAYS", (0.0, 0.0, 0.0))

    main._supervise_webadmin_process(threading.Event())

    assert len(started) == len(main._WEBADMIN_RESTART_DELAYS)


def test_supervisor_does_not_restart_clean_exit(monkeypatch):
    clean = _ScriptedProcess(exitcode=0, alive_checks=1)
    started = []

    def fake_start():
        started.append(clean)
        return clean

    monkeypatch.setattr(main, "_start_webadmin_process", fake_start)
    monkeypatch.setattr(main, "_stop_webadmin_process", lambda process: None)
    monkeypatch.setattr(main, "_WEBADMIN_RESTART_DELAYS", (0.0,))

    stop_event = threading.Event()
    main._supervise_webadmin_process(stop_event)

    assert started == [clean]
