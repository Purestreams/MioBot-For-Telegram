import asyncio
from pathlib import Path

import pytest

import app.md2jpg as md2jpg


@pytest.fixture(autouse=True)
def _reset_shared_browser(monkeypatch):
    """Each test gets a fresh shared-browser cache and lock."""
    monkeypatch.setattr(md2jpg, "_playwright_ref", None)
    monkeypatch.setattr(md2jpg, "_browser_ref", None)
    monkeypatch.setattr(md2jpg, "_browser_lock", None)
    monkeypatch.setattr(md2jpg, "_browser_lock_loop", None)
    monkeypatch.setattr(md2jpg, "_browser_users", 0)
    monkeypatch.setattr(md2jpg, "_browser_loop", None)


class _FakeImg:
    def __init__(self):
        self.mode = "RGB"
        self.saved = []

    def convert(self, mode):
        self.mode = mode
        return self

    def copy(self):
        return self

    def save(self, path, *args, **kwargs):
        self.saved.append((path, args, kwargs))
        Path(path).write_bytes(b"img")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakePage:
    def __init__(self):
        self.routes = []

    async def route(self, pattern, handler):
        self.routes.append((pattern, handler))

    async def set_content(self, html):
        self.html = html

    async def set_viewport_size(self, vp):
        self.vp = vp

    async def screenshot(self, path, full_page=True):
        Path(path).write_bytes(b"png")

    async def close(self):
        return None


class _FakeBrowser:
    def __init__(self):
        self.pages = []
        self.connected = True

    async def new_page(self, device_scale_factor=1):
        page = _FakePage()
        self.pages.append(page)
        return page

    async def close(self):
        self.connected = False

    def is_connected(self):
        return self.connected


class _FakeChromium:
    def __init__(self, browser):
        self._browser = browser

    async def launch(self):
        return self._browser


class _FakePlaywright:
    def __init__(self, browser):
        self.chromium = _FakeChromium(browser)

    async def stop(self):
        return None


class _FakePlaywrightManager:
    def __init__(self, browser):
        self._browser = browser

    async def start(self):
        return _FakePlaywright(self._browser)


def test_md_to_image_appends_jpg_when_no_extension(monkeypatch, tmp_path):
    browser = _FakeBrowser()
    monkeypatch.setattr(md2jpg, "async_playwright", lambda: _FakePlaywrightManager(browser))
    monkeypatch.setattr(md2jpg.Image, "open", lambda path: _FakeImg())

    out_base = tmp_path / "rendered"
    asyncio.run(md2jpg.md_to_image("# title", output_path=str(out_base), theme="formal_code"))

    assert (tmp_path / "rendered.jpg").exists()


def test_md_to_image_escapes_raw_html_and_blocks_network(monkeypatch, tmp_path):
    page = _FakePage()

    class _FixedPageBrowser(_FakeBrowser):
        async def new_page(self, device_scale_factor=1):
            self.pages.append(page)
            return page

    browser = _FixedPageBrowser()

    monkeypatch.setattr(md2jpg, "async_playwright", lambda: _FakePlaywrightManager(browser))
    monkeypatch.setattr(md2jpg.Image, "open", lambda path: _FakeImg())

    asyncio.run(
        md2jpg.md_to_image(
            '<img src="http://127.0.0.1/private">',
            output_path=str(tmp_path / "rendered"),
        )
    )

    assert "&lt;img" in page.html
    assert page.routes and page.routes[0][0] == "**/*"


def test_shared_browser_is_reused_across_renders(monkeypatch, tmp_path):
    browser = _FakeBrowser()
    launched = {"count": 0}

    class _CountingManager(_FakePlaywrightManager):
        async def start(self):
            launched["count"] += 1
            return await super().start()

    monkeypatch.setattr(md2jpg, "async_playwright", lambda: _CountingManager(browser))
    monkeypatch.setattr(md2jpg.Image, "open", lambda path: _FakeImg())

    async def render_twice():
        await md2jpg.md_to_image("# one", output_path=str(tmp_path / "one"), reuse_browser=True)
        await md2jpg.md_to_image("# two", output_path=str(tmp_path / "two"), reuse_browser=True)
        await md2jpg.close_shared_browser()

    asyncio.run(render_twice())

    assert launched["count"] == 1
    assert len(browser.pages) == 2
    assert (tmp_path / "one.jpg").exists()
    assert (tmp_path / "two.jpg").exists()


def test_standalone_browser_is_closed_on_owning_loop_before_next_run(monkeypatch, tmp_path):
    browsers = []
    stopped = []

    class LoopBrowser(_FakeBrowser):
        def __init__(self):
            super().__init__()
            self.loop = asyncio.get_running_loop()

        async def new_page(self, **kwargs):
            assert asyncio.get_running_loop() is self.loop
            return await super().new_page(**kwargs)

        async def close(self):
            assert asyncio.get_running_loop() is self.loop
            await super().close()

    class Playwright(_FakePlaywright):
        async def stop(self):
            assert asyncio.get_running_loop() is self.chromium._browser.loop
            stopped.append(self)

    class Manager:
        async def start(self):
            browser = LoopBrowser()
            browsers.append(browser)
            return Playwright(browser)

    monkeypatch.setattr(md2jpg, "async_playwright", Manager)
    monkeypatch.setattr(md2jpg.Image, "open", lambda path: _FakeImg())

    for name in ("one", "two"):
        asyncio.run(md2jpg.md_to_image("# test", output_path=str(tmp_path / name)))
        assert md2jpg._browser_ref is None
        assert not browsers[-1].is_connected()

    assert len(browsers) == len(stopped) == 2


@pytest.mark.parametrize("close_fails", [False, True])
def test_shutdown_closes_browser_before_stopping_playwright(monkeypatch, close_fails):
    events = []

    class Browser(_FakeBrowser):
        async def close(self):
            events.append("browser.close")
            if close_fails:
                raise RuntimeError("browser disconnected during close")
            await super().close()

    class Playwright(_FakePlaywright):
        async def stop(self):
            events.append("playwright.stop")

    browser = Browser()
    playwright = Playwright(browser)
    monkeypatch.setattr(md2jpg, "_browser_ref", browser)
    monkeypatch.setattr(md2jpg, "_playwright_ref", playwright)

    asyncio.run(md2jpg.close_shared_browser())

    assert events == ["browser.close", "playwright.stop"]
    assert md2jpg._browser_ref is None
    assert md2jpg._playwright_ref is None
    if not close_fails:
        assert not browser.is_connected()


@pytest.mark.parametrize("cancel_launch", [False, True])
def test_failed_browser_launch_stops_driver_and_allows_retry(monkeypatch, cancel_launch):
    browser = _FakeBrowser()
    events = []
    failure = asyncio.CancelledError() if cancel_launch else RuntimeError("launch failed")

    class Chromium(_FakeChromium):
        async def launch(self):
            events.append("launch")
            if events.count("launch") == 1:
                raise failure
            return await super().launch()

    class Playwright(_FakePlaywright):
        def __init__(self):
            self.chromium = Chromium(browser)

        async def stop(self):
            events.append("stop")

    class Manager:
        async def start(self):
            events.append("start")
            return Playwright()

    monkeypatch.setattr(md2jpg, "async_playwright", Manager)

    async def scenario():
        with pytest.raises(type(failure)) as caught:
            await md2jpg._get_browser()
        assert caught.value is failure
        assert events == ["start", "launch", "stop"]
        assert md2jpg._playwright_ref is None
        assert md2jpg._browser_ref is None

        _, acquired_browser = await md2jpg._get_browser()
        assert acquired_browser is browser
        await md2jpg._release_browser(browser)
        await md2jpg.close_shared_browser()

    asyncio.run(scenario())

    assert events == ["start", "launch", "stop", "start", "launch", "stop"]
    assert not browser.is_connected()
