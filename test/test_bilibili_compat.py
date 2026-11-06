from types import SimpleNamespace

import pytest
import yt_dlp
from yt_dlp.extractor.bilibili import BiliBiliIE
from yt_dlp.utils import ExtractorError

from app.bilibili_compat import BiliBiliCompatIE
from app.youtube_dl import _configure_bilibili_extractor


@pytest.mark.parametrize(
    ('url', 'query'),
    [
        ('https://www.bilibili.com/video/BV1BGp76qEht/', {'platform': 'web', 'bvid': 'BV1BGp76qEht'}),
        ('https://www.bilibili.com/video/av170001/', {'platform': 'web', 'aid': '170001'}),
    ],
)
def test_missing_page_state_uses_video_api_and_keeps_upstream_extractor(monkeypatch, url, query):
    handle = SimpleNamespace(url=url)
    monkeypatch.setattr(BiliBiliIE, '_download_webpage_handle', lambda *args, **kwargs: ('<html></html>', handle))
    view = {'bvid': 'BV1BGp76qEht', 'cid': 123, 'owner': {'name': 'author', 'mid': 1}, 'pages': [{'cid': 123}, {'cid': 456}]}
    with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
        extractor = BiliBiliCompatIE(ydl)
        calls = []

        def download_json(endpoint, video_id, **kwargs):
            calls.append((endpoint, kwargs))
            return {'code': 0, 'data': {'View': view, 'Tags': [{'tag_name': 'tag'}]}}

        monkeypatch.setattr(extractor, '_download_json', download_json)
        monkeypatch.setattr(extractor, '_sign_wbi', lambda query, video_id: query)
        webpage, returned_handle = extractor._download_webpage_handle(url, 'test')
        state = extractor._search_json(r'window\.__INITIAL_STATE__\s*=', webpage, 'initial state', 'test')

    assert returned_handle is handle
    assert state['videoData'] == view
    assert state['upData'] == view['owner']
    assert state['tags'] == [{'tag_name': 'tag'}]
    assert calls[0][1]['query'] == query
    assert calls[0][1]['headers']['Referer'] == url


@pytest.mark.parametrize('webpage', [
    '<script>window.__INITIAL_STATE__={"videoData":{"bvid":"BV1BGp76qEht"}};</script>',
    '<script>window._riskdata_={"v_voucher":"rate-limit"};</script>',
])
def test_existing_state_and_rate_limit_do_not_call_metadata_api(monkeypatch, webpage):
    url = 'https://www.bilibili.com/video/BV1BGp76qEht/'
    handle = SimpleNamespace(url=url)
    monkeypatch.setattr(BiliBiliIE, '_download_webpage_handle', lambda *args, **kwargs: (webpage, handle))
    with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
        extractor = BiliBiliCompatIE(ydl)
        monkeypatch.setattr(extractor, '_download_json', lambda *args, **kwargs: pytest.fail('metadata API must not run'))
        assert extractor._download_webpage_handle(url, 'test') == (webpage, handle)


def test_metadata_api_errors_are_reported_without_synthesizing_state(monkeypatch):
    url = 'https://www.bilibili.com/video/BV1BGp76qEht/'
    monkeypatch.setattr(BiliBiliIE, '_download_webpage_handle', lambda *args, **kwargs: ('<html></html>', SimpleNamespace(url=url)))
    with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
        extractor = BiliBiliCompatIE(ydl)
        monkeypatch.setattr(extractor, '_sign_wbi', lambda query, video_id: query)
        monkeypatch.setattr(extractor, '_download_json', lambda *args, **kwargs: {'code': -404, 'message': 'video unavailable'})
        with pytest.raises(ExtractorError, match='video unavailable') as exc:
            extractor._download_webpage_handle(url, 'test')
        assert exc.value.expected


def test_registration_replaces_bilibili_for_short_link_redirects():
    with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
        _configure_bilibili_extractor(ydl, 'https://b23.tv/4y2p4HB')
        assert isinstance(ydl.get_info_extractor('BiliBili'), BiliBiliCompatIE)
