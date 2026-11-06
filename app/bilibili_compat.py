"""Compatibility for Bilibili pages that omit window.__INITIAL_STATE__."""

import json

from yt_dlp.extractor.bilibili import BiliBiliIE
from yt_dlp.utils import ExtractorError


class BiliBiliCompatIE(BiliBiliIE):
    @classmethod
    def ie_key(cls):
        # Replace this extractor inside each downloader, including redirects
        # from b23.tv; keep the upstream key used by playlist entries.
        return BiliBiliIE.ie_key()

    def _download_webpage_handle(self, url_or_request, video_id, *args, **kwargs):
        webpage, handle = super()._download_webpage_handle(url_or_request, video_id, *args, **kwargs)
        match = self._match_valid_url(handle.url) if handle else None
        if not match or not webpage:
            return webpage, handle
        if self._search_json(r'window\.__INITIAL_STATE__\s*=', webpage, 'initial state', video_id, default=None):
            return webpage, handle
        risk = self._search_json(r'\bwindow\._riskdata_\s*=', webpage, 'risk', video_id, default={})
        if risk.get('v_voucher'):
            # Let upstream retain its rate-limit error instead of retrying.
            return webpage, handle

        prefix, identifier = match.group('prefix', 'id')
        query = {'platform': 'web'}
        if prefix.upper() == 'BV':
            query['bvid'] = 'BV' + identifier
        else:
            query['aid'] = identifier
        headers = {**self.geo_verification_headers(), 'Referer': handle.url}
        payload = self._download_json(
            'https://api.bilibili.com/x/web-interface/wbi/view/detail', video_id,
            note='Downloading video metadata for page compatibility',
            query=self._sign_wbi(query, video_id), headers=headers,
        )
        data = payload.get('data') or {}
        view = data.get('View') or {}
        if view.get('redirect_url'):
            # Upstream handles redirects to Bangumi and its access checks.
            return webpage, handle
        if payload.get('code') != 0 or not view.get('bvid') or not view.get('cid'):
            raise ExtractorError(
                f"Bilibili video metadata unavailable: {payload.get('message') or 'incomplete API response'}",
                expected=True,
            )

        # Keep upstream format selection, WBI signing, subtitles, multipart
        # handling, and paid-content checks. Supply only the missing metadata.
        state = {'videoData': view, 'upData': view.get('owner') or {}, 'tags': data.get('Tags') or []}
        return webpage + '\n<script>window.__INITIAL_STATE__=' + json.dumps(state) + ';</script>', handle
