"""Refresh MioBot's local Zhihu session via a user-operated browser window."""

import os
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import Error, sync_playwright

from app.zhihu_dl import LOCAL_COOKIE_FILE, LOGIN_COOKIE_NAMES


HOME = 'https://www.zhihu.com/'
SIGN_IN = HOME + 'signin'
LOGIN_TIMEOUT_SECONDS = 300


def save_cookies(cookies):
    # Write Netscape format, which the existing downloader already supports.
    # Replace the old file atomically so readers never see a partial session.
    output = tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', newline='\n', prefix='.zhihu-cookies-',
        suffix='.tmp', dir=LOCAL_COOKIE_FILE.parent, delete=False,
    )
    staged_path = Path(output.name)
    try:
        with output:
            output.write('# Netscape HTTP Cookie File\n')
            for cookie in cookies:
                domain = cookie['domain']
                output.write('\t'.join((
                    '#HttpOnly_' + domain if cookie['httpOnly'] else domain,
                    'TRUE' if domain.startswith('.') else 'FALSE',
                    cookie['path'],
                    'TRUE' if cookie['secure'] else 'FALSE',
                    str(max(0, int(cookie['expires']))),
                    cookie['name'],
                    cookie['value'],
                )) + '\n')
        os.replace(staged_path, LOCAL_COOKIE_FILE)
    finally:
        staged_path.unlink(missing_ok=True)


def main():
    try:
        with sync_playwright() as playwright:
            browser_options = {}
            if sys.platform == 'win32' and not Path(playwright.chromium.executable_path).is_file():
                browser_options['channel'] = 'msedge'
            browser = playwright.chromium.launch(headless=False, **browser_options)
            try:
                context = browser.new_context()
                page = context.new_page()
                page.goto(SIGN_IN, wait_until='domcontentloaded', timeout=45_000)
                print('Sign in to Zhihu in the opened window. The session will be saved automatically.', flush=True)
                deadline = time.monotonic() + LOGIN_TIMEOUT_SECONDS
                while time.monotonic() < deadline and not page.is_closed():
                    # Only read first-party cookies applicable to Zhihu's home
                    # page, from the dedicated session created by this script.
                    cookies = context.cookies([HOME])
                    if any(cookie['name'] in LOGIN_COOKIE_NAMES and cookie['value'] for cookie in cookies):
                        save_cookies(cookies)
                        print(f'Zhihu session saved to {LOCAL_COOKIE_FILE}', flush=True)
                        return 0
                    page.wait_for_timeout(750)
                print('Login window closed or timed out. Existing cookie file was not replaced.', flush=True)
                return 1
            finally:
                browser.close()
    except (Error, OSError):
        # Browser exception details can include data from the session.
        print('Could not open Zhihu or save its session. Check the browser, network and config directory.', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
