#!/bin/bash
set -eo pipefail

# Preserve 1Panel's existing startup configuration and environment loading.
source /.env
cd /app
mode=${1:-}
if [[ ${EXEC_SCRIPT:-} != 'bash init.sh' ]]; then
    if [[ $mode == --check ]]; then
        printf 'Unexpected 1Panel startup command.\n' >&2
        exit 1
    fi
    exec bash -c "${EXEC_SCRIPT:?1Panel startup command is missing}"
fi

if [[ -f "$HOME/.local/bin/env" ]]; then
    source "$HOME/.local/bin/env"
fi
set -u

cache_root=/app/.cache/miobot-runtime
export FASTEMBED_CACHE_PATH=${FASTEMBED_CACHE_PATH:-$cache_root/fastembed}
export PLAYWRIGHT_BROWSERS_PATH=${PLAYWRIGHT_BROWSERS_PATH:-$cache_root/playwright}
python=${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python
started_ms=$(date +%s%3N)

report() {
    local now_ms
    now_ms=$(date +%s%3N)
    printf '[miobot-startup] +%sms %s\n' "$((now_ms - started_ms))" "$1"
}

needs_setup() {
    if [[ $mode == --check ]]; then
        report "Setup required: $1" >&2
        exit 1
    fi
    report "Preparing $1"
}

system_packages=(
    texlive-latex-recommended texlive-fonts-recommended texlive-xetex
    texlive-latex-extra texlive-pstricks texlive-lang-chinese ffmpeg
)
installed=$(dpkg-query -W -f='${db:Status-Status}\n' "${system_packages[@]}" 2>/dev/null || true)
if [[ $(grep -xc installed <<< "$installed" || true) != "${#system_packages[@]}" ]]; then
    needs_setup 'Debian packages'
    apt-get update
    DEBIAN_FRONTEND=noninteractive apt-get install -y "${system_packages[@]}"
fi
report 'Debian packages ready'

if ! command -v uv >/dev/null; then
    needs_setup 'uv'
    curl -fsSL https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi
if [[ ! -x $python ]] || ! uv sync --check --locked --offline --extra med >/dev/null 2>&1; then
    needs_setup 'locked Python dependencies'
    uv sync --locked --extra med
fi
report 'Python environment ready'

browser_plan=$("$python" -m playwright install --dry-run chromium --only-shell)
mapfile -t browser_dirs < <(sed -n 's/^ *Install location: *//p' <<< "$browser_plan")
browser_ready=true
if (( ${#browser_dirs[@]} == 0 )); then
    browser_ready=false
fi
for browser_dir in "${browser_dirs[@]}"; do
    if [[ ! -f "$browser_dir/INSTALLATION_COMPLETE" ]]; then
        browser_ready=false
        break
    fi
done
if [[ $browser_ready == false ]]; then
    needs_setup 'Playwright Chromium and FFmpeg'
    "$python" -m playwright install chromium --only-shell
fi
report 'Browser runtime ready'

if [[ $mode == --check ]]; then
    exit 0
fi
report 'Starting MioBot Python process'
exec "$python" main.py
