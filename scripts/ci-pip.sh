#!/bin/sh
# Makes `python3 -m pip` work: pip is looked for, then brought by ensurepip, then by the package manager (as root). Ends the job
# with the reason if none can be had (an interpreter without pip and without ensurepip, such as a stripped venv).
set -eu

pip_ok() { python3 -m pip --version >/dev/null 2>&1; }
pip_ok && exit 0
python3 -m ensurepip --user >/dev/null 2>&1 || true
if ! pip_ok && [ "$(id -u)" = 0 ]; then
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq python3-pip >/dev/null || true
  elif command -v apk >/dev/null 2>&1; then
    apk add --no-cache py3-pip >/dev/null || true
  fi
fi
if ! pip_ok; then
  echo "ci-pip: $(command -v python3) has no pip and none could be installed" >&2
  exit 1
fi
