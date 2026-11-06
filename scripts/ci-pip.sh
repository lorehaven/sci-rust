#!/bin/sh
# Installs Python packages for a step:  sh scripts/ci-pip.sh install SPEC...
#
# With a python3 that has pip they go to the user site (--break-system-packages where the distribution insists). With a python3
# that has none (a stripped venv such as the image's /opt/numpy) a virtual environment is made in target/ci/venv - without pip,
# which needs no ensurepip - and installed into by the pip of the system Python, brought by the package manager when the job
# is root. Steps put the environment on PATH with `. scripts/ci-pyenv.sh`. Nothing is installed into the image's own Python.
set -eu
[ "${1:-}" = install ] || { echo "usage: ci-pip.sh install SPEC..." >&2; exit 2; }
shift

if python3 -m pip --version >/dev/null 2>&1; then
  python3 -m pip install --quiet --user "$@" 2>/dev/null \
    || python3 -m pip install --quiet --user --break-system-packages "$@"
  exit
fi

venv=target/ci/venv
if [ ! -x "$venv/bin/python3" ]; then
  python3 -m venv --without-pip "$venv" \
    || { echo "ci-pip: $(command -v python3) has no pip and cannot make a virtual environment" >&2; exit 1; }
fi

driver=
for py in /usr/bin/python3 /usr/local/bin/python3; do
  if [ -x "$py" ] && "$py" -m pip --version >/dev/null 2>&1; then driver=$py; break; fi
done
if [ -z "$driver" ] && [ "$(id -u)" = 0 ]; then
  if command -v apt-get >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq python3-pip >/dev/null || true
  elif command -v apk >/dev/null 2>&1; then
    apk add --no-cache py3-pip >/dev/null || true
  fi
  for py in /usr/bin/python3 /usr/local/bin/python3; do
    if [ -x "$py" ] && "$py" -m pip --version >/dev/null 2>&1; then driver=$py; break; fi
  done
fi
[ -n "$driver" ] || { echo "ci-pip: no pip anywhere (and not root, or no package manager) to fill $venv" >&2; exit 1; }
"$driver" -m pip --python "$venv/bin/python3" install --quiet "$@"
