#!/bin/sh
# Publishes the crates of the workspace to crates.io one at a time, in dependency order, skipping those whose version
# is already there and waiting between uploads: crates.io limits new crates (a burst of five, then about one every ten
# minutes; the 429 answer names the time to retry). Needs `cargo login` done beforehand. Versions cannot be deleted from
# crates.io afterwards, only yanked, so the working tree must be clean and CONFIRM=yes must be set.
#
#   PUBLISH_PAUSE   seconds between two uploads of new crates (default 620)
set -e
cd "$(dirname "$0")/.." || exit 1
if [ -n "$(git status --porcelain)" ]; then
  echo "crates-io-publish: the working tree is not clean; commit first" >&2
  exit 1
fi
if [ "${CONFIRM:-}" != "yes" ]; then
  echo "crates-io-publish: set CONFIRM=yes to publish (this cannot be undone)" >&2
  exit 1
fi
pause="${PUBLISH_PAUSE:-620}"
# package name and version, in dependency order
order="scirust-core scirust-base-array scirust-fortran-array scirust-python-array scirust-lapack scirust-num scirust-sci"
version=$(cargo metadata --no-deps --format-version 1 | python3 -c 'import json,sys; print(json.load(sys.stdin)["packages"][0]["version"])')
uploaded=0
for name in $order; do
  if curl -fs -A "crate-publish-check" "https://crates.io/api/v1/crates/$name/$version" >/dev/null 2>&1; then
    echo "$name $version is already on crates.io; skipped"
    continue
  fi
  if [ "$uploaded" -gt 0 ]; then
    echo "waiting $pause s before the next new crate (crates.io rate limit)"
    sleep "$pause"
  fi
  # a 429 names the time to retry; try again a few times after a pause
  attempt=1
  until cargo publish -p "$name"; do
    if [ "$attempt" -ge 3 ]; then
      echo "crates-io-publish: $name failed $attempt times; stopping (rerun later: finished crates are skipped)" >&2
      exit 1
    fi
    attempt=$((attempt + 1))
    echo "retrying $name in $pause s (attempt $attempt)"
    sleep "$pause"
  done
  uploaded=$((uploaded + 1))
done
echo "published; tag the release, e.g. git tag v$version"
