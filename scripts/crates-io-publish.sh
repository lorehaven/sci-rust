#!/bin/sh
# Publishes every crate of the workspace to crates.io, in dependency order (`cargo publish --workspace` waits for each
# crate to appear in the index before the next one). Needs `cargo login` done beforehand. Versions cannot be deleted
# from crates.io afterwards, only yanked, so the working tree must be clean and CONFIRM=yes must be set.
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
cargo publish --workspace
echo "published; tag the release, e.g. git tag v$(cargo metadata --no-deps --format-version 1 | python3 -c 'import json,sys; print(json.load(sys.stdin)["packages"][0]["version"])')"
