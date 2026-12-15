#!/bin/sh
# Prints, for each crate of the workspace, whether its name is still free on crates.io, or who owns it.
# Read-only: it asks the public crates.io API for the names only.
cd "$(dirname "$0")/.." || exit 1
rc=0
for name in $(cargo metadata --no-deps --format-version 1 | python3 -c \
  'import json,sys; print(" ".join(sorted(p["name"] for p in json.load(sys.stdin)["packages"])))'); do
  code=$(curl -s -o /dev/null -w "%{http_code}" -A "crate-name-check" "https://crates.io/api/v1/crates/$name")
  case "$code" in
    404) printf '%-28s free\n' "$name" ;;
    200) printf '%-28s taken (already on crates.io; fine only if it is yours)\n' "$name" ;;
    *)   printf '%-28s unknown (HTTP %s)\n' "$name" "$code"; rc=1 ;;
  esac
done
exit $rc
