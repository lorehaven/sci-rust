#!/bin/sh
# Creates the work directory the translation scripts read and write.
set -e
here=$(cd "$(dirname "$0")" && pwd)
work=/tmp/lapack-rs-translate
mkdir -p "$work/gen" "$work/f90"
cp -r "$here/split" "$work/"
echo "work directory ready: $work"
