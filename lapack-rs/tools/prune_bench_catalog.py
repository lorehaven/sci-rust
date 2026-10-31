#!/usr/bin/env python3
"""Drop generated catalog cases that do not compile (listed in
`benches/catalog/compile_skips.txt`) and regenerate until the bench builds."""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CRATE = os.path.dirname(HERE)
GEN = os.path.join(CRATE, "benches", "catalog", "generated.rs")
SKIPS = os.path.join(CRATE, "benches", "catalog", "compile_skips.txt")


def main():
    for _ in range(12):
        subprocess.run([sys.executable, os.path.join(HERE, "gen_bench_catalog.py")], check=True)
        out = subprocess.run(["cargo", "check", "--bench", "catalog", "--message-format=json"],
                             cwd=CRATE, capture_output=True, text=True).stdout
        lines = open(GEN).read().split("\n")
        starts = [(i + 1, re.match(r"fn case_(\w+)\(", l).group(1)) for i, l in enumerate(lines) if re.match(r"fn case_(\w+)\(", l)]
        bad = {}
        for l in out.splitlines():
            try:
                m = json.loads(l)
            except ValueError:
                continue
            if m.get("reason") != "compiler-message" or m["message"]["level"] != "error":
                continue
            for sp in m["message"]["spans"]:
                if sp["file_name"].endswith("generated.rs") and sp["is_primary"]:
                    ln = sp["line_start"]
                    name = None
                    for st, nm in starts:
                        if st <= ln:
                            name = nm
                    if name:
                        bad.setdefault(name, m["message"]["message"][:80])
        other = [m for m in (json.loads(l) for l in out.splitlines() if l.startswith("{"))
                 if m.get("reason") == "compiler-message" and m["message"]["level"] == "error"
                 and not any(sp["file_name"].endswith("generated.rs") for sp in m["message"]["spans"])]
        if other:
            print("errors outside generated.rs:", other[0]["message"]["rendered"][:600])
            return 1
        if not bad:
            print("catalog compiles")
            return 0
        with open(SKIPS, "a") as fh:
            for k, why in sorted(bad.items()):
                fh.write(f"{k}\t{why}\n")
        print(f"pruned {len(bad)} cases")
    return 1


if __name__ == "__main__":
    sys.exit(main())
