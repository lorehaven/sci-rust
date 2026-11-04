---
title: Regenerating the docs
parent: Guides
nav_order: 5
---

# Regenerating the docs

The API reference (everything under `crates/*/api*.md`) and the data-driven performance pages (`performance/num-rs.md`, `performance/lapack-rs.md`) are generated; do not edit them by hand.

```sh
python3 scripts/gen-docs.py             # runs rustdoc (nightly) and rewrites the pages
python3 scripts/gen-docs.py --no-rustdoc   # reuses target/doc/*.json
anvil docs check                        # front matter, navigation, links
anvil docs build                        # the site, to target/docs
```

## How it works

1. `cargo +nightly rustdoc -p <crate> --lib -- -Z unstable-options --output-format json` writes `target/doc/<lib>.json`.
2. `scripts/rustdoc_model.py` loads the JSON, finds each item's **public paths** (following `pub use` through private modules), and renders signatures from the types: generics, bounds and `where` clauses included.
3. `scripts/gen-docs.py` writes one page per source module (`api-<module>.md`) with, per item: the path, the signature, the item's own documentation (its first paragraph is the purpose), a table of the parameters with their types, and the return type. For `lapack-rs` the module documentation (Purpose, Arguments, Errors, Returns) is placed with the routine, together with the four precision variants and their time in the bench catalog.
4. The performance pages read `num-rs/perf/results.csv`, `num-rs/perf/machine.txt` and `lapack-rs/perf/results.csv`.

Because purpose, input and output come from the code's documentation, improving a function's page means improving its doc comment, then regenerating. `docs/_reports/stats.json` records the counts of the last run; `docs/_reports/docs.md` lists what the generation could not do and what looks wrong.
