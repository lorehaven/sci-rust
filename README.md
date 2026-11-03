# sci-rust

SciRust monorepo

## Pipeline

`.conveyor.toml` is the [conveyor](../forge) pipeline of the repository, in the shape of `../quench` and `../forge`. Every
stage can be run by itself (`conveyor run lorehaven/sci-rust --stage lint,test --wait`, or "run with parameters" in the UI):

| stage | what | runs on | artifacts |
|---|---|---|---|
| `format` | `anvil format --check` (rustfmt on the nightly toolchain) | push, pull request | |
| `lint` | `anvil lint --all-targets --deny-warnings` (clippy) | push, pull request | |
| `deps` | `anvil machete`, `audit`, `deny` (`deny.toml`) | push, pull request | |
| `build` | `anvil build --all`, after the three above | push, pull request | |
| `test` | `anvil test --all`, doctests included; the Fortran parity tests are left out here | push, pull request | |
| `coverage` | `cargo llvm-cov` over the workspace, with the parity tests when the reference can be fetched (15-20 minutes) | nightly; by name | `lcov.info`, `coverage.txt` |
| `lapack-parity` | every routine against the reference Fortran LAPACK, bit for bit, in release mode | nightly (02:00 Warsaw); by name | `target/ci/lapack-parity.log`, `lapack-parity-summary.txt` |
| `lapack-bench` | the full catalog (2284 cases, Rust against Fortran `-O3`), its report, and the comparison with `lapack-rs/perf` | nightly, after `lapack-parity` and `coverage`; by name | `target/perf/lapack/`: `catalog.tsv`, `report/{report.md,report.html,results.csv}`, `perf-diff.md`, `not-compared.txt`, `machine.txt` |

`scripts/ci-lapack-reference.sh` fetches the reference LAPACK at the commit `lapack-rs/README.md` names into `external/lapack` and
installs `gfortran` and `python3` if the image lacks them; `scripts/ci-lapack-parity.sh` and `scripts/ci-lapack-bench.sh` are the two
nightly jobs of the `lapack` service (`numpy` and `scipy` get `<service>-parity` and `<service>-bench` stages of their own
when their ports are there), and run the same way on a developer's machine (`CATALOG_FILTER=dgemm sh scripts/ci-lapack-bench.sh` times one
routine). `lapack-rs/tools/perf_compare.py` compares two `results.csv`.

The repository's GitHub webhook points at `https://ennor.ddns.net/conveyor/api/v1/webhooks/github` for `push` and `pull_request`
events, with content type `json` (as `../quench` and `../forge` have it): any other value makes GitHub send form-encoded bodies,
which conveyor answers with `400`.
