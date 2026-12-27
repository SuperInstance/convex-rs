# Thor proving ground — convex-rs 0.1.1

Measured 2026-12-26 (AKST) on two boxes, `CARGO_BUILD_JOBS=2`, sequential:
ProArt (WSL, x86_64, cargo 1.93.1) and Jetson AGX Thor (aarch64, cargo 1.100.1).
Reproduce: `cargo run --example proving_ground` (deterministic, seeded/fixed inputs).

| check | ProArt | Thor |
|---|---|---|
| tests passed | 99 | 99 |
| test exit | 0 | 0 |
| clippy --all-targets -D warnings exit | 0 | 0 |
| fmt --check exit | 0 | 0 |
| cargo test wall (incl. compile/contention) | 51s | 25s |

Proving-ground example output (parity: **MATCH**):

```
ProArt: PROVING convex-rs x0=0.500000 x1=2.000000 value=-4.500000 checksum=-2000000
Thor:   PROVING convex-rs x0=0.500000 x1=2.000000 value=-4.500000 checksum=-2000000
```

License: MIT (manifest + LICENSE file checked). Metadata: homepage,
documentation (docs.rs), readme, keywords, categories completed 2026-12-26.
