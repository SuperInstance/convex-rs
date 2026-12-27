# Changelog

## 0.1.3

Hardening release: version 0.1.2->0.1.3; README install snippet version synced; README related-crates cross-links; CI: fmt + clippy --all-targets + timeout/concurrency caps. Includes the 0.1.2 bump, which was pushed but never published (dirty Cargo.lock).

## 0.1.1

- Simplex: now two-phase. Infeasible problems no longer report `converged`, negative right-hand sides work, and duals are correct.
- QP: equality constraints are honoured (they were ignored), multipliers are correct, and `converged` means the KKT conditions hold.
- Interior point: the barrier gradient had the wrong sign and could report convergence far from the minimum. `LogBarrier::eval` is now `-sum ln(-g)`.
- Projections onto halfspaces, affine sets and polyhedra returned the point unchanged.
- Lasso and proximal gradient now test the right optimality measure.
- `allocate` solves with the constraints instead of clipping afterwards. `proportional_fair` says when a share breaks a budget.
- NaN and impossible input no longer panics or counts as success.
- Licence is now MIT.
