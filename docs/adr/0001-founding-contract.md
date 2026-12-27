# ADR 0001: Founding optimization contract

- Status: Accepted
- Date: 2026-12-27

This decision governs the initial Daedalus implementation; Atlas-wide ownership change awaits the separate Atlas ADR.

## Decision

Each Atlas shared component has exactly one owner. This decision repurposes the previously provisional Daedalus name for optimization; parametric geometric modeling remains Gaia’s responsibility. Daedalus owns nonlinear optimization: objective-value/gradient-driven iteration, optimizers, line searches, and convergence/termination. Athena owns equation solving (`Ax = b`, `F(x) = 0`), residual-driven iterations and linear least squares (LSQR/LSMR). Nonlinear least-squares fitting (Gauss–Newton, Levenberg–Marquardt) belongs in Daedalus. Objective-driven Jacobian-free Newton–Krylov owns its outer Newton iteration here and delegates only the inner linear solve to Athena. Coeus supplies autodiff and training-side first-order methods used as NN training rules. Leto supplies dense linear algebra.

## First migration

The original MIT/Apache-2.0 code and tests come from Ryan Clanton's Leto commit `6e78297035fd9f7c2e8f7b24bc9607a44848f7f7` (`crates/leto-ops/src/application/optimization/lbfgs`) and Coeus commit `c3945ae09c8d565f7997d1c8fa173c116b491bae` (`crates/coeus-optim/src/lbfgs`, objective contract and dense helpers from the same crate).

The public Armijo path preserves its externally owned f64 history, lazy ring allocation and fixed curvature acceptance threshold. The Wolfe path preserves its monomorphized objective contract, eagerly dimensioned workspace, distinct positivity and Hessian scaling policies, caller-visible termination taxonomy and domain/error handling, with strong Wolfe search and Armijo fallback. The distinct cores remain separate in this founding slice: combining them without preserving separate signed-zero arithmetic, curvature policies, fallback scaling and input/ownership contracts risks numerical and API changes. Shared numeric types come directly from Eunomia in the objective-driven path, rather than a Coeus backend trait. Its finite check uses Eunomia's working-precision predicate instead of an f64 maximum cast (which can round to infinity for f32).

The small slice reductions are optimizer-internal recurrence operations, not a public dense-linalg provider. Future consolidation should reuse a shared allocation-conscious vector/core interface after differential testing, and must not introduce redundant provider APIs.

## Migration sequence

1. Qualify the initial crate, including both original test suites, then publish only after approval.
2. Accept the Atlas ownership ADR; migrate consumers to the exact published Daedalus APIs.
3. Deprecate and remove both old L-BFGS copies after compatibility validation. Preserve Coeus training rules and Athena equation-solving ownership.


## Known inherited limitations

The founding migration does not claim to resolve all inherited numerical edge cases. Armijo history shape enforcement on later pushes is a debug assertion, and non-finite curvature can be accepted by its existing comparison. The Wolfe driver may return its previous gradient norm on step/cost termination, and its positive-slope bracketing policy merits further review. These are separate follow-up correctness changes; no behavior is silently changed here except the documented finite-predicate correction.
