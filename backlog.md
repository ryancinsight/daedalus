# Daedalus backlog

## Carried defects

- **DAEDALUS-CURVATURE-CUTOFF (from leto #494) — resolved in slice 1.**
  The founding Armijo port's `LbfgsMemory::push` accepted a pair only when
  `sᵀy > 1e-12` — an absolute cutoff inherited from leto. Near a minimum on
  an ill-conditioned problem, valid pairs fall under it, the history
  starves, and the default `daedalus::armijo::minimize` configuration could
  stall at ‖g‖∞ ≈ 4e-6 (leto #494's cond-1e4 quadratic; filed in Daedalus
  as #5). Slice 1 fixes this in the shared history core
  (`daedalus::history::History`): the default acceptance policy is now
  `RelativeCurvature` (`sᵀy > ε·‖s‖·‖y‖`, ε the working precision), which
  is scale-invariant. `AbsoluteCurvature::legacy()` retains the founding
  `1e-12` cutoff exactly, for regression comparison only; the legacy-driver
  test reproduces the stall, and the relative-policy oracle tests converge
  past it at f32 and f64 with zero rejected pairs. No further action; this
  entry is the record.

## Recorded follow-ups

- **Driver unification — done in slice 1.** `daedalus::armijo` and
  `daedalus::wolfe` shared the two-loop recursion but not an
  implementation. They now sit on the one history core in
  `daedalus::history` (`History<T, S: HistoryStorage, C: CurvaturePolicy>`,
  with `DynHistory` and `StaticHistory` storage), while keeping their
  documented divergent shell semantics: lazy storage and first-step
  scaling on the Armijo side; eager `preallocate`, Barzilai–Borwein
  initial scaling, the strong-Wolfe search, and the termination taxonomy
  on the Wolfe side. Both ported suites pass unchanged in their
  assertions.
- **Leto substrate re-base — done in slice 1.** The founding port carried
  a private dense-helper module (`src/dense.rs`, the atlas's fourth copy
  of the slice kernels). It is deleted; all slice arithmetic runs on the
  leto substrate's scalar contract (`leto_ops::RealScalar`, with
  `dot_slice` / `axpy_slice` / `scale_slice` routed through hermes-simd),
  and `daedalus::ObjectiveScalar` is a blanket implementation over
  `RealScalar`. The one retained local helper is the bisection
  `machine_epsilon` in `src/scalar.rs`, because the `RealScalar` surface
  exposes no epsilon constant.
- **Migration slice 2 (Atlas ADR 0079).** The `minimize` family and
  `least_squares` (Gauss–Newton / Levenberg–Marquardt, incl. the bounded
  variant) migrate from `coeus-optim` (Daedalus #2, #3); Coeus issues
  #749 and #787–#790 travel with that code, and #789 stays in Coeus
  re-scoped as the autodiff→Jacobian adapter over the Daedalus core.
- **Consumer migration and deprecation.** After Daedalus publishes,
  re-point the consumers (ritk registration and diffusion fitting, CFDrs
  calibration, kwavers FWI, helios) and deprecate and remove the old
  L-BFGS copies in leto-ops and coeus-optim (Daedalus #1). leto-ops must
  not consume Daedalus back: its optimization module is deleted, not
  re-pointed, keeping the dependency graph acyclic.
- **Bounded L-BFGS (L-BFGS-B).** Neither founding implementation has
  bound support. A bounded variant is new work, commissioned explicitly,
  not a migration item.
- **Publication.** `daedalus-optim` 0.1.0 is not yet published; publishing
  needs a crates.io token with publish scopes (see ADR 0002).
