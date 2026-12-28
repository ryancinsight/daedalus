# Changelog

## 0.1.0

- Found the Atlas nonlinear optimization library.
- Expose bounded Armijo and strong-Wolfe search for joint value and gradient closures. Reuse solver scratch and report the accepted point on exhaustion.
- Port the existing Armijo and strong-Wolfe L-BFGS APIs and their test suites.
- Slice 1: re-base all slice arithmetic on the leto substrate's scalar
  contract (`leto-ops` 0.60, `RealScalar`); `ObjectiveScalar` is now a
  blanket implementation over `RealScalar`, and the private dense-helper
  module is deleted.
- Slice 1: unify both L-BFGS drivers behind one curvature-history core
  (`daedalus::history`), generic over scalar, storage (`DynHistory` /
  `StaticHistory`), and curvature-acceptance policy. The default
  `RelativeCurvature` policy is scale-invariant and fixes the inherited
  absolute-cutoff stall (leto #494, Daedalus #5);
  `AbsoluteCurvature::legacy()` retains the founding `1e-12` cutoff for
  regression comparison. Pair shape errors are now checked `HistoryError`s
  in every build profile instead of a debug-only assertion.
- Record the crates.io package identity (`daedalus-optim`, library name
  `daedalus`) in ADR 0002, and carry the founding backlog in `backlog.md`.
