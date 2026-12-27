# Changelog

## 0.1.0 (unreleased)

- Found the Atlas nonlinear optimization library.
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
- Slice 2: migrate the Levenberg-Marquardt family from `coeus-optim`
  (`daedalus::least_squares`, Daedalus #2): the `LeastSquaresProblem`
  contract, the Marquardt-scaled damped Gauss-Newton core, the bounded
  variant as a `Bounded` constraint policy over the same core (absorbing
  `levenberg_marquardt_bounded`), the batched driver, and the
  identifiability diagnostics. Damping is a policy type
  (`MarquardtScaling`); consumers re-point by changing an import.
- Record the crates.io package identity (`daedalus-optim`, library name
  `daedalus`) in ADR 0002, and carry the founding backlog in `backlog.md`.
