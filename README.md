# Daedalus

Atlas's shared nonlinear optimization library: nonlinear optimizers, line searches, and convergence and termination contracts.

## Ownership

Daedalus owns objective-driven nonlinear optimization (including Gauss–Newton and Levenberg–Marquardt fitting). Athena owns equation solving, residual-driven iteration, and linear least squares (LSQR/LSMR). Coeus owns automatic differentiation and training-specific first-order rules; Leto owns dense linear algebra; Gaia owns parametric geometry. In an objective-driven Newton–Krylov algorithm, Daedalus owns the outer iteration, Athena the inner linear solve. See [ADR 0001](docs/adr/0001-founding-contract.md).

## Founding L-BFGS APIs

- `daedalus::armijo::{minimize, LbfgsConfig, LbfgsMemory, LbfgsResult}`: preserves Leto’s f64 slice-based driver and externally driven memory (e.g. acoustic and elastic FWI).
- `daedalus::wolfe::{lbfgs, LbfgsConfig, LbfgsReport, LbfgsTermination, LbfgsError}`: preserves Coeus’s scalar-generic objective driver, strong Wolfe search plus Armijo fallback, and explicit termination/error contracts. Implement `daedalus::{Objective, SmoothObjective}`.

The registry name is `daedalus-optim` because `daedalus` is already taken; the Rust library name remains `daedalus`, following Prometheus.

The source migration records provenance and deliberate differences in ADR 0001. The upstream copies will be deprecated separately after publication; no upstream source changes are made in this slice.

## License

MIT OR Apache-2.0.
