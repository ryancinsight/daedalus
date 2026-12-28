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

## Flat joint evaluations

`daedalus::wolfe::minimize` accepts a mutable closure that returns cost and fills
the gradient in one pass. Set the memory and tolerances in `LbfgsConfig` and
pass `SearchOptions` to choose bounded Armijo or strict strong Wolfe. The
latter brackets by expansion and interval subdivision. It never accepts a
step on sufficient decrease alone. The original `lbfgs` entry point retains
its own fallback contract.

A zero history setting on this entry point disables all pair updates.
`Outcome::Stalled` retains the last accepted parameters when the trial
budget runs out. Treat it as an unconverged result. With relative gradient
stopping enabled, compare the gradient two-norm divided by the larger of 1
and the parameter two-norm to the gradient tolerance. The report field
continues to give the infinity norm. Step and cost stops now report this
norm at the accepted point.

The bounded driver uses at most five length-n vectors, two length-mn history buffers
and two length-m vectors. The correction capacity m is capped at the number of
steps that can affect another direction. A zero iteration budget uses only
the initial parameters and gradient. The joint evaluator
owns any problem-specific workspace. Repeated directions use
`History::direction_in` with the same coefficient buffer.
