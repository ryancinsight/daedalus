# ADR 0002: crates.io package identity

- Status: Accepted
- Date: 2026-12-27

## Context

The `daedalus` package name on crates.io is owned by an unrelated
project. Cargo does not permit this repository to publish as `daedalus`,
and consumers would otherwise resolve the unrelated implementation. This
is the same situation Themis (atlas `themis` → `themis-topology`) and
Prometheus (`prometheus` → `prometheus-kinetics`) already settled.

## Decision

Publish this repository as `daedalus-optim` and set the library target
name to `daedalus`. Consumers declare
`daedalus = { package = "daedalus-optim", ... }`, preserving Rust paths
(`daedalus::armijo`, `daedalus::wolfe`, `daedalus::history`) while binding
Cargo resolution to the correct package.

This ADR decides package identity only. The founding scalar question is
not part of it: slice 1 separately re-based the crate's scalar contract
on `leto_ops::RealScalar` (see `daedalus::ObjectiveScalar`), superseding
the dependency-free scalar sketch in the superseded local founding
draft.

## Alternatives

Requesting transfer of the `daedalus` name depends on unrelated owners
and provides no bounded release path; it is rejected, as in the Themis
precedent. Publishing under a different library name would break the
Atlas naming convention and every planned consumer path for no benefit.

## Verification

`cargo package --locked` must normalize the package as
`daedalus-optim 0.1.0` with library target `daedalus`. The manifest
already carries both halves of the decision: `[package] name =
"daedalus-optim"` and `[lib] name = "daedalus"`.
