//! Nonlinear least-squares fitting.
//!
//! The objective contracts elsewhere in this crate evaluate a scalar cost
//! at trial points. Fitting a model to measurements is a different shape:
//! the residual vector is the primitive, its Jacobian exposes the
//! Gauss-Newton curvature approximation `JᵀJ ≈ H` that a bare gradient
//! hides, and progress is decided by re-evaluating the model at trial
//! points.
//!
//! This module owns that shape: define a [`LeastSquaresProblem`] and solve
//! it with [`levenberg_marquardt`] — or with [`levenberg_marquardt_bounded`]
//! when the parameters carry box bounds ([`ParameterBounds`]). Independent
//! problems sharing one shape run through [`batched_levenberg_marquardt`],
//! and [`diagnose_jacobian`]/[`diagnose_design`] report local
//! identifiability of a fitted model.
//!
//! The family migrated from `coeus-optim` (Daedalus #2): nothing in it
//! touches an autodiff tape, graph, or parameter inventory — it is an
//! objective-driven core, and its home is here. Coeus keeps only the
//! autodiff coupling *over* this core (an autograd-supplied Jacobian is a
//! Coeus adapter, coeus #789).

mod batch;
mod bounded;
mod config;
mod damped;
mod diagnostics;
mod problem;
mod solver;

#[cfg(test)]
mod tests;

pub use batch::{BatchedLeastSquaresProblem, BatchedSolverError, batched_levenberg_marquardt};
pub use bounded::levenberg_marquardt_bounded;
pub use config::{
    ActiveBound, LeastSquaresReport, LevenbergMarquardtConfig, ParameterBounds, Termination,
};
pub use diagnostics::{DesignDiagnosticError, diagnose_design, diagnose_jacobian};
pub use problem::{LeastSquaresProblem, ProblemError};
pub use solver::{
    DampingPolicy, LeastSquaresScalar, MarquardtScaling, SolverError, levenberg_marquardt,
};
