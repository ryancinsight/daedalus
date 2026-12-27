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
//! when the parameters carry box bounds ([`ParameterBounds`]).
//!
//! The family migrated from `coeus-optim` (Daedalus #2): nothing in it
//! touches an autodiff tape, graph, or parameter inventory — it is an
//! objective-driven core, and its home is here. Coeus keeps only the
//! autodiff coupling *over* this core (an autograd-supplied Jacobian is a
//! Coeus adapter, coeus #789).

mod bounded;
mod config;
mod damped;
mod problem;
mod solver;

pub use bounded::levenberg_marquardt_bounded;
pub use config::{
    ActiveBound, LeastSquaresReport, LevenbergMarquardtConfig, ParameterBounds, Termination,
};
pub use problem::{LeastSquaresProblem, ProblemError};
pub use solver::{
    DampingPolicy, LeastSquaresScalar, MarquardtScaling, SolverError, levenberg_marquardt,
};
