#![deny(missing_docs)]

//! Nonlinear objective-driven optimization for the Atlas simulation stack.
//!
//! The Armijo API supports caller-driven curvature history; the Wolfe API
//! evaluates a smooth objective and its gradient as one contract.

pub mod armijo;
mod dense;
pub mod objective;
mod scalar;
pub mod wolfe;

pub use objective::{Objective, ObjectiveError, ObjectiveScalar, SmoothObjective};
