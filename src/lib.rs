#![deny(missing_docs)]

//! Nonlinear objective-driven optimization for the Atlas simulation stack.
//!
//! The Armijo API supports caller-driven curvature history; the Wolfe API
//! evaluates a smooth objective and its gradient as one contract. Both
//! sit on the shared curvature-history core in [`history`], and all slice
//! arithmetic runs on the leto substrate's scalar contract
//! (`leto_ops::RealScalar`).

pub mod armijo;
pub mod history;
pub mod objective;
mod scalar;
pub mod wolfe;

pub use objective::{Objective, ObjectiveError, ObjectiveScalar, SmoothObjective};
