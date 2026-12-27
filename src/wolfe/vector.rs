//! Dense vector primitives specific to the L-BFGS solver.
//!
//! The slice kernels every objective-driven solver shares live in the
//! leto substrate (`leto_ops::Scalar` / `leto_ops::RealScalar`); the
//! shared ones are bound here under the solver's local names, and this
//! leaf adds the scaled-norm helper, the solver's finiteness guards, and
//! the report constructor, so the solver and the line search share
//! exactly one implementation of each.

use eunomia::NumericElement;
use leto_ops::RealScalar;

use super::config::{LbfgsReport, LbfgsTermination};
use super::solver::LbfgsError;

/// Dot product, via the substrate kernel.
pub(crate) fn dot<T: RealScalar>(left: &[T], right: &[T]) -> T {
    T::dot_slice(left, right)
}

/// Euclidean norm, via the substrate dot kernel.
pub(crate) fn euclidean_norm<T: RealScalar>(values: &[T]) -> T {
    T::dot_slice(values, values).sqrt()
}

/// Infinity norm, via the substrate `abs_max_slice` reduction.
pub(crate) fn infinity_norm<T: RealScalar>(values: &[T]) -> T {
    T::abs_max_slice(values)
}

/// The scalar's finiteness predicate at its working precision.
pub(crate) fn is_finite<T: NumericElement>(value: T) -> bool {
    value.is_finite()
}

pub(crate) fn euclidean_norm_of_scaled<T: NumericElement>(direction: &[T], step_length: T) -> T {
    direction
        .iter()
        .fold(T::ZERO, |sum, value| {
            let scaled = step_length * *value;
            sum + scaled * scaled
        })
        .sqrt()
}

pub(crate) fn check_finite<T: NumericElement>(
    values: &[T],
    evaluation: &'static str,
    iteration: usize,
) -> Result<(), LbfgsError> {
    if values.iter().all(|value| is_finite(*value)) {
        Ok(())
    } else {
        Err(LbfgsError::NonFinite {
            evaluation,
            iteration,
        })
    }
}

pub(crate) fn check_finite_value<T: NumericElement>(
    value: T,
    evaluation: &'static str,
    iteration: usize,
) -> Result<(), LbfgsError> {
    if is_finite(value) {
        Ok(())
    } else {
        Err(LbfgsError::NonFinite {
            evaluation,
            iteration,
        })
    }
}

pub(crate) fn report<T>(
    parameters: Vec<T>,
    cost: T,
    gradient_norm: T,
    iterations: usize,
    termination: LbfgsTermination,
) -> LbfgsReport<T> {
    LbfgsReport {
        parameters,
        cost,
        gradient_norm,
        iterations,
        termination,
    }
}
