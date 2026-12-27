//! Dense host-slice arithmetic shared by the objective-driven solvers.
//!
//! One implementation of each primitive — dot products, scaled accumulation,
//! norms, the finiteness guard, machine epsilon — so L-BFGS and the
//! `minimize` family cannot drift apart on what "finite" or "the
//! gradient norm" means.

use eunomia::{FloatElement, NumericElement};

pub(crate) fn dot<T: NumericElement>(left: &[T], right: &[T]) -> T {
    left.iter()
        .zip(right.iter())
        .fold(T::ZERO, |sum, (a, b)| sum + *a * *b)
}

/// `target += scale * source`.
pub(crate) fn axpy<T: NumericElement>(scale: T, source: &[T], target: &mut [T]) {
    for (slot, value) in target.iter_mut().zip(source.iter()) {
        *slot += scale * *value;
    }
}

pub(crate) fn euclidean_norm<T: NumericElement>(values: &[T]) -> T {
    dot(values, values).sqrt()
}

pub(crate) fn infinity_norm<T: NumericElement>(values: &[T]) -> T {
    values.iter().fold(T::ZERO, |best, value| {
        let magnitude = value.abs();
        if magnitude > best { magnitude } else { best }
    })
}

/// Use Eunomia’s finiteness predicate at the working precision.
pub(crate) fn is_finite<T: NumericElement + FloatElement>(value: T) -> bool {
    value.is_finite()
}

/// Machine epsilon of `T`, obtained through the scalar's own round-trip.
///
/// `NumericElement` exposes no epsilon associated constant, so this derives it by
/// bisection on the round-tripped value — exact for IEEE binary formats and
/// evaluated once per construction, not per iteration.
pub(crate) fn machine_epsilon<T: NumericElement + FloatElement>() -> T {
    let mut epsilon = T::ONE;
    let two = <T as FloatElement>::from_f64(2.0);
    while T::ONE + epsilon / two > T::ONE {
        epsilon = epsilon / two;
    }
    epsilon
}

#[cfg(test)]
mod tests {
    use super::is_finite;

    #[test]
    fn finite_predicate_rejects_infinity_at_both_working_precisions() {
        assert!(is_finite(f32::MAX));
        assert!(is_finite(f64::MAX));
        assert!(!is_finite(f32::INFINITY));
        assert!(!is_finite(f32::NEG_INFINITY));
        assert!(!is_finite(f32::NAN));
        assert!(!is_finite(f64::INFINITY));
        assert!(!is_finite(f64::NEG_INFINITY));
        assert!(!is_finite(f64::NAN));
    }
}
