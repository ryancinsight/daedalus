//! Scalar (non-kernel) utilities the substrate contract does not expose.
//!
//! The slice kernels — dot products, scaled accumulation, norms — live in
//! the leto substrate (`leto_ops::Scalar` / `leto_ops::RealScalar`) since
//! the slice-1 re-base; this module keeps only the one scalar quantity that
//! contract does not carry: machine epsilon, from which the Wolfe driver's
//! default tolerances and the relative curvature guard derive their
//! working-precision floor.

use eunomia::{FloatElement, NumericElement};

/// Machine epsilon of `T`, obtained through the scalar's own round-trip.
///
/// Neither Eunomia's element traits nor the leto scalar contract exposes an
/// epsilon associated constant on the `RealScalar` surface, so this derives
/// it by bisection on the round-tripped value — exact for IEEE binary
/// formats and evaluated once per construction, not per iteration.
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
    use super::machine_epsilon;

    #[test]
    fn machine_epsilon_matches_the_ieee_constants() {
        assert_eq!(machine_epsilon::<f32>().to_bits(), f32::EPSILON.to_bits());
        assert_eq!(machine_epsilon::<f64>().to_bits(), f64::EPSILON.to_bits());
    }
}
