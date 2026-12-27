//! Verification of the shared history core: the acceptance policies, the
//! shape contract, storage parity, and the leto #494 oracle (the
//! cond-1e4 quadratic the absolute cutoff stalled on), driven through a
//! test-local Armijo loop that mirrors the Armijo shell's `minimize`.

use eunomia::{FloatElement, NumericElement};
use leto_ops::RealScalar;

/// Bit patterns of a vector's entries, for the exact-equality claims
/// these tests make (storage parity, steepest descent).
fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|value| value.to_bits()).collect()
}

use super::{
    AbsoluteCurvature, CurvaturePolicy, DynHistory, History, HistoryError, PositiveCurvature,
    RelativeCurvature, StaticHistory,
};

#[test]
fn relative_policy_accepts_positive_curvature_at_any_scale() {
    let policy = RelativeCurvature;
    // A healthy pair: curvature comparable to ‖s‖·‖y‖.
    assert!(policy.accepts(0.5, 1.0, 1.0));
    // The same geometry at a tiny scale — the pair the absolute cutoff
    // rejected near a minimum: sᵀy = 1e-13 with ‖s‖·‖y‖ = 1e-13.
    assert!(policy.accepts(1e-13, 1e-6, 1e-7));
    // Numerically orthogonal: curvature at the noise floor of the ratio.
    assert!(!policy.accepts(1e-18, 1.0, 1.0));
    // Non-positive curvature is never accepted.
    assert!(!policy.accepts(0.0, 1.0, 1.0));
    assert!(!policy.accepts(-1.0, 1.0, 1.0));
}

#[test]
fn absolute_policy_reproduces_the_legacy_cutoff() {
    let policy = AbsoluteCurvature::legacy();
    assert_eq!(policy.threshold().to_bits(), (1e-12_f64).to_bits());
    assert!(!policy.accepts(1e-13, 1e-6, 1e-7));
    assert!(policy.accepts(1e-11, 1.0, 1.0));
}

#[test]
fn positive_policy_accepts_any_positive_curvature() {
    let policy = PositiveCurvature;
    assert!(policy.accepts(1e-300, 1.0, 1.0));
    assert!(!policy.accepts(0.0, 1.0, 1.0));
    assert!(!policy.accepts(-1e-300, 1.0, 1.0));
}

#[test]
fn push_reports_shape_errors_and_leaves_the_history_unchanged() {
    let mut history = History::new(DynHistory::new(4), RelativeCurvature);
    assert_eq!(
        history.push(&[1.0, 2.0], &[1.0]),
        Err(HistoryError::PairLengthMismatch {
            step: 2,
            difference: 1
        })
    );
    assert_eq!(history.push(&[1.0, 0.0], &[1.0, 0.0]), Ok(true));
    assert_eq!(
        history.push(&[1.0, 0.0, 0.0], &[1.0, 0.0, 0.0]),
        Err(HistoryError::DimensionMismatch {
            expected: 2,
            actual: 3
        })
    );
    assert_eq!(history.len(), 1, "a failed push must not store anything");
    // The recorded pair still drives a direction.
    let mut direction = [0.0, 0.0];
    history.direction(&[0.5, -0.25], &mut direction);
    assert!(direction.iter().all(|value| value.is_finite()));
}

#[test]
fn empty_history_direction_is_steepest_descent() {
    let history = History::new(DynHistory::new(4), RelativeCurvature);
    let mut direction = [0.0; 3];
    history.direction(&[1.0, -2.0, 0.5], &mut direction);
    assert_eq!(bits(&direction), bits(&[-1.0, 2.0, -0.5]));
}

#[test]
fn static_history_matches_dynamic_history() {
    let pairs: [([f64; 2], [f64; 2]); 5] = [
        ([1.0, 0.5], [2.0, 1.0]),
        ([0.5, -1.0], [1.0, -1.5]),
        ([-0.25, 0.75], [-0.5, 1.25]),
        ([0.9, 0.1], [1.7, 0.4]),
        ([0.3, -0.6], [0.8, -0.9]),
    ];
    let mut dynamic = History::new(DynHistory::new(3), RelativeCurvature);
    let mut fixed = History::new(StaticHistory::<f64, 3>::new(), RelativeCurvature);
    for (step, difference) in &pairs {
        assert_eq!(dynamic.push(step, difference), Ok(true));
        assert_eq!(fixed.push(step, difference), Ok(true));
    }
    assert_eq!(dynamic.len(), 3);
    assert_eq!(fixed.len(), 3);
    let gradient = [0.3, -0.7];
    let mut dynamic_direction = [0.0; 2];
    let mut fixed_direction = [0.0; 2];
    dynamic.direction(&gradient, &mut dynamic_direction);
    fixed.direction(&gradient, &mut fixed_direction);
    assert_eq!(bits(&dynamic_direction), bits(&fixed_direction));
}

/// One Armijo backtracking search along `direction` from `x`: returns
/// the accepted step, the trial point, and the objective there, or
/// `None` when no step in the halving budget gives sufficient decrease.
fn armijo_step<T: RealScalar>(
    value: &dyn Fn(&[T]) -> T,
    x: &[T],
    fx: T,
    gradient: &[T],
    direction: &[T],
    first_step: T,
) -> Option<(T, Vec<T>, T)> {
    let directional = T::dot_slice(gradient, direction);
    let c1 = <T as FloatElement>::from_f64(1e-4);
    let half = <T as FloatElement>::from_f64(0.5);
    let mut step = first_step;
    let mut trial = x.to_vec();
    for _ in 0..30 {
        for (slot, (xi, di)) in trial.iter_mut().zip(x.iter().zip(direction.iter())) {
            *slot = *xi + step * *di;
        }
        let trial_cost = value(&trial);
        if trial_cost <= fx + c1 * step * directional {
            return Some((step, trial, trial_cost));
        }
        step *= half;
    }
    None
}

/// Outcome of the test-local driver below.
struct Run {
    iterations: usize,
    converged: bool,
    rejected: usize,
    gradient_norm: f64,
}

/// The leto #494 oracle problem, driven through the shared core by an
/// Armijo loop mirroring the Armijo shell's `minimize`: the 50-D diagonal
/// quadratic with eigenvalues log-spaced from 1 to 1e4, started at the
/// ones vector, `f` scaled by `scale`, with `gtol` the (caller-scaled)
/// gradient tolerance.
fn run_cond_quadratic<T: RealScalar>(scale: f64, gtol: f64, max_iters: usize) -> Run {
    let n = 50;
    let eigenvalues: Vec<T> = (0..50_u32)
        .map(|i| {
            let exponent = 4.0 * f64::from(i) / 49.0;
            <T as FloatElement>::from_f64(10f64.powf(exponent))
        })
        .collect();
    let scale_t = <T as FloatElement>::from_f64(scale);
    let gtol_t = <T as FloatElement>::from_f64(gtol);
    let value = |x: &[T]| -> T {
        let mut sum = T::ZERO;
        for (xi, di) in x.iter().zip(eigenvalues.iter()) {
            sum += *di * *xi * *xi;
        }
        scale_t * <T as FloatElement>::from_f64(0.5) * sum
    };
    let gradient_of = |x: &[T]| -> Vec<T> {
        x.iter()
            .zip(eigenvalues.iter())
            .map(|(xi, di)| scale_t * *di * *xi)
            .collect()
    };

    let mut x = vec![T::ONE; n];
    let mut fx = value(&x);
    let mut gradient = gradient_of(&x);
    let mut history = History::new(DynHistory::new(8), RelativeCurvature);
    let mut rejected = 0_usize;
    if T::abs_max_slice(&gradient) < gtol_t {
        return Run {
            iterations: 0,
            converged: true,
            rejected,
            gradient_norm: 0.0,
        };
    }
    for iteration in 1..=max_iters {
        let mut direction = vec![T::ZERO; n];
        history.direction(&gradient, &mut direction);
        let first_step = if history.is_empty() {
            (T::ONE / T::abs_max_slice(&gradient)).min(T::ONE)
        } else {
            T::ONE
        };
        let Some((_, trial, trial_cost)) =
            armijo_step(&value, &x, fx, &gradient, &direction, first_step)
        else {
            return Run {
                iterations: iteration,
                converged: T::abs_max_slice(&gradient) < gtol_t,
                rejected,
                gradient_norm: NumericElement::to_f64(T::abs_max_slice(&gradient)),
            };
        };
        let new_gradient = gradient_of(&trial);
        let step_vector: Vec<T> = trial
            .iter()
            .zip(x.iter())
            .map(|(new, old)| *new - *old)
            .collect();
        let difference: Vec<T> = new_gradient
            .iter()
            .zip(gradient.iter())
            .map(|(new, old)| *new - *old)
            .collect();
        match history.push(&step_vector, &difference) {
            Ok(true) => {}
            Ok(false) => rejected += 1,
            Err(error) => panic!("driver pairs are shape-consistent: {error}"),
        }
        x = trial;
        fx = trial_cost;
        gradient = new_gradient;
        if T::abs_max_slice(&gradient) < gtol_t {
            return Run {
                iterations: iteration,
                converged: true,
                rejected,
                gradient_norm: NumericElement::to_f64(T::abs_max_slice(&gradient)),
            };
        }
    }
    Run {
        iterations: max_iters,
        converged: false,
        rejected,
        gradient_norm: NumericElement::to_f64(T::abs_max_slice(&gradient)),
    }
}

#[test]
fn relative_curvature_converges_on_the_cond_1e4_quadratic_f64() {
    // leto #494: with the absolute cutoff this run stalls at
    // ‖g‖∞ ≈ 4e-6 with most pairs rejected. The relative guard must
    // converge to the driver's own tolerance with no rejections.
    let run = run_cond_quadratic::<f64>(1.0, 1e-8, 5000);
    assert!(
        run.converged,
        "must converge, ran {} iterations",
        run.iterations
    );
    assert_eq!(run.rejected, 0, "the relative guard rejects no valid pair");
    assert!(
        run.gradient_norm < 4e-6,
        "must pass the old stall point, ended at {}",
        run.gradient_norm
    );
}

#[test]
fn relative_curvature_converges_on_the_cond_1e4_quadratic_f32() {
    // The same oracle at single precision, with the tolerance at the
    // f32-appropriate scale: it must still pass the 4e-6 stall point.
    let run = run_cond_quadratic::<f32>(1.0, 1e-6, 20000);
    assert!(
        run.converged,
        "must converge, ran {} iterations",
        run.iterations
    );
    assert_eq!(run.rejected, 0, "the relative guard rejects no valid pair");
    assert!(
        run.gradient_norm < 4e-6,
        "must pass the old stall point, ended at {}",
        run.gradient_norm
    );
}

#[test]
fn relative_curvature_iteration_counts_are_scale_invariant() {
    // Rescaling the objective (and the caller's tolerance with it) is a
    // change of units, not of problem: every scale must converge with no
    // pair rejected, and the iteration counts must agree up to the
    // floating-point trajectory noise that decimal rescaling itself
    // introduces. (Exact count identity is not a floating-point
    // property: leto #494's own reference run reports 1024 / 1069 / 1076
    // iterations at scales 1 / 1e-3 / 1e-6. The invariant the relative
    // guard provides is the acceptance behaviour — zero rejections at
    // every scale, where the absolute cutoff rejected most pairs and
    // stalled.)
    let counts: Vec<usize> = [1e6, 1.0, 1e-6]
        .iter()
        .map(|&scale| {
            let run = run_cond_quadratic::<f64>(scale, scale * 1e-8, 5000);
            assert!(run.converged, "scale {scale} must converge");
            assert_eq!(run.rejected, 0, "scale {scale} must reject no pair");
            run.iterations
        })
        .collect();
    let (min, max) = (
        *counts.iter().min().expect("three scales"),
        *counts.iter().max().expect("three scales"),
    );
    assert!(
        max - min <= min / 10,
        "counts across 1e±6 rescaling must agree within 10%: {counts:?}"
    );
}
