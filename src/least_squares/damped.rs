//! Damped normal-equation steps and the dense products behind them.
//!
//! The step machinery of [`super::solver`]: forming `JᵀJ` and `Jᵀr`,
//! solving `(JᵀJ + λ · diag(scale)) δ = -Jᵀr` through the leto substrate's
//! Cholesky solve with damping raised until the system is solvable, and
//! embedding a free-set step back into the full parameter vector.

use eunomia::FloatElement;
use leto::{Array1, Array2};
use leto_ops::cholesky_solve;

use super::config::LevenbergMarquardtConfig;
use super::solver::{DampingPolicy, LeastSquaresScalar, SolverError};

/// Damping is abandoned past this factor; beyond it the step is numerically a
/// zero-length gradient step and further increases cannot recover a solve.
const MAX_DAMPING_EXPONENT: u32 = 30;

/// The damped step over the free parameters, embedded in a full-length
/// vector whose pinned entries are zero.
///
/// With nothing pinned this is exactly the full-system damped solve: the
/// reduced system is the full system, entry for entry.
pub(super) fn solve_step<T, D>(
    normal_matrix: &[T],
    gradient: &[T],
    pinned: &[bool],
    parameter_count: usize,
    damping: &mut T,
    config: &LevenbergMarquardtConfig<T>,
    damping_policy: &D,
) -> Option<Vec<T>>
where
    T: LeastSquaresScalar,
    D: DampingPolicy<T>,
{
    let free: Vec<usize> = (0..parameter_count)
        .filter(|index| !pinned[*index])
        .collect();
    if free.len() == parameter_count {
        return solve_damped(
            normal_matrix,
            gradient,
            parameter_count,
            damping,
            config,
            damping_policy,
        );
    }
    // An empty free set cannot reach here: it would make the constraint's
    // stationarity measure zero, and the caller's gradient test fires first.
    let reduced_matrix: Vec<T> = free
        .iter()
        .flat_map(|row| {
            free.iter()
                .map(move |column| normal_matrix[row * parameter_count + column])
        })
        .collect();
    let reduced_gradient: Vec<T> = free.iter().map(|index| gradient[*index]).collect();
    let reduced_step = solve_damped(
        &reduced_matrix,
        &reduced_gradient,
        free.len(),
        damping,
        config,
        damping_policy,
    )?;
    let mut step = vec![T::ZERO; parameter_count];
    for (slot, value) in free.iter().zip(reduced_step) {
        step[*slot] = value;
    }
    Some(step)
}

/// Solve the damped system, raising damping until it is solvable.
///
/// Returns the step `δ`, or `None` once damping passes the cap without
/// producing a solvable system. `damping` is left at the value that worked, so
/// the caller's accept/reject update continues from it.
pub(super) fn solve_damped<T, D>(
    normal_matrix: &[T],
    gradient: &[T],
    parameter_count: usize,
    damping: &mut T,
    config: &LevenbergMarquardtConfig<T>,
    damping_policy: &D,
) -> Option<Vec<T>>
where
    T: LeastSquaresScalar,
    D: DampingPolicy<T>,
{
    let mut damped = vec![T::ZERO; parameter_count * parameter_count];
    let negative_gradient: Vec<T> = gradient.iter().map(|value| T::ZERO - *value).collect();

    let rhs = Array1::from_shape_vec([parameter_count], negative_gradient).ok()?;

    for _ in 0..MAX_DAMPING_EXPONENT {
        damped.copy_from_slice(normal_matrix);
        for index in 0..parameter_count {
            let diagonal = normal_matrix[index * parameter_count + index];
            damped[index * parameter_count + index] =
                diagonal + *damping * damping_policy.damping_scale(diagonal);
        }

        // The damped matrix is symmetric positive definite whenever damping is
        // positive and the Jacobian has full column rank, so Cholesky is the
        // correct factorization and its failure is the signal to raise damping.
        let matrix =
            Array2::from_shape_vec([parameter_count, parameter_count], damped.clone()).ok()?;
        if let Ok(step) = cholesky_solve(&matrix.view(), &rhs.view())
            && let Some(values) = step.as_slice()
        {
            return Some(values.to_vec());
        }

        *damping *= config.damping_increase;
    }

    None
}

/// `JᵀJ`, row-major and symmetric.
pub(super) fn jacobian_transpose_jacobian<T: LeastSquaresScalar>(
    jacobian: &[T],
    parameter_count: usize,
) -> Vec<T> {
    let residual_count = jacobian.len() / parameter_count;
    let mut product = vec![T::ZERO; parameter_count * parameter_count];
    for row in 0..parameter_count {
        for column in row..parameter_count {
            let mut sum = T::ZERO;
            for residual in 0..residual_count {
                let base = residual * parameter_count;
                sum += jacobian[base + row] * jacobian[base + column];
            }
            product[row * parameter_count + column] = sum;
            product[column * parameter_count + row] = sum;
        }
    }
    product
}

/// `Jᵀr`, the gradient of `0.5‖r‖²`.
pub(super) fn jacobian_transpose_times<T: LeastSquaresScalar>(
    jacobian: &[T],
    residuals: &[T],
    parameter_count: usize,
) -> Vec<T> {
    let mut gradient = vec![T::ZERO; parameter_count];
    for (residual_index, residual) in residuals.iter().enumerate() {
        let base = residual_index * parameter_count;
        for (parameter, slot) in gradient.iter_mut().enumerate() {
            *slot += jacobian[base + parameter] * *residual;
        }
    }
    gradient
}

pub(super) fn half_sum_of_squares<T: LeastSquaresScalar>(values: &[T]) -> T {
    T::dot_slice(values, values) / <T as FloatElement>::from_f64(2.0)
}

pub(super) fn check_finite<T: LeastSquaresScalar>(
    values: &[T],
    evaluation: &'static str,
    iteration: usize,
) -> Result<(), SolverError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(SolverError::NonFinite {
            evaluation,
            iteration,
        })
    }
}
