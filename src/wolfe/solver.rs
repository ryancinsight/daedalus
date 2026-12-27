//! Limited-memory BFGS for small dense smooth problems.

use super::config::{LbfgsConfig, LbfgsReport, LbfgsTermination};
use super::search::{Ray, backtrack};
use super::vector::{
    check_finite, check_finite_value, dot, euclidean_norm, euclidean_norm_of_scaled, infinity_norm,
    report,
};
use crate::history::{DynHistory, History, PositiveCurvature};
use crate::objective::{ObjectiveError, ObjectiveScalar, SmoothObjective};

/// Failure modes of the solver itself, as distinct from the problem's.
#[derive(Debug, thiserror::Error)]
pub enum LbfgsError {
    /// The initial parameter vector length disagrees with the problem.
    #[error("expected {expected} parameters, got {actual}")]
    ParameterCount {
        /// What the problem declares.
        expected: usize,
        /// What the caller supplied.
        actual: usize,
    },

    /// The problem reported an unrecoverable evaluation failure.
    #[error(transparent)]
    Problem(#[from] ObjectiveError),

    /// The backtracking line search shrank the step below the minimum without
    /// finding sufficient decrease.
    ///
    /// The search direction is a descent direction by construction, so this
    /// means the objective is not smooth along the ray at the working
    /// precision — a cliff, a cusp, or noise at the scale of the step.
    #[error(
        "line search failed at iteration {iteration}: no sufficient-decrease step above the minimum"
    )]
    LineSearchFailed {
        /// The iteration whose line search exhausted the step budget.
        iteration: usize,
    },

    /// The model produced a non-finite objective or gradient entry.
    #[error("non-finite value in {evaluation} at iteration {iteration}")]
    NonFinite {
        /// Which evaluation produced it.
        evaluation: &'static str,
        /// Iteration it appeared at.
        iteration: usize,
    },
}

/// Solve `min f(p)` by limited-memory BFGS from `initial_parameters`.
///
/// Each iteration forms the search direction with the two-loop recursion
/// over the retained `(s, y)` curvature pairs — the shared history core
/// in [`crate::history`], under this shell's [`PositiveCurvature`]
/// acceptance guard — scaled by the Barzilai–Borwein factor
/// `γ = (sᵀy)/(yᵀy)` from the most recent pair (or `1` before the first
/// update), then searches along the ray until the Wolfe conditions hold
/// (see the `search` module).
///
/// Convergence is decided by the derived criteria in [`LbfgsConfig`]; the
/// iteration cap is a runaway guard and is reported as a non-converged
/// [`LbfgsTermination::IterationLimit`].
///
/// # Errors
///
/// [`LbfgsError`] for a malformed problem, an unrecoverable evaluation
/// failure, a non-finite model value, or an exhausted line search.
pub fn lbfgs<T, P>(
    problem: &P,
    initial_parameters: &[T],
    config: &LbfgsConfig<T>,
) -> Result<LbfgsReport<T>, LbfgsError>
where
    T: ObjectiveScalar,
    P: SmoothObjective<T>,
{
    let parameter_count = problem.parameter_count();
    if initial_parameters.len() != parameter_count {
        return Err(LbfgsError::ParameterCount {
            expected: parameter_count,
            actual: initial_parameters.len(),
        });
    }
    let history_size = config.history_size.max(1);

    let mut parameters = initial_parameters.to_vec();
    let mut gradient = vec![T::ZERO; parameter_count];
    let mut cost = problem.value_and_gradient(&parameters, &mut gradient)?;
    check_finite_value(cost, "objective", 0)?;
    check_finite(&gradient, "gradient", 0)?;

    // The shared history core, with this shell's eager workspace contract:
    // the ring storage is allocated for the problem dimension up front,
    // before the first iteration, rather than on the first accepted pair.
    let mut history = History::new(DynHistory::new(history_size), PositiveCurvature);
    history.preallocate(parameter_count);

    let mut trial_parameters = vec![T::ZERO; parameter_count];
    let mut trial_gradient = vec![T::ZERO; parameter_count];
    let mut direction = vec![T::ZERO; parameter_count];
    // Scratch for the pair the core records each iteration: the step
    // `s = step_length · direction` and the gradient difference
    // `y = ∇f(new) − ∇f(old)`, materialised once here rather than per push.
    let mut step = vec![T::ZERO; parameter_count];
    let mut gradient_difference = vec![T::ZERO; parameter_count];

    for iteration in 0..config.max_iterations {
        let gradient_norm = infinity_norm(&gradient);
        if gradient_norm <= config.gradient_tolerance {
            return Ok(report(
                parameters,
                cost,
                gradient_norm,
                iteration,
                LbfgsTermination::GradientTolerance,
            ));
        }

        history.direction(&gradient, &mut direction);

        let directional_derivative = dot(&gradient, &direction);
        debug_assert!(
            directional_derivative <= T::ZERO,
            "the two-loop direction is a descent direction"
        );

        let ray = Ray {
            problem,
            parameters: &parameters,
            cost,
            direction: &direction,
            directional_derivative,
            config,
        };
        let Some((trial_cost, step_length)) =
            backtrack(&ray, &mut trial_parameters, &mut trial_gradient)?
        else {
            return Err(LbfgsError::LineSearchFailed { iteration });
        };

        let step_norm = euclidean_norm_of_scaled(&direction, step_length);
        let parameter_norm = euclidean_norm(&parameters);
        let previous_cost = cost;

        // Record the (s, y) pair from the accepted step in the shared
        // core. Both scratch vectors have the problem's parameter count
        // by construction, so the core's checked shape error cannot fire.
        for (slot, d) in step.iter_mut().zip(direction.iter()) {
            *slot = step_length * *d;
        }
        for (slot, (new, old)) in gradient_difference
            .iter_mut()
            .zip(trial_gradient.iter().zip(gradient.iter()))
        {
            *slot = *new - *old;
        }
        let _ = history.push(&step, &gradient_difference);
        gradient.copy_from_slice(&trial_gradient);
        parameters.copy_from_slice(&trial_parameters);
        cost = trial_cost;

        if step_norm <= config.step_tolerance * (parameter_norm + config.step_tolerance) {
            return Ok(report(
                parameters,
                cost,
                gradient_norm,
                iteration + 1,
                LbfgsTermination::StepTolerance,
            ));
        }
        // Relative against the previous cost, so the test means the same thing
        // whether the objective is in millimetres or signal counts.
        if previous_cost > T::ZERO
            && (previous_cost - cost) <= config.cost_tolerance * previous_cost
        {
            return Ok(report(
                parameters,
                cost,
                gradient_norm,
                iteration + 1,
                LbfgsTermination::CostTolerance,
            ));
        }
    }

    let gradient_norm = infinity_norm(&gradient);
    Ok(report(
        parameters,
        cost,
        gradient_norm,
        config.max_iterations,
        LbfgsTermination::IterationLimit,
    ))
}
