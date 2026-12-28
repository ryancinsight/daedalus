//! Limited-memory BFGS for small dense smooth problems.

use super::bounded::{Outcome, SearchOptions, bounded_search};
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
    match solve(problem, initial_parameters, config, None)? {
        Outcome::Finished(report) => Ok(report),
        Outcome::Stalled { iterations, .. } => Err(LbfgsError::LineSearchFailed {
            iteration: iterations,
        }),
    }
}

pub(super) fn solve<T: ObjectiveScalar, P: SmoothObjective<T>>(
    problem: &P,
    initial_parameters: &[T],
    config: &LbfgsConfig<T>,
    options: Option<&SearchOptions<T>>,
) -> Result<Outcome<T>, LbfgsError> {
    let parameter_count = problem.parameter_count();
    if initial_parameters.len() != parameter_count {
        return Err(LbfgsError::ParameterCount {
            expected: parameter_count,
            actual: initial_parameters.len(),
        });
    }
    let parameters = initial_parameters.to_vec();
    let mut gradient = vec![T::ZERO; parameter_count];
    let cost = problem.value_and_gradient(&parameters, &mut gradient)?;
    check_finite_value(cost, "objective", 0)?;
    check_finite(&gradient, "gradient", 0)?;

    if config.max_iterations == 0 {
        return Ok(Outcome::Finished(report(
            parameters,
            cost,
            infinity_norm(&gradient),
            0,
            LbfgsTermination::IterationLimit,
        )));
    }

    iterate(problem, config, options, parameters, gradient, cost)
}

fn iterate<T: ObjectiveScalar, P: SmoothObjective<T>>(
    problem: &P,
    config: &LbfgsConfig<T>,
    options: Option<&SearchOptions<T>>,
    mut parameters: Vec<T>,
    mut gradient: Vec<T>,
    mut cost: T,
) -> Result<Outcome<T>, LbfgsError> {
    let parameter_count = parameters.len();
    // A pair from the final step can never contribute to another direction.
    let history_size = if options.is_some() {
        config
            .history_size
            .min(config.max_iterations.saturating_sub(1))
    } else {
        config.history_size.max(1)
    };

    // The shared history core, with this shell's eager workspace contract:
    // the ring storage is allocated for the problem dimension up front,
    // before the first iteration, rather than on the first accepted pair.
    let mut history = History::new(DynHistory::new(history_size), PositiveCurvature);
    if history_size != 0 {
        history.preallocate(parameter_count);
    }
    let mut alphas = vec![T::ZERO; history_size];

    let mut trial_parameters = vec![T::ZERO; parameter_count];
    let mut trial_gradient = vec![T::ZERO; parameter_count];
    let mut direction = vec![T::ZERO; parameter_count];

    for iteration in 0..config.max_iterations {
        let gradient_norm = infinity_norm(&gradient);
        let stationary = if options.is_some_and(|o| o.relative_gradient) {
            let x_norm = euclidean_norm(&parameters);
            euclidean_norm(&gradient) / if x_norm > T::ONE { x_norm } else { T::ONE }
                <= config.gradient_tolerance
        } else {
            gradient_norm <= config.gradient_tolerance
        };
        if stationary {
            return Ok(Outcome::Finished(report(
                parameters,
                cost,
                gradient_norm,
                iteration,
                LbfgsTermination::GradientTolerance,
            )));
        }

        history.direction_in(&gradient, &mut direction, &mut alphas);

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
        let accepted = match options {
            None => backtrack(&ray, &mut trial_parameters, &mut trial_gradient)?,
            Some(opts) => bounded_search(&ray, opts, &mut trial_parameters, &mut trial_gradient)?,
        };
        let Some((trial_cost, step_length)) = accepted else {
            return Ok(Outcome::Stalled {
                parameters,
                cost,
                iterations: iteration,
                gradient_norm,
            });
        };

        let step_norm = euclidean_norm_of_scaled(&direction, step_length);
        let parameter_norm = euclidean_norm(&parameters);
        let previous_cost = cost;

        // The old iterate and gradient are now disposable. Reuse direction
        // and the old gradient for the pair instead of allocating two buffers.
        std::mem::swap(&mut parameters, &mut trial_parameters);
        std::mem::swap(&mut gradient, &mut trial_gradient);
        if history_size != 0 && iteration + 1 < config.max_iterations {
            for d in &mut direction {
                *d *= step_length;
            }
            for (old, new) in trial_gradient.iter_mut().zip(&gradient) {
                *old = *new - *old;
            }
            history
                .push(&direction, &trial_gradient)
                .expect("workspace dimensions match");
        }
        cost = trial_cost;
        if let Some(stop) = after_step(config, step_norm, parameter_norm, previous_cost, cost) {
            return Ok(Outcome::Finished(report(
                parameters,
                cost,
                infinity_norm(&gradient),
                iteration + 1,
                stop,
            )));
        }
    }

    let gradient_norm = infinity_norm(&gradient);
    Ok(Outcome::Finished(report(
        parameters,
        cost,
        gradient_norm,
        config.max_iterations,
        LbfgsTermination::IterationLimit,
    )))
}

fn after_step<T: ObjectiveScalar>(
    config: &LbfgsConfig<T>,
    step: T,
    norm: T,
    previous: T,
    cost: T,
) -> Option<LbfgsTermination> {
    if step <= config.step_tolerance * (norm + config.step_tolerance) {
        Some(LbfgsTermination::StepTolerance)
    } else if previous > T::ZERO && previous - cost <= config.cost_tolerance * previous {
        Some(LbfgsTermination::CostTolerance)
    } else {
        None
    }
}
