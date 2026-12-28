//! Explicit line-search contracts for flat, mutable objective closures.
use super::{
    LbfgsConfig, LbfgsError, LbfgsReport,
    search::{Ray, copy_trial},
    solver::solve,
    vector::{dot, is_finite},
};
use crate::{Objective, ObjectiveError, ObjectiveScalar, SmoothObjective};
use std::cell::RefCell;

/// Acceptance policy for a bounded search.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Search {
    /// Backtrack until sufficient decrease.
    Armijo,
    /// Require both sufficient decrease and the strong curvature condition.
    StrongWolfe,
}

/// Per-direction trial controls, independent of the outer iteration limit.
#[derive(Clone, Copy, Debug)]
pub struct SearchOptions<T> {
    /// Acceptance policy.
    pub search: Search,
    /// Maximum joint objective and gradient trials per iteration.
    pub max_trials: usize,
    /// First step tested on each ray.
    pub initial_step: T,
    /// Use ‖g‖₂ / max(1, ‖x‖₂) for stationarity. Reports still give ‖g‖∞.
    pub relative_gradient: bool,
}

/// Completion status including recoverable exhaustion of a trial budget.
#[derive(Debug)]
pub enum Outcome<T> {
    /// A tolerance or the outer budget ended the solve.
    Finished(LbfgsReport<T>),
    /// Search exhausted without satisfying the selected acceptance rule.
    Stalled {
        /// Last accepted point, never a rejected trial.
        parameters: Vec<T>,
        /// Cost at that point.
        cost: T,
        /// Gradient infinity norm at that point.
        gradient_norm: T,
        /// Number of accepted steps.
        iterations: usize,
    },
}

struct Flat<F>(usize, RefCell<F>);
impl<T: ObjectiveScalar, F: FnMut(&[T], &mut [T]) -> Result<T, ObjectiveError>> Objective<T>
    for Flat<F>
{
    fn parameter_count(&self) -> usize {
        self.0
    }
    fn value(&self, p: &[T]) -> Result<T, ObjectiveError> {
        self.value_and_gradient(p, &mut vec![T::ZERO; self.0])
    }
}
impl<T: ObjectiveScalar, F: FnMut(&[T], &mut [T]) -> Result<T, ObjectiveError>> SmoothObjective<T>
    for Flat<F>
{
    fn value_and_gradient(&self, p: &[T], g: &mut [T]) -> Result<T, ObjectiveError> {
        (self.1.borrow_mut())(p, g)
    }
}

/// Minimize with a mutable joint evaluator and a bounded line search.
/// The closure must fill the entire gradient. Zero history disables corrections.
/// Zero outer iterations evaluates the initial point only.
///
/// # Errors
/// Returns an error for invalid controls, invalid initial evaluations or fatal
/// trial errors. Domain failures at trials contract the search interval.
pub fn minimize<T: ObjectiveScalar>(
    initial: &[T],
    config: &LbfgsConfig<T>,
    options: &SearchOptions<T>,
    evaluate: impl FnMut(&[T], &mut [T]) -> Result<T, ObjectiveError>,
) -> Result<Outcome<T>, LbfgsError> {
    let c = config;
    if initial.is_empty()
        || !initial.iter().copied().all(is_finite)
        || options.max_trials == 0
        || ![c.gradient_tolerance, c.step_tolerance, c.cost_tolerance]
            .into_iter()
            .all(|x| is_finite(x) && x >= T::ZERO)
        || !(T::ZERO < c.armijo_constant
            && c.armijo_constant < c.wolfe_curvature
            && c.wolfe_curvature < T::ONE
            && T::ZERO < c.min_step
            && c.min_step <= options.initial_step
            && is_finite(options.initial_step)
            && T::ZERO < c.backtrack_factor
            && c.backtrack_factor < T::ONE
            && c.bracket_factor > T::ONE
            && is_finite(c.bracket_factor))
        || c.history_size > (isize::MAX as usize) / std::mem::size_of::<T>() / initial.len()
    {
        return Err(ObjectiveError::Evaluation {
            reason: "invalid L-BFGS controls or initial point".into(),
        }
        .into());
    }
    solve(
        &Flat(initial.len(), RefCell::new(evaluate)),
        initial,
        config,
        Some(options),
    )
}

pub(super) fn bounded_search<T: ObjectiveScalar, P: SmoothObjective<T>>(
    ray: &Ray<'_, T, P>,
    opts: &SearchOptions<T>,
    trial: &mut [T],
    g: &mut [T],
) -> Result<Option<(T, T)>, LbfgsError> {
    let c = ray.config;
    let (mut low, mut high, mut step) = (T::ZERO, None, opts.initial_step);
    let mut best = ray.cost;
    let slope = ray.directional_derivative;
    if !is_finite(slope) || slope >= T::ZERO {
        return Ok(None);
    }
    for _ in 0..opts.max_trials {
        if !is_finite(step) || step < c.min_step || step == low || high == Some(step) {
            break;
        }
        copy_trial(ray.parameters, ray.direction, step, trial);
        let cost = if trial.iter().copied().all(is_finite) {
            match ray.problem.value_and_gradient(trial, g) {
                Ok(f) if is_finite(f) && g.iter().copied().all(is_finite) => Some(f),
                Ok(_) | Err(ObjectiveError::Domain { .. }) => None,
                Err(e) => return Err(e.into()),
            }
        } else {
            None
        };
        if let Some(f) =
            cost.filter(|&f| f < best && f <= ray.cost + c.armijo_constant * step * slope)
        {
            let derivative = dot(g, ray.direction);
            if opts.search == Search::Armijo
                || derivative.abs() <= T::ZERO - c.wolfe_curvature * slope
            {
                return Ok(Some((f, step)));
            }
            if derivative < T::ZERO {
                low = step;
                best = f;
            } else {
                high = Some(step);
            }
        } else {
            high = Some(step);
        }
        step = high.map_or_else(
            || step * c.bracket_factor,
            |upper| low + (upper - low) * c.backtrack_factor,
        );
    }
    Ok(None)
}
