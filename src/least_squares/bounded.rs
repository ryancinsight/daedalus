//! The bounded driver: the Levenberg-Marquardt core under a box
//! constraint policy.
//!
//! Bounded fitting is not a parallel solver. It is the same core loop as
//! [`levenberg_marquardt`](super::levenberg_marquardt), monomorphized
//! over a [`Bounded`] constraint policy whose hooks carry the active-set
//! semantics: project the start, pin parameters whose gradient points
//! out of the box, clamp every trial back into the box, and test
//! stationarity on the projected gradient.

use super::config::{ActiveBound, LeastSquaresReport, LevenbergMarquardtConfig, ParameterBounds};
use super::problem::LeastSquaresProblem;
use super::solver::{Constraint, LeastSquaresScalar, MarquardtScaling, SolverError, solve};

/// Solve `min 0.5‖r(p)‖²` subject to the box `bounds`, by bounded
/// Levenberg-Marquardt.
///
/// The method is the unbounded solver's active-set extension, not a
/// reparameterization. At each iteration a parameter sitting on a bound
/// whose gradient points out of the box — the unconstrained step would
/// push it further against the fence — is pinned: it leaves the free set,
/// and the damped normal equations are solved over the free parameters
/// only. The trial point is the step clamped back into the box, so the
/// problem is never evaluated at an infeasible point, and a parameter
/// whose optimum lies on a bound lands on it exactly and stays there
/// while its gradient keeps pointing outward. A pinned parameter whose
/// gradient turns inward re-enters the free set on the next iteration.
///
/// Termination mirrors the unbounded criteria with one substitution: the
/// gradient test uses the projected gradient, whose pinned components
/// contribute zero, so a bound-active optimum — where `‖Jᵀr‖_∞` itself is
/// generally nonzero — can still certify. The report's `gradient_norm`
/// remains the unconstrained `‖Jᵀr‖_∞`; [`LeastSquaresReport::active_bounds`]
/// names the bounds the solution terminated on.
///
/// An infeasible start is projected into the box before the first
/// evaluation, not refused: the solver already treats a start as a guess
/// to be corrected (a domain error mid-solve is a rejected step, not a
/// failure), and projection is the same posture at iteration zero. The
/// projection is visible in that the first evaluation is the projected
/// point.
///
/// Bounds that never activate change nothing: with an empty active set
/// and no clamped step, each iteration is arithmetically the unbounded
/// one, and [`ParameterBounds::unbounded`] reproduces
/// [`levenberg_marquardt`](super::levenberg_marquardt) bit for bit.
///
/// # Errors
///
/// As [`levenberg_marquardt`](super::levenberg_marquardt), plus
/// [`SolverError::InvalidBounds`] when the bounds do not form a box over
/// the problem's parameters.
pub fn levenberg_marquardt_bounded<T, P>(
    problem: &P,
    initial_parameters: &[T],
    config: &LevenbergMarquardtConfig<T>,
    bounds: &ParameterBounds<T>,
) -> Result<LeastSquaresReport<T>, SolverError>
where
    T: LeastSquaresScalar,
    P: LeastSquaresProblem<T>,
{
    // Error precedence matches the unbounded entry point, then the box:
    // parameter count, underdetermination, bounds validity.
    if initial_parameters.len() != problem.parameter_count() {
        return Err(SolverError::ParameterCount {
            expected: problem.parameter_count(),
            actual: initial_parameters.len(),
        });
    }
    if problem.residual_count() < problem.parameter_count() {
        return Err(SolverError::Underdetermined {
            residuals: problem.residual_count(),
            parameters: problem.parameter_count(),
        });
    }
    validate_bounds(bounds, problem.parameter_count())?;

    solve(
        problem,
        initial_parameters,
        config,
        &MarquardtScaling,
        &Bounded { bounds },
    )
}

/// The box constraint policy over a [`ParameterBounds`] fence.
struct Bounded<'a, T> {
    bounds: &'a ParameterBounds<T>,
}

impl<T: LeastSquaresScalar> Constraint<T> for Bounded<'_, T> {
    fn project_start(&self, parameters: &mut [T]) {
        for ((value, lower), upper) in parameters
            .iter_mut()
            .zip(self.bounds.lower())
            .zip(self.bounds.upper())
        {
            *value = clamp(*value, *lower, *upper);
        }
    }

    fn pin_mask(&self, gradient: &[T], parameters: &[T]) -> Vec<bool> {
        // The active set: parameter `i` is pinned when it sits on a bound
        // and its gradient points out of the box — at the lower bound with
        // a positive gradient (the descent direction leaves through the
        // floor), or at the upper bound with a negative gradient.
        gradient
            .iter()
            .zip(parameters)
            .zip(self.bounds.lower())
            .zip(self.bounds.upper())
            .map(|(((gradient, value), lower), upper)| {
                (*value <= *lower && *gradient > T::ZERO)
                    || (*value >= *upper && *gradient < T::ZERO)
            })
            .collect()
    }

    fn stationarity(&self, gradient: &[T], pinned: &[bool]) -> T {
        // `‖Jᵀr‖_∞` with pinned components zeroed: the stationarity
        // measure of the constrained problem, zero at a bound-active
        // optimum whose raw gradient is not.
        gradient
            .iter()
            .zip(pinned)
            .fold(T::ZERO, |best, (value, is_pinned)| {
                if *is_pinned {
                    best
                } else {
                    let magnitude = value.abs();
                    if magnitude > best { magnitude } else { best }
                }
            })
    }

    fn constrain_trial(&self, trial: &mut [T]) {
        for ((value, lower), upper) in trial
            .iter_mut()
            .zip(self.bounds.lower())
            .zip(self.bounds.upper())
        {
            *value = clamp(*value, *lower, *upper);
        }
    }

    fn active_bounds(&self, parameters: &[T]) -> Vec<Option<ActiveBound>> {
        parameters
            .iter()
            .zip(self.bounds.lower())
            .zip(self.bounds.upper())
            .map(|((value, lower), upper)| {
                if lower.is_finite() && *value <= *lower {
                    Some(ActiveBound::Lower)
                } else if upper.is_finite() && *value >= *upper {
                    Some(ActiveBound::Upper)
                } else {
                    None
                }
            })
            .collect()
    }
}

/// Refuse bounds that do not form a box over `parameter_count` parameters.
///
/// The ordering test covers an inverted pair and any NaN entry alike:
/// `partial_cmp` returns `None` for a NaN fence, so it is refused by the
/// same branch as an inverted one.
fn validate_bounds<T: LeastSquaresScalar>(
    bounds: &ParameterBounds<T>,
    parameter_count: usize,
) -> Result<(), SolverError> {
    if bounds.lower().len() != parameter_count || bounds.upper().len() != parameter_count {
        return Err(SolverError::InvalidBounds {
            reason: format!(
                "expected {parameter_count} lower and upper entries, got {} and {}",
                bounds.lower().len(),
                bounds.upper().len()
            ),
        });
    }
    for (index, (lower, upper)) in bounds.lower().iter().zip(bounds.upper()).enumerate() {
        // `partial_cmp` returns `None` exactly when an entry is NaN, so the
        // NaN fence and the inverted fence are the same refusal.
        let ordered = matches!(
            lower.partial_cmp(upper),
            Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
        );
        if !ordered {
            return Err(SolverError::InvalidBounds {
                reason: format!(
                    "parameter {index}: lower bound is not below or equal to the upper bound"
                ),
            });
        }
    }
    Ok(())
}

fn clamp<T: LeastSquaresScalar>(value: T, lower: T, upper: T) -> T {
    if value < lower {
        lower
    } else if value > upper {
        upper
    } else {
        value
    }
}
