//! Damped Gauss-Newton (Levenberg-Marquardt) for small dense problems.

use leto_ops::RealScalar;

use super::config::{ActiveBound, LeastSquaresReport, LevenbergMarquardtConfig, Termination};
use super::damped::{
    check_finite, half_sum_of_squares, jacobian_transpose_jacobian, jacobian_transpose_times,
    solve_step,
};
use super::problem::{LeastSquaresProblem, ProblemError};

/// Failure modes of the solver itself, as distinct from the problem's.
#[derive(Debug, thiserror::Error)]
pub enum SolverError {
    /// The initial parameter vector length disagrees with the problem.
    #[error("expected {expected} parameters, got {actual}")]
    ParameterCount {
        /// What the problem declares.
        expected: usize,
        /// What the caller supplied.
        actual: usize,
    },

    /// A least-squares problem needs at least as many residuals as parameters.
    ///
    /// With fewer, `JᵀJ` is singular by construction and the fit is
    /// underdetermined: damping would mask that rather than solve it.
    #[error("underdetermined: {residuals} residuals for {parameters} parameters")]
    Underdetermined {
        /// Residual count.
        residuals: usize,
        /// Parameter count.
        parameters: usize,
    },

    /// The problem reported an unrecoverable evaluation failure.
    #[error(transparent)]
    Problem(#[from] ProblemError),

    /// The damped normal equations stayed unsolvable up to the damping cap.
    ///
    /// Damping drives `JᵀJ + λ·diag(JᵀJ)` toward diagonal dominance, so this
    /// means the Jacobian is degenerate rather than merely ill-conditioned.
    #[error("normal equations remained singular at maximum damping")]
    Singular,

    /// The model produced a non-finite residual or Jacobian entry.
    #[error("non-finite value in {evaluation} at iteration {iteration}")]
    NonFinite {
        /// Which evaluation produced it.
        evaluation: &'static str,
        /// Iteration it appeared at.
        iteration: usize,
    },

    /// The supplied [`ParameterBounds`](super::config::ParameterBounds) do not form a box over the
    /// problem's parameters: a length mismatch, a lower entry above its
    /// upper entry, or a NaN entry (which fences nothing, since every
    /// comparison against NaN is false).
    #[error("invalid parameter bounds: {reason}")]
    InvalidBounds {
        /// What makes the bounds invalid.
        reason: String,
    },
}

/// Scalars this solver operates on.
///
/// The bound is the leto substrate's scalar contract: `leto_ops::RealScalar`
/// carries the slice kernels (`dot_slice`, `axpy_slice`, `abs_max_slice`)
/// the solver's arithmetic runs on, over Eunomia's numeric-element
/// vocabulary — the same bridge the L-BFGS drivers sit on through
/// [`ObjectiveScalar`](crate::ObjectiveScalar). (In `coeus-optim` this trait
/// composed Coeus's own element vocabulary with the same `RealScalar`; the
/// name and the contract are unchanged.)
pub trait LeastSquaresScalar: RealScalar {}

impl<T: RealScalar> LeastSquaresScalar for T {}

/// How the damping term scales the normal equations' diagonal.
///
/// The damped system is `(JᵀJ + λ · diag(scale)) δ = -Jᵀr`; the policy
/// supplies `scale` per parameter from that parameter's `JᵀJ` diagonal.
/// The solver core is generic over this trait, so an update rule (a
/// Nielsen-style trust-region update, say) is a new policy type, not a
/// second driver.
pub trait DampingPolicy<T: LeastSquaresScalar> {
    /// The diagonal scale damping multiplies for a parameter whose
    /// normal-equation diagonal is `normal_diagonal`.
    fn damping_scale(&self, normal_diagonal: T) -> T;
}

/// Marquardt's scaling: `scale = diag(JᵀJ)`.
///
/// Scaling by the diagonal makes the step invariant to rescaling of
/// individual parameters — a diffusion model mixing diffusivities near
/// `1e-3` with signal amplitudes near `1e3` is exactly the badly-scaled
/// case that motivates it. A structurally zero diagonal means the
/// parameter has no local influence; the policy falls back to absolute
/// damping (`scale = 1`) so the row stays solvable rather than scaling
/// by nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct MarquardtScaling;

impl<T: LeastSquaresScalar> DampingPolicy<T> for MarquardtScaling {
    fn damping_scale(&self, normal_diagonal: T) -> T {
        if normal_diagonal > T::ZERO {
            normal_diagonal
        } else {
            T::ONE
        }
    }
}

/// How an iteration's trial point and termination test are constrained.
///
/// The solver core is generic over this trait: [`Unconstrained`] is the
/// plain driver, and the bounded driver is the same core instantiated
/// with a box policy — one loop, monomorphized per policy, rather than a
/// parallel bounded function duplicating the iteration.
pub(crate) trait Constraint<T: LeastSquaresScalar> {
    /// Project the starting point into the feasible set, before the first
    /// evaluation. The identity when unconstrained.
    fn project_start(&self, parameters: &mut [T]);

    /// The pin mask for this iteration: parameters held out of the free
    /// set for the step solve. All `false` when unconstrained.
    fn pin_mask(&self, gradient: &[T], parameters: &[T]) -> Vec<bool>;

    /// The stationarity measure the gradient test compares against the
    /// tolerance: `‖Jᵀr‖_∞` when unconstrained, the projected gradient
    /// norm under a box.
    fn stationarity(&self, gradient: &[T], pinned: &[bool]) -> T;

    /// Bring a trial point back into the feasible set. The identity when
    /// unconstrained.
    fn constrain_trial(&self, trial: &mut [T]);

    /// The report's active-bounds field at the returned point. Empty when
    /// unconstrained.
    fn active_bounds(&self, parameters: &[T]) -> Vec<Option<ActiveBound>>;
}

/// The unconstrained constraint policy: every hook is the identity, so the
/// core loop it drives is the plain Levenberg-Marquardt iteration.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Unconstrained;

impl<T: LeastSquaresScalar> Constraint<T> for Unconstrained {
    fn project_start(&self, _parameters: &mut [T]) {}

    fn pin_mask(&self, gradient: &[T], _parameters: &[T]) -> Vec<bool> {
        vec![false; gradient.len()]
    }

    fn stationarity(&self, gradient: &[T], _pinned: &[bool]) -> T {
        T::abs_max_slice(gradient)
    }

    fn constrain_trial(&self, _trial: &mut [T]) {}

    fn active_bounds(&self, _parameters: &[T]) -> Vec<Option<ActiveBound>> {
        Vec::new()
    }
}

/// Solve `min 0.5‖r(p)‖²` by damped Gauss-Newton from `initial_parameters`.
///
/// Each iteration solves the damped normal equations
///
/// ```text
/// (JᵀJ + λ · diag(JᵀJ)) δ = -Jᵀr
/// ```
///
/// and accepts `p + δ` when it reduces the cost. Damping is scaled by
/// `diag(JᵀJ)` rather than the identity (Marquardt's modification), which makes
/// the step invariant to rescaling of individual parameters — a diffusion model
/// mixing diffusivities near `1e-3` with signal amplitudes near `1e3` is
/// exactly the badly-scaled case that motivates it.
///
/// Convergence is decided by the derived criteria in
/// [`LevenbergMarquardtConfig`]; the iteration cap is a runaway guard and is
/// reported as a non-converged [`Termination::IterationLimit`].
///
/// # Errors
///
/// [`SolverError`] for a malformed problem, an unrecoverable evaluation
/// failure, a non-finite model value, or a Jacobian degenerate enough that
/// damping cannot produce a solvable system.
pub fn levenberg_marquardt<T, P>(
    problem: &P,
    initial_parameters: &[T],
    config: &LevenbergMarquardtConfig<T>,
) -> Result<LeastSquaresReport<T>, SolverError>
where
    T: LeastSquaresScalar,
    P: LeastSquaresProblem<T>,
{
    solve(
        problem,
        initial_parameters,
        config,
        &MarquardtScaling,
        &Unconstrained,
    )
}

/// The one Levenberg-Marquardt iteration, generic over the damping and
/// constraint policies. Both public entry points are this loop
/// monomorphized; their documented divergences (projected start,
/// projected-gradient termination, clamped trials, active-set pinning)
/// live entirely in the [`Constraint`] policy.
#[allow(clippy::too_many_lines)]
pub(super) fn solve<T, P, D, C>(
    problem: &P,
    initial_parameters: &[T],
    config: &LevenbergMarquardtConfig<T>,
    damping_policy: &D,
    constraint: &C,
) -> Result<LeastSquaresReport<T>, SolverError>
where
    T: LeastSquaresScalar,
    P: LeastSquaresProblem<T>,
    D: DampingPolicy<T>,
    C: Constraint<T>,
{
    let parameter_count = problem.parameter_count();
    let residual_count = problem.residual_count();

    if initial_parameters.len() != parameter_count {
        return Err(SolverError::ParameterCount {
            expected: parameter_count,
            actual: initial_parameters.len(),
        });
    }
    if residual_count < parameter_count {
        return Err(SolverError::Underdetermined {
            residuals: residual_count,
            parameters: parameter_count,
        });
    }

    let mut parameters = initial_parameters.to_vec();
    constraint.project_start(&mut parameters);

    let mut residuals = vec![T::ZERO; residual_count];
    let mut jacobian = vec![T::ZERO; residual_count * parameter_count];
    let mut trial_parameters = vec![T::ZERO; parameter_count];
    let mut trial_residuals = vec![T::ZERO; residual_count];

    problem.residuals(&parameters, &mut residuals)?;
    check_finite(&residuals, "residuals", 0)?;
    let mut cost = half_sum_of_squares(&residuals);
    let mut damping = config.initial_damping;

    for iteration in 0..config.max_iterations {
        problem.jacobian(&parameters, &mut jacobian)?;
        check_finite(&jacobian, "jacobian", iteration)?;

        let gradient = jacobian_transpose_times(&jacobian, &residuals, parameter_count);
        let gradient_norm = T::abs_max_slice(&gradient);
        let pinned = constraint.pin_mask(&gradient, &parameters);
        if constraint.stationarity(&gradient, &pinned) <= config.gradient_tolerance {
            return Ok(report(
                parameters,
                cost,
                gradient_norm,
                iteration,
                Termination::GradientTolerance,
                constraint,
            ));
        }

        let normal_matrix = jacobian_transpose_jacobian(&jacobian, parameter_count);
        let Some(step) = solve_step(
            &normal_matrix,
            &gradient,
            &pinned,
            parameter_count,
            &mut damping,
            config,
            damping_policy,
        ) else {
            return Err(SolverError::Singular);
        };

        for (slot, (current, delta)) in trial_parameters
            .iter_mut()
            .zip(parameters.iter().zip(step.iter()))
        {
            *slot = *current + *delta;
        }
        constraint.constrain_trial(&mut trial_parameters);

        // A domain error is a statement about the trial point, not the solve:
        // treat it exactly like a cost increase and let damping pull the next
        // trial back toward the last accepted point.
        let trial_cost = match problem.residuals(&trial_parameters, &mut trial_residuals) {
            Ok(()) if trial_residuals.iter().all(|value| value.is_finite()) => {
                Some(half_sum_of_squares(&trial_residuals))
            }
            Ok(()) | Err(ProblemError::Domain { .. }) => None,
            Err(error) => return Err(error.into()),
        };

        let accepted = trial_cost.is_some_and(|trial| trial < cost);
        if !accepted {
            damping *= config.damping_increase;
            continue;
        }

        let step_norm = T::dot_slice(&step, &step).sqrt();
        let parameter_norm = T::dot_slice(&parameters, &parameters).sqrt();
        let previous_cost = cost;

        parameters.copy_from_slice(&trial_parameters);
        residuals.copy_from_slice(&trial_residuals);
        cost = trial_cost.unwrap_or(cost);
        damping = damping / config.damping_decrease;

        if step_norm <= config.step_tolerance * (parameter_norm + config.step_tolerance) {
            return Ok(report(
                parameters,
                cost,
                gradient_norm,
                iteration + 1,
                Termination::StepTolerance,
                constraint,
            ));
        }
        // Relative against the previous cost, so the test means the same thing
        // whether residuals are in millimetres or signal counts.
        if previous_cost > T::ZERO
            && (previous_cost - cost) <= config.cost_tolerance * previous_cost
        {
            return Ok(report(
                parameters,
                cost,
                gradient_norm,
                iteration + 1,
                Termination::CostTolerance,
                constraint,
            ));
        }
    }

    problem.jacobian(&parameters, &mut jacobian)?;
    let gradient = jacobian_transpose_times(&jacobian, &residuals, parameter_count);
    let gradient_norm = T::abs_max_slice(&gradient);
    Ok(report(
        parameters,
        cost,
        gradient_norm,
        config.max_iterations,
        Termination::IterationLimit,
        constraint,
    ))
}

fn report<T, C>(
    parameters: Vec<T>,
    cost: T,
    gradient_norm: T,
    iterations: usize,
    termination: Termination,
    constraint: &C,
) -> LeastSquaresReport<T>
where
    T: LeastSquaresScalar,
    C: Constraint<T>,
{
    LeastSquaresReport {
        active_bounds: constraint.active_bounds(&parameters),
        parameters,
        cost,
        gradient_norm,
        iterations,
        termination,
    }
}
