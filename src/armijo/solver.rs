use leto_ops::{RealScalar, Scalar};

use crate::history::{CurvaturePolicy, DynHistory, History, RelativeCurvature};

/// L-BFGS configuration.
#[derive(Debug, Clone, Copy)]
pub struct LbfgsConfig {
    /// Number of `(s, y)` correction pairs kept (`m`).
    pub memory: usize,
    /// Maximum outer iterations.
    pub max_iters: usize,
    /// Convergence tolerance on the gradient infinity-norm.
    pub gtol: f64,
    /// Armijo sufficient-decrease constant `c₁ ∈ (0, 1)`.
    pub c1: f64,
    /// Maximum backtracking line-search steps per iteration.
    pub max_line_search: usize,
}

impl Default for LbfgsConfig {
    fn default() -> Self {
        Self {
            memory: 8,
            max_iters: 200,
            gtol: 1e-8,
            c1: 1e-4,
            max_line_search: 30,
        }
    }
}

/// Result of an L-BFGS run.
#[derive(Debug, Clone)]
pub struct LbfgsResult {
    /// Minimiser estimate.
    pub x: Vec<f64>,
    /// Objective value at `x`.
    pub fx: f64,
    /// Outer iterations performed.
    pub iterations: usize,
    /// Whether the gradient tolerance was met.
    pub converged: bool,
}

/// Limited-memory inverse-Hessian state: the last `m` correction pairs
/// `(sₖ, yₖ)` with `sₖ = xₖ₊₁ − xₖ`, `yₖ = ∇f(xₖ₊₁) − ∇f(xₖ)`.
///
/// This is the externally driven face of the shared history core
/// ([`crate::history::History`]): both its in-process [`minimize`] driver
/// and externally-driven optimisation loops (e.g. adjoint-state
/// full-waveform inversion, where each objective/gradient evaluation is
/// an expensive PDE solve owned by the caller) share it: the caller
/// computes `(f, ∇f)`, asks for a search [`direction`], runs its own line
/// search, then records the resulting pair via [`push`].
///
/// The acceptance policy is a type parameter, fixed at construction:
/// [`RelativeCurvature`] by default — the scale-invariant guard
/// `sᵀy > ε·‖s‖·‖y‖`. The founding port's absolute cutoff
/// (`sᵀy > 1e-12`) starved the history near a minimum and stalled this
/// driver (leto #494); it remains available as
/// [`AbsoluteCurvature::legacy`](crate::history::AbsoluteCurvature::legacy)
/// for bit-compatibility, via [`LbfgsMemory::with_policy`].
///
/// [`direction`]: LbfgsMemory::direction
/// [`push`]: LbfgsMemory::push
#[derive(Debug, Clone)]
pub struct LbfgsMemory<C: CurvaturePolicy<f64> = RelativeCurvature> {
    history: History<f64, DynHistory<f64>, C>,
}

impl LbfgsMemory<RelativeCurvature> {
    /// Create an empty memory keeping at most `memory` correction pairs,
    /// accepting pairs by the relative curvature guard.
    #[must_use]
    pub fn new(memory: usize) -> Self {
        Self::with_policy(memory, RelativeCurvature)
    }
}

impl<C: CurvaturePolicy<f64>> LbfgsMemory<C> {
    /// Create an empty memory keeping at most `memory` correction pairs,
    /// accepting pairs by `policy`.
    #[must_use]
    pub fn with_policy(memory: usize, policy: C) -> Self {
        Self {
            history: History::new(DynHistory::new(memory), policy),
        }
    }

    /// Number of stored correction pairs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.history.len()
    }

    /// Whether no correction pairs are stored yet (first iteration).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    /// Descent direction `d = −H·g` from the two-loop recursion, where `H`
    /// is the implicit limited-memory inverse-Hessian approximation. With
    /// no stored pairs this reduces to steepest descent `d = −g`.
    ///
    /// The initial Hessian scaling `γ = (sₖᵀyₖ)/(yₖᵀyₖ)` uses the newest
    /// pair (Nocedal & Wright, Alg. 7.4).
    ///
    /// # Panics
    /// Panics if the gradient dimension differs from the recorded history.
    #[must_use]
    pub fn direction(&self, gradient: &[f64]) -> Vec<f64> {
        let mut direction = vec![0.0_f64; gradient.len()];
        self.history.direction(gradient, &mut direction);
        direction
    }

    /// Record a correction pair, evicting the oldest when full. The pair
    /// is stored only if the acceptance policy admits it (skipping
    /// preserves positive-definiteness of the implicit inverse-Hessian);
    /// returns whether it was stored.
    ///
    /// Both vectors must share the same length; the dimension is recorded
    /// on the first accepted push and enforced on every later one.
    ///
    /// # Errors
    ///
    /// [`HistoryError`](crate::history::HistoryError) if the pair's
    /// vectors differ in length or disagree with the recorded dimension
    /// — checked in every build profile (the founding port's
    /// `debug_assert` let a release build write at an inconsistent
    /// stride).
    #[expect(
        clippy::needless_pass_by_value,
        reason = "preserve the public owned correction-pair API"
    )]
    pub fn push(&mut self, s: Vec<f64>, y: Vec<f64>) -> Result<bool, crate::history::HistoryError> {
        self.history.push(&s, &y)
    }
}

/// Minimise `f` with gradient `grad`, starting from `x0`, via L-BFGS.
///
/// `f: &[f64] -> f64` is the objective; `grad: &[f64] -> Vec<f64>` its gradient.
/// Returns the minimiser, the objective there, the iteration count, and whether
/// the gradient infinity-norm fell below `config.gtol`.
pub fn minimize<F, G>(x0: Vec<f64>, objective: F, grad: G, config: LbfgsConfig) -> LbfgsResult
where
    F: FnMut(&[f64]) -> f64,
    G: FnMut(&[f64]) -> Vec<f64>,
{
    minimize_with(x0, objective, grad, config, RelativeCurvature)
}

/// [`minimize`] with the history's curvature-acceptance policy chosen by
/// the caller. Crate-internal: the public driver always runs the relative
/// guard; the policy seam exists so the regression suite can run the
/// legacy absolute cutoff against the same driver (leto #494).
pub(super) fn minimize_with<F, G, C>(
    x0: Vec<f64>,
    mut objective: F,
    mut grad: G,
    config: LbfgsConfig,
    policy: C,
) -> LbfgsResult
where
    F: FnMut(&[f64]) -> f64,
    G: FnMut(&[f64]) -> Vec<f64>,
    C: CurvaturePolicy<f64>,
{
    let dimension = x0.len();
    let mut x = x0;
    let mut fx = objective(&x);
    let mut gradient = grad(&x);

    let mut mem = LbfgsMemory::with_policy(config.memory, policy);

    if f64::abs_max_slice(&gradient) < config.gtol {
        return LbfgsResult {
            x,
            fx,
            iterations: 0,
            converged: true,
        };
    }

    let mut x_new = vec![0.; dimension];
    let mut dir = vec![0.; dimension];
    let mut coefficients = vec![0.; mem.history.capacity().min(config.max_iters)];
    for it in 1..=config.max_iters {
        // ---- two-loop recursion: direction d = -H·g (shared history core) ----
        mem.history
            .direction_in(&gradient, &mut dir, &mut coefficients);

        // ---- Armijo backtracking line search ----
        let gd = f64::dot_slice(&gradient, &dir); // directional derivative (< 0 for a descent dir)
        let mut step = if mem.is_empty() {
            // first iteration: scale the steepest-descent step
            (1.0 / f64::abs_max_slice(&gradient)).min(1.0)
        } else {
            1.0
        };
        let mut fx_new = fx;
        let mut accepted = false;
        for _ in 0..config.max_line_search {
            for j in 0..dimension {
                x_new[j] = x[j] + step * dir[j];
            }
            fx_new = objective(&x_new);
            if fx_new <= fx + config.c1 * step * gd {
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            // line search failed to make progress → stop
            return LbfgsResult {
                x,
                fx,
                iterations: it,
                converged: f64::abs_max_slice(&gradient) < config.gtol,
            };
        }

        let g_new = grad(&x_new);

        // ---- store correction pair (curvature condition enforced inside) ----
        // Recycle the direction and outgoing gradient for the correction.
        for j in 0..dimension {
            dir[j] = x_new[j] - x[j];
            gradient[j] = g_new[j] - gradient[j];
        }
        mem.history
            .push(&dir, &gradient)
            .expect("matching iterate dimensions");
        std::mem::swap(&mut x, &mut x_new);
        fx = fx_new;
        gradient = g_new;

        if f64::abs_max_slice(&gradient) < config.gtol {
            return LbfgsResult {
                x,
                fx,
                iterations: it,
                converged: true,
            };
        }
    }

    LbfgsResult {
        x,
        fx,
        iterations: config.max_iters,
        converged: false,
    }
}
