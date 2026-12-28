//! The L-BFGS curvature-history core shared by both driver shells.
//!
//! At the founding, the Armijo and Wolfe drivers each carried a private
//! copy of the same mathematics: a ring of `(s, y)` correction pairs, the
//! Nocedal two-loop recursion over it, and a curvature-acceptance test on
//! [`History::push`]. Any fix to that mathematics had to be made twice and
//! could drift. This module is the one implementation both shells sit on:
//!
//! - [`History`] owns the ring bookkeeping, the two-loop recursion, and
//!   pair acceptance. It is generic over the scalar (`T: RealScalar`, the
//!   leto substrate contract), the storage ([`HistoryStorage`]), and the
//!   acceptance rule ([`CurvaturePolicy`]) — all resolved at compile time.
//! - [`DynHistory`] is the runtime-capacity ring (flat `Vec` storage,
//!   allocated lazily on the first accepted pair); [`StaticHistory`] fixes
//!   the capacity in the type, for small or embedded problems.
//! - [`RelativeCurvature`] is the default acceptance policy: the
//!   scale-invariant guard `sᵀy > ε·‖s‖·‖y‖` with `ε` the working
//!   precision of `T` (the leto #494 fix — an absolute cutoff starves the
//!   history near a minimum and makes the algorithm depend on the
//!   objective's units). [`AbsoluteCurvature`] retains a fixed threshold
//!   for bit-compatibility with the founding ports' regression behaviour,
//!   and [`PositiveCurvature`] is the Wolfe shell's plain `sᵀy > 0` guard.
//!
//! The shells keep their documented divergent behaviour — externally owned
//! history and lazy allocation on the Armijo side; eager workspace, the
//! strong-Wolfe search, and the termination taxonomy on the Wolfe side.
//! What they share is this core, per ADR 0001's caution against silently
//! merging the shells themselves.
//!
//! All slice arithmetic runs through the leto substrate kernels
//! (`Scalar::dot_slice` / `axpy_slice` / `scale_slice`,
//! `RealScalar::abs_max_slice`), behind Hermes' bit-identical gate.

use core::marker::PhantomData;

use leto_ops::RealScalar;

use crate::scalar::machine_epsilon;

/// Failure modes of a curvature-pair [`History::push`].
///
/// A rejected pair (the acceptance policy declines it) is not an error —
/// [`History::push`] returns `Ok(false)` for it. These variants are the
/// shape contract: a pair whose length disagrees with its partner or with
/// the dimension recorded by earlier pairs is a caller bug, reported in
/// every build profile. (The founding Armijo port checked the second case
/// with a `debug_assert` only, so a release build wrote the pair at an
/// inconsistent stride and silently corrupted neighbouring ring slots.)
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum HistoryError {
    /// The pair's two vectors have different lengths.
    #[error(
        "curvature pair length mismatch: step has {step} elements, \
         gradient difference has {difference}"
    )]
    PairLengthMismatch {
        /// Length of the step vector `s`.
        step: usize,
        /// Length of the gradient-difference vector `y`.
        difference: usize,
    },

    /// The pair's length disagrees with the recorded history dimension.
    #[error(
        "curvature pair length {actual} does not match the recorded \
         history dimension {expected}"
    )]
    DimensionMismatch {
        /// The dimension recorded by the first accepted pair.
        expected: usize,
        /// The length of the pair that was pushed.
        actual: usize,
    },
}

/// Curvature-acceptance policy: whether a candidate pair `(s, y)` is
/// stored, decided from the pair's geometry alone.
///
/// Implementations receive the curvature `sᵀy` and the two vector norms,
/// so a policy can be absolute (a fixed threshold on `sᵀy`), relative (a
/// threshold on the dimensionless ratio `sᵀy / (‖s‖·‖y‖)`), or anything
/// between. The policy is a type parameter of [`History`], fixed when the
/// history is constructed — there is no mutable acceptance field to change
/// mid-run.
pub trait CurvaturePolicy<T: RealScalar> {
    /// Whether the pair with this curvature and these norms is stored.
    fn accepts(&self, curvature: T, step_norm: T, difference_norm: T) -> bool;
}

/// The default policy: accept when `sᵀy > ε·‖s‖·‖y‖`, with `ε` the
/// machine epsilon of the working scalar.
///
/// The ratio `sᵀy / (‖s‖·‖y‖)` is the cosine of the angle between the step
/// and the gradient difference — a pure geometry statement, independent of
/// the objective's units and of how close the iterate is to a minimum.
/// The founding Armijo port's absolute cutoff (`sᵀy > 1e-12`, inherited
/// from leto) rejected every pair once the steps shrank near a minimiser,
/// starving the history and stalling the driver (leto #494: the default
/// configuration stalls at `‖g‖∞ ≈ 4e-6` on a cond-1e4 quadratic, with
/// most pairs rejected). The relative guard rejects only pairs that are
/// numerically orthogonal — curvature at the noise floor of the working
/// precision — and accepts at every scale.
#[derive(Clone, Copy, Debug, Default)]
pub struct RelativeCurvature;

impl<T: RealScalar> CurvaturePolicy<T> for RelativeCurvature {
    fn accepts(&self, curvature: T, step_norm: T, difference_norm: T) -> bool {
        curvature > machine_epsilon::<T>() * step_norm * difference_norm
    }
}

/// A fixed absolute threshold on `sᵀy`.
///
/// Retained for bit-compatibility with the founding ports' regression
/// behaviour: [`AbsoluteCurvature::legacy`] reproduces the leto port's
/// hard-coded `1e-12` cutoff exactly. An absolute threshold is not
/// scale-invariant — rescaling the objective changes which pairs are
/// accepted — so new drivers should use [`RelativeCurvature`].
#[derive(Clone, Copy, Debug)]
pub struct AbsoluteCurvature<T> {
    threshold: T,
}

impl<T> AbsoluteCurvature<T> {
    /// A policy accepting pairs with `sᵀy` strictly above `threshold`.
    #[must_use]
    pub const fn new(threshold: T) -> Self {
        Self { threshold }
    }

    /// The fixed threshold.
    #[must_use]
    pub const fn threshold(&self) -> T
    where
        T: Copy,
    {
        self.threshold
    }
}

impl AbsoluteCurvature<f64> {
    /// The founding Armijo port's hard-coded cutoff, from leto's L-BFGS.
    pub const LEGACY_CUTOFF: f64 = 1e-12;

    /// The legacy policy: accept when `sᵀy > 1e-12`, exactly as the
    /// founding Armijo port (and leto before it) did.
    #[must_use]
    pub const fn legacy() -> Self {
        Self::new(Self::LEGACY_CUTOFF)
    }
}

impl<T: RealScalar> CurvaturePolicy<T> for AbsoluteCurvature<T> {
    fn accepts(&self, curvature: T, _step_norm: T, _difference_norm: T) -> bool {
        curvature > self.threshold
    }
}

/// The Wolfe shell's guard: accept when `sᵀy > 0`.
///
/// A non-positive inner product means the objective curved the wrong way
/// along the step (numerical noise or non-convexity at this scale), and
/// retaining the pair would poison the positive-definiteness of the
/// implicit inverse-Hessian approximation. The strong-Wolfe search
/// already works to produce positive curvature; this guard is the
/// history's own check, preserved from the founding Wolfe port.
#[derive(Clone, Copy, Debug, Default)]
pub struct PositiveCurvature;

impl<T: RealScalar> CurvaturePolicy<T> for PositiveCurvature {
    fn accepts(&self, curvature: T, _step_norm: T, _difference_norm: T) -> bool {
        curvature > T::ZERO
    }
}

/// Backing storage for a [`History`] ring: flat pair buffers plus the
/// per-pair scalars `rho = 1/(sᵀy)`.
///
/// Slot `i` of the ring occupies `i * dimension..(i + 1) * dimension` of
/// each flat buffer. Storage is allocated for a dimension once, by
/// [`HistoryStorage::allocate`], before the first pair is written; the
/// ring bookkeeping (which slot is oldest, how many pairs are live) lives
/// in [`History`], not in the storage.
pub trait HistoryStorage<T: RealScalar> {
    /// Maximum number of correction pairs the ring holds.
    fn capacity(&self) -> usize;

    /// Allocate the flat buffers for pairs of length `dimension`.
    ///
    /// Called at most once, before the first write; a no-op if the
    /// buffers are already allocated.
    fn allocate(&mut self, dimension: usize);

    /// The `dimension`-element step vector stored at `slot`.
    fn step_row(&self, slot: usize, dimension: usize) -> &[T];

    /// The `dimension`-element gradient-difference vector at `slot`.
    fn difference_row(&self, slot: usize, dimension: usize) -> &[T];

    /// The scalar `rho = 1/(sᵀy)` stored at `slot`.
    fn rho(&self, slot: usize) -> T;

    /// Write a pair and its `rho` into `slot`.
    fn write_pair(&mut self, slot: usize, dimension: usize, step: &[T], difference: &[T], rho: T);
}

/// Runtime-capacity ring storage: flat `Vec` buffers of
/// `capacity * dimension`, allocated lazily on the first accepted pair.
///
/// This is the founding ports' storage shape (the Armijo port's CSR-shaped
/// ring): one allocation per buffer rather than one per pair, eviction by
/// in-place overwrite rather than shifting.
#[derive(Clone, Debug)]
pub struct DynHistory<T> {
    capacity: usize,
    steps: Vec<T>,
    differences: Vec<T>,
    rhos: Vec<T>,
}

impl<T> DynHistory<T> {
    /// Empty storage holding at most `capacity` pairs (at least one).
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            steps: Vec::new(),
            differences: Vec::new(),
            rhos: Vec::new(),
        }
    }
}

impl<T: RealScalar> HistoryStorage<T> for DynHistory<T> {
    fn capacity(&self) -> usize {
        self.capacity
    }

    fn allocate(&mut self, dimension: usize) {
        if self.rhos.is_empty() {
            self.steps = vec![T::ZERO; self.capacity * dimension];
            self.differences = vec![T::ZERO; self.capacity * dimension];
            self.rhos = vec![T::ZERO; self.capacity];
        }
    }

    fn step_row(&self, slot: usize, dimension: usize) -> &[T] {
        &self.steps[slot * dimension..(slot + 1) * dimension]
    }

    fn difference_row(&self, slot: usize, dimension: usize) -> &[T] {
        &self.differences[slot * dimension..(slot + 1) * dimension]
    }

    fn rho(&self, slot: usize) -> T {
        self.rhos[slot]
    }

    fn write_pair(&mut self, slot: usize, dimension: usize, step: &[T], difference: &[T], rho: T) {
        self.steps[slot * dimension..(slot + 1) * dimension].copy_from_slice(step);
        self.differences[slot * dimension..(slot + 1) * dimension].copy_from_slice(difference);
        self.rhos[slot] = rho;
    }
}

/// Compile-time-capacity ring storage: the capacity `M` is a type
/// parameter, selected by the consumer's storage regime at compile time.
///
/// The `rho` scalars live in a fixed `[T; M]` array; the flat pair
/// buffers are allocated exactly once, at `M * dimension`, on the first
/// accepted pair and never grow. For small or embedded problems where the
/// history size is part of the problem's shape, not a runtime choice.
#[derive(Clone, Debug)]
pub struct StaticHistory<T, const M: usize> {
    steps: Vec<T>,
    differences: Vec<T>,
    rhos: [T; M],
}

impl<T: RealScalar, const M: usize> StaticHistory<T, M> {
    /// Empty storage holding at most `M` pairs.
    #[must_use]
    pub fn new() -> Self {
        Self {
            steps: Vec::new(),
            differences: Vec::new(),
            rhos: core::array::from_fn(|_| T::ZERO),
        }
    }
}

impl<T: RealScalar, const M: usize> Default for StaticHistory<T, M> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: RealScalar, const M: usize> HistoryStorage<T> for StaticHistory<T, M> {
    fn capacity(&self) -> usize {
        M
    }

    fn allocate(&mut self, dimension: usize) {
        if self.steps.is_empty() {
            self.steps = vec![T::ZERO; M * dimension];
            self.differences = vec![T::ZERO; M * dimension];
        }
    }

    fn step_row(&self, slot: usize, dimension: usize) -> &[T] {
        &self.steps[slot * dimension..(slot + 1) * dimension]
    }

    fn difference_row(&self, slot: usize, dimension: usize) -> &[T] {
        &self.differences[slot * dimension..(slot + 1) * dimension]
    }

    fn rho(&self, slot: usize) -> T {
        self.rhos[slot]
    }

    fn write_pair(&mut self, slot: usize, dimension: usize, step: &[T], difference: &[T], rho: T) {
        self.steps[slot * dimension..(slot + 1) * dimension].copy_from_slice(step);
        self.differences[slot * dimension..(slot + 1) * dimension].copy_from_slice(difference);
        self.rhos[slot] = rho;
    }
}

/// A bounded ring of L-BFGS correction pairs `(s, y)` with the two-loop
/// recursion over it — the shared core of both driver shells.
///
/// Pairs are addressed by logical position: position `0` is the oldest
/// surviving pair, position `len - 1` the newest. When the ring is full, a
/// push overwrites the oldest pair in place.
#[derive(Clone, Debug)]
pub struct History<T, S, C = RelativeCurvature>
where
    T: RealScalar,
    S: HistoryStorage<T>,
    C: CurvaturePolicy<T>,
{
    storage: S,
    policy: C,
    /// Problem dimension recorded by the first accepted pair (or by
    /// [`History::preallocate`]); enforced on every later push.
    dimension: Option<usize>,
    /// Ring slot of the oldest surviving pair.
    start: usize,
    /// Number of stored pairs, in `0..=capacity`.
    len: usize,
    scalar: PhantomData<T>,
}

impl<T, S, C> History<T, S, C>
where
    T: RealScalar,
    S: HistoryStorage<T>,
    C: CurvaturePolicy<T>,
{
    /// An empty history over `storage`, accepting pairs by `policy`.
    ///
    /// # Panics
    ///
    /// Panics if the storage capacity is zero.
    #[must_use]
    pub fn new(storage: S, policy: C) -> Self {
        assert!(
            storage.capacity() >= 1,
            "history capacity must be at least 1"
        );
        Self {
            storage,
            policy,
            dimension: None,
            start: 0,
            len: 0,
            scalar: PhantomData,
        }
    }

    /// Number of stored correction pairs.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether no correction pairs are stored yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Maximum number of correction pairs the ring holds.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.storage.capacity()
    }

    /// The recorded problem dimension, once a pair has been accepted or
    /// the storage preallocated.
    #[must_use]
    pub fn dimension(&self) -> Option<usize> {
        self.dimension
    }

    /// Allocate the storage for pairs of length `dimension` now and
    /// record the dimension, instead of waiting for the first pair.
    ///
    /// The Wolfe shell's eager-workspace contract: every buffer the
    /// driver will ever touch exists before the first iteration. A no-op
    /// if a dimension is already recorded.
    pub fn preallocate(&mut self, dimension: usize) {
        if self.dimension.is_none() {
            self.storage.allocate(dimension);
            self.dimension = Some(dimension);
        }
    }

    /// Record a correction pair, evicting the oldest when full.
    ///
    /// The pair is stored only if the acceptance policy admits it
    /// (skipping preserves positive-definiteness of the implicit
    /// inverse-Hessian); the return value says whether it was stored.
    /// The dimension is recorded on the first accepted pair and enforced
    /// on every later one.
    ///
    /// # Errors
    ///
    /// [`HistoryError::PairLengthMismatch`] if `step` and `difference`
    /// differ in length, [`HistoryError::DimensionMismatch`] if their
    /// length disagrees with the recorded dimension — in every build
    /// profile, never a silent write at an inconsistent stride.
    pub fn push(&mut self, step: &[T], difference: &[T]) -> Result<bool, HistoryError> {
        if step.len() != difference.len() {
            return Err(HistoryError::PairLengthMismatch {
                step: step.len(),
                difference: difference.len(),
            });
        }
        let n = step.len();
        if n == 0 {
            return Ok(false);
        }
        if let Some(recorded) = self.dimension
            && recorded != n
        {
            return Err(HistoryError::DimensionMismatch {
                expected: recorded,
                actual: n,
            });
        }
        let curvature = T::dot_slice(step, difference);
        let step_norm = T::dot_slice(step, step).sqrt();
        let difference_norm = T::dot_slice(difference, difference).sqrt();
        if !self.policy.accepts(curvature, step_norm, difference_norm) {
            return Ok(false);
        }
        if self.dimension.is_none() {
            self.storage.allocate(n);
            self.dimension = Some(n);
        }
        let capacity = self.storage.capacity();
        let slot = if self.len < capacity {
            let slot = (self.start + self.len) % capacity;
            self.len += 1;
            slot
        } else {
            let slot = self.start;
            self.start = (self.start + 1) % capacity;
            slot
        };
        self.storage
            .write_pair(slot, n, step, difference, T::ONE / curvature);
        Ok(true)
    }

    /// Write the descent direction `d = −H·g` into `direction`, where `H`
    /// is the implicit limited-memory inverse-Hessian approximation.
    ///
    /// The Nocedal two-loop recursion (Nocedal & Wright, Alg. 7.5): the
    /// first pass walks newest→oldest computing the `α` coefficients, the
    /// initial scaling is the Barzilai–Borwein factor
    /// `γ = (sᵀy)/(yᵀy)` from the newest pair, and the second pass walks
    /// oldest→newest accumulating the direction. With no stored pairs
    /// this reduces to steepest descent `d = −g`.
    ///
    /// # Panics
    ///
    /// Panics if `gradient` and `direction` differ in length, or if the
    /// gradient length differs from the recorded history dimension.
    pub fn direction(&self, gradient: &[T], direction: &mut [T]) {
        let mut alphas = vec![T::ZERO; self.len];
        self.direction_in(gradient, direction, &mut alphas);
    }

    /// As [`Self::direction`], with reusable two-loop coefficients.
    ///
    /// # Panics
    /// Same dimension contract as [`Self::direction`]. Scratch needs at least
    /// [`Self::len`] elements, so capacity elements suffice across updates.
    pub fn direction_in(&self, gradient: &[T], direction: &mut [T], scratch: &mut [T]) {
        let alphas = &mut scratch[..self.len];
        assert_eq!(
            gradient.len(),
            direction.len(),
            "direction output length {} != gradient length {}",
            direction.len(),
            gradient.len()
        );
        direction.copy_from_slice(gradient);
        if self.len == 0 {
            negate(direction);
            return;
        }
        let dimension = self
            .dimension
            .expect("invariant: len > 0 implies a dimension was recorded");
        assert_eq!(
            gradient.len(),
            dimension,
            "gradient length {} != stored history dimension {dimension}",
            gradient.len()
        );
        let capacity = self.storage.capacity();
        // First pass, newest → oldest: `position` counts from the oldest
        // pair, so the pass runs the position range in reverse.
        for position in (0..self.len).rev() {
            let slot = (self.start + position) % capacity;
            let rho = self.storage.rho(slot);
            let alpha = rho * T::dot_slice(self.storage.step_row(slot, dimension), direction);
            alphas[position] = alpha;
            T::axpy_slice(
                T::ZERO - alpha,
                self.storage.difference_row(slot, dimension),
                direction,
            );
        }
        // γ uses the newest pair (the last position).
        let newest = (self.start + self.len - 1) % capacity;
        let newest_step = self.storage.step_row(newest, dimension);
        let newest_difference = self.storage.difference_row(newest, dimension);
        let squared = T::dot_slice(newest_difference, newest_difference);
        if squared > T::ZERO {
            let gamma = T::dot_slice(newest_step, newest_difference) / squared;
            if gamma > T::ZERO {
                T::scale_slice(direction, gamma);
            }
        }
        // Second pass, oldest → newest.
        for (position, alpha) in alphas.iter().enumerate() {
            let slot = (self.start + position) % capacity;
            let rho = self.storage.rho(slot);
            let beta = rho * T::dot_slice(self.storage.difference_row(slot, dimension), direction);
            T::axpy_slice(
                *alpha - beta,
                self.storage.step_row(slot, dimension),
                direction,
            );
        }
        negate(direction);
    }
}

/// `values = −values`, element-wise.
fn negate<T: RealScalar>(values: &mut [T]) {
    for value in values.iter_mut() {
        *value = T::ZERO - *value;
    }
}

#[cfg(test)]
mod tests;
