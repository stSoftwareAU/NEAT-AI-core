//! Squash (activation) functions for neural network neurons.
//!
//! This module provides the squash function types and their implementations,
//! matching the TypeScript activation functions in the NEAT-AI project.

/// SELU scale parameter `alpha` (Klambauer et al., 2017).
pub const SELU_ALPHA: f32 = 1.673_263_2;
/// SELU scale parameter `lambda` (Klambauer et al., 2017).
pub const SELU_LAMBDA: f32 = 1.050_701;

/// GELU tanh-approximation cubic coefficient.
pub const GELU_COEFF: f32 = 0.044715;
/// GELU tanh-approximation scale factor `sqrt(2/pi)`.
pub const SQRT_2_OVER_PI: f32 = 0.797_884_6;

/// LeakyReLU negative-slope coefficient `alpha`.
pub const LEAKY_RELU_ALPHA: f32 = 0.01;

/// Practical upper bound for very large one-sided outputs (e.g. Exponential).
///
/// Matches the JS implementation, which uses `Number.MAX_SAFE_INTEGER`
/// (~9.007e15) as the upper bound for several unbounded activations.
pub const JS_MAX_SAFE_INTEGER: f32 = 9_007_199_254_740_992.0;

/// Softsign output limit — the function approaches but never reaches `±1`.
pub const SOFTSIGN_LIMIT: f32 = 0.99;

/// Output clamp for the unbounded Tan activation near its asymptotes (#2151).
pub const TAN_OUTPUT_CLAMP: f64 = 1000.0;
/// Output clamp for the unbounded Square activation (#2151).
pub const SQUARE_OUTPUT_CLAMP: f64 = 1e6;
/// Output clamp for the unbounded Cube activation (#2151).
pub const CUBE_OUTPUT_CLAMP: f64 = 1e6;

/// Squash function identifiers - must match TypeScript enum
///
/// Codes 35 and 36 are retired (Issues #829, #831, #832): the `Hypotenuse` and
/// `HypotenuseV2` variants no longer exist, and a compiled network declaring
/// either code is rejected at load. The gate is a doctest pair per retired
/// variant, beside a passing doctest of the same shape naming `If`. A
/// doctest compiles as its own crate linking `neat_core`, so it is an
/// out-of-crate caller: the `compile_fail` half must not compile because the
/// variant is gone, while the passing half must, so a broken fixture cannot
/// satisfy the failing half for the wrong reason.
///
/// ```
/// use neat_core::squash::SquashType;
/// let squash = SquashType::If;
/// assert_eq!(squash as u8, 34);
/// ```
///
/// ```compile_fail
/// #![allow(deprecated)] // Issue #829: the variant was deprecated before this removal
/// use neat_core::squash::SquashType;
/// let squash = SquashType::Hypotenuse;
/// ```
///
/// ```
/// use neat_core::squash::SquashType;
/// let squash = SquashType::If;
/// assert_eq!(squash as u8, 34);
/// ```
///
/// ```compile_fail
/// #![allow(deprecated)] // Issue #829: the variant was deprecated before this removal
/// use neat_core::squash::SquashType;
/// let squash = SquashType::HypotenuseV2;
/// ```
///
/// `Mean` (code 37) is deprecated (Issue #976): phase 1 of its removal under
/// #975, which issue #978 completes. Its gate has the same shape as the HYPOT
/// one had while that was deprecated: the `compile_fail` half denies the
/// `deprecated` lint and must not compile, and the passing half is the
/// identical snippet with the lint allowed.
///
/// ```
/// #[allow(deprecated)]
/// let squash = neat_core::squash::SquashType::Mean;
/// assert_eq!(squash as u8, 37);
/// ```
///
/// ```compile_fail
/// #![deny(deprecated)]
/// let squash = neat_core::squash::SquashType::Mean;
/// assert_eq!(squash as u8, 37);
/// ```
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SquashType {
    /// Identity — passes the input through unchanged.
    Identity = 0,
    /// Rectified Linear Unit — `max(0, x)`.
    Relu = 1,
    /// ReLU clamped to a maximum of 6 — `min(max(0, x), 6)`.
    Relu6 = 2,
    /// Leaky ReLU — small negative slope for `x < 0`.
    LeakyRelu = 3,
    /// Scaled Exponential Linear Unit (self-normalising).
    Selu = 4,
    /// Exponential Linear Unit.
    Elu = 5,
    /// Logistic sigmoid — output in `(0, 1)`.
    Logistic = 6,
    /// Hyperbolic tangent — output in `(-1, 1)`.
    Tanh = 7,
    /// Hard tanh — tanh clamped linearly to `[-1, 1]`.
    HardTanh = 8,
    /// Softsign — `x / (1 + |x|)`.
    Softsign = 9,
    /// Softplus — smooth approximation of ReLU, `ln(1 + e^x)`.
    Softplus = 10,
    /// Swish — `x * sigmoid(x)`.
    Swish = 11,
    /// Mish — `x * tanh(softplus(x))`.
    Mish = 12,
    /// Gaussian Error Linear Unit (tanh approximation).
    Gelu = 13,
    /// Sine of the input.
    Sine = 14,
    /// Cosine of the input.
    Cosine = 15,
    /// Tangent of the input (clamped near its asymptotes).
    Tan = 16,
    /// Inverse tangent (arctangent) of the input.
    ArcTan = 17,
    /// Gaussian bell curve — `e^(-x^2)`.
    Gaussian = 18,
    /// Bent identity — `(sqrt(x^2 + 1) - 1) / 2 + x`.
    BentIdentity = 19,
    /// Bipolar sigmoid — logistic scaled to `(-1, 1)`.
    BipolarSigmoid = 20,
    /// Bipolar sign — `-1` for `x <= 0`, `+1` otherwise.
    Bipolar = 21,
    /// Step — `0` for `x < 0`, `1` otherwise.
    Step = 22,
    /// Complement — `1 - x`.
    Complement = 23,
    /// Absolute value — `|x|`.
    Absolute = 24,
    /// Square — `x^2` (clamped for stability).
    Square = 25,
    /// Cube — `x^3` (clamped for stability).
    Cube = 26,
    /// Square root of the input.
    Sqrt = 27,
    /// Standard inverse — `1 / x` guarded against division by zero.
    StdInverse = 28,
    /// Exponential — `e^x` (clamped for stability).
    Exponential = 29,
    /// Log-sigmoid — `ln(sigmoid(x))`.
    LogSigmoid = 30,
    /// Inverse Square Root Unit.
    Isru = 31,
    // Aggregate functions (Issue #1125)
    /// Aggregate minimum of the weighted inputs.
    Minimum = 32,
    /// Aggregate maximum of the weighted inputs.
    Maximum = 33,
    /// Conditional aggregate — gate-style selection over inputs.
    If = 34,
    // Codes 35 and 36 are retired (Issue #832, part of #817): they named the
    // `Hypotenuse` / `HypotenuseV2` squashes, whose variants were deprecated
    // in #829, whose names were rejected in #830, and whose compiled networks
    // were rejected at load in #831. The codes are never reused.
    /// Deprecated: mean of the weighted inputs, then add bias.
    #[deprecated(
        note = "scheduled for removal under #978 (part of #975); stop naming this variant, and classify aggregates with SquashType::is_aggregate()"
    )]
    Mean = 37, // MEAN: (sum of weighted_inputs) / n + bias
}

/// Squash codes a compiled network may no longer declare: 35 (`HYPOT`) and
/// 36 (`HYPOTv2`) since Issue #831, and 37 (`MEAN`) since Issue #977.
///
/// The single home of the retired set (Issue #944): the loader
/// ([`crate::network::CompiledNetwork::from_parts`]) and packed validation both
/// ask [`is_retired_squash_code`], so retiring another code is a one-line
/// change that neither can miss. A retired code is never reused.
pub const RETIRED_SQUASH_CODES: [u8; 3] = [35, 36, 37];

/// Is `code` one of the [`RETIRED_SQUASH_CODES`]?
///
/// ```
/// use neat_core::squash::is_retired_squash_code;
/// assert!(is_retired_squash_code(37));
/// assert!(!is_retired_squash_code(34));
/// ```
#[must_use]
pub fn is_retired_squash_code(code: u8) -> bool {
    RETIRED_SQUASH_CODES.contains(&code)
}

/// The aggregate squash variants as an or-pattern — the single home of the
/// membership list behind [`SquashType::is_aggregate`] (Issue #446).
///
/// Prefer `is_aggregate()`; reach for this macro only where an exhaustive
/// `match` over `SquashType` needs the set as a *pattern* (a guard arm would
/// forfeit the compiler's exhaustiveness check).
macro_rules! aggregate_squash_patterns {
    () => {
        $crate::squash::SquashType::Minimum
            | $crate::squash::SquashType::Maximum
            | $crate::squash::SquashType::If
            | $crate::squash::SquashType::Mean
    };
}
pub(crate) use aggregate_squash_patterns;

impl SquashType {
    /// True for the four **aggregate** squashes — `Minimum`, `Maximum`, `If`
    /// and `Mean` (Issue #446).
    ///
    /// These reduce a neuron's whole synapse range at once rather than
    /// squashing a weighted sum, so they cannot be lane-vectorised: every
    /// batched kernel routes them to the exact single-record kernel, and
    /// tracing reports the activation itself as the hint. This predicate is
    /// the single home of that membership rule — a site that restated the list
    /// and missed a type would silently route it down the weighted-sum path.
    ///
    /// # Examples
    ///
    /// ```
    /// use neat_core::squash::SquashType;
    /// assert!(SquashType::Minimum.is_aggregate());
    /// assert!(!SquashType::Relu.is_aggregate());
    /// ```
    #[must_use]
    #[allow(deprecated)] // #978: aggregate_squash_patterns! contains the deprecated Mean variant
    pub const fn is_aggregate(self) -> bool {
        matches!(self, aggregate_squash_patterns!())
    }

    /// Whether this squash jumps: its output moves by a whole level across a
    /// point that an `f32` ulp in the pre-activation can straddle (Issues #820
    /// and #779).
    ///
    /// The members, each read from `apply_squash`:
    ///
    /// - `Step` and `Bipolar` jump at `x = 0`;
    /// - `StdInverse` is `+1e10` for `0 <= x < 1e-10` and `-1e10` just below zero;
    /// - `Exponential` is capped at `JS_MAX_SAFE_INTEGER` from `x >= 36`, where
    ///   `e^36` is about `4.3e15`;
    /// - `LogSigmoid` is capped at `-JS_MAX_SAFE_INTEGER` from `x <= -709`, where
    ///   the true value is about `-709`;
    /// - `Tan` swings between its two clamp values across the asymptote at
    ///   `pi / 2`, which no `f32` lands on.
    ///
    /// Softplus also changes behaviour at 709, but its output range clamps both
    /// sides to the same `100`, so it is not a jump. This is the one home of the
    /// membership.
    #[must_use]
    pub(crate) const fn is_discontinuous(self) -> bool {
        matches!(
            self,
            SquashType::Step
                | SquashType::Bipolar
                | SquashType::StdInverse
                | SquashType::Exponential
                | SquashType::LogSigmoid
                | SquashType::Tan
        )
    }
}

impl From<u8> for SquashType {
    fn from(v: u8) -> Self {
        match v {
            0 => SquashType::Identity,
            1 => SquashType::Relu,
            2 => SquashType::Relu6,
            3 => SquashType::LeakyRelu,
            4 => SquashType::Selu,
            5 => SquashType::Elu,
            6 => SquashType::Logistic,
            7 => SquashType::Tanh,
            8 => SquashType::HardTanh,
            9 => SquashType::Softsign,
            10 => SquashType::Softplus,
            11 => SquashType::Swish,
            12 => SquashType::Mish,
            13 => SquashType::Gelu,
            14 => SquashType::Sine,
            15 => SquashType::Cosine,
            16 => SquashType::Tan,
            17 => SquashType::ArcTan,
            18 => SquashType::Gaussian,
            19 => SquashType::BentIdentity,
            20 => SquashType::BipolarSigmoid,
            21 => SquashType::Bipolar,
            22 => SquashType::Step,
            23 => SquashType::Complement,
            24 => SquashType::Absolute,
            25 => SquashType::Square,
            26 => SquashType::Cube,
            27 => SquashType::Sqrt,
            28 => SquashType::StdInverse,
            29 => SquashType::Exponential,
            30 => SquashType::LogSigmoid,
            31 => SquashType::Isru,
            // Aggregate functions (Issue #1125)
            32 => SquashType::Minimum,
            33 => SquashType::Maximum,
            34 => SquashType::If,
            // Codes 35 and 36 are retired (Issue #832): they fall through to
            // the `Identity` fallback, but a compiled network declaring either
            // is rejected at load before this mapping runs (Issue #831).
            #[allow(deprecated)] // #978: u8 decoding of the deprecated Mean variant
            37 => SquashType::Mean,
            _ => SquashType::Identity,
        }
    }
}

/// `Isru` (`x / sqrt(1 + x^2)`). Single owner shared by the scalar and batched
/// paths (Issue #836).
#[inline]
pub(crate) fn isru(x: f32) -> f32 {
    // The f64 fallback only runs once `x * x` overflows f32, so every currently finite result stays bit-identical.
    if (x * x).is_finite() {
        x / (1.0 + x * x).sqrt()
    } else {
        let xf = f64::from(x);
        (xf / (1.0 + xf * xf).sqrt()) as f32
    }
}

/// `BentIdentity` (`(sqrt(x^2 + 1) - 1) / 2 + x`). Single owner shared by the
/// scalar and batched paths (Issue #836).
#[inline]
pub(crate) fn bent_identity(x: f32) -> f32 {
    // The f64 fallback only runs once `x * x` overflows f32, so every currently finite result stays bit-identical.
    if (x * x).is_finite() {
        ((x * x + 1.0).sqrt() - 1.0) / 2.0 + x
    } else {
        let xf = f64::from(x);
        (((xf * xf + 1.0).sqrt() - 1.0) / 2.0 + xf) as f32
    }
}

/// Apply a squash (activation) function to a value.
///
/// # Examples
///
/// ```
/// use neat_core::squash::{apply_squash, SquashType};
///
/// // ReLU maps negatives to zero and passes positives through.
/// assert_eq!(apply_squash(SquashType::Relu, -2.0), 0.0);
/// assert_eq!(apply_squash(SquashType::Relu, 3.0), 3.0);
/// // Identity returns the input unchanged.
/// assert_eq!(apply_squash(SquashType::Identity, 1.5), 1.5);
/// ```
#[inline(always)]
pub fn apply_squash(squash_type: SquashType, x: f32) -> f32 {
    match squash_type {
        SquashType::Identity => x,
        SquashType::Relu => x.max(0.0),
        SquashType::Relu6 => x.clamp(0.0, 6.0),
        SquashType::LeakyRelu => {
            if x >= 0.0 {
                x
            } else {
                LEAKY_RELU_ALPHA * x
            }
        }
        // Match TypeScript behaviour (SELU clamps upper bound to avoid exp overflow).
        SquashType::Selu => {
            if !x.is_finite() {
                return -JS_MAX_SAFE_INTEGER;
            }
            let safe_x = (x as f64).min(709.0);
            let fx = if safe_x > 0.0 {
                safe_x
            } else {
                (SELU_ALPHA as f64) * safe_x.exp() - (SELU_ALPHA as f64)
            };
            ((SELU_LAMBDA as f64) * fx) as f32
        }
        SquashType::Elu => {
            if x > 0.0 {
                x
            } else {
                x.exp() - 1.0
            }
        }
        SquashType::Logistic => 1.0 / (1.0 + (-x).exp()),
        SquashType::Tanh => x.tanh(),
        SquashType::HardTanh => x.clamp(-1.0, 1.0),
        SquashType::Softsign => {
            // Match JS ActivationRange bounds (+/-0.99) and avoid tiny f32 overshoots
            // that can fail validation (see test/propagate/ToValue.ts).
            let y = x / (1.0 + x.abs());
            // IMPORTANT: `0.99` in f32 is slightly *greater* than `0.99` in JS (f64),
            // so clamping to `SOFTSIGN_LIMIT` can still yield values > 0.99 in JS.
            // Use the next smaller f32 value to stay within the JS bounds.
            let limit = f32::from_bits(SOFTSIGN_LIMIT.to_bits() - 1);
            y.max(-limit).min(limit)
        }
        // Match TypeScript behaviour (Softplus clamps at x>=709 to 100, non-finite -> 1e-15).
        SquashType::Softplus => {
            if !x.is_finite() {
                return 1e-15;
            }
            if x >= 709.0 {
                return 100.0;
            }
            ((1.0f64 + (x as f64).exp()).ln()) as f32
        }
        SquashType::Swish => x / (1.0 + (-x).exp()),
        SquashType::Mish => x * (1.0 + x.exp()).ln().tanh(),
        SquashType::Gelu => {
            0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + GELU_COEFF * x * x * x)).tanh())
        }
        SquashType::Sine => x.sin(),
        SquashType::Cosine => ((x as f64).cos()) as f32,
        SquashType::Tan => {
            let result = (x as f64).tan();
            if !result.is_finite() {
                0.0
            } else {
                result.clamp(-TAN_OUTPUT_CLAMP, TAN_OUTPUT_CLAMP) as f32
            }
        }
        SquashType::ArcTan => x.atan(),
        SquashType::Gaussian => (-x * x).exp(),
        SquashType::BentIdentity => bent_identity(x),
        SquashType::BipolarSigmoid => 2.0 / (1.0 + (-x).exp()) - 1.0,
        SquashType::Bipolar => {
            if x > 0.0 {
                1.0
            } else {
                -1.0
            }
        }
        SquashType::Step => {
            if x > 0.0 {
                1.0
            } else {
                0.0
            }
        }
        SquashType::Complement => 1.0 - x,
        SquashType::Absolute => x.abs(),
        SquashType::Square => {
            let xf = x as f64;
            (xf * xf).min(SQUARE_OUTPUT_CLAMP) as f32
        }
        SquashType::Cube => {
            let xf = x as f64;
            (xf * xf * xf).clamp(-CUBE_OUTPUT_CLAMP, CUBE_OUTPUT_CLAMP) as f32
        }
        SquashType::Sqrt => {
            if x >= 0.0 {
                x.sqrt()
            } else {
                0.0
            }
        }
        SquashType::StdInverse => {
            if x.abs() < 1e-10 {
                if x >= 0.0 { 1e10 } else { -1e10 }
            } else {
                1.0 / x
            }
        }
        SquashType::Exponential => {
            // Match TypeScript behaviour:
            // - For non-finite x, return a safe capped value.
            // - For x >= 36, clamp to MAX_SAFE_INTEGER to prevent runaway growth.
            //   (JS uses this to avoid overflow and destabilising downstream sums.)
            if !x.is_finite() || x >= 36.0 {
                JS_MAX_SAFE_INTEGER
            } else {
                ((x as f64).exp()) as f32
            }
        }
        SquashType::LogSigmoid => {
            // Match TypeScript behaviour:
            // - Non-finite -> MIN_SAFE_INTEGER
            // - For x <= -709, exp(-x) overflows in JS; TS clamps to low bound.
            if !x.is_finite() || x <= -709.0 {
                return -JS_MAX_SAFE_INTEGER;
            }
            let xf = x as f64;
            let exp_neg_x = (-xf).exp();
            (-(1.0f64 + exp_neg_x).ln()) as f32
        }
        SquashType::Isru => isru(x),
        // Aggregate functions (Issue #1125) - these are handled specially in the
        // neuron activation loop and don't use the standard sum-then-squash pattern.
        // Return identity as a fallback if they're ever called directly.
        SquashType::Minimum | SquashType::Maximum | SquashType::If => x,
        #[allow(deprecated)] // #978: single-value fallback for the deprecated Mean variant
        SquashType::Mean => x,
    }
}
