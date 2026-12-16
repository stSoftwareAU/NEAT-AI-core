//! Signature merge of hidden neurons that share their inward sources
//! (Issues #847, #848, #849 and #850, part of #811).
//!
//! Two hidden neurons with the same inward `(source, synapse type)` set and
//! squash are *signature twins*. Into an `IF` neuron an edge's type is its role
//! as the forward pass reads it: condition, negative, or positive (a standard
//! edge counts as positive). When their inward weights are proportional and
//! the squash makes one an affine image of the other, the later neuron `B` is
//! redundant: `B = alpha * A + beta` for every input, so its outward synapses
//! can be folded onto the earlier neuron `A`.
//!
//! # Relations
//!
//! With `k` the common ratio `w_B / w_A` over the inward edges and
//! `c = b_B - k * b_A`:
//!
//! | Relation    | Applies when                              | `alpha` | `beta`        |
//! |-------------|-------------------------------------------|---------|---------------|
//! | exact twin  | every weight and the bias are bit-equal   | `1`     | `0`           |
//! | `IDENTITY`  | squash is `IDENTITY`                      | `k`     | `c`           |
//! | `COMPLEMENT`| squash is `COMPLEMENT`                    | `k`     | `1 - k - c`   |
//! | IF | `IF`; condition weights × one positive factor, positive and negative weights × one shared `k` | `k` | `c` |
//! | scale       | `RELU` or `LeakyReLU`, `c = 0`, `k > 0`   | `k`     | `0`           |
//! | scale       | `SQRT`, `c = 0`, `k > 0`                  | `sqrt(k)` | `0`         |
//! | absolute    | `ABSOLUTE`, `c = 0`                       | `abs(k)` | `0`          |
//! | threshold   | `STEP` or `BIPOLAR`, `c = 0`, `k > 0`     | `1`     | `0`           |
//! | odd mirror  | `TANH`, `SINE`, `ArcTan`, `BIPOLAR_SIGMOID`, `SOFTSIGN`, `HARD_TANH`, `ISRU`, `Cube` or `TAN`; `c = 0`, `k = -1` | `-1` | `0` |
//! | even mirror | `GAUSSIAN`, `Cosine` or `SQUARE`; `c = 0`, `k = -1` | `1` | `0`   |
//! | logistic mirror | `LOGISTIC`; `c = 0`, `k = -1`         | `-1`    | `1`           |
//!
//! For `IF`, `k` is taken over the positive and negative edges only, and the
//! condition edges must share their own positive ratio. The condition sum
//! carries no bias, so a positive factor keeps the same branch taken, and
//! whichever branch is taken, its sum is scaled by `k`, giving
//! `B = k * A + b_B - k * b_A`.
//!
//! `c = 0` holds within the ratio test's relative tolerance (`1e-9` of the larger
//! of `|b_B|` and `|k * b_A|`) and `k = -1` within `|k + 1| <= 1e-9`. The first
//! matching row wins. Folding rewrites each outward edge `B -> T`:
//! the weight of `A -> T` becomes `w_A + alpha * w_B` (or a new edge carries
//! `alpha * w_B`) and `T`'s bias gains `beta * w_B`.
//!
//! An `IF` target `T` sums each role separately and adds its bias to whichever
//! branch is taken, so `beta * w_B` cannot go into its bias. The survivor's edge
//! in the **same role** takes `w_A + alpha * w_B` (or `B`'s edge is redirected
//! to `A`, keeping its type), `T`'s bias is untouched, and when
//! `beta * w_B != 0` a bias-1 support constant's edge into `T` in that role
//! carries it. The constant is the first bias-1 `constant` listed before `T`
//! (activation runs in list order); failing that, a canonical `constant-N` is
//! minted at the front while fewer than
//! [`MAX_SUPPORT_CONSTANTS`] constants exist; failing that, the merge is
//! declined.
//!
//! # Declines
//!
//! - `STEP` and `BIPOLAR` are declined at `k < 0`: both map `0` to their low
//!   value, so the mirror is not exact there. Every other point-wise squash
//!   (`RELU6`, `SELU`, `ELU`, `Softplus`, `Swish`, `Mish`, `GELU`,
//!   `BENT_IDENTITY`, `Exponential`, `LogSigmoid`, `StdInverse`) stays
//!   exact-twin only. A threshold branch flip downstream (for example f32
//!   rounding at a threshold) is caught by the self-guard below.
//! - An `IF` pair is declined when its condition weights are not proportional,
//!   its condition factor is negative, or its positive and negative weights do
//!   not share one factor. A source playing
//!   different roles in the two neurons puts them in different groups. A
//!   condition sum within f32 rounding of zero could take the other branch,
//!   which the self-guard catches.
//! - A group with any recurrent or self-loop member is left whole: a member
//!   whose inward source sits at or after it, or whose outward target sits at or
//!   before it, declines its entire signature group, not just itself. A neuron
//!   with no outward edge, or an inward source of unknown position, is skipped.
//! - A removed neuron must feed only listed targets that sum their inputs, or
//!   `IF` targets with a usable support constant (above). A `constant` target,
//!   an aggregate target other than `IF` (`MAXIMUM`, `MINIMUM`) or one
//!   whose squash name cannot be parsed declines the merge.
//! - Inward weights must be proportional (relative tolerance `1e-9`); a zero
//!   against a non-zero weight is not proportional, and neither is a ratio that
//!   is not finite.
//!
//! # Fixed point and self-guard
//!
//! One call merges until no group qualifies, rescanning after every merge
//! because a merge rewrites targets' weights and biases, which can change
//! other groups' signatures. The result is then graded against the input by
//! the role-typed `IF` exactness probe
//! (`exact_behaviour_preserved` in `compact_behaviour_guard`); if it moves an
//! output beyond its tolerance (`max(1e-5, 1e-4 * scale)`), the whole
//! call is refused and the input is returned unchanged.
//!
//! Memetic rows naming a removed neuron or edge go through
//! [`CreatureExport::prune_memetic`], as in [`crate::compact_parallel_bridge`].

use std::collections::{HashMap, HashSet};
use std::fmt;

use crate::compact_behaviour_guard::exact_behaviour_preserved;
use crate::compact_constant_merge::CANONICAL_CONSTANT_UUIDS;
use crate::compact_parallel_bridge::{activation_position, target_is_not_a_plain_sum};
use crate::creature::{
    CreatureExport, NeuronExport, SynapseExport, parse_squash_name, parse_synapse_type,
    synapse_type_name_from,
};
use crate::frozen_topology::{FrozenTopologyError, check_frozen_topology};
use crate::prune_cleanup::{MAX_SUPPORT_CONSTANTS, SUPPORT_CONSTANT_BIAS};
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;

/// Relative tolerance on the ratio of proportional inward weights.
const RATIO_TOLERANCE: f64 = 1e-9;

/// Result of [`merge_shared_signature_neurons`].
#[derive(Debug, Clone, PartialEq)]
pub struct SignatureMerge {
    /// The creature after the pass. Equal to the input when nothing merged.
    pub creature: CreatureExport,
    /// Number of hidden neurons removed.
    pub removed_neurons: usize,
}

/// A merge that would produce a non-finite number, or break the frozen
/// topology.
///
/// The input is never mutated, so the error leaves nothing half-written.
#[derive(Debug, Clone, PartialEq)]
pub enum SignatureMergeError {
    /// A folded outward weight (`w_A + alpha * w_B`, or `alpha * w_B` for a new
    /// edge) was not finite.
    NonFiniteWeight {
        /// UUID of the removed neuron whose outward weight did not fold.
        neuron_uuid: String,
    },
    /// A target's folded bias (`bias + beta * w_B`) was not finite.
    NonFiniteBias {
        /// UUID of the target neuron whose bias did not fold.
        neuron_uuid: String,
    },
    /// The merge would break the frozen-topology rule against the input
    /// (Issue #964): it removes a frozen neuron, or removes or rewires a synapse
    /// touching one, or a frozen synapse.
    FrozenTopology(FrozenTopologyError),
}

impl fmt::Display for SignatureMergeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFiniteWeight { neuron_uuid } => write!(
                f,
                "signature merge would give an outward weight of neuron {neuron_uuid} a non-finite value"
            ),
            Self::NonFiniteBias { neuron_uuid } => write!(
                f,
                "signature merge would give neuron {neuron_uuid} a non-finite bias"
            ),
            Self::FrozenTopology(error) => {
                write!(
                    f,
                    "signature merge would break the frozen topology: {error}"
                )
            }
        }
    }
}

impl std::error::Error for SignatureMergeError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::FrozenTopology(error) => Some(error),
            _ => None,
        }
    }
}

/// How a removed neuron `B` relates to the survivor `A`: `B = alpha * A + beta`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct OutputMap {
    alpha: f64,
    beta: f64,
}

/// What the inward edges and biases of a pair say about their relation.
struct InwardFit {
    /// Common ratio `w_B / w_A` (`1.0` when there is no non-zero pair). For an
    /// `IF` neuron it is taken over the positive and negative edges only; the
    /// condition edges carry their own positive ratio.
    k: f64,
    /// `b_B - k * b_A`.
    c: f64,
    /// `c` is zero within the same relative tolerance as the ratio, so
    /// `b_A = 0.1`, `k = -3`, `b_B = -0.3` (`c` is about `5.6e-17`) counts as
    /// `c = 0`. Both biases zero is `c = 0`.
    c_is_zero: bool,
    /// Every weight and the bias are bit-identical.
    bit_identical: bool,
}

/// The relations the pass knows, tried in table order.
#[derive(Debug, Clone, Copy)]
enum Relation {
    ExactTwin,
    Identity,
    Complement,
    IfBranch,
    Scale,
    Absolute,
    Threshold,
    OddMirror,
    EvenMirror,
    LogisticMirror,
}

const RELATIONS: [Relation; 10] = [
    Relation::ExactTwin,
    Relation::Identity,
    Relation::Complement,
    Relation::IfBranch,
    Relation::Scale,
    Relation::Absolute,
    Relation::Threshold,
    Relation::OddMirror,
    Relation::EvenMirror,
    Relation::LogisticMirror,
];

/// `k = -1` within the ratio tolerance.
fn k_is_minus_one(k: f64) -> bool {
    (k + 1.0).abs() <= RATIO_TOLERANCE
}

impl Relation {
    fn output_map(self, squash: SquashType, fit: &InwardFit) -> Option<OutputMap> {
        match self {
            Self::ExactTwin => fit.bit_identical.then_some(OutputMap {
                alpha: 1.0,
                beta: 0.0,
            }),
            Self::Identity => (squash == SquashType::Identity).then_some(OutputMap {
                alpha: fit.k,
                beta: fit.c,
            }),
            Self::Complement => (squash == SquashType::Complement).then_some(OutputMap {
                alpha: fit.k,
                beta: 1.0 - fit.k - fit.c,
            }),
            Self::IfBranch => (squash == SquashType::If).then_some(OutputMap {
                alpha: fit.k,
                beta: fit.c,
            }),
            Self::Scale => {
                if !fit.c_is_zero || fit.k <= 0.0 {
                    return None;
                }
                let alpha = match squash {
                    SquashType::Relu | SquashType::LeakyRelu => fit.k,
                    SquashType::Sqrt => fit.k.sqrt(),
                    _ => return None,
                };
                Some(OutputMap { alpha, beta: 0.0 })
            }
            Self::Absolute => {
                (fit.c_is_zero && squash == SquashType::Absolute).then(|| OutputMap {
                    alpha: fit.k.abs(),
                    beta: 0.0,
                })
            }
            Self::Threshold => (fit.c_is_zero
                && fit.k > 0.0
                && matches!(squash, SquashType::Step | SquashType::Bipolar))
            .then_some(OutputMap {
                alpha: 1.0,
                beta: 0.0,
            }),
            Self::OddMirror => (fit.c_is_zero
                && k_is_minus_one(fit.k)
                && matches!(
                    squash,
                    SquashType::Tanh
                        | SquashType::Sine
                        | SquashType::ArcTan
                        | SquashType::BipolarSigmoid
                        | SquashType::Softsign
                        | SquashType::HardTanh
                        | SquashType::Isru
                        | SquashType::Cube
                        | SquashType::Tan
                ))
            .then_some(OutputMap {
                alpha: -1.0,
                beta: 0.0,
            }),
            Self::EvenMirror => (fit.c_is_zero
                && k_is_minus_one(fit.k)
                && matches!(
                    squash,
                    SquashType::Gaussian | SquashType::Cosine | SquashType::Square
                ))
            .then_some(OutputMap {
                alpha: 1.0,
                beta: 0.0,
            }),
            Self::LogisticMirror => {
                (fit.c_is_zero && k_is_minus_one(fit.k) && squash == SquashType::Logistic)
                    .then_some(OutputMap {
                        alpha: -1.0,
                        beta: 1.0,
                    })
            }
        }
    }
}

/// A hidden neuron eligible for grouping.
struct Candidate<'a> {
    /// Index into `creature.neurons`.
    index: usize,
    /// Inward `(source, type, weight)`, sorted by `(source, type)` with ties
    /// broken by the parsed synapse type. For an `IF` neuron the type is the
    /// edge's role (a standard edge keyed as positive).
    inward: Vec<(&'a str, &'a str, f64)>,
}

/// Merge every group of hidden neurons that share an inward signature.
///
/// Never mutates `creature`. When nothing merges, or the self-guard refuses the
/// result, the returned creature is a clone of the input and `removed_neurons`
/// is `0`. See the module documentation for the relation table, the decline
/// rules and the self-guard.
///
/// # Errors
///
/// [`SignatureMergeError`] when a folded weight or bias is not finite, or
/// [`SignatureMergeError::FrozenTopology`] when a merge that would be kept
/// removes a frozen neuron, or removes or rewires a synapse touching one, or a
/// frozen synapse (Issue #964). A result the self-guard refuses is returned
/// unchanged and is not checked.
///
/// # Examples
///
/// ```
/// use neat_core::{CreatureExport, NeuronExport, SynapseExport, merge_shared_signature_neurons};
///
/// let neuron = |kind: &str, uuid: &str, bias: f64| NeuronExport {
///     id: None,
///     neuron_type: kind.to_string(),
///     uuid: uuid.to_string(),
///     bias,
///     squash: Some("IDENTITY".to_string()),
///     tags: None,
///     frozen: None,
/// };
/// let edge = |from: &str, to: &str, weight: f64| SynapseExport {
///     from_uuid: from.to_string(),
///     to_uuid: to.to_string(),
///     weight,
///     synapse_type: None,
///     frozen: None,
/// };
/// let creature = CreatureExport {
///     input: 1,
///     output: 1,
///     neurons: vec![
///         neuron("hidden", "h-a", 0.1),
///         neuron("hidden", "h-b", 0.5),
///         neuron("output", "output-0", 0.0),
///     ],
///     synapses: vec![
///         edge("input-0", "h-a", 1.0),
///         edge("input-0", "h-b", 2.0),
///         edge("h-a", "output-0", 0.5),
///         edge("h-b", "output-0", 0.25),
///     ],
///     semantic_version: None,
///     forward_only: true,
///     memetic: None,
/// };
/// let merged = merge_shared_signature_neurons(&creature).unwrap();
/// assert_eq!(merged.removed_neurons, 1);
/// // k = 2, c = 0.5 - 2 * 0.1 = 0.3: w(h-a -> out) = 0.5 + 2 * 0.25 = 1.0.
/// let weight = merged.creature.synapses.iter()
///     .find(|s| s.from_uuid == "h-a" && s.to_uuid == "output-0").unwrap().weight;
/// assert!((weight - 1.0).abs() < 1e-12);
/// // The output bias gains c * w_B = 0.3 * 0.25.
/// assert!((merged.creature.neurons[1].bias - 0.075).abs() < 1e-12);
/// ```
pub fn merge_shared_signature_neurons(
    creature: &CreatureExport,
) -> Result<SignatureMerge, SignatureMergeError> {
    let mut current = creature.clone();
    let mut removed_total = 0usize;
    while let Some((survivor, merges)) = find_group(&current) {
        removed_total += apply_group(&mut current, survivor, &merges)?;
    }
    if removed_total == 0 {
        return Ok(SignatureMerge {
            creature: creature.clone(),
            removed_neurons: 0,
        });
    }
    if !exact_behaviour_preserved(creature, &current) {
        return Ok(SignatureMerge {
            creature: creature.clone(),
            removed_neurons: 0,
        });
    }
    check_frozen_topology(creature, &current).map_err(SignatureMergeError::FrozenTopology)?;
    current.prune_memetic();
    Ok(SignatureMerge {
        creature: current,
        removed_neurons: removed_total,
    })
}

/// Scan for the first mergeable group: the survivor's neuron index and the
/// `(removed index, map)` pairs to fold into it.
fn find_group(creature: &CreatureExport) -> Option<(usize, Vec<(usize, OutputMap)>)> {
    let mut inward: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut outward: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, s) in creature.synapses.iter().enumerate() {
        outward.entry(s.from_uuid.as_str()).or_default().push(i);
        inward.entry(s.to_uuid.as_str()).or_default().push(i);
    }
    let mut neuron_index: HashMap<&str, usize> = HashMap::with_capacity(creature.neurons.len());
    for (k, n) in creature.neurons.iter().enumerate() {
        neuron_index.insert(n.uuid.as_str(), k);
    }
    let position = |uuid: &str| activation_position(uuid, &neuron_index, creature.input);

    type Key<'a> = (u8, Vec<(&'a str, &'a str)>);
    // Per group: the members, and whether any member is recurrent.
    let mut groups: Vec<(SquashType, Vec<Candidate<'_>>, bool)> = Vec::new();
    let mut group_of: HashMap<Key<'_>, usize> = HashMap::new();

    'neurons: for (k, neuron) in creature.neurons.iter().enumerate() {
        if neuron.neuron_type != "hidden" {
            continue;
        }
        let Ok(squash) = parse_squash_name(neuron.squash.as_deref().unwrap_or("IDENTITY")) else {
            continue;
        };
        let Some(own) = position(neuron.uuid.as_str()) else {
            continue;
        };
        let outs = outward.get(neuron.uuid.as_str());
        let Some(outs) = outs.filter(|o| !o.is_empty()) else {
            continue;
        };
        let mut recurrent = false;
        for &o in outs {
            if !matches!(position(creature.synapses[o].to_uuid.as_str()), Some(p) if p > own) {
                recurrent = true;
            }
        }
        // Each edge also carries its parsed type, the last sort key: an `IF`
        // may take a standard and a `positive` edge from one source, which
        // share a `(source, role)` key, and `validate_no_duplicate_synapses`
        // makes the parsed type unique per source, so the tie breaks the same
        // way whichever order the creature lists the two in.
        let mut keyed: Vec<((&str, &str, f64), SynapseType)> = Vec::new();
        for &i in inward
            .get(neuron.uuid.as_str())
            .map_or(&[][..], Vec::as_slice)
        {
            let s = &creature.synapses[i];
            let Some(p) = position(s.from_uuid.as_str()) else {
                continue 'neurons;
            };
            if p >= own {
                recurrent = true;
            }
            keyed.push((
                (
                    s.from_uuid.as_str(),
                    if squash == SquashType::If {
                        if_role(s.synapse_type.as_deref())
                    } else {
                        s.synapse_type.as_deref().unwrap_or("")
                    },
                    s.weight,
                ),
                parse_synapse_type(s.synapse_type.as_deref()),
            ));
        }
        keyed.sort_by(|(a, ta), (b, tb)| (a.0, a.1, ta).cmp(&(b.0, b.1, tb)));
        let edges: Vec<(&str, &str, f64)> = keyed.into_iter().map(|(e, _)| e).collect();
        let key: Key<'_> = (squash as u8, edges.iter().map(|e| (e.0, e.1)).collect());
        let slot = *group_of.entry(key).or_insert_with(|| {
            groups.push((squash, Vec::new(), false));
            groups.len() - 1
        });
        groups[slot].2 |= recurrent;
        groups[slot].1.push(Candidate {
            index: k,
            inward: edges,
        });
    }

    // `B` may be removed when every outward edge reaches a listed, non-constant
    // target that either sums its inputs, or is an `IF` whose role can carry
    // `beta * w_B` on a support constant (Issue #850).
    let removable = |b: &Candidate<'_>, map: &OutputMap| -> bool {
        outward[creature.neurons[b.index].uuid.as_str()]
            .iter()
            .all(|&o| {
                let edge = &creature.synapses[o];
                let Some(&t) = neuron_index.get(edge.to_uuid.as_str()) else {
                    return false;
                };
                let target = &creature.neurons[t];
                if target.neuron_type == "constant" {
                    return false;
                }
                if !target_is_not_a_plain_sum(target.squash.as_deref()) {
                    return true;
                }
                is_if_target(target)
                    && (map.beta * edge.weight == 0.0 || support_constant(creature, t).is_some())
            })
    };

    for (squash, members, recurrent) in &groups {
        if members.len() < 2 || *recurrent {
            continue;
        }
        for (ai, a) in members.iter().enumerate() {
            let mut merges = Vec::new();
            for b in &members[ai + 1..] {
                let Some(fit) = fit_inward(creature, a, b, *squash) else {
                    continue;
                };
                if let Some(map) = RELATIONS.iter().find_map(|r| r.output_map(*squash, &fit))
                    && removable(b, &map)
                {
                    merges.push((b.index, map));
                }
            }
            if !merges.is_empty() {
                return Some((a.index, merges));
            }
        }
    }
    None
}

/// Whether `target` is an `IF` neuron.
fn is_if_target(target: &NeuronExport) -> bool {
    target
        .squash
        .as_deref()
        .is_some_and(|name| matches!(parse_squash_name(name), Ok(SquashType::If)))
}

/// The bias-1 constant that carries `beta * w_B` into an `IF` target.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Support {
    /// An existing constant (its UUID).
    Reuse(String),
    /// A canonical constant to create at the front of the neuron list.
    Mint(&'static str),
}

/// Choose the support constant for the `IF` neuron at `target_index`.
///
/// Reuse the first bias-1 constant listed before the target (activation runs in
/// list order, so a later constant would be read before it is set). Otherwise
/// mint the first unused canonical UUID while fewer than
/// [`MAX_SUPPORT_CONSTANTS`] constants exist. `None` declines the merge.
fn support_constant(creature: &CreatureExport, target_index: usize) -> Option<Support> {
    if let Some(n) = creature
        .neurons
        .iter()
        .take(target_index)
        .find(|n| n.neuron_type == "constant" && n.bias == SUPPORT_CONSTANT_BIAS)
    {
        return Some(Support::Reuse(n.uuid.clone()));
    }
    let constants = creature
        .neurons
        .iter()
        .filter(|n| n.neuron_type == "constant")
        .count();
    if constants >= MAX_SUPPORT_CONSTANTS {
        return None;
    }
    CANONICAL_CONSTANT_UUIDS
        .iter()
        .copied()
        .find(|uuid| creature.neurons.iter().all(|n| n.uuid != *uuid))
        .map(Support::Mint)
}

/// The role an inward edge plays in an `IF` neuron, as the forward pass reads
/// it: a standard edge (untyped or any unrecognised type) feeds the positive sum.
fn if_role(synapse_type: Option<&str>) -> &'static str {
    // `if_role` never returns Standard, the only type without a name, so the
    // default is unreachable.
    synapse_type_name_from(parse_synapse_type(synapse_type).if_role()).unwrap_or_default()
}

/// Whether an `IF` role key names the condition role.
fn is_condition_role(role: &str) -> bool {
    synapse_type_name_from(SynapseType::Condition) == Some(role)
}

/// Common ratio `w_B / w_A` over `(w_A, w_B)` pairs, or `None` when the pairs
/// are not proportional. A `0/0` pair is skipped; `1.0` when none remain.
fn common_ratio(pairs: impl Iterator<Item = (f64, f64)>) -> Option<f64> {
    let mut k: Option<f64> = None;
    for (wa, wb) in pairs {
        if wa == 0.0 && wb == 0.0 {
            continue;
        }
        if wa == 0.0 || wb == 0.0 {
            return None;
        }
        let r = wb / wa;
        // An overflowing ratio would make the tolerance test `inf > tol * inf` false.
        if !r.is_finite() {
            return None;
        }
        match k {
            None => k = Some(r),
            Some(first) => {
                if (r - first).abs() > RATIO_TOLERANCE * first.abs().max(r.abs()) {
                    return None;
                }
            }
        }
    }
    Some(k.unwrap_or(1.0))
}

/// Align `a` and `b` (same key, so same edge order) and fit `B = k * A + c`.
fn fit_inward(
    creature: &CreatureExport,
    a: &Candidate<'_>,
    b: &Candidate<'_>,
    squash: SquashType,
) -> Option<InwardFit> {
    let bias_a = creature.neurons[a.index].bias;
    let bias_b = creature.neurons[b.index].bias;
    let mut bit_identical = bias_a == bias_b;
    for (ea, eb) in a.inward.iter().zip(&b.inward) {
        bit_identical &= ea.2 == eb.2;
    }
    let pairs = || a.inward.iter().zip(&b.inward);
    let k = if squash == SquashType::If {
        let condition = common_ratio(
            pairs()
                .filter(|(ea, _)| is_condition_role(ea.1))
                .map(|(ea, eb)| (ea.2, eb.2)),
        )?;
        if condition <= 0.0 {
            return None;
        }
        common_ratio(
            pairs()
                .filter(|(ea, _)| !is_condition_role(ea.1))
                .map(|(ea, eb)| (ea.2, eb.2)),
        )?
    } else {
        common_ratio(pairs().map(|(ea, eb)| (ea.2, eb.2)))?
    };
    let c = bias_b - k * bias_a;
    let c_is_zero = c.abs() <= RATIO_TOLERANCE * bias_b.abs().max((k * bias_a).abs());
    Some(InwardFit {
        k,
        c,
        c_is_zero,
        bit_identical,
    })
}

/// Fold each `(B, map)` into `survivor`, then drop the `B`s. Returns the count.
fn apply_group(
    creature: &mut CreatureExport,
    survivor: usize,
    merges: &[(usize, OutputMap)],
) -> Result<usize, SignatureMergeError> {
    let a_uuid = creature.neurons[survivor].uuid.clone();
    let neuron_index: HashMap<String, usize> = creature
        .neurons
        .iter()
        .enumerate()
        .map(|(k, n)| (n.uuid.clone(), k))
        .collect();
    let mut removed: HashSet<String> = HashSet::new();
    let mut doomed_edges: HashSet<usize> = HashSet::new();

    let mut mint: Option<&'static str> = None;

    for &(b, map) in merges {
        let b_uuid = creature.neurons[b].uuid.clone();
        // The survivor's outward edges, keyed by target and, for an `IF`
        // target, by the role the edge plays there.
        let key_of =
            |creature: &CreatureExport, s: &SynapseExport| -> (String, Option<&'static str>) {
                let role = neuron_index
                    .get(s.to_uuid.as_str())
                    .filter(|&&t| is_if_target(&creature.neurons[t]))
                    .map(|_| if_role(s.synapse_type.as_deref()));
                (s.to_uuid.clone(), role)
            };
        let mut a_out: HashMap<(String, Option<&'static str>), usize> = creature
            .synapses
            .iter()
            .enumerate()
            .filter(|(i, s)| s.from_uuid == a_uuid && !doomed_edges.contains(i))
            .map(|(i, s)| (key_of(creature, s), i))
            .collect();
        let b_out: Vec<usize> = creature
            .synapses
            .iter()
            .enumerate()
            .filter(|(_, s)| s.from_uuid == b_uuid)
            .map(|(i, _)| i)
            .collect();
        for o in b_out {
            let w_b = creature.synapses[o].weight;
            let target = creature.synapses[o].to_uuid.clone();
            let key = key_of(creature, &creature.synapses[o]);
            debug_assert!(
                neuron_index
                    .get(target.as_str())
                    .is_some_and(|&t| t > survivor),
                "a folded edge must stay forward"
            );
            if let Some(&existing) = a_out.get(&key) {
                let folded = creature.synapses[existing].weight + map.alpha * w_b;
                if !folded.is_finite() {
                    return Err(SignatureMergeError::NonFiniteWeight {
                        neuron_uuid: b_uuid,
                    });
                }
                creature.synapses[existing].weight = folded;
                doomed_edges.insert(o);
            } else {
                let moved = map.alpha * w_b;
                if !moved.is_finite() {
                    return Err(SignatureMergeError::NonFiniteWeight {
                        neuron_uuid: b_uuid,
                    });
                }
                let syn = &mut creature.synapses[o];
                syn.from_uuid.clone_from(&a_uuid);
                syn.weight = moved;
                a_out.insert(key.clone(), o);
            }
            let Some(&t) = neuron_index.get(target.as_str()) else {
                continue;
            };
            let carried = map.beta * w_b;
            if let Some(role) = key.1 {
                // An `IF` bias is not part of any role sum, so `beta * w_B`
                // rides a bias-1 constant's edge into the same role.
                if carried == 0.0 {
                    continue;
                }
                if !carried.is_finite() {
                    return Err(SignatureMergeError::NonFiniteWeight {
                        neuron_uuid: b_uuid,
                    });
                }
                let support = support_constant(creature, t)
                    .expect("find_group only accepts an IF edge with a support constant");
                let constant_uuid = match &support {
                    Support::Reuse(uuid) => uuid.clone(),
                    Support::Mint(uuid) => {
                        mint = Some(uuid);
                        (*uuid).to_string()
                    }
                };
                let synapse_type = creature.synapses[o].synapse_type.clone();
                let existing = creature.synapses.iter().position(|s| {
                    s.from_uuid == constant_uuid
                        && s.to_uuid == target
                        && if_role(s.synapse_type.as_deref()) == role
                });
                if let Some(i) = existing {
                    let folded = creature.synapses[i].weight + carried;
                    if !folded.is_finite() {
                        return Err(SignatureMergeError::NonFiniteWeight {
                            neuron_uuid: b_uuid,
                        });
                    }
                    creature.synapses[i].weight = folded;
                } else {
                    creature.synapses.push(SynapseExport {
                        from_uuid: constant_uuid,
                        to_uuid: target,
                        weight: carried,
                        synapse_type,
                        frozen: None,
                    });
                }
            } else {
                let bias = creature.neurons[t].bias + carried;
                if !bias.is_finite() {
                    return Err(SignatureMergeError::NonFiniteBias {
                        neuron_uuid: target,
                    });
                }
                creature.neurons[t].bias = bias;
            }
        }
        removed.insert(b_uuid);
    }

    let mut index = 0usize;
    creature.synapses.retain(|s| {
        let keep = !doomed_edges.contains(&index)
            && !removed.contains(&s.to_uuid)
            && !removed.contains(&s.from_uuid);
        index += 1;
        keep
    });
    creature.neurons.retain(|n| !removed.contains(&n.uuid));
    if let Some(uuid) = mint {
        creature.neurons.insert(
            0,
            NeuronExport {
                id: None,
                neuron_type: "constant".to_string(),
                uuid: uuid.to_string(),
                bias: SUPPORT_CONSTANT_BIAS,
                squash: None,
                tags: None,
                frozen: None,
            },
        );
    }
    Ok(removed.len())
}
