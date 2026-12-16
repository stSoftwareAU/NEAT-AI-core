//! The role-typed `IF` exactness probe (Issue #814).
//!
//! Ports `verifyExactBehaviour` and `hasRoleTypedIfStructure` from NEAT-AI
//! `src/architecture/BehaviourGuard.ts` (revision
//! `60d6b4e5d3af20afbaaeb3420d588ad673ab8dab`), which `buildSafeCompact` in
//! `src/compact/CompactCreature.ts` runs at its end.
//!
//! When the input creature carries a role-typed `IF` structure, or a threshold
//! squash neuron (`STEP`, `BIPOLAR`, `StdInverse`, `Exponential`, `LogSigmoid`
//! or `TAN`), the safe
//! candidate is run over a deterministic probe matrix next to the original.
//! If its outputs move beyond `max(1e-5, 1e-4 * scale)`, the pass is discarded
//! (compaction judges each safe pass and keeps the last accepted one). The probe exists because a rewrite can be exact in real
//! arithmetic and still move one term by an ulp; an `IF` that then takes the
//! other branch on every record is a behaviour change no structural check sees.
//!
//! Running the probe for a threshold squash is a deliberate departure from
//! TypeScript `buildSafeCompact`, which gates it on the `IF` structure alone
//! (Issue #820): a `STEP` neuron flips on an ulp just as an `IF` branch does, and
//! cleanup's constant rescale can cause that with no `IF` in sight.
//!
//! The probe is deliberately independent of the rewrites it grades. It scores
//! both creatures through the scalar forward pass ([`compile_creature`] and
//! [`crate::network::CompiledNetwork::activate`]), never through a batched
//! kernel.
//!
//! The probe has two callers: [`crate::compact_creature`], after each safe pass,
//! and [`crate::merge_shared_signature_neurons`] as its self-guard (Issue #847).
//! [`exact_behaviour_preserved`] stays `pub(crate)`: consumers that want the
//! verdict call one of those two.

use crate::creature::{CreatureExport, NeuronExport, compile_creature, parse_squash_name};
use crate::network::CompiledNetwork;

/// Probe rows per comparison, `DEFAULT_PROBE_ROWS` in the TypeScript guard.
const DEFAULT_PROBE_ROWS: usize = 24;

/// LCG seed for the probe inputs, `DEFAULT_PROBE_SEED` in the TypeScript guard.
const DEFAULT_PROBE_SEED: f64 = 1_234_567.0;

/// Input magnitudes cycled through by row, `PROBE_SCALES` in the TypeScript guard.
const PROBE_SCALES: [f64; 3] = [1.0, 3.0, 0.25];

/// Absolute floor on the allowed output movement, `BEHAVIOUR_NOISE_FLOOR`.
const BEHAVIOUR_NOISE_FLOOR: f64 = 1e-5;

/// Relative allowance on the largest original output, `EXACT_BEHAVIOUR_TOLERANCE`.
const EXACT_BEHAVIOUR_TOLERANCE: f64 = 1e-4;

/// Lower bound on the scale the relative allowance is taken against,
/// `OUTPUT_SCALE_FLOOR`.
const OUTPUT_SCALE_FLOOR: f64 = 1e-3;

/// Modulus of the TypeScript LCG, `2147483647`, which is also its output divisor.
const LCG_MODULUS: f64 = 2_147_483_647.0;

/// Multiplier of the TypeScript LCG.
const LCG_MULTIPLIER: f64 = 1_103_515_245.0;

/// Increment of the TypeScript LCG.
const LCG_INCREMENT: f64 = 12_345.0;

/// `2^32`, the modulus JavaScript's `ToInt32` reduces by before a bitwise `&`.
const TWO_POW_32: f64 = 4_294_967_296.0;

/// Whether the creature has a role-typed `IF` structure, `hasRoleTypedIfStructure`.
///
/// True iff some neuron has squash exactly `IF` and some synapse carrying any
/// `synapse_type` has `to_uuid` equal to that neuron's uuid.
pub(crate) fn has_role_typed_if_structure(creature: &CreatureExport) -> bool {
    creature.neurons.iter().any(|neuron| {
        neuron.squash.as_deref() == Some("IF")
            && creature
                .synapses
                .iter()
                .any(|synapse| synapse.synapse_type.is_some() && synapse.to_uuid == neuron.uuid)
    })
}

/// Whether `neuron` has a discontinuous squash
/// ([`crate::squash::SquashType::is_discontinuous`], Issue #820).
///
/// The one home of that test: such a neuron jumps, so a rewrite that moves its
/// pre-activation across the jump by an ulp changes its output by a whole level.
pub(crate) fn is_discontinuous_neuron(neuron: &NeuronExport) -> bool {
    neuron
        .squash
        .as_deref()
        .and_then(|name| parse_squash_name(name).ok())
        .is_some_and(|squash| squash.is_discontinuous())
}

/// Whether the creature has a neuron with a discontinuous squash (Issue #820).
///
/// Such a neuron jumps, so a rewrite that moves its pre-activation across the
/// jump by an ulp changes its output by a whole level.
pub(crate) fn has_discontinuous_squash(creature: &CreatureExport) -> bool {
    creature.neurons.iter().any(is_discontinuous_neuron)
}

/// Whether `candidate` behaves exactly like `original` on the probe matrix.
///
/// Mirrors `measureBehaviourDeviation` followed by `compareProbeOutputs`: a
/// differing input or output count is a violation, and so is a creature that
/// fails to compile, which this port treats as not preserved.
pub(crate) fn exact_behaviour_preserved(
    original: &CreatureExport,
    candidate: &CreatureExport,
) -> bool {
    if original.input != candidate.input || original.output != candidate.output {
        return false;
    }
    let (Ok(mut before_net), Ok(mut after_net)) =
        (compile_creature(original), compile_creature(candidate))
    else {
        return false;
    };

    let rows = probe_rows(original.input);
    let before = probe_outputs(&mut before_net, &rows, original.output);
    let after = probe_outputs(&mut after_net, &rows, candidate.output);
    compare_probe_outputs(&before, &after)
}

/// Score every probe row through the scalar forward pass, copying the outputs.
fn probe_outputs(
    network: &mut CompiledNetwork,
    rows: &[Vec<f32>],
    num_outputs: usize,
) -> Vec<Vec<f32>> {
    rows.iter()
        .map(|row| network.activate(row, num_outputs))
        .collect()
}

/// The TypeScript `makeRandom` LCG, reproduced step for step.
///
/// JavaScript evaluates `state * 1103515245 + 12345` in `f64`, and then applies
/// `&` through `ToInt32`, which reduces the truncated value modulo `2^32`. The
/// mask keeps 31 bits, so the result is the truncated value modulo `2^31`.
struct ProbeRandom {
    state: f64,
}

impl ProbeRandom {
    fn new(seed: f64) -> Self {
        let mut state = seed.trunc().abs() % LCG_MODULUS;
        if state == 0.0 {
            state = 1.0;
        }
        Self { state }
    }

    /// The next value in `[0, 1]`, `state / 0x7fffffff`.
    fn next_unit(&mut self) -> f64 {
        let product_sum = self.state * LCG_MULTIPLIER + LCG_INCREMENT;
        let wrapped = product_sum.trunc().rem_euclid(TWO_POW_32);
        self.state = ((wrapped as u64) & 0x7fff_ffff) as f64;
        self.state / LCG_MODULUS
    }
}

/// The probe inputs: `DEFAULT_PROBE_ROWS` rows of `input_count` values, each
/// `f32((random() * 2 - 1) * scale)` with `scale` cycling through
/// [`PROBE_SCALES`] by row.
fn probe_rows(input_count: usize) -> Vec<Vec<f32>> {
    let mut random = ProbeRandom::new(DEFAULT_PROBE_SEED);
    let mut rows = Vec::with_capacity(DEFAULT_PROBE_ROWS);
    for row in 0..DEFAULT_PROBE_ROWS {
        let scale = PROBE_SCALES[row % PROBE_SCALES.len()];
        let mut values = Vec::with_capacity(input_count);
        for _ in 0..input_count {
            values.push(((random.next_unit() * 2.0 - 1.0) * scale) as f32);
        }
        rows.push(values);
    }
    rows
}

/// `compareProbeOutputs`: whether the candidate's outputs stay within tolerance.
///
/// Violations are: a row count that differs or is zero, a row length that
/// differs, a non-finite candidate value where the original is finite, and no
/// comparison at all. A non-finite original value is skipped. The tolerance is
/// `max(1e-5, 1e-4 * scale)`, where `scale = max(max |before|, 1e-3)`.
fn compare_probe_outputs(expected: &[Vec<f32>], actual: &[Vec<f32>]) -> bool {
    if expected.is_empty() || expected.len() != actual.len() {
        return false;
    }

    let mut worst_delta = 0.0_f64;
    let mut max_before = 0.0_f64;
    let mut comparisons = 0_usize;
    for (before_row, after_row) in expected.iter().zip(actual) {
        if before_row.len() != after_row.len() {
            return false;
        }
        for (&before, &after) in before_row.iter().zip(after_row) {
            let before = f64::from(before);
            if !before.is_finite() {
                continue;
            }
            let after = f64::from(after);
            if !after.is_finite() {
                return false;
            }
            worst_delta = worst_delta.max((after - before).abs());
            max_before = max_before.max(before.abs());
            comparisons += 1;
        }
    }

    if comparisons == 0 {
        return false;
    }
    let scale = max_before.max(OUTPUT_SCALE_FLOOR);
    worst_delta <= BEHAVIOUR_NOISE_FLOOR.max(EXACT_BEHAVIOUR_TOLERANCE * scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::creature::{NeuronExport, SynapseExport};

    fn neuron(neuron_type: &str, uuid: &str, squash: Option<&str>) -> NeuronExport {
        NeuronExport {
            id: None,
            neuron_type: neuron_type.to_string(),
            uuid: uuid.to_string(),
            bias: 0.0,
            squash: squash.map(str::to_string),
            tags: None,
            frozen: None,
        }
    }

    fn synapse(from: &str, to: &str, synapse_type: Option<&str>) -> SynapseExport {
        SynapseExport {
            from_uuid: from.to_string(),
            to_uuid: to.to_string(),
            weight: 1.0,
            synapse_type: synapse_type.map(str::to_string),
            frozen: None,
        }
    }

    fn creature(neurons: Vec<NeuronExport>, synapses: Vec<SynapseExport>) -> CreatureExport {
        CreatureExport {
            input: 1,
            output: 1,
            neurons,
            synapses,
            semantic_version: None,
            forward_only: false,
            memetic: None,
        }
    }

    #[test]
    fn the_first_probe_rows_match_the_typescript_oracle() {
        // Independent oracle: the frozen TypeScript `buildProbeInputs(2)`, run
        // under Deno. Each value is an f32 printed as f64.
        let expected: [[f64; 2]; 4] = [
            [0.8874916434288025, 0.001055241096764803],
            [0.37073278427124023, -0.7353558540344238],
            [0.04775440692901611, 0.062105774879455566],
            [-0.47191953659057617, 0.9589753150939941],
        ];
        let rows = probe_rows(2);
        assert_eq!(rows.len(), DEFAULT_PROBE_ROWS);
        for (row, wanted) in rows.iter().zip(expected) {
            assert_eq!(row.len(), 2);
            for (got, want) in row.iter().zip(wanted) {
                assert_eq!(f64::from(*got), want);
            }
        }
    }

    #[test]
    fn a_value_just_inside_the_relative_tolerance_is_preserved() {
        // Scale 1.0 makes the relative allowance 1e-4, above the 1e-5 floor.
        let before = vec![vec![1.0_f32]];
        let after = vec![vec![1.0_f32 + 0.99e-4]];
        assert!(compare_probe_outputs(&before, &after));
    }

    #[test]
    fn a_value_just_outside_the_relative_tolerance_is_a_violation() {
        let before = vec![vec![1.0_f32]];
        let after = vec![vec![1.0_f32 + 1.01e-4]];
        assert!(!compare_probe_outputs(&before, &after));
    }

    #[test]
    fn tiny_outputs_are_held_to_the_noise_floor() {
        // Zero outputs give scale 1e-3, so the relative allowance is 1e-7 and
        // the 1e-5 noise floor decides.
        let before = vec![vec![0.0_f32]];
        assert!(compare_probe_outputs(&before, &[vec![0.9e-5_f32]]));
        assert!(!compare_probe_outputs(&before, &[vec![1.1e-5_f32]]));
    }

    #[test]
    fn a_non_finite_candidate_where_the_original_is_finite_is_a_violation() {
        let before = vec![vec![1.0_f32]];
        assert!(!compare_probe_outputs(&before, &[vec![f32::NAN]]));
        assert!(!compare_probe_outputs(&before, &[vec![f32::INFINITY]]));
    }

    #[test]
    fn a_non_finite_original_value_is_skipped() {
        let before = vec![vec![f32::NAN, 1.0_f32]];
        let after = vec![vec![f32::INFINITY, 1.0_f32]];
        assert!(compare_probe_outputs(&before, &after));
    }

    #[test]
    fn a_comparison_with_nothing_to_compare_is_a_violation() {
        assert!(!compare_probe_outputs(&[], &[]));
        assert!(!compare_probe_outputs(&[vec![f32::NAN]], &[vec![f32::NAN]]));
    }

    #[test]
    fn mismatched_row_counts_or_lengths_are_violations() {
        assert!(!compare_probe_outputs(
            &[vec![1.0]],
            &[vec![1.0], vec![1.0]]
        ));
        assert!(!compare_probe_outputs(&[vec![1.0, 1.0]], &[vec![1.0]]));
    }

    #[test]
    fn an_if_with_only_untyped_inbound_edges_is_not_role_typed() {
        let c = creature(
            vec![
                neuron("hidden", "if-0", Some("IF")),
                neuron("output", "output-0", Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "if-0", None),
                synapse("if-0", "output-0", None),
            ],
        );
        assert!(!has_role_typed_if_structure(&c));
    }

    #[test]
    fn a_typed_edge_into_an_if_is_role_typed() {
        let c = creature(
            vec![
                neuron("hidden", "if-0", Some("IF")),
                neuron("output", "output-0", Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "if-0", Some("condition")),
                synapse("if-0", "output-0", None),
            ],
        );
        assert!(has_role_typed_if_structure(&c));
    }

    #[test]
    fn a_typed_edge_into_a_non_if_is_not_role_typed() {
        let c = creature(
            vec![
                neuron("hidden", "tanh-0", Some("TANH")),
                neuron("output", "output-0", Some("IDENTITY")),
            ],
            vec![
                synapse("input-0", "tanh-0", Some("positive")),
                synapse("tanh-0", "output-0", None),
            ],
        );
        assert!(!has_role_typed_if_structure(&c));
    }
}
