//! Lossless numeric transport for discovery's row-only compensation operation.
//!
//! JSON carries identities only. Numeric slices and the numeric return slab
//! preserve NaN, infinities and signed zero across the WASM boundary.

use serde::Deserialize;

use crate::discovery_compensation::{
    CompensationMode, CompensationNeuron, CompensationSynapse, CompensationWriteKind,
    ConstantBiasDelta, SurvivorWeightDelta, apply_remove_neuron_compensation_rows,
};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Descriptor {
    neuron_uuids: Vec<Option<String>>,
    synapse_from_uuids: Vec<Option<String>>,
    synapse_to_uuids: Vec<Option<String>>,
    removed_uuid: String,
    constant_target_uuids: Vec<String>,
    redistribution: Option<Redistribution>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Redistribution {
    survivor_uuid: String,
    target_uuid: String,
}

/// Decode identities, apply the native remedy, and encode ordered row writes.
///
/// `descriptor_json` contains `neuronUuids`, `synapseFromUuids`,
/// `synapseToUuids` (nullable string arrays), `removedUuid` (string),
/// `constantTargetUuids` (string array), and optional `redistribution` with
/// string `survivorUuid` / `targetUuid`. Each numeric slice matches its label
/// array exactly. Missing bias values are zero-filled by the host; an absent
/// mean is represented by NaN. All numeric bit patterns are accepted.
///
/// Return layout: `[mode, missingSurvivor, ...writes]`, where mode is
/// 0=none, 1=constant, 2=variance, and each write is
/// `[kind, rowIndex, rawValue, assignedValue, clamped]`. Kind is
/// 0=mean bias, 1=constant bias, 2=survivor weight; booleans are 0/1.
///
/// # Errors
/// Refuses malformed descriptors or mismatched slice lengths before applying
/// any remedy. This is transport validation, never whole-graph validation.
pub fn apply_remove_neuron_compensation_rows_wire(
    descriptor_json: &str,
    biases: &[f64],
    weights: &[f64],
    constant_deltas: &[f64],
    mean_activation: f64,
    delta_weight: f64,
) -> Result<Vec<f64>, String> {
    let descriptor: Descriptor = serde_json::from_str(descriptor_json)
        .map_err(|error| format!("invalid compensation descriptor: {error}"))?;
    if descriptor.neuron_uuids.len() != biases.len()
        || descriptor.synapse_from_uuids.len() != weights.len()
        || descriptor.synapse_to_uuids.len() != weights.len()
        || descriptor.constant_target_uuids.len() != constant_deltas.len()
    {
        return Err("compensation label and numeric slice lengths differ".into());
    }
    // Row indices cross as f64; constrain only their transport representation,
    // not graph width, topology, roles or completeness.
    if biases.len() > u32::MAX as usize || weights.len() > u32::MAX as usize {
        return Err("compensation row indices exceed the transport range".into());
    }
    let neurons: Vec<_> = descriptor
        .neuron_uuids
        .iter()
        .zip(biases)
        .map(|(uuid, &bias)| CompensationNeuron {
            uuid: uuid.as_deref(),
            bias,
        })
        .collect();
    let synapses: Vec<_> = descriptor
        .synapse_from_uuids
        .iter()
        .zip(&descriptor.synapse_to_uuids)
        .zip(weights)
        .map(|((from, to), &weight)| CompensationSynapse {
            from_uuid: from.as_deref(),
            to_uuid: to.as_deref(),
            weight,
        })
        .collect();
    let constants: Vec<_> = descriptor
        .constant_target_uuids
        .iter()
        .zip(constant_deltas)
        .map(|(target, &delta)| ConstantBiasDelta {
            target_uuid: target,
            delta,
        })
        .collect();
    let redistribution = descriptor
        .redistribution
        .as_ref()
        .map(|row| SurvivorWeightDelta {
            survivor_uuid: &row.survivor_uuid,
            target_uuid: &row.target_uuid,
            delta: delta_weight,
        });
    let result = apply_remove_neuron_compensation_rows(
        &neurons,
        &synapses,
        &descriptor.removed_uuid,
        mean_activation,
        &constants,
        redistribution,
    );
    let mode = match result.mode {
        CompensationMode::None => 0.0,
        CompensationMode::Constant => 1.0,
        CompensationMode::Variance => 2.0,
    };
    let mut slab = vec![mode, f64::from(result.missing_survivor)];
    for write in result.writes {
        let kind = match write.kind {
            CompensationWriteKind::MeanBias => 0.0,
            CompensationWriteKind::ConstantBias => 1.0,
            CompensationWriteKind::SurvivorWeight => 2.0,
        };
        slab.extend_from_slice(&[
            kind,
            write.index as f64,
            write.raw,
            write.value,
            f64::from(write.clamped),
        ]);
    }
    Ok(slab)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DESCRIPTOR: &str = r#"{"neuronUuids":[null,"","target"],"synapseFromUuids":["survivor"],"synapseToUuids":["target"],"removedUuid":"removed","constantTargetUuids":["","target"],"redistribution":{"survivorUuid":"survivor","targetUuid":"target"}}"#;

    #[test]
    fn wire_preserves_signed_zero_and_nonfinite_values_without_json_numbers() {
        let result = apply_remove_neuron_compensation_rows_wire(
            DESCRIPTOR,
            &[123.0, -0.0, f64::MAX],
            &[1.0],
            &[-0.0, f64::MAX],
            f64::NAN,
            2.0,
        )
        .unwrap();
        assert_eq!(&result[..2], &[1.0, 0.0]);
        assert_eq!(result.len(), 2 + 2 * 5);
        assert_eq!(&result[2..4], &[1.0, 1.0]);
        assert_eq!(result[4].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(result[5].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(result[6], 0.0);
        assert_eq!(&result[7..], &[1.0, 2.0, f64::INFINITY, f64::INFINITY, 0.0]);
    }

    #[test]
    fn wire_rejects_mismatched_parallel_arrays_and_malformed_labels() {
        for (biases, weights, deltas) in [
            (vec![0.0], vec![0.0], vec![0.0, 0.0]),
            (vec![0.0; 3], vec![], vec![0.0, 0.0]),
            (vec![0.0; 3], vec![0.0], vec![]),
        ] {
            assert!(
                apply_remove_neuron_compensation_rows_wire(
                    DESCRIPTOR, &biases, &weights, &deltas, 0.0, 0.0
                )
                .is_err()
            );
        }
        for invalid in [
            "{}",
            "null",
            "not json",
            &DESCRIPTOR.replace("\"target\"", "42"),
            &DESCRIPTOR.replace(
                "\"synapseFromUuids\":[\"survivor\"]",
                "\"synapseFromUuids\":[]",
            ),
            &DESCRIPTOR.replace("\"synapseToUuids\":[\"target\"]", "\"synapseToUuids\":[]"),
        ] {
            assert!(
                apply_remove_neuron_compensation_rows_wire(
                    invalid,
                    &[0.0; 3],
                    &[0.0],
                    &[0.0; 2],
                    0.0,
                    0.0
                )
                .is_err()
            );
        }
    }

    #[test]
    fn wire_reports_absent_survivor_after_mean_writes_in_order() {
        let descriptor = r#"{"neuronUuids":["target"],"synapseFromUuids":["removed"],"synapseToUuids":["target"],"removedUuid":"removed","constantTargetUuids":[],"redistribution":{"survivorUuid":"absent","targetUuid":"target"}}"#;
        let result =
            apply_remove_neuron_compensation_rows_wire(descriptor, &[2.0], &[3.0], &[], 4.0, 1.0)
                .unwrap();
        assert_eq!(result, vec![2.0, 1.0, 0.0, 0.0, 14.0, 14.0, 0.0]);
    }
}
