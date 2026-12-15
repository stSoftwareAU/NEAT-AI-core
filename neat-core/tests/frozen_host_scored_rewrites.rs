//! Host-driven rewrites honour the frozen-topology contract (Issue #964).
//!
//! `drop_dominated_aggregate_inputs`, `flatten_corpus_decided_ifs` and the smooth
//! synapse deletion are never called by compaction, so each must refuse frozen
//! structure itself. Every refusal has a positive control: the same fixture with
//! only the mark removed rewrites.

use neat_core::compact_tags::CompactionTags;
use neat_core::{
    AggregateDominanceError, CorpusIfError, CreatureExport, NeuronExport, ObservedRange,
    SourceRange, StaticIfRewrite, SynapseExport, SynapseType, delete_smooth_synapse,
    drop_dominated_aggregate_inputs, flatten_corpus_decided_ifs, parse_creature_json,
    propose_smooth_synapse_deletions,
};

fn neuron(kind: &str, uuid: &str, squash: &str) -> NeuronExport {
    NeuronExport {
        neuron_type: kind.to_string(),
        uuid: uuid.to_string(),
        squash: Some(squash.to_string()),
        ..Default::default()
    }
}

fn syn(from: &str, to: &str, weight: f64) -> SynapseExport {
    SynapseExport {
        from_uuid: from.to_string(),
        to_uuid: to.to_string(),
        weight,
        ..Default::default()
    }
}

fn creature(
    input: usize,
    neurons: Vec<NeuronExport>,
    synapses: Vec<SynapseExport>,
) -> CreatureExport {
    CreatureExport {
        input,
        output: 1,
        neurons,
        synapses,
        semantic_version: None,
        forward_only: true,
        memetic: None,
    }
}

// ---------------------------------------------------------------- aggregate

fn range(uuid: &str, min: f32, max: f32) -> ObservedRange {
    ObservedRange {
        uuid: uuid.to_string(),
        min,
        max,
    }
}

/// MINIMUM over `input-0` in [0, 1] and `input-1` in [5, 6] (weights 1). The
/// smallest input-0 product is at most 1 and input-1's is at least 5, so the
/// `input-1` edge can never win and is dropped.
fn minimum_fixture() -> CreatureExport {
    creature(
        2,
        vec![neuron("output", "output-0", "MINIMUM")],
        vec![
            syn("input-0", "output-0", 1.0),
            syn("input-1", "output-0", 1.0),
        ],
    )
}

fn minimum_ranges() -> Vec<ObservedRange> {
    vec![range("input-0", 0.0, 1.0), range("input-1", 5.0, 6.0)]
}

#[test]
fn an_unfrozen_dominated_input_is_dropped() {
    let drop =
        drop_dominated_aggregate_inputs(&minimum_fixture(), &minimum_ranges(), &[], false).unwrap();
    assert_eq!(drop.creature.synapses.len(), 1);
    assert_eq!(drop.creature.synapses[0].from_uuid, "input-0");
}

#[test]
fn a_frozen_synapse_is_not_dropped_as_dominated() {
    let mut c = minimum_fixture();
    c.synapses[1].frozen = Some(true);
    let e = drop_dominated_aggregate_inputs(&c, &minimum_ranges(), &[], false).unwrap_err();
    assert!(
        matches!(e, AggregateDominanceError::FrozenTopology(_)),
        "{e:?}"
    );
}

#[test]
fn a_frozen_aggregate_neuron_keeps_its_inputs() {
    let mut c = minimum_fixture();
    c.neurons[0].frozen = Some(true);
    let e = drop_dominated_aggregate_inputs(&c, &minimum_ranges(), &[], false).unwrap_err();
    assert!(
        matches!(e, AggregateDominanceError::FrozenTopology(_)),
        "{e:?}"
    );
}

// --------------------------------------------------------------- corpus IF

fn if_creature(extra_feeder: bool) -> CreatureExport {
    let feeder = if extra_feeder {
        r#"{"type":"hidden","uuid":"h-c","bias":0.0,"squash":"IDENTITY"},"#
    } else {
        ""
    };
    let feeder_edges = if extra_feeder {
        r#"{"weight":1.0,"fromUUID":"input-1","toUUID":"h-c"},
           {"weight":1.0,"fromUUID":"h-c","toUUID":"h-b"},"#
    } else {
        r#"{"weight":1.0,"fromUUID":"input-1","toUUID":"h-b"},"#
    };
    parse_creature_json(&format!(
        r#"{{
  "input":2,"output":1,"forwardOnly":true,
  "neurons":[
    {{"type":"constant","uuid":"c","bias":1.0}},
    {feeder}
    {{"type":"hidden","uuid":"h-a","bias":0.0,"squash":"IDENTITY"}},
    {{"type":"hidden","uuid":"h-b","bias":0.0,"squash":"LOGISTIC"}},
    {{"type":"hidden","uuid":"if-1","bias":0.0,"squash":"IF"}},
    {{"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}}
  ],
  "synapses":[
    {{"weight":1.0,"fromUUID":"input-1","toUUID":"h-a"}},
    {feeder_edges}
    {{"weight":1.0,"fromUUID":"input-0","toUUID":"if-1","type":"condition"}},
    {{"weight":-0.5,"fromUUID":"c","toUUID":"if-1","type":"condition"}},
    {{"weight":1.0,"fromUUID":"h-a","toUUID":"if-1","type":"positive"}},
    {{"weight":1.0,"fromUUID":"h-b","toUUID":"if-1","type":"negative"}},
    {{"weight":1.0,"fromUUID":"if-1","toUUID":"output-0"}}
  ]
}}"#
    ))
    .expect("fixture parses")
}

fn positive() -> Vec<StaticIfRewrite> {
    vec![StaticIfRewrite {
        uuid: "if-1".to_string(),
        branch: SynapseType::Positive,
    }]
}

fn mark(c: &mut CreatureExport, uuid: &str) {
    c.neurons
        .iter_mut()
        .find(|n| n.uuid == uuid)
        .unwrap()
        .frozen = Some(true);
}

#[test]
fn an_unfrozen_corpus_decided_if_is_flattened() {
    let out = flatten_corpus_decided_ifs(&if_creature(false), &positive(), false).unwrap();
    assert!(out.removed_neurons.contains(&"h-b".to_string()));
    assert_eq!(
        out.creature
            .neurons
            .iter()
            .find(|n| n.uuid == "if-1")
            .unwrap()
            .squash
            .as_deref(),
        Some("IDENTITY")
    );
}

#[test]
fn a_frozen_if_is_not_flattened() {
    let mut c = if_creature(false);
    mark(&mut c, "if-1");
    let e = flatten_corpus_decided_ifs(&c, &positive(), false).unwrap_err();
    assert!(matches!(e, CorpusIfError::FrozenTopology(_)), "{e:?}");
}

#[test]
fn a_frozen_dead_branch_feeder_is_refused_not_wrapped_as_cleanup() {
    // h-c feeds only h-b, which feeds only the dead negative arm. The flatten
    // itself leaves h-c alone; only the cleanup cascade would remove it.
    let control = flatten_corpus_decided_ifs(&if_creature(true), &positive(), false).unwrap();
    assert!(control.removed_neurons.contains(&"h-c".to_string()));

    let mut c = if_creature(true);
    mark(&mut c, "h-c");
    let e = flatten_corpus_decided_ifs(&c, &positive(), false).unwrap_err();
    assert!(matches!(e, CorpusIfError::FrozenTopology(_)), "{e:?}");
}

// ---------------------------------------------------------- smooth deletion

fn ranges(uuids: &[&str]) -> Vec<SourceRange> {
    uuids
        .iter()
        .map(|u| SourceRange {
            source_uuid: u.to_string(),
            range: 1.0,
        })
        .collect()
}

fn proposes(c: &CreatureExport, from: &str, to: &str, sources: &[&str]) -> bool {
    propose_smooth_synapse_deletions(c, &ranges(sources), &CompactionTags::default())
        .unwrap()
        .iter()
        .any(|p| p.key.from_uuid == from && p.key.to_uuid == to)
}

fn deletes(c: &CreatureExport, from: &str, to: &str, sources: &[&str]) -> bool {
    let tags = CompactionTags::default();
    // Take the proposal from the unmarked twin so the key exists regardless.
    let mut open = c.clone();
    for n in &mut open.neurons {
        n.frozen = None;
    }
    for s in &mut open.synapses {
        s.frozen = None;
    }
    let p = propose_smooth_synapse_deletions(&open, &ranges(sources), &tags)
        .unwrap()
        .into_iter()
        .find(|p| p.key.from_uuid == from && p.key.to_uuid == to)
        .expect("the unmarked twin proposes it");
    delete_smooth_synapse(c, &p, &tags).is_some()
}

fn fan_in() -> CreatureExport {
    creature(
        3,
        vec![neuron("output", "output-0", "IDENTITY")],
        vec![
            syn("input-0", "output-0", 0.5),
            syn("input-1", "output-0", 0.7),
            syn("input-2", "output-0", 0.9),
        ],
    )
}

const FAN: [&str; 3] = ["input-0", "input-1", "input-2"];

#[test]
fn an_unfrozen_smooth_synapse_is_proposed_and_deleted() {
    let c = fan_in();
    assert!(proposes(&c, "input-0", "output-0", &FAN));
    assert!(deletes(&c, "input-0", "output-0", &FAN));
}

#[test]
fn a_struct_marked_synapse_is_neither_proposed_nor_deleted() {
    let mut c = fan_in();
    c.synapses[0].frozen = Some(true);
    assert!(!proposes(&c, "input-0", "output-0", &FAN));
    assert!(!deletes(&c, "input-0", "output-0", &FAN));
    // Its unmarked sibling is unaffected.
    assert!(proposes(&c, "input-1", "output-0", &FAN));
}

/// `h` is fed by `input-0`, feeds `output-0` and `h2`; `h2` feeds `output-0`.
/// `h -> output-0` has a hidden source with two outward edges and a destination
/// with three inward edges.
fn hidden_source() -> CreatureExport {
    creature(
        2,
        vec![
            neuron("hidden", "h", "IDENTITY"),
            neuron("hidden", "h2", "IDENTITY"),
            neuron("output", "output-0", "IDENTITY"),
        ],
        vec![
            syn("input-0", "h", 1.0),
            syn("h", "h2", 1.0),
            syn("h", "output-0", 0.5),
            syn("h2", "output-0", 0.8),
            syn("input-1", "output-0", 0.9),
        ],
    )
}

#[test]
fn a_frozen_source_neuron_keeps_its_outgoing_synapse() {
    let src = ["h", "h2", "input-1"];
    let control = hidden_source();
    assert!(proposes(&control, "h", "output-0", &src));
    assert!(deletes(&control, "h", "output-0", &src));

    let mut c = hidden_source();
    mark(&mut c, "h");
    assert!(!proposes(&c, "h", "output-0", &src));
    assert!(!deletes(&c, "h", "output-0", &src));
}
