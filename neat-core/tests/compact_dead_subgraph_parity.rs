//! Existing TypeScript DeadSubgraphPruning behaviour, including recurrent islands.
use neat_core::{CompactOptions, compact_creature, compile_creature, parse_creature_json};

#[test]
fn safe_compaction_removes_an_output_disconnected_recurrent_island() {
    let creature = parse_creature_json(
        r#"{
      "input":1,"output":1,
      "neurons":[
        {"type":"hidden","uuid":"live","squash":"LOGISTIC","bias":-1},
        {"type":"hidden","uuid":"dead","squash":"LOGISTIC","bias":0.5},
        {"type":"hidden","uuid":"island","squash":"MAXIMUM","bias":-0.25},
        {"type":"output","uuid":"output-0","squash":"LOGISTIC","bias":0}
      ],
      "synapses":[
        {"fromUUID":"input-0","toUUID":"live","weight":0.1},
        {"fromUUID":"input-0","toUUID":"dead","weight":0.5},
        {"fromUUID":"live","toUUID":"output-0","weight":0.2},
        {"fromUUID":"dead","toUUID":"island","weight":0.7},
        {"fromUUID":"island","toUUID":"island","weight":0.7}
      ]
    }"#,
    )
    .unwrap();
    let result = compact_creature(&creature, &CompactOptions::default()).unwrap();
    let uuids: Vec<_> = result
        .creature
        .neurons
        .iter()
        .map(|n| n.uuid.as_str())
        .collect();
    assert_eq!(uuids, vec!["live", "output-0"]);
    assert_eq!(result.creature.synapses.len(), 2);
    let mut before = compile_creature(&creature).unwrap();
    let mut after = compile_creature(&result.creature).unwrap();
    for input in [-10.0, -1.0, 0.0, 0.5, 10.0] {
        assert_eq!(before.activate(&[input], 1), after.activate(&[input], 1));
    }
    let second = compact_creature(&result.creature, &CompactOptions::default()).unwrap();
    assert_eq!(second.creature, result.creature);
}

#[test]
fn dead_subgraph_pass_preserves_live_recurrence_bias_sources_and_declared_outputs() {
    use neat_core::compact_dead_subgraphs::prune_dead_subgraphs;
    let creature = parse_creature_json(
        r#"{
      "input":2,"output":2,
      "neurons":[
        {"type":"constant","uuid":"bias","bias":0.25},
        {"type":"hidden","uuid":"loop","squash":"LOGISTIC","bias":0.5},
        {"type":"output","uuid":"output-0","squash":"LOGISTIC","bias":0},
        {"type":"output","uuid":"output-1","squash":"IDENTITY","bias":0}
      ],
      "synapses":[
        {"fromUUID":"input-0","toUUID":"loop","weight":0.1},
        {"fromUUID":"bias","toUUID":"output-1","weight":2},
        {"fromUUID":"loop","toUUID":"loop","weight":0.7},
        {"fromUUID":"loop","toUUID":"output-0","weight":0.2}
      ]
    }"#,
    )
    .unwrap();
    assert_eq!(prune_dead_subgraphs(&creature).unwrap(), creature);
    let mut invalid = creature.clone();
    invalid.synapses[0].from_uuid = "missing".into();
    assert!(prune_dead_subgraphs(&invalid).is_err());
    assert_eq!(creature.neurons.len(), 4);
}
