//! CostFX parity with GRQ's TypeScript `CostFX.calculate` (NEAT-AI #4241).
//!
//! `tests/fixtures/cost_fx_golden.json` holds target/output pairs and the cost
//! GRQ's own `src/fx/CostFX.ts` returned for them under Node, with the values
//! passed as `Float32Array` exactly as NEAT-AI's training loop passes them.
//! The cases cover an exact match, small misses, every outlier tier, the
//! hard wall, saturated (±1) outputs, the shape penalty and the output-range
//! penalty.

use neat_core::{
    COST_FX_OUTPUTS, CostFxShapeError, compile_creature, cost_fx_record, cost_fx_sum_batch_packed,
    creature::CreatureExport,
};

#[derive(serde::Deserialize)]
struct Case {
    t: Vec<f32>,
    o: Vec<f32>,
    cost: f64,
}

#[derive(serde::Deserialize)]
struct Golden {
    cases: Vec<Case>,
}

fn golden() -> Golden {
    serde_json::from_str(include_str!("fixtures/cost_fx_golden.json")).unwrap()
}

fn assert_close(got: f64, want: f64, what: &str) {
    let tolerance = 1e-12 * want.abs().max(1e-300);
    assert!(
        (got - want).abs() <= tolerance || got == want,
        "{what}: got {got:e}, TypeScript gave {want:e}"
    );
}

#[test]
fn every_record_costs_what_grq_typescript_costfx_returns() {
    let golden = golden();
    assert!(golden.cases.len() >= 15);
    for (i, case) in golden.cases.iter().enumerate() {
        assert_close(
            cost_fx_record(&case.t, &case.o),
            case.cost,
            &format!("case {i}"),
        );
    }
}

#[test]
fn an_exact_match_inside_the_output_ranges_costs_nothing() {
    let t = [0.01f32, 0.02, 0.03, 0.04, 0.05];
    assert_eq!(cost_fx_record(&t, &t), 0.0);
}

/// One input per horizon, wired straight through IDENTITY outputs, so each
/// record's outputs equal its inputs and the batch sum can be checked against
/// the golden per-record costs.
fn pass_through_creature() -> CreatureExport {
    let neurons: Vec<String> = (0..COST_FX_OUTPUTS)
        .map(|i| format!(r#"{{"type":"output","uuid":"o{i}","bias":0,"squash":"IDENTITY"}}"#))
        .collect();
    let synapses: Vec<String> = (0..COST_FX_OUTPUTS)
        .map(|i| format!(r#"{{"fromUUID":"input-{i}","toUUID":"o{i}","weight":1}}"#))
        .collect();
    let json = format!(
        r#"{{"input":{n},"output":{n},"forwardOnly":true,"neurons":[{}],"synapses":[{}]}}"#,
        neurons.join(","),
        synapses.join(","),
        n = COST_FX_OUTPUTS
    );
    serde_json::from_str(&json).unwrap()
}

#[test]
fn the_batch_sum_is_the_sum_of_the_per_record_costs() {
    let golden = golden();
    // The two saturated cases are left out: their costs reach 1e42, which
    // would swamp every other record in the sum.
    let cases: Vec<&Case> = golden.cases.iter().filter(|c| c.cost < 1e12).collect();
    let mut packed = Vec::new();
    let mut want = 0.0f64;
    for case in &cases {
        packed.extend_from_slice(&case.o);
        packed.extend_from_slice(&case.t);
        want += case.cost;
    }
    let mut network = compile_creature(&pass_through_creature()).unwrap();
    let got = cost_fx_sum_batch_packed(
        &mut network,
        &packed,
        COST_FX_OUTPUTS,
        COST_FX_OUTPUTS,
        true,
    )
    .unwrap();
    assert_close(got, want, "batch sum");
}

#[test]
fn a_creature_without_five_outputs_is_refused() {
    let mut network = compile_creature(&pass_through_creature()).unwrap();
    let err = cost_fx_sum_batch_packed(&mut network, &[0.0; 8], 4, 4, true).unwrap_err();
    assert_eq!(err, CostFxShapeError { outputs: 4 });
    assert!(err.to_string().contains("5 outputs"), "{err}");
    assert!(err.to_string().contains("got 4"), "{err}");
}
