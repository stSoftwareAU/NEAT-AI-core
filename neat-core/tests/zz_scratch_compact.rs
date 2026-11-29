use neat_core::*;
use serde::Deserialize;
#[derive(Deserialize)]
struct Capture { name: String, before: CreatureExport, after: Option<CreatureExport>, #[serde(rename="feedbackLoop")] feedback_loop: bool }
fn sum(c: &CreatureExport) -> String {
    let mut n: Vec<String> = c.neurons.iter().map(|n| format!("{}:{}:{}:{:?}:{}", n.uuid, n.neuron_type, n.bias, n.squash, n.id.is_some())).collect(); n.sort();
    let mut s: Vec<String> = c.synapses.iter().map(|s| format!("{}->{} w={} t={:?}", s.from_uuid, s.to_uuid, s.weight, s.synapse_type)).collect(); s.sort();
    format!("N[{}]\n S[{}]", n.join(" | "), s.join(" | "))
}
#[test]
fn scratch() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/compact_legacy.json");
    let caps: Vec<Capture> = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let mut out = String::new();
    // tiny-edge fixture
    let mut t = caps.iter().find(|c| c.name=="nonlinear_noop").unwrap().before.clone();
    t.synapses.push(SynapseExport{from_uuid:"input-0".into(),to_uuid:"output-0".into(),weight:1e-6,synapse_type:None});
    let r = compact_creature(&t, &CompactOptions{mode:CompactMode::Safe, feedback_loop:true}).unwrap();
    out += &format!("TINY outcome={:?} steps={:?}\n", r.outcome, r.steps);
    for c in &caps {
        let r = compact_creature(&c.before, &CompactOptions{mode:CompactMode::Safe, feedback_loop:c.feedback_loop}).unwrap();
        let steps: Vec<String> = r.steps.iter().map(|s| format!("{:?}(-n{:?} s{}->{} r{})", s.rule, s.removed_neurons, s.synapses_before, s.synapses_after, s.rescaled_neurons)).collect();
        out += &format!("== {} outcome={:?} steps={:?}\n", c.name, r.outcome, steps);
        if let Some(after) = &c.after { out += &format!("  TS:\n {}\n  RS:\n {}\n", sum(after), sum(&r.creature)); }
        else { out += &format!("  TS: null\n  RS:\n {}\n", sum(&r.creature)); }
    }
    std::fs::write("/tmp/zz_scratch_out.txt", out).unwrap();
}
