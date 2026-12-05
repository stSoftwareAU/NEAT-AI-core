use serde_json::{Value, json};

pub fn fixture() -> Value {
    let records: Vec<Value> =
        serde_json::from_str(include_str!("../golden/compact_legacy_simplify.json")).unwrap();
    let mut creature = records
        .iter()
        .find(|r| r["name"] == "worse_mcmc_accept")
        .unwrap()["input"]
        .clone();
    for neuron in creature["neurons"].as_array_mut().unwrap() {
        neuron["bias"] = json!(neuron["bias"].as_str().unwrap().parse::<f64>().unwrap());
    }
    for edge in creature["synapses"].as_array_mut().unwrap() {
        edge["weight"] = json!(edge["weight"].as_str().unwrap().parse::<f64>().unwrap());
    }
    creature
}
