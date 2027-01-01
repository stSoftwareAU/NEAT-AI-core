//! The first creature of a run is the one NEAT-AI's TypeScript made of the same
//! random numbers, and it is always one that can be used (Issue #1148).

use neat_core::creature::compile_creature;
use neat_core::creature_type::Tags;
use neat_core::{
    Creature, Layer, Layers, MutationError, ProblemHints, TrainingRecord, ValidateOptions,
};
use serde_json::Value;

const RECORDED: &str = include_str!("fixtures/first_creature/creatures.json");

/// Numbers in `[0, 1)` that differ with `seed`.
fn numbers(seed: u32) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        f64::from(state) / 2_f64.powi(32)
    }
}

fn check(creature: &Creature) {
    let options = ValidateOptions::default();
    creature.validate(&options).expect("a creature to use");
    let structure = creature.structure();
    let mut network = compile_creature(structure).unwrap();
    let answers = network.activate(&vec![0.5; structure.input], structure.output);
    assert!(answers.iter().all(|answer| answer.is_finite()));
    let saved = creature.to_json().unwrap();
    let loaded = Creature::from_json(&saved).unwrap();
    assert_eq!(loaded.to_json().unwrap(), saved);
}

fn text(value: &Value) -> Option<String> {
    value.as_str().map(str::to_owned)
}

fn count(value: &Value) -> Option<usize> {
    value.as_u64().map(|count| usize::try_from(count).unwrap())
}

fn values(value: &Value) -> Vec<f32> {
    let values = value.as_array().unwrap().iter();
    values.map(|value| value.as_f64().unwrap() as f32).collect()
}

fn hints(given: &Value) -> ProblemHints {
    let range = given["outputRange"].as_array();
    ProblemHints {
        cost: text(&given["cost"]),
        output_range: range.map(|r| (r[0].as_f64().unwrap(), r[1].as_f64().unwrap())),
        hidden_neurons: count(&given["hiddenNeurons"]),
        hidden_squash: text(&given["hiddenSquash"]),
        feedback: given["feedback"].as_bool().unwrap_or_default(),
        warm_up_generations: count(&given["warmUpGenerations"]).unwrap_or_default() as u32,
    }
}

fn make(case: &Value, random: &mut dyn FnMut() -> f64) -> Result<Creature, MutationError> {
    if let Some(records) = case["records"].as_array() {
        let records: Vec<_> = records
            .iter()
            .map(|record| TrainingRecord {
                inputs: values(&record[0]),
                outputs: values(&record[1]),
            })
            .collect();
        return Creature::for_dataset(&records, &hints(&case["hints"]), random);
    }
    let (inputs, outputs) = (
        count(&case["inputs"]).unwrap(),
        count(&case["outputs"]).unwrap(),
    );
    let Some(layout) = case.get("layout") else {
        return Creature::for_problem(inputs, outputs, &hints(&case["hints"]), random);
    };
    let hidden = layout["hidden"].as_array().into_iter().flatten();
    let layers = Layers {
        hidden: hidden
            .map(|layer| Layer {
                neurons: count(&layer["neurons"]).unwrap(),
                squash: text(&layer["squash"]),
            })
            .collect(),
        output_squash: text(&layout["outputSquash"]),
    };
    Creature::with_layers(inputs, outputs, &layers, random)
}

/// `creature` with its hidden neurons called `hidden-0`, `hidden-1` and so on.
fn renamed(creature: &Creature) -> Creature {
    let mut json = creature.to_json().unwrap();
    let neurons = creature.structure().neurons.iter();
    for (place, neuron) in neurons.filter(|n| n.neuron_type == "hidden").enumerate() {
        json = json.replace(&neuron.uuid, &format!("hidden-{place}"));
    }
    Creature::from_json(&json).unwrap()
}

#[test]
fn the_same_random_numbers_make_the_creature_that_typescript_made() {
    let cases: Vec<Value> = serde_json::from_str(RECORDED).unwrap();
    assert_eq!(cases.len(), 12);
    for case in &cases {
        let mut draws = case["draws"].as_array().unwrap().iter();
        // The draws for the UUIDs come after the recorded ones.
        let mut later = numbers(5);
        let creature = make(case, &mut || {
            draws
                .next()
                .map_or_else(&mut later, |d| d.as_f64().unwrap())
        });
        let creature = creature.unwrap();
        check(&creature);
        assert_eq!(draws.next(), None, "{}: every draw is used", case["name"]);
        let expected = Creature::from_json(&case["creature"].to_string()).unwrap();
        assert_eq!(renamed(&creature), expected, "{}", case["name"]);
    }
}

#[test]
fn every_creature_can_be_used_whatever_squashes_are_drawn() {
    let layer = |neurons| Layer {
        neurons,
        squash: None,
    };
    let mut seen = std::collections::BTreeSet::new();
    for seed in 0..300 {
        let mut random = numbers(seed);
        // One, two and more sources: too few for an `IF`, and for a `MINIMUM`.
        for inputs in [1, 2, 5] {
            let hidden = vec![layer(3), layer(1), layer(4)];
            let layers = Layers {
                hidden,
                output_squash: None,
            };
            for creature in [
                Creature::new(inputs, 2, &mut random).unwrap(),
                Creature::with_layers(inputs, 2, &layers, &mut random).unwrap(),
            ] {
                check(&creature);
                let neurons = creature.structure().neurons.iter();
                seen.extend(neurons.map(|neuron| neuron.squash.clone().unwrap()));
            }
        }
    }
    for squash in ["IF", "MINIMUM", "MAXIMUM", "TANH", "IDENTITY"] {
        assert!(seen.contains(squash), "{squash} was never drawn");
    }
}

#[test]
fn without_hidden_layers_as_many_weights_are_negative_as_positive() {
    let creature = Creature::new(50, 20, &mut numbers(7)).unwrap();
    let synapses = creature.structure().synapses.iter();
    let weights: Vec<f64> = synapses.map(|synapse| synapse.weight).collect();
    assert_eq!(weights.len(), 1_000);
    let negative = weights.iter().filter(|&&weight| weight < 0.0).count();
    assert!((450..=550).contains(&negative), "{negative} are negative");
    let largest = weights
        .iter()
        .fold(0.0, |most: f64, weight| most.max(weight.abs()));
    assert!((9.0..=10.0).contains(&largest), "{largest}");
}

#[test]
fn another_seed_makes_another_creature_and_the_same_seed_the_same() {
    let make = |seed| Creature::for_problem(3, 2, &ProblemHints::default(), &mut numbers(seed));
    assert_eq!(make(1).unwrap(), make(1).unwrap());
    assert_ne!(make(1).unwrap(), make(2).unwrap());
}

#[test]
fn the_hidden_layer_grows_with_the_inputs_but_not_without_end() {
    let hidden = |inputs, outputs| {
        let hints = ProblemHints::default();
        let made = Creature::for_problem(inputs, outputs, &hints, &mut numbers(3));
        made.unwrap().structure().neurons.len() - outputs
    };
    assert_eq!(hidden(6, 1), 5, "two thirds of the inputs, and the output");
    assert_eq!(hidden(1, 9), 2, "twice the inputs at most");
    assert_eq!(hidden(400, 1), 20, "the geometric mean of many");
}

#[test]
fn what_cannot_be_made_is_refused() {
    let made = |inputs, outputs, hidden: &[(usize, &str)]| {
        let hidden = hidden.iter().map(|&(neurons, squash)| Layer {
            neurons,
            squash: Some(squash.to_owned()),
        });
        let layers = Layers {
            hidden: hidden.collect(),
            output_squash: Some("IDENTITY".to_owned()),
        };
        let made = Creature::with_layers(inputs, outputs, &layers, &mut numbers(1));
        made.unwrap_err().to_string()
    };
    assert!(made(0, 1, &[]).contains("input"));
    assert!(made(1, 0, &[]).contains("output"));
    assert!(made(1, 1, &[(2, "TANH"), (0, "TANH")]).contains("layer 1 has no neurons"));
    assert!(made(1, 1, &[(2, "WOBBLE")]).contains("WOBBLE"));
    assert!(made(2, 1, &[(2, "IF")]).contains("at least 3 connections"));
    assert!(made(1, 1, &[(usize::MAX, "TANH")]).contains("nodes"));

    let bad = Creature::new(1, 1, &mut || 1.0).unwrap_err();
    assert!(matches!(bad, MutationError::BadDraw(_)));

    let record = |inputs: &[f32]| TrainingRecord {
        inputs: inputs.to_vec(),
        outputs: vec![1.0],
    };
    let from = |records: &[TrainingRecord]| {
        let made = Creature::for_dataset(records, &ProblemHints::default(), &mut numbers(1));
        made.unwrap_err().to_string()
    };
    assert!(from(&[]).contains("at least one record"));
    let uneven = [record(&[1.0, 2.0]), record(&[1.0])];
    assert!(from(&uneven).contains("Record 1 has 1 inputs"));
}

#[test]
fn a_creature_for_a_data_set_starts_near_the_mean_of_what_is_wanted() {
    let records: Vec<_> = (0_u8..20)
        .map(|i| TrainingRecord {
            inputs: vec![f32::from(i) / 20.0],
            outputs: vec![100.0 + f32::from(i)],
        })
        .collect();
    let hints = ProblemHints::default();
    let creature = Creature::for_dataset(&records, &hints, &mut numbers(4)).unwrap();
    let output = creature.structure().neurons.last().unwrap();
    assert_eq!(output.bias, 109.5);
    assert_eq!(creature.tags(), &Tags::default());
}
