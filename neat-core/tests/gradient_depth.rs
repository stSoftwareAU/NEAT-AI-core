//! How much gradient reaches each depth, and what stops it (NEAT-AI#4488).
//!
//! `golden/gradient_depth.md` says where the recorded answers are from.

use std::collections::BTreeMap;
use std::error::Error;
use std::num::NonZeroUsize;

use neat_core::gradient_depth::DEFAULT_QUANTILE_SAMPLE_LIMIT;
use neat_core::{
    Creature, GradientDepthBucket, GradientDepthError, GradientDepthProfile, ZeroGradientCause,
    gradient_depth_json, probe_gradient_depth,
};
use serde_json::{Value, json};

const RECORDED: &str = include_str!("golden/gradient_depth.json");

/// A creature of `inputs` inputs, hidden neurons by squash and one `IDENTITY`
/// output. Connections are by index, inputs first, with a weight and a role.
fn creature(inputs: usize, hidden: &[&str], edges: &[(usize, usize, f64, &str)]) -> Value {
    let name = |index: usize| match index.checked_sub(inputs) {
        None => format!("input-{index}"),
        Some(position) if position == hidden.len() => "output-0".to_owned(),
        Some(position) => format!("h{position}"),
    };
    let squashes = hidden.iter().chain(&["IDENTITY"]).enumerate();
    let neurons = squashes.map(|(position, squash)| {
        let kind = if position == hidden.len() {
            "output"
        } else {
            "hidden"
        };
        json!({ "type": kind, "uuid": name(inputs + position), "bias": 0, "squash": squash })
    });
    let synapses = edges.iter().map(|&(from, to, weight, role)| {
        let mut saved = json!({ "fromUUID": name(from), "toUUID": name(to), "weight": weight });
        if !role.is_empty() {
            saved["type"] = json!(role);
        }
        saved
    });
    json!({
        "input": inputs,
        "output": 1,
        "forwardOnly": true,
        "neurons": neurons.collect::<Vec<_>>(),
        "synapses": synapses.collect::<Vec<_>>(),
    })
}

fn probe(creature: &Value, samples: &[f32]) -> Result<GradientDepthProfile, GradientDepthError> {
    let creature = Creature::from_json(&creature.to_string()).unwrap();
    probe_gradient_depth(&creature, samples, DEFAULT_QUANTILE_SAMPLE_LIMIT)
}

fn blamed(bucket: &GradientDepthBucket) -> Vec<(ZeroGradientCause, usize)> {
    let causes = bucket
        .zero_causes
        .iter()
        .map(|(&cause, &count)| (cause, count));
    causes.filter(|(_, count)| *count > 0).collect()
}

/// Input 0 feeds hidden 1 by 2, which feeds hidden 2 by 3, which feeds the output
/// by 4.
fn chain(second: &str) -> Value {
    let edges = [(0, 1, 2.0, ""), (1, 2, 3.0, ""), (2, 3, 4.0, "")];
    creature(1, &["IDENTITY", second], &edges)
}

/// The same value: exactly, but for a size, which is `f32` arithmetic.
fn assert_same(measured: &Value, recorded: &Value, at: &str) {
    match (measured, recorded) {
        (Value::Object(measured), Value::Object(recorded)) => {
            let keys = |object: &serde_json::Map<String, Value>| {
                let mut keys: Vec<String> = object.keys().cloned().collect();
                keys.sort_unstable();
                keys
            };
            assert_eq!(keys(measured), keys(recorded), "{at}");
            for (key, value) in measured {
                assert_same(value, &recorded[key], &format!("{at}.{key}"));
            }
        }
        (Value::Array(measured), Value::Array(recorded)) => {
            assert_eq!(measured.len(), recorded.len(), "{at}");
            for (index, value) in measured.iter().enumerate() {
                assert_same(value, &recorded[index], &format!("{at}.{index}"));
            }
        }
        (Value::Number(measured), Value::Number(recorded)) if at.ends_with("AbsGradient") => {
            let (measured, recorded) = (measured.as_f64().unwrap(), recorded.as_f64().unwrap());
            let apart = (measured - recorded).abs();
            assert!(
                apart <= 1e-6 * recorded.abs(),
                "{at}: {measured} {recorded}"
            );
        }
        (Value::Number(measured), Value::Number(recorded)) => {
            assert_eq!(measured.as_f64(), recorded.as_f64(), "{at}");
        }
        _ => assert_eq!(measured, recorded, "{at}"),
    }
}

/// A bucket as the TypeScript answered it.
fn as_typescript(bucket: &mut Value) {
    let squashes = bucket["zeroDerivativeSquashes"].take();
    let squashes: Vec<(String, u64)> = serde_json::from_value(squashes).unwrap();
    assert!(squashes.is_sorted_by(|one, next| one.1 >= next.1));
    let squashes: BTreeMap<String, u64> = squashes.into_iter().collect();
    bucket["zeroDerivativeSquashes"] = json!(squashes);
}

#[test]
fn every_profile_is_the_one_typescript_measured() {
    let recorded: Vec<Value> = serde_json::from_str(RECORDED).unwrap();
    for (row, recorded) in recorded.iter().enumerate() {
        let samples: Vec<f32> = serde_json::from_value(recorded["samples"].clone()).unwrap();
        let limit: Option<usize> = serde_json::from_value(recorded["limit"].clone()).unwrap();
        let answer = gradient_depth_json(&recorded["creature"].to_string(), &samples, limit);
        let mut answer: Value = serde_json::from_str(&answer).unwrap();
        assert_eq!(answer["ok"], true, "{row}: {answer}");

        let mut profile = answer["profile"].take();
        let buckets = profile["buckets"].as_array_mut().unwrap();
        buckets.iter_mut().for_each(as_typescript);
        let chain = &mut profile["serialChain"];
        if !chain.is_null() {
            as_typescript(&mut chain["aggregate"]);
            chain["measured"] = chain["aggregate"]["neurons"].clone();
        }
        assert_same(&profile, &recorded["profile"], &format!("{row}"));
    }
}

#[test]
fn a_gradient_is_the_product_of_what_is_after_it() -> Result<(), Box<dyn Error>> {
    let profile = probe(&chain("IDENTITY"), &[0.25, -0.5])?;
    assert_eq!((profile.samples, profile.max_depth), (2, 3));
    // The output's own gradient is where it starts, not a measurement.
    let [first, second] = &profile.buckets[..] else {
        panic!("{profile:?}");
    };
    assert_eq!((first.depth, first.mean_abs_gradient), (1, 12.0));
    assert_eq!((second.depth, second.mean_abs_gradient), (2, 4.0));
    assert_eq!((first.neurons, first.observations), (1, 2));
    assert_eq!((first.zero_observations, first.zero_fraction), (0, 0.0));
    assert_eq!((first.sign_flip_comparisons, first.sign_flips), (1, 0));
    assert_eq!(first.zero_causes.len(), ZeroGradientCause::ALL.len());
    assert_eq!(blamed(first), []);

    let chain = profile.serial_chain.unwrap();
    assert_eq!((chain.start_depth, &chain.members[..]), (1, &[1, 2, 3][..]));
    assert_eq!((chain.aggregate.neurons, chain.aggregate.depth), (2, 1));
    assert_eq!(chain.aggregate.mean_abs_gradient, 8.0);
    Ok(())
}

#[test]
fn a_saturated_squash_stops_the_gradient_and_is_named() -> Result<(), Box<dyn Error>> {
    // 0.1 is inside HARD_TANH's slope once it is times 6, and 5 is not.
    let profile = probe(&chain("HARD_TANH"), &[0.1, 5.0])?;
    let first = &profile.buckets[0];
    assert_eq!((first.observations, first.zero_observations), (2, 1));
    assert_eq!(blamed(first), [(ZeroGradientCause::ZeroDerivative, 1)]);
    assert_eq!(
        first.zero_derivative_squashes,
        [("HARD_TANH".to_owned(), 1)]
    );
    // Nothing to compare: one of the two is 0.
    assert_eq!(first.sign_flip_comparisons, 0);
    assert_eq!(profile.buckets[1].zero_observations, 0);
    Ok(())
}

#[test]
fn a_squash_too_steep_for_a_number_carries_nothing_when_nothing_arrived()
-> Result<(), Box<dyn Error>> {
    // The slope of Cube at 1e20 is more than an f32 holds, and STEP is flat.
    let edges = [
        (0, 1, 1.0, ""),
        (1, 2, 1.0, ""),
        (2, 3, 1.0, ""),
        (3, 4, 1.0, ""),
    ];
    let creature = creature(1, &["IDENTITY", "Cube", "STEP"], &edges);
    let profile = probe(&creature, &[1e20])?;
    assert_eq!(
        blamed(&profile.buckets[0]),
        [(ZeroGradientCause::DownstreamZero, 1)]
    );
    Ok(())
}

#[test]
fn a_close_runner_up_is_given_a_little() -> Result<(), Box<dyn Error>> {
    for (squash, sign) in [("MINIMUM", 1.0), ("MAXIMUM", -1.0)] {
        let edges = [
            (0, 2, 1.0, ""),
            (1, 3, 1.0, ""),
            (2, 4, 1.0, ""),
            (3, 4, 1.0, ""),
            (4, 5, 1.0, ""),
        ];
        let pick = creature(2, &["IDENTITY", "IDENTITY", squash], &edges);
        // Half way to the edge of a window of 0.2, then well past it.
        let close = &probe(&pick, &[sign, 1.1 * sign])?.buckets[0];
        assert_eq!(close.zero_observations, 0);
        let given = close.mean_abs_gradient * 2.0 - 1.0;
        assert!((given - 0.075).abs() < 1e-6, "{squash}: {given}");
        let far = &probe(&pick, &[sign, 1.5 * sign])?.buckets[0];
        assert_eq!(blamed(far), [(ZeroGradientCause::UnselectedMinMax, 1)]);
        assert_eq!((far.max_abs_gradient, far.median_abs_gradient), (1.0, 0.0));
        assert_eq!(far.p95_abs_gradient, 1.0);
        // Two as close as each other, which are not given the same.
        let level = &probe(&pick, &[sign, sign])?.buckets[0];
        assert_eq!(
            (level.mean_abs_gradient, level.max_abs_gradient),
            (0.575, 1.0)
        );
        // The window is never narrower than that of 1e-7.
        let beside_none = &probe(&pick, &[0.0, 1e-8 * sign])?.buckets[0];
        let given = beside_none.mean_abs_gradient * 2.0 - 1.0;
        assert!((given - 0.075).abs() < 1e-6, "{squash}: {given}");
        let beyond = &probe(&pick, &[0.0, 1e-7 * sign])?.buckets[0];
        assert_eq!(beyond.zero_observations, 1);
    }
    Ok(())
}

#[test]
fn the_first_of_two_as_good_wins() -> Result<(), Box<dyn Error>> {
    let edges = [
        (0, 1, 1.0, ""),
        (1, 2, 1.0, ""),
        (1, 3, 1.0, ""),
        (2, 3, 1.0, ""),
        (3, 4, 1.0, ""),
    ];
    let pick = creature(1, &["IDENTITY", "IDENTITY", "MINIMUM"], &edges);
    let profile = probe(&pick, &[1.0])?;
    assert_eq!(profile.buckets[1].mean_abs_gradient, 0.15);
    assert_eq!(profile.buckets[0].mean_abs_gradient, 1.15);
    Ok(())
}

#[test]
fn a_gradient_that_turns_with_the_sample_is_a_flip() -> Result<(), Box<dyn Error>> {
    // The gate adds hidden 3 on one side, and takes it away on the other.
    let edges = [
        (0, 2, 1.0, ""),
        (1, 3, 1.0, ""),
        (2, 4, 1.0, "condition"),
        (3, 4, 1.0, "positive"),
        (3, 4, -1.0, "negative"),
        (4, 5, 1.0, ""),
    ];
    let gate = creature(2, &["IDENTITY", "IDENTITY", "IF"], &edges);
    let profile = probe(&gate, &[1.0, 0.5, -1.0, 0.5, 1.0, 0.5])?;
    let first = &profile.buckets[0];
    assert_eq!((first.sign_flip_comparisons, first.sign_flips), (2, 2));
    assert_eq!(first.sign_flip_rate, 1.0);
    assert_eq!(blamed(first), [(ZeroGradientCause::IfCondition, 3)]);
    Ok(())
}

#[test]
fn a_connection_with_no_role_is_on_the_positive_side() -> Result<(), Box<dyn Error>> {
    let edges = [
        (0, 3, 1.0, "condition"),
        (1, 2, 1.0, ""),
        (2, 3, 1.0, ""),
        (1, 3, 1.0, "negative"),
        (3, 4, 1.0, ""),
    ];
    let gate = creature(2, &["IDENTITY", "IF"], &edges);
    let profile = probe(&gate, &[1.0, 0.5, -1.0, 0.5])?;
    let first = &profile.buckets[0];
    assert_eq!(first.max_abs_gradient, 1.0);
    assert_eq!(blamed(first), [(ZeroGradientCause::UntakenIfBranch, 1)]);
    Ok(())
}

#[test]
fn only_the_first_gradients_are_kept_for_the_quantiles() -> Result<(), Box<dyn Error>> {
    let creature = Creature::from_json(&chain("HARD_TANH").to_string())?;
    let limit = NonZeroUsize::new(1).unwrap();
    let first = &probe_gradient_depth(&creature, &[0.1, 5.0, 5.0], limit)?.buckets[0];
    assert!(first.quantiles_truncated);
    assert_eq!((first.observations, first.median_abs_gradient), (3, 12.0));
    let whole = NonZeroUsize::new(3).unwrap();
    let first = &probe_gradient_depth(&creature, &[0.1, 5.0, 5.0], whole)?.buckets[0];
    assert!(!first.quantiles_truncated);
    assert_eq!(first.median_abs_gradient, 0.0);
    Ok(())
}

#[test]
fn a_probe_that_cannot_measure_says_why() {
    let said = |creature: &Value, samples: &[f32]| probe(creature, samples).unwrap_err();
    let two = creature(2, &[], &[(0, 2, 1.0, ""), (1, 2, 1.0, "")]);
    assert!(matches!(said(&two, &[]), GradientDepthError::NoSamples));
    let uneven = said(&two, &[1.0, 2.0, 3.0]);
    assert_eq!(
        uneven.to_string(),
        "3 values do not make whole samples for a creature with 2 inputs"
    );
    // Twenty weights of 2^53 one after another are more than an f64 holds.
    let edges: Vec<_> = (0..=20)
        .map(|from| (from, from + 1, 2.0_f64.powi(53), ""))
        .collect();
    let steep = said(&creature(1, &["IDENTITY"; 20], &edges), &[0.0]);
    assert_eq!(
        steep.to_string(),
        "the gradient of neuron 1 on sample 0 is not finite"
    );
}

#[test]
fn a_failure_is_an_answer_over_the_boundary() {
    let failure = |creature: &str, samples: &[f32], limit| {
        let answer: Value =
            serde_json::from_str(&gradient_depth_json(creature, samples, limit)).unwrap();
        assert_eq!(answer["ok"], false, "{answer}");
        answer["failure"].clone()
    };
    let none = failure(&chain("IDENTITY").to_string(), &[], None);
    assert_eq!(none["class"], "AssertionError");
    assert_eq!(
        none["message"],
        "the gradient-depth probe needs at least one sample"
    );
    assert_eq!(failure("[]", &[1.0], None)["malformed"], true);
    let unread = failure(&chain("IDENTITY").to_string(), &[1.0], Some(0));
    assert_eq!(unread["message"], "the quantiles need a gradient to read");
}
