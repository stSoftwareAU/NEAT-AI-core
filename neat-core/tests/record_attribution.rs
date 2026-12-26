//! Discovery's error attribution (NEAT-AI#4417), against what the TypeScript
//! recorder it replaced answered. `golden/record_attribution.md` says how the
//! capture was made.

use neat_core::record_attribution::{
    RecordError, RecordTopology, RecordTopologyInput, RecordedNeuron,
};
use neat_core::squash::SquashType;
use neat_core::synapse_type::SynapseType;
use neat_core::topological_backprop::{NEURON_TYPE_HIDDEN, NEURON_TYPE_INPUT, NEURON_TYPE_OUTPUT};
use serde::Deserialize;

/// See `golden/record_attribution.md`. The largest difference is 1.7e-7.
const TOLERANCE: f64 = 1e-6;

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Case {
    name: String,
    neuron_types: Vec<u8>,
    squash_types: Vec<u8>,
    biases: Vec<f64>,
    range_low: Vec<f64>,
    range_high: Vec<f64>,
    inward_counts: Vec<u32>,
    from: Vec<u32>,
    weights: Vec<f64>,
    roles: Vec<u8>,
    output_count: usize,
    activations: Vec<f32>,
    expected: Vec<f32>,
    recorded: Vec<(usize, f64, Option<f64>)>,
}

/// An inward link: source neuron, weight, role.
type InwardLink = (u32, f64, SynapseType);
/// Breaks one slice of a good case.
type Break = fn(&mut Case);

#[derive(Deserialize)]
struct Golden {
    cases: Vec<Case>,
}

impl Case {
    fn topology(&self) -> Result<RecordTopology, RecordError> {
        RecordTopology::new(&RecordTopologyInput {
            neuron_types: &self.neuron_types,
            squash_types: &self.squash_types,
            biases: &self.biases,
            range_low: &self.range_low,
            range_high: &self.range_high,
            inward_counts: &self.inward_counts,
            from: &self.from,
            weights: &self.weights,
            roles: &self.roles,
            output_count: self.output_count,
        })
    }

    fn record(&self) -> Result<Vec<RecordedNeuron>, RecordError> {
        self.topology()?.record(&self.activations, &self.expected)
    }

    /// One input, then a neuron per entry of `neurons`: its squash and its
    /// inward `(from, weight, role)` links. The last neuron is the output, all
    /// biases are 0 and every activation is 1.
    fn build(neurons: &[(SquashType, &[InwardLink])], expected: f32) -> Self {
        let count = neurons.len() + 1;
        let mut case = Self {
            name: String::new(),
            neuron_types: vec![NEURON_TYPE_HIDDEN; count],
            squash_types: vec![SquashType::Identity as u8; count],
            biases: vec![0.0; count],
            range_low: vec![-1e9; count],
            range_high: vec![1e9; count],
            inward_counts: vec![0; count],
            from: Vec::new(),
            weights: Vec::new(),
            roles: Vec::new(),
            output_count: 1,
            activations: vec![1.0; count],
            expected: vec![expected],
            recorded: Vec::new(),
        };
        case.neuron_types[0] = NEURON_TYPE_INPUT;
        case.neuron_types[count - 1] = NEURON_TYPE_OUTPUT;
        for (n, (squash, links)) in neurons.iter().enumerate() {
            case.squash_types[n + 1] = *squash as u8;
            case.inward_counts[n + 1] = links.len() as u32;
            for &(from, weight, role) in *links {
                case.from.push(from);
                case.weights.push(weight);
                case.roles.push(role as u8);
            }
        }
        case
    }
}

fn close(found: f64, wanted: f64) -> bool {
    (found - wanted).abs() <= TOLERANCE * wanted.abs().max(1.0)
}

#[test]
fn records_what_the_typescript_recorder_did() {
    let golden: Golden =
        serde_json::from_str(include_str!("golden/record_attribution.json")).unwrap();
    assert_eq!(golden.cases.len(), 115, "the whole capture");
    for case in &golden.cases {
        let recorded = case.record().unwrap();
        let order: Vec<usize> = recorded.iter().map(|r| r.neuron).collect();
        let wanted: Vec<usize> = case.recorded.iter().map(|r| r.0).collect();
        assert_eq!(order, wanted, "{}: neurons recorded", case.name);
        for (found, &(neuron, value, error)) in recorded.iter().zip(&case.recorded) {
            let errors_agree = match (found.error, error) {
                (Some(found), Some(wanted)) => close(found, wanted),
                (found, wanted) => found == wanted,
            };
            assert!(
                close(found.value, value) && errors_agree,
                "{} neuron {neuron}: {found:?}, expected value {value} error {error:?}",
                case.name
            );
        }
    }
}

/// `weight²` decides the shares: 9 : 1 of an error of 10.
#[test]
fn shares_an_error_by_squared_weight() {
    use SquashType::Identity;
    use SynapseType::Standard;
    let case = Case::build(
        &[
            (Identity, &[(0, 1.0, Standard)]),
            (Identity, &[(0, 1.0, Standard)]),
            (Identity, &[(1, 3.0, Standard), (2, 1.0, Standard)]),
        ],
        11.0,
    );
    let error = |n: usize| {
        let recorded = case.record().unwrap();
        recorded.iter().find(|r| r.neuron == n).unwrap().error
    };
    // The output is at 1 and asked for 11. A parent's own error is its share
    // of that divided by the weight it passes through: 9 / 3 and 1 / 1.
    assert_eq!(error(3), Some(10.0));
    assert!(close(error(1).unwrap(), 3.0));
    assert!(close(error(2).unwrap(), 1.0));
}

/// The `IF` is first asked, straight from the output, for a change too small to
/// count, and then through a neuron for one that does. Its parent must hear of
/// the second.
#[test]
fn a_later_request_reaches_the_parents_an_earlier_one_did_not() {
    use SquashType::{Identity, If};
    use SynapseType::{Condition, Positive, Standard};
    let case = Case::build(
        &[
            (Identity, &[(0, 1.0, Standard)]),
            (If, &[(0, 1.0, Condition), (1, 1.0, Positive)]),
            (Identity, &[(2, 1.0, Standard)]),
            (Identity, &[(2, 1e-3, Standard), (3, 1.0, Standard)]),
        ],
        1.000_005,
    );
    let recorded = case.record().unwrap();
    let error = |n: usize| recorded.iter().find(|r| r.neuron == n).unwrap().error;
    assert_eq!(error(2), Some(0.0), "the first request, which it keeps");
    assert!((error(1).unwrap() - 5e-6).abs() < 1e-7, "the second");
}

/// Each `IF` is reached twice from the one above, so following every path
/// would take 2^60 visits. Half the error at half the weight asks each parent
/// for the same change again, so it does not fade on the way down.
#[test]
fn a_deep_net_of_if_neurons_finishes() {
    use SquashType::{Identity, If};
    use SynapseType::{Condition, Positive, Standard};
    const LAYERS: u32 = 60;
    let first: &[_] = &[(0, 1.0, Standard)];
    let links: Vec<[InwardLink; 3]> = (0..2 * LAYERS)
        .map(|n| {
            let below = 2 * (n / 2) + 1;
            [
                (0, 1.0, Condition),
                (below, 0.5, Positive),
                (below + 1, 0.5, Positive),
            ]
        })
        .collect();
    let mut neurons = vec![(Identity, first), (Identity, first)];
    neurons.extend(links.iter().map(|l| (If, &l[..])));
    let recorded = Case::build(&neurons, 2.0).record().unwrap();
    // The output reaches both neurons of every layer below its own, and not
    // its neighbour in the top one.
    assert_eq!(recorded.len(), neurons.len() - 1);
    assert!(recorded.iter().all(|r| r.error.is_some()));
}

#[test]
fn a_chain_longer_than_any_stack_finishes() {
    const LENGTH: u32 = 200_000;
    let links: Vec<[InwardLink; 1]> = (0..LENGTH)
        .map(|n| [(n, 1.0, SynapseType::Standard)])
        .collect();
    let neurons: Vec<_> = links
        .iter()
        .map(|l| (SquashType::Identity, &l[..]))
        .collect();
    let recorded = Case::build(&neurons, 2.0).record().unwrap();
    assert_eq!(recorded.len(), LENGTH as usize);
    assert_eq!(recorded.last().unwrap().error, Some(1.0));
}

#[test]
fn refuses_aggregates_that_feed_each_other() {
    use SquashType::Maximum;
    use SynapseType::Standard;
    let case = Case::build(
        &[
            (Maximum, &[(2, 1.0, Standard)]),
            (Maximum, &[(1, 1.0, Standard)]),
        ],
        3.0,
    );
    assert_eq!(case.record(), Err(RecordError::Cycle { neuron: 2 }));
}

#[test]
fn refuses_a_target_that_is_not_a_number() {
    let links: &[_] = &[(0, 1.0, SynapseType::Standard)];
    let case = Case::build(&[(SquashType::Identity, links)], f32::NAN);
    assert!(matches!(
        case.record(),
        Err(RecordError::InvalidTarget { neuron: 1, target }) if target.is_nan()
    ));
}

#[test]
fn refuses_slices_that_disagree() {
    let links: &[_] = &[(0, 1.0, SynapseType::Standard)];
    let good = Case::build(&[(SquashType::Identity, links)], 2.0);
    assert!(good.record().is_ok());

    let empty: [(&str, Break); 10] = [
        ("squash_types", |c| c.squash_types.clear()),
        ("biases", |c| c.biases.clear()),
        ("range_low", |c| c.range_low.clear()),
        ("range_high", |c| c.range_high.clear()),
        ("inward_counts", |c| c.inward_counts.clear()),
        ("from", |c| c.from.clear()),
        ("weights", |c| c.weights.clear()),
        ("roles", |c| c.roles.clear()),
        ("activations", |c| c.activations.clear()),
        ("expected", |c| c.expected.clear()),
    ];
    for (slice, empty) in empty {
        let mut bad = good.clone();
        empty(&mut bad);
        assert!(
            matches!(bad.record(), Err(RecordError::Length { which, .. }) if which == slice),
            "{slice}: {:?}",
            bad.record()
        );
    }

    let mut bad = good.clone();
    bad.output_count = 3;
    assert!(matches!(bad.record(), Err(RecordError::Length { .. })));

    let mut bad = good;
    bad.from[0] = 2;
    assert_eq!(
        bad.record(),
        Err(RecordError::SourceOutOfRange {
            synapse: 0,
            from: 2
        })
    );
}
