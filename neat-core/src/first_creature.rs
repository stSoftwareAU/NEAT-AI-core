//! The first creature of a run: random, for a problem, or for its records.
//!
//! [`Creature::new`] connects every input to every output. [`Creature::with_layers`]
//! puts hidden layers between them. [`Creature::for_problem`] chooses both from
//! what is known about the problem, and [`Creature::for_dataset`] also looks at the
//! records. Each takes random numbers in `[0, 1)` from the caller.
//!
//! They make what NEAT-AI's TypeScript makes of the same random numbers, apart
//! from this:
//!
//! - A squash that nobody chose is drawn from [`Creature::mutate`]'s own list. The
//!   TypeScript has the same squashes, as often, in another order.
//! - No squash is drawn for an output that was given one.
//! - Without hidden layers, a weight is as often negative as positive. All those of
//!   the TypeScript were positive (Issue #1164).
//! - An output's squash also counts when there are no hidden layers. The TypeScript
//!   left it out.
//! - The draws for the UUIDs of hidden neurons come last. The TypeScript has other
//!   random numbers for them.
//! - An `IF` always hears all three roles. One that was drawn and has fewer than
//!   three connections becomes an `IDENTITY`, as does a `MINIMUM` or `MAXIMUM` with
//!   only one. The TypeScript left that to a later repair.

use std::ops::Range;

use crate::compact_creature::{CompactOptions, CompactOutcome, compact_creature};
use crate::cost::output_squash_for_cost;
use crate::creature::{
    CreatureError, CreatureExport, NeuronExport, SynapseExport, parse_squash_name,
    synapse_type_name_from,
};
use crate::creature_load::DEFAULT_SEMANTIC_VERSION;
use crate::creature_type::{Creature, Extras, Tags};
use crate::mutate::{MutationError, draw, random_squash, random_uuid, random_weight};
use crate::network::MAX_NODE_COUNT;
use crate::squash::SquashType;
use crate::synapse_type::SynapseType;
use crate::training_data::TrainingRecord;

/// The variance up to which an input counts as one that never changes.
const STILL: f64 = 1e-8;
/// From this many inputs, two thirds of them would be too wide a layer.
const MANY_INPUTS: usize = 100;
/// What an `IF`'s connections are, in turn.
const ROLES: [SynapseType; 3] = [
    SynapseType::Condition,
    SynapseType::Positive,
    SynapseType::Negative,
];

/// The hidden layers and the outputs of a new creature.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Layers {
    /// The hidden layers, from the inputs to the outputs. Every neuron hears all of
    /// the layer before it.
    pub hidden: Vec<Layer>,
    /// The name of the outputs' squash. `None` draws one for each output.
    /// [`output_squash_for_cost`] knows which one suits a cost.
    pub output_squash: Option<String>,
}

/// One hidden layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layer {
    /// How many neurons it has. At least 1.
    pub neurons: usize,
    /// The name of their squash. `None` draws one for each neuron.
    pub squash: Option<String>,
}

/// What is known about a problem. All of it may be left out.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProblemHints {
    /// The name of the cost, such as `MSE` or `CROSS_ENTROPY`. It decides the
    /// outputs' squash, when it has one that suits it.
    pub cost: Option<String>,
    /// The least and the greatest value of an output. It decides the outputs' squash
    /// when the cost doesn't: `LOGISTIC` for values from 0 to 1, and `TANH` for any
    /// other range. Without a range it is `IDENTITY`.
    pub output_range: Option<(f64, f64)>,
    /// How many hidden neurons there are, at least 1. `None` works it out from the
    /// number of inputs and outputs.
    pub hidden_neurons: Option<usize>,
    /// The name of the hidden neurons' squash. `None` is `RELU`.
    pub hidden_squash: Option<String>,
    /// Whether the creature may later have connections that lead back.
    pub feedback: bool,
    /// For how many generations a run leaves the structure as it is. Kept in the
    /// creature's tag `warmupGenerations`.
    pub warm_up_generations: u32,
}

impl Creature {
    /// A creature with every input connected to every output, and random weights,
    /// biases and squashes.
    ///
    /// ```
    /// use neat_core::{Creature, ValidateOptions};
    /// let mut state = 7_u32;
    /// let mut random = || {
    ///     state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    ///     f64::from(state) / 2_f64.powi(32)
    /// };
    /// let creature = Creature::new(2, 1, &mut random)?;
    /// assert_eq!(creature.structure().synapses.len(), 2);
    /// creature.validate(&ValidateOptions::default()).unwrap();
    /// # Ok::<(), neat_core::MutationError>(())
    /// ```
    ///
    /// # Errors
    /// There is no input, no output or too many neurons, or a random number is not
    /// in `[0, 1)`.
    pub fn new(
        inputs: usize,
        outputs: usize,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Self, MutationError> {
        Self::with_layers(inputs, outputs, &Layers::default(), random)
    }

    /// A creature with hidden layers between its inputs and its outputs, and random
    /// weights and biases.
    ///
    /// # Errors
    /// As [`Self::new`], or a layer is empty, a squash is not known, or an `IF` was
    /// asked for where there are fewer than three connections to it.
    pub fn with_layers(
        inputs: usize,
        outputs: usize,
        layers: &Layers,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Self, MutationError> {
        Draft::new(inputs, outputs, layers, random)?.finish(random)
    }

    /// A creature with one hidden layer, whose width, squashes and size of weights
    /// suit the problem.
    ///
    /// # Errors
    /// As [`Self::with_layers`].
    pub fn for_problem(
        inputs: usize,
        outputs: usize,
        hints: &ProblemHints,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Self, MutationError> {
        let layers = Layers {
            hidden: vec![Layer {
                neurons: hints.hidden_neurons(inputs, outputs),
                squash: Some(hints.hidden_squash.as_deref().unwrap_or("RELU").to_owned()),
            }],
            output_squash: Some(hints.output_squash(outputs).to_owned()),
        };
        let mut draft = Draft::new(inputs, outputs, &layers, random)?;
        draft.scale_weights();
        let mut creature = draft.finish(random)?;
        creature.structure.forward_only = !hints.feedback;
        if hints.warm_up_generations > 0 {
            let generations = hints.warm_up_generations.to_string();
            creature.tags.set("warmupGenerations", &generations);
        }
        Ok(creature)
    }

    /// As [`Self::for_problem`], after a look at the records.
    ///
    /// An output that is an `IDENTITY` starts with the mean of what the records want
    /// of it as its bias. An input that is the same in every record gets no
    /// connections; what that leaves without use goes too. With a warm-up, these
    /// connections stay and weigh nothing.
    ///
    /// # Errors
    /// As [`Self::for_problem`], or there is no record, or one has another number of
    /// inputs or outputs than the first.
    pub fn for_dataset(
        records: &[TrainingRecord],
        hints: &ProblemHints,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Self, MutationError> {
        let Some(first) = records.first() else {
            return Err(MutationError::BadOption(
                "There must be at least one record".to_owned(),
            ));
        };
        let (inputs, outputs) = (first.inputs.len(), first.outputs.len());
        for (place, record) in records.iter().enumerate() {
            let found = (record.inputs.len(), record.outputs.len());
            if found != (inputs, outputs) {
                return Err(MutationError::BadOption(format!(
                    "Record {place} has {} inputs and {} outputs, and the first has {inputs} and \
                     {outputs}",
                    found.0, found.1
                )));
            }
        }

        let mut creature = Self::for_problem(inputs, outputs, hints, random)?;
        if hints.output_squash(outputs) == "IDENTITY" {
            let places = creature.structure.neurons.len() - outputs..;
            for (place, neuron) in creature.structure.neurons[places].iter_mut().enumerate() {
                let (mean, _) = mean_and_variance(records.iter().map(|r| r.outputs[place]));
                let mean = mean as f32;
                if mean.is_finite() {
                    neuron.bias = f64::from(mean);
                }
            }
        }

        let still: Vec<String> = (0..inputs)
            .filter(|&i| mean_and_variance(records.iter().map(|r| r.inputs[i])).1 <= STILL)
            .map(|i| format!("input-{i}"))
            .collect();
        if still.is_empty() {
            return Ok(creature);
        }
        for synapse in &mut creature.structure.synapses {
            if still.contains(&synapse.from_uuid) {
                synapse.weight = 0.0;
            }
        }
        if hints.warm_up_generations == 0 {
            let report = compact_creature(&creature.structure, &CompactOptions::default())
                .map_err(MutationError::Compact)?;
            if report.outcome == CompactOutcome::Changed {
                creature.replace_structure(report.creature);
            }
        }
        Ok(creature)
    }
}

impl ProblemHints {
    fn output_squash(&self, outputs: usize) -> &'static str {
        let cost = self.cost.as_deref().unwrap_or_default();
        if let Some(squash) = output_squash_for_cost(cost, outputs as f64) {
            return squash;
        }
        match self.output_range {
            Some((least, greatest)) if least.is_finite() && greatest.is_finite() => {
                if least >= 0.0 && greatest <= 1.0 {
                    "LOGISTIC"
                } else {
                    "TANH"
                }
            }
            _ => "IDENTITY",
        }
    }

    /// Two thirds of the inputs and all outputs, but no more than twice the inputs.
    /// For many inputs, the geometric mean of both numbers.
    fn hidden_neurons(&self, inputs: usize, outputs: usize) -> usize {
        if let Some(asked) = self.hidden_neurons {
            return asked.max(1);
        }
        if inputs >= MANY_INPUTS {
            return (inputs as f64 * outputs as f64).sqrt().round() as usize;
        }
        (2 * inputs)
            .div_ceil(3)
            .saturating_add(outputs)
            .min(2 * inputs)
    }
}

/// A new creature whose hidden neurons have no UUIDs yet. A neuron goes by its
/// position, inputs first.
struct Draft {
    inputs: usize,
    outputs: usize,
    /// The squash and the bias of each neuron after the inputs.
    neurons: Vec<(String, f64)>,
    /// From, to and weight, ordered by the first two within each layer.
    connections: Vec<(usize, usize, f64)>,
}

impl Draft {
    fn new(
        inputs: usize,
        outputs: usize,
        layers: &Layers,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Self, MutationError> {
        check_size(inputs, outputs, &layers.hidden)?;
        let mut draft = Self {
            inputs,
            outputs,
            neurons: Vec::new(),
            connections: Vec::new(),
        };
        let mut before = 0..inputs;
        for layer in &layers.hidden {
            before = draft.add_layer(layer.neurons, layer.squash.as_deref(), before, random)?;
        }
        let squash = layers.output_squash.as_deref();
        if layers.hidden.is_empty() {
            let largest = (2.0 * inputs as f64).sqrt();
            let to = draft.add_neurons(outputs, squash, before.len(), random)?;
            draft.connect(before, to, || random_weight(2.0 * largest, random))?;
        } else {
            draft.add_layer(outputs, squash, before, random)?;
        }
        Ok(draft)
    }

    /// Add neurons that each hear all of `before`. Answers their positions.
    fn add_layer(
        &mut self,
        count: usize,
        squash: Option<&str>,
        before: Range<usize>,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Range<usize>, MutationError> {
        let to = self.add_neurons(count, squash, before.len(), random)?;
        self.connect(before, to.clone(), || random_weight(1.0, random))?;
        Ok(to)
    }

    fn add_neurons(
        &mut self,
        count: usize,
        squash: Option<&str>,
        sources: usize,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Range<usize>, MutationError> {
        let first = self.inputs + self.neurons.len();
        for _ in 0..count {
            let squash = match squash {
                Some(name) => chosen_squash(name, sources)?.to_owned(),
                None => drawn_squash(sources, random)?,
            };
            let bias = draw(random)? * 0.2 - 0.1;
            self.neurons.push((squash, bias));
        }
        Ok(first..first + count)
    }

    fn connect(
        &mut self,
        from: Range<usize>,
        to: Range<usize>,
        mut weight: impl FnMut() -> Result<f64, MutationError>,
    ) -> Result<(), MutationError> {
        for from in from {
            for to in to.clone() {
                self.connections.push((from, to, weight()?));
            }
        }
        Ok(())
    }

    /// Make the weights into each neuron as large, on average, as suits its squash
    /// and the number of connections: He's rule for the squashes that are flat on
    /// one side, Glorot's for those that are symmetric, and LeCun's for the others.
    fn scale_weights(&mut self) {
        // Of a uniform draw between -0.5 and 0.5.
        let drawn = (1.0_f64 / 12.0).sqrt();
        let count = self.inputs + self.neurons.len();
        let (mut into, mut out_of) = (vec![0_u32; count], vec![0_u32; count]);
        for &(from, to, _) in &self.connections {
            into[to] += 1;
            out_of[from] += 1;
        }
        for (from, to, weight) in &mut self.connections {
            let (into, out_of) = (f64::from(into[*to]), f64::from(out_of[*from]));
            let wanted = match family(&self.neurons[*to - self.inputs].0) {
                Family::OneSided => 2.0 / into,
                Family::Symmetric => 2.0 / (into + out_of),
                Family::Other => 1.0 / into,
            };
            *weight *= wanted.sqrt() / drawn;
        }
    }

    fn finish(self, random: &mut dyn FnMut() -> f64) -> Result<Creature, MutationError> {
        let hidden = self.neurons.len() - self.outputs;
        let mut names: Vec<String> = (0..self.inputs).map(|i| format!("input-{i}")).collect();
        for _ in 0..hidden {
            names.push(random_uuid(random)?);
        }
        names.extend((0..self.outputs).map(|i| format!("output-{i}")));

        let mut heard = vec![0; self.neurons.len()];
        let synapses: Vec<_> = self
            .connections
            .iter()
            .map(|&(from, to, weight)| {
                let place = to - self.inputs;
                let role = if is_if(&self.neurons[place].0) {
                    ROLES[heard[place] % ROLES.len()]
                } else {
                    SynapseType::Standard
                };
                heard[place] += 1;
                SynapseExport {
                    from_uuid: names[from].clone(),
                    to_uuid: names[to].clone(),
                    weight,
                    synapse_type: synapse_type_name_from(role).map(str::to_owned),
                    frozen: None,
                }
            })
            .collect();
        let neurons = self.neurons.into_iter().zip(names.drain(self.inputs..));
        let neurons: Vec<_> = neurons
            .enumerate()
            .map(|(place, ((squash, bias), uuid))| NeuronExport {
                id: None,
                neuron_type: if place < hidden { "hidden" } else { "output" }.to_owned(),
                uuid,
                bias,
                squash: Some(squash),
                tags: None,
                frozen: None,
            })
            .collect();
        Ok(Creature {
            neuron_extras: vec![Extras::default(); neurons.len()],
            synapse_extras: vec![Extras::default(); synapses.len()],
            structure: CreatureExport {
                input: self.inputs,
                output: self.outputs,
                neurons,
                synapses,
                semantic_version: Some(DEFAULT_SEMANTIC_VERSION.to_owned()),
                forward_only: true,
                memetic: None,
            },
            tags: Tags::default(),
            memetic: None,
        })
    }
}

fn check_size(inputs: usize, outputs: usize, hidden: &[Layer]) -> Result<(), MutationError> {
    if inputs == 0 {
        return Err(CreatureError::InvalidInputCount { found: 0 }.into());
    }
    if outputs == 0 {
        return Err(CreatureError::InvalidOutputCount { found: 0 }.into());
    }
    if let Some(place) = hidden.iter().position(|layer| layer.neurons == 0) {
        return Err(MutationError::BadOption(format!(
            "Hidden layer {place} has no neurons"
        )));
    }
    let sizes = hidden.iter().map(|layer| layer.neurons);
    let count = sizes.fold(inputs.saturating_add(outputs), usize::saturating_add);
    if count > MAX_NODE_COUNT {
        return Err(CreatureError::TooManyNodes { count }.into());
    }
    Ok(())
}

/// The name that was asked for, unless a neuron with so few sources can't have it.
fn chosen_squash(name: &str, sources: usize) -> Result<&str, MutationError> {
    if parse_squash_name(name)? == SquashType::If && sources < ROLES.len() {
        return Err(MutationError::BadOption(format!(
            "An '{name}' needs at least {} connections, for its condition and both answers, and \
             would get {sources}",
            ROLES.len()
        )));
    }
    Ok(name)
}

/// A random squash that a neuron with so many sources can have.
fn drawn_squash(sources: usize, random: &mut dyn FnMut() -> f64) -> Result<String, MutationError> {
    let name = random_squash(random)?;
    let least = match parse_squash_name(&name)? {
        SquashType::If => ROLES.len(),
        SquashType::Minimum | SquashType::Maximum => 2,
        _ => 1,
    };
    Ok(if sources < least {
        "IDENTITY".to_owned()
    } else {
        name
    })
}

fn is_if(squash: &str) -> bool {
    parse_squash_name(squash).is_ok_and(|squash| squash == SquashType::If)
}

/// What a squash asks of the weights that lead to it.
enum Family {
    OneSided,
    Symmetric,
    Other,
}

fn family(squash: &str) -> Family {
    use SquashType as S;
    match parse_squash_name(squash) {
        Ok(
            S::Relu
            | S::LeakyRelu
            | S::Relu6
            | S::Elu
            | S::Selu
            | S::Gelu
            | S::Mish
            | S::Swish
            | S::Softplus,
        ) => Family::OneSided,
        Ok(
            S::Logistic
            | S::Tanh
            | S::BipolarSigmoid
            | S::Softsign
            | S::ArcTan
            | S::HardTanh
            | S::LogSigmoid
            | S::Bipolar
            | S::Identity,
        ) => Family::Symmetric,
        _ => Family::Other,
    }
}

/// The mean of `values` and how far they are from it, squared and on average, by
/// Welford's method.
fn mean_and_variance(values: impl Iterator<Item = f32>) -> (f64, f64) {
    let (mut mean, mut squares, mut count) = (0.0, 0.0, 0.0);
    for value in values.map(f64::from) {
        count += 1.0;
        let distance = value - mean;
        mean += distance / count;
        squares += distance * (value - mean);
    }
    (mean, squares / count)
}
