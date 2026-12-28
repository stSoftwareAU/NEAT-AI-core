//! Finding a neuron to change.

use std::ops::Range;

use super::graph::Graph;
use super::{MutationError, draw};
use crate::creature::{CreatureExport, NeuronExport};

/// How often [`Find::guess`] guesses.
const GUESSES: usize = 12;
/// The guess from which it takes a neuron that is out of focus.
const RELAXED: usize = 6;

/// The neurons of a creature that an operator may change: not an input, a
/// constant or frozen.
pub(super) struct Find<'a> {
    structure: &'a CreatureExport,
    /// Whether each neuron is in focus. `None` is all of them.
    focus: Option<Vec<bool>>,
}

impl<'a> Find<'a> {
    pub(super) fn new(
        structure: &'a CreatureExport,
        focus: Option<&[String]>,
    ) -> Result<Self, MutationError> {
        let focus = match focus {
            None => None,
            Some(_) => Some(Graph::new(structure).focus(focus)?),
        };
        Ok(Self { structure, focus })
    }

    pub(super) fn neuron(&self, index: usize) -> &'a NeuronExport {
        &self.structure.neurons[index - self.structure.input]
    }

    pub(super) fn not_inputs(&self) -> Range<usize> {
        self.structure.input..self.structure.input + self.structure.neurons.len()
    }

    /// The hidden neurons, and the constants among them.
    pub(super) fn not_outputs(&self) -> Range<usize> {
        let Range { start, end } = self.not_inputs();
        start..end - self.structure.output
    }

    /// Every neuron in focus, in order.
    pub(super) fn in_focus(&self) -> impl Iterator<Item = usize> + '_ {
        self.not_inputs()
            .filter(|&index| self.may_change(index) && self.focuses_on(index))
    }

    /// A neuron at random from `range`, or `None` when no guess finds one.
    ///
    /// A focus is a preference here: a small one may never be guessed.
    pub(super) fn guess(
        &self,
        range: Range<usize>,
        random: &mut dyn FnMut() -> f64,
    ) -> Result<Option<usize>, MutationError> {
        if range.is_empty() {
            return Ok(None);
        }
        for guess in 0..GUESSES {
            let index = range.start + (draw(random)? * range.len() as f64) as usize;
            if self.may_change(index) && (guess >= RELAXED || self.focuses_on(index)) {
                return Ok(Some(index));
            }
        }
        Ok(None)
    }

    fn may_change(&self, index: usize) -> bool {
        let neuron = self.neuron(index);
        neuron.neuron_type != "constant" && !neuron.is_frozen()
    }

    fn focuses_on(&self, index: usize) -> bool {
        self.focus.as_ref().is_none_or(|focus| focus[index])
    }
}
