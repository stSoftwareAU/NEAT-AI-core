//! Backpropagation configuration and the analyse-without-apply learning
//! signals that trainers accumulate from [`PropagateOutput`].
//!
//! The reverse-topological loop lives in [`crate::topological_backprop`]. This
//! module holds the shared configuration and the bias / weight accumulators
//! that finalise proposals through [`calculate_bias`] / [`calculate_weight`].
//!
//! Defaults use a fixed `generations: 1.0` (not the TypeScript random 1–10
//! draw) so optimisation runs stay deterministic under a seeded RNG. The
//! learning-rate schedule and the apply policy stay with each trainer.

use crate::accumulate::{calculate_bias, calculate_weight};
use crate::topological_backprop::{
    PropagateOutcome, PropagateOutput, StandardOutcome, SynapseDelta,
};
use serde::{Deserialize, Serialize};

/// Learning-rate schedule strategies matching the TypeScript port.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LearningRateStrategy {
    /// Constant learning rate.
    #[default]
    Fixed,
    /// Multiplicative decay each iteration.
    Decay,
    /// Boost when error improves / stagnates.
    Adaptive,
    /// Decay with periodic warm restart.
    WarmRestart,
}

/// Backpropagation configuration — behavioural port of NEAT-AI defaults.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackpropConfig {
    /// Generational dampening weight.
    pub generations: f64,
    /// Active learning rate (may be overridden by strategy).
    pub learning_rate: f64,
    /// Maximum bias adjustment magnitude per apply.
    pub maximum_bias_adjustment_scale: f64,
    /// Maximum weight adjustment magnitude per apply.
    pub maximum_weight_adjustment_scale: f64,
    /// Hard bias magnitude limit.
    pub limit_bias_scale: f64,
    /// Hard weight magnitude limit.
    pub limit_weight_scale: f64,
    /// Minimum meaningful magnitude (plank constant).
    pub plank_constant: f64,
    /// Disable bias updates.
    pub disable_bias_adjustment: bool,
    /// Disable weight updates.
    pub disable_weight_adjustment: bool,
    /// Learning-rate strategy.
    pub learning_rate_strategy: LearningRateStrategy,
    /// Initial learning rate for decay/adaptive/warm_restart.
    pub initial_learning_rate: f64,
    /// Decay factor for decay / warm_restart.
    pub learning_rate_decay: f64,
    /// L1 bias decay.
    pub l1_bias_decay: f64,
    /// L2 bias decay.
    pub l2_bias_decay: f64,
    /// L1 weight decay.
    pub l1_weight_decay: f64,
    /// L2 weight decay.
    pub l2_weight_decay: f64,
    /// Fraction of eligible (hidden/output) neurons selected for sparse updates.
    /// `1.0` = full network (the default, for the strongest focus signals).
    pub sparse_ratio: f64,
    /// When true, skip TS-style random generation sampling (already fixed here).
    pub disable_random_samples: bool,
    /// Divide multi-path gradients by `sqrt(path_count)` (NEAT-AI #1872).
    pub normalise_gradients: bool,
    /// Probability of mutating a gene during sparse clustering (TS `trainingMutationRate`).
    pub training_mutation_rate: f64,
}

impl Default for BackpropConfig {
    fn default() -> Self {
        Self {
            // Fixed (not TS random 1–10) for deterministic seeded runs.
            generations: 1.0,
            learning_rate: 0.01,
            maximum_bias_adjustment_scale: 10.0,
            maximum_weight_adjustment_scale: 10.0,
            limit_bias_scale: 10_000.0,
            limit_weight_scale: 100_000.0,
            plank_constant: 1e-7,
            disable_bias_adjustment: false,
            disable_weight_adjustment: false,
            learning_rate_strategy: LearningRateStrategy::Fixed,
            initial_learning_rate: 0.01,
            learning_rate_decay: 0.95,
            l1_bias_decay: 0.0,
            l2_bias_decay: 0.0,
            l1_weight_decay: 0.0,
            l2_weight_decay: 0.0,
            sparse_ratio: 1.0,
            disable_random_samples: true,
            normalise_gradients: false,
            training_mutation_rate: 1.0,
        }
    }
}

/// Accumulated bias learning signal for one neuron (analyse-without-apply).
#[derive(Debug, Clone, Default)]
pub struct BiasSignal {
    /// Accumulation count.
    pub count: f64,
    /// Sum of adjusted bias contributions.
    pub total_adjusted_bias: f64,
    /// Whether the neuron flagged no-change.
    pub no_change: bool,
}

impl BiasSignal {
    /// Fold a standard backprop outcome into this accumulator.
    pub fn accumulate_standard(&mut self, outcome: &StandardOutcome) {
        self.count += f64::from(outcome.bias_count_delta);
        self.total_adjusted_bias += f64::from(outcome.total_adjusted_bias_delta);
        self.no_change |= outcome.no_change;
    }

    /// Fold another accumulator's totals into this one.
    ///
    /// Used to merge per-chunk partials of a parallel scan (issue #107). The
    /// caller merges in chunk order, so the sum stays reproducible.
    pub fn merge(&mut self, other: &Self) {
        self.count += other.count;
        self.total_adjusted_bias += other.total_adjusted_bias;
        self.no_change |= other.no_change;
    }

    /// Propose a new bias without mutating the creature.
    pub fn propose(&self, current_bias: f64, config: &BackpropConfig, learning_rate: f64) -> f64 {
        if config.disable_bias_adjustment {
            return current_bias;
        }
        calculate_bias(
            self.count,
            self.total_adjusted_bias,
            current_bias,
            self.no_change,
            config.generations,
            config.plank_constant,
            learning_rate,
            config.maximum_bias_adjustment_scale,
            config.limit_bias_scale,
            config.l1_bias_decay,
            config.l2_bias_decay,
        )
    }
}

/// Accumulated weight learning signal for one synapse (analyse-without-apply).
#[derive(Debug, Clone, Default)]
pub struct WeightSignal {
    /// Accumulation count.
    pub count: f64,
    /// Positive activation mass.
    pub total_positive_activation: f64,
    /// Negative activation mass.
    pub total_negative_activation: f64,
    /// Positive activation count.
    pub count_positive: f64,
    /// Negative activation count.
    pub count_negative: f64,
    /// Positive adjusted-value mass.
    pub total_positive_adjusted_value: f64,
    /// Negative adjusted-value mass.
    pub total_negative_adjusted_value: f64,
}

impl WeightSignal {
    /// Fold a synapse delta into this accumulator.
    pub fn accumulate_delta(&mut self, delta: &SynapseDelta) {
        self.count += f64::from(delta.count);
        self.total_positive_activation += f64::from(delta.total_positive_activation);
        self.total_negative_activation += f64::from(delta.total_negative_activation);
        self.count_positive += f64::from(delta.count_positive);
        self.count_negative += f64::from(delta.count_negative);
        self.total_positive_adjusted_value += f64::from(delta.total_positive_adjusted_value);
        self.total_negative_adjusted_value += f64::from(delta.total_negative_adjusted_value);
    }

    /// Fold another accumulator's totals into this one (issue #107).
    pub fn merge(&mut self, other: &Self) {
        self.count += other.count;
        self.total_positive_activation += other.total_positive_activation;
        self.total_negative_activation += other.total_negative_activation;
        self.count_positive += other.count_positive;
        self.count_negative += other.count_negative;
        self.total_positive_adjusted_value += other.total_positive_adjusted_value;
        self.total_negative_adjusted_value += other.total_negative_adjusted_value;
    }

    /// Propose a new weight without mutating the creature.
    pub fn propose(&self, current_weight: f64, config: &BackpropConfig, learning_rate: f64) -> f64 {
        if config.disable_weight_adjustment {
            return current_weight;
        }
        calculate_weight(
            self.count,
            self.total_positive_activation,
            self.total_negative_activation,
            self.count_positive,
            self.count_negative,
            self.total_positive_adjusted_value,
            self.total_negative_adjusted_value,
            current_weight,
            config.generations,
            config.plank_constant,
            learning_rate,
            config.maximum_weight_adjustment_scale,
            config.limit_weight_scale,
            config.l1_weight_decay,
            config.l2_weight_decay,
        )
    }
}

/// Aggregated learning signal for a creature — never applied automatically.
#[derive(Debug, Clone, Default)]
pub struct LearningSignal {
    /// Per-neuron bias signals indexed by `CreatureExport.neurons` position
    /// (non-input neurons only — matches candidate generation).
    pub biases: Vec<BiasSignal>,
    /// Per-synapse weight signals indexed by `CreatureExport.synapses` position.
    pub weights: Vec<WeightSignal>,
}

impl LearningSignal {
    /// Create empty accumulators sized for export neurons/synapses.
    pub fn new(neuron_count: usize, synapse_count: usize) -> Self {
        Self {
            biases: vec![BiasSignal::default(); neuron_count],
            weights: vec![WeightSignal::default(); synapse_count],
        }
    }

    /// Fold one full-layout [`PropagateOutput`] into export-indexed signals.
    ///
    /// Propagate neuron indices `0..input_count` are virtual inputs and skipped;
    /// `input_count + i` maps to `biases[i]`. Synapses share export order.
    pub fn accumulate_propagate_output(&mut self, output: &PropagateOutput, input_count: usize) {
        for (prop_idx, outcome) in output.neurons.iter().enumerate() {
            if prop_idx < input_count {
                continue;
            }
            let export_idx = prop_idx - input_count;
            if let Some(signal) = self.biases.get_mut(export_idx)
                && let PropagateOutcome::Standard(standard) = outcome
            {
                signal.accumulate_standard(standard);
            }
        }
        for (idx, delta) in output.synapses.iter().enumerate() {
            if let Some(signal) = self.weights.get_mut(idx) {
                signal.accumulate_delta(delta);
            }
        }
    }
}

impl LearningSignal {
    /// Fold another signal's accumulators into this one, index for index.
    ///
    /// The parallel pre-focus scan accumulates one signal per record chunk and
    /// merges them in **chunk order** (issue #107) — never in completion order,
    /// which would move the low-order bits from run to run.
    ///
    /// A signal of a different shape is a bug in the caller, not something to
    /// paper over: merging stops at the shorter side and the mismatch is
    /// reported.
    pub fn merge(&mut self, other: &Self) -> Result<(), String> {
        if self.biases.len() != other.biases.len() || self.weights.len() != other.weights.len() {
            return Err(format!(
                "cannot merge learning signals of different shapes: {}×{} vs {}×{}",
                self.biases.len(),
                self.weights.len(),
                other.biases.len(),
                other.weights.len()
            ));
        }
        for (mine, theirs) in self.biases.iter_mut().zip(&other.biases) {
            mine.merge(theirs);
        }
        for (mine, theirs) in self.weights.iter_mut().zip(&other.weights) {
            mine.merge(theirs);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ordinary absolute / relative tolerance for comparing floats.
    fn nearly_equal(a: f64, b: f64) -> bool {
        let diff = (a - b).abs();
        if diff <= 1e-9 {
            return true;
        }
        let scale = a.abs().max(b.abs()).max(1.0);
        diff <= 1e-6 * scale
    }

    #[test]
    fn bias_propose_uses_neat_core_calculate_bias() {
        let cfg = BackpropConfig::default();
        let signal = BiasSignal {
            count: 10.0,
            total_adjusted_bias: 5.0,
            no_change: false,
        };
        let proposed = signal.propose(0.0, &cfg, 0.01);
        let expected = calculate_bias(
            10.0,
            5.0,
            0.0,
            false,
            cfg.generations,
            cfg.plank_constant,
            0.01,
            cfg.maximum_bias_adjustment_scale,
            cfg.limit_bias_scale,
            0.0,
            0.0,
        );
        assert!(nearly_equal(proposed, expected));
    }

    #[test]
    fn weight_propose_uses_neat_core_calculate_weight() {
        let cfg = BackpropConfig::default();
        let signal = WeightSignal {
            count: 4.0,
            total_positive_activation: 2.0,
            total_negative_activation: 0.0,
            count_positive: 4.0,
            count_negative: 0.0,
            total_positive_adjusted_value: 1.0,
            total_negative_adjusted_value: 0.0,
        };
        let proposed = signal.propose(0.5, &cfg, 0.01);
        let expected = calculate_weight(
            4.0,
            2.0,
            0.0,
            4.0,
            0.0,
            1.0,
            0.0,
            0.5,
            cfg.generations,
            cfg.plank_constant,
            0.01,
            cfg.maximum_weight_adjustment_scale,
            cfg.limit_weight_scale,
            0.0,
            0.0,
        );
        assert!(nearly_equal(proposed, expected));
    }

    #[test]
    fn learning_signal_does_not_mutate_creature_on_accumulate() {
        let mut signal = LearningSignal::new(1, 1);
        let output = PropagateOutput {
            neurons: vec![
                PropagateOutcome::Skipped,
                PropagateOutcome::Standard(StandardOutcome {
                    bias_count_delta: 1,
                    total_adjusted_bias_delta: 0.25,
                    ..StandardOutcome::default()
                }),
            ],
            synapses: vec![SynapseDelta {
                count: 1.0,
                total_positive_activation: 1.0,
                count_positive: 1.0,
                total_positive_adjusted_value: 0.5,
                ..SynapseDelta::default()
            }],
        };
        // Full layout: [input0, export0] with input_count=1.
        signal.accumulate_propagate_output(&output, 1);
        assert!(nearly_equal(signal.biases[0].count, 1.0));
        assert!(nearly_equal(signal.weights[0].count, 1.0));
    }

    #[test]
    fn merging_two_signals_totals_both_sides() {
        let outcome = |bias: f32| PropagateOutput {
            neurons: vec![
                PropagateOutcome::Skipped,
                PropagateOutcome::Standard(StandardOutcome {
                    bias_count_delta: 1,
                    total_adjusted_bias_delta: bias,
                    no_change: bias == 0.0,
                    ..StandardOutcome::default()
                }),
            ],
            synapses: vec![SynapseDelta {
                count: 1.0,
                total_positive_activation: f64::from(bias) as f32,
                count_positive: 1.0,
                total_positive_adjusted_value: 0.5,
                ..SynapseDelta::default()
            }],
        };

        // One signal over both records must equal two signals merged.
        let mut serial = LearningSignal::new(1, 1);
        serial.accumulate_propagate_output(&outcome(0.25), 1);
        serial.accumulate_propagate_output(&outcome(0.0), 1);

        let mut first = LearningSignal::new(1, 1);
        first.accumulate_propagate_output(&outcome(0.25), 1);
        let mut second = LearningSignal::new(1, 1);
        second.accumulate_propagate_output(&outcome(0.0), 1);
        first.merge(&second).unwrap();

        assert_eq!(format!("{serial:?}"), format!("{first:?}"));
        assert!(
            first.biases[0].no_change,
            "a no-change flag on either side must survive the merge"
        );
    }

    #[test]
    fn merging_an_empty_signal_changes_nothing() {
        let mut signal = LearningSignal::new(2, 2);
        signal.biases[0] = BiasSignal {
            count: 3.0,
            total_adjusted_bias: 1.5,
            no_change: false,
        };
        let before = format!("{signal:?}");
        signal.merge(&LearningSignal::new(2, 2)).unwrap();
        assert_eq!(before, format!("{signal:?}"));
    }

    #[test]
    fn merging_a_differently_shaped_signal_fails_loudly() {
        let mut signal = LearningSignal::new(2, 2);
        let err = signal
            .merge(&LearningSignal::new(3, 2))
            .expect_err("a shape mismatch must not merge silently");
        assert!(err.contains("different shapes"), "{err}");
    }
}
