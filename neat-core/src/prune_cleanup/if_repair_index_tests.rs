//! The indexed `IF` repair answers exactly what the pre-change scan did
//! (NEAT-AI#4281).
//!
//! `Engine::repair_if_neurons` used to scan every synapse once per `IF`
//! (`inward_roles`, and `static_condition_branch` per `IF` in the rewrite
//! policy), and each flatten rebuilt the synapse list, which made a cleanup
//! pass O(`IF` neurons x synapses). It now reads an [`InwardIndex`] built once
//! per pass, and removes every flatten's dropped edges in one sweep at the end
//! of the pass. The oracle here is the **pre-change
//! implementation, kept verbatim** below as a differential reference, so it
//! shares none of the index code it checks (AGENTS.md, oracle rule 1). Each
//! generated creature is cleaned to its fixed point twice — once with the
//! production repair and once with the reference — and everything observable
//! must be identical: the creature, the metadata tags (whose merge order
//! follows the order edges are visited), every outcome list in order, the pass
//! count, or the error.

use super::*;
use crate::compact_tags::{CompactTag, CompactionTags};

// ---------------------------------------------------------------------------
// The pre-change implementation, verbatim apart from the `reference_` names.
// ---------------------------------------------------------------------------

trait ReferenceRepair {
    fn reference_inward_roles(&self, uuid: &str) -> (usize, IfRoles);
    fn reference_downgrade_if_neurons(&mut self) -> Result<bool, CleanupError>;
    fn reference_rewrite_if_neurons(&mut self) -> Result<bool, CleanupError>;
    fn reference_flatten_static_if(&mut self, uuid: &str, branch: SynapseType);
}

impl ReferenceRepair for Engine {
    fn reference_inward_roles(&self, uuid: &str) -> (usize, IfRoles) {
        let inward: Vec<SynapseType> = self
            .creature
            .synapses
            .iter()
            .filter(|s| s.to_uuid == uuid)
            .map(role_of)
            .collect();
        (inward.len(), IfRoles::tally(inward.iter().copied()))
    }
    fn reference_downgrade_if_neurons(&mut self) -> Result<bool, CleanupError> {
        let if_uuids = self.if_uuids()?;

        let mut changed = false;
        for uuid in if_uuids {
            // `IfRoles` / `if_neuron_fault` are the single home of "does this
            // IF carry all three roles" (Issue #560) — asked here rather than
            // restated, so a repair and a validation can never disagree.
            let (inward, roles) = self.reference_inward_roles(&uuid);
            if if_neuron_fault(inward, roles).is_none() {
                continue;
            }

            for neuron in &mut self.creature.neurons {
                if neuron.uuid == uuid {
                    neuron.squash = Some(squash_name_from(SquashType::Identity).to_string());
                }
            }
            for synapse in &mut self.creature.synapses {
                if synapse.to_uuid == uuid {
                    let original = self.tags.as_ref().map(|_| synapse.clone());
                    synapse.synapse_type = None;
                    if let (Some(tags), Some(original)) = (self.tags.as_mut(), original.as_ref()) {
                        tags.normalise_synapse_role(original, synapse);
                    }
                }
            }
            self.downgraded_if_neurons.push(uuid);
            changed = true;
        }
        Ok(changed)
    }
    fn reference_rewrite_if_neurons(&mut self) -> Result<bool, CleanupError> {
        let if_uuids = self.if_uuids()?;

        let mut changed = false;
        for uuid in if_uuids {
            if let Some(branch) = reference_static_condition_branch(&self.creature, &uuid)? {
                self.reference_flatten_static_if(&uuid, branch);
                self.static_if_neurons
                    .push(StaticIfRewrite { uuid, branch });
                changed = true;
                continue;
            }

            // The condition varies, so the `IF` still has to branch: give back
            // whichever arm the removal emptied rather than refuse the removal.
            //
            // `if_neuron_fault` (Issue #560) is the single home of "is this IF
            // wired", and `downgrade_if_neurons` asks it; it reports only the
            // *first* fault, so it cannot say which arms to restore when both
            // are empty. The tally it is built from answers that, and restoring
            // every empty arm satisfies the fault helper by construction.
            let (_, roles) = self.reference_inward_roles(&uuid);
            for role in [SynapseType::Positive, SynapseType::Negative] {
                let present = match role {
                    SynapseType::Negative => roles.negative,
                    _ => roles.positive,
                };
                if present {
                    continue;
                }
                self.restore_if_role(&uuid, role);
                changed = true;
            }
        }
        Ok(changed)
    }
    fn reference_flatten_static_if(&mut self, uuid: &str, branch: SynapseType) {
        let removed = reference_flatten_static_if_with_tags(
            &mut self.creature,
            uuid,
            branch,
            self.tags.as_mut(),
        );
        self.removed_synapses.extend(removed);
    }
}

fn reference_flatten_static_if_with_tags(
    creature: &mut CreatureExport,
    uuid: &str,
    branch: SynapseType,
    mut tags: Option<&mut crate::compact_tags::CompactionTags>,
) -> Vec<SynapseKey> {
    for neuron in &mut creature.neurons {
        if neuron.uuid == uuid {
            neuron.squash = Some(squash_name_from(SquashType::Identity).to_string());
        }
    }

    let mut removed = Vec::new();
    let mut kept = Vec::with_capacity(creature.synapses.len());
    for mut synapse in std::mem::take(&mut creature.synapses) {
        if synapse.to_uuid != uuid {
            kept.push(synapse);
            continue;
        }
        let role = role_of(&synapse);
        let survives = match branch {
            SynapseType::Negative => role == SynapseType::Negative,
            _ => matches!(role, SynapseType::Positive | SynapseType::Standard),
        };
        if survives {
            let original = tags.as_ref().map(|_| synapse.clone());
            synapse.synapse_type = None;
            if let (Some(tags), Some(original)) = (tags.as_deref_mut(), original.as_ref()) {
                tags.normalise_synapse_role(original, &synapse);
            }
            kept.push(synapse);
        } else {
            removed.push(SynapseKey {
                from_uuid: synapse.from_uuid,
                to_uuid: synapse.to_uuid,
                role,
            });
        }
    }
    creature.synapses = kept;
    removed
}

fn reference_repair_if_neurons(engine: &mut Engine) -> Result<bool, CleanupError> {
    match engine.options.if_repair {
        IfRepair::Downgrade => engine.reference_downgrade_if_neurons(),
        IfRepair::Rewrite => engine.reference_rewrite_if_neurons(),
    }
}

fn reference_fixed_activation(
    creature: &CreatureExport,
    uuid: &str,
) -> Result<Option<f32>, CleanupError> {
    // An observation neuron is not listed in `neurons`, and it varies with the
    // record; a name that is neither listed nor an observation is a dangling
    // endpoint `check_references` fails on before any pass runs.
    if is_observation_uuid(creature, uuid) || creature.synapses.iter().any(|s| s.to_uuid == uuid) {
        return Ok(None);
    }
    let Some(neuron) = creature.neurons.iter().find(|n| n.uuid == uuid) else {
        return Ok(None);
    };
    Ok(Some(zero_inward_activation(
        squash_of(neuron)?,
        neuron.bias,
    )))
}
fn reference_condition_selector<E>(
    creature: &CreatureExport,
    uuid: &str,
    mut activation: impl FnMut(&SynapseExport) -> Result<Option<f32>, E>,
) -> Result<Option<f32>, E> {
    let mut sum = 0.0f32;
    for synapse in creature
        .synapses
        .iter()
        .filter(|s| s.to_uuid == uuid && role_of(s) == SynapseType::Condition)
    {
        let Some(value) = activation(synapse)? else {
            return Ok(None);
        };
        sum += value * synapse.weight as f32;
    }
    Ok(Some(sum))
}
fn reference_static_condition_branch(
    creature: &CreatureExport,
    uuid: &str,
) -> Result<Option<SynapseType>, CleanupError> {
    let position = listing_positions(creature);
    // Later ticks: every fixed source is read at its fixed value, early or
    // late, because a neuron with no inward edge emits it on every tick.
    let settled = reference_condition_selector(creature, uuid, |synapse| {
        reference_fixed_activation(creature, &synapse.from_uuid)
    })?;
    // A fresh or reset tick: a back edge still reads the `0` the network
    // started from, so only forward-edge sources are at their fixed value.
    let first_tick = reference_condition_selector(creature, uuid, |synapse| {
        if is_forward_edge(&position, synapse) {
            reference_fixed_activation(creature, &synapse.from_uuid)
        } else {
            Ok(Some(0.0))
        }
    })?;
    Ok(match (settled, first_tick) {
        (Some(settled), Some(first_tick))
            if branch_of_selector(settled) == branch_of_selector(first_tick) =>
        {
            Some(branch_of_selector(settled))
        }
        _ => None,
    })
}

// ---------------------------------------------------------------------------
// The loop the two repairs run inside: `cleanup_creature_impl`'s pass loop.
// ---------------------------------------------------------------------------

/// Everything a cleanup run leaves observable, in order.
#[derive(Debug, PartialEq)]
struct Run {
    creature: CreatureExport,
    tags: Option<CompactionTags>,
    passes: usize,
    removed_neurons: Vec<String>,
    removed_synapses: Vec<SynapseKey>,
    folded_neurons: Vec<String>,
    rescaled_constants: Vec<String>,
    merged_constants: Vec<String>,
    downgraded_if_neurons: Vec<String>,
    static_if_neurons: Vec<StaticIfRewrite>,
    restored_if_roles: Vec<SynapseKey>,
    spliced_neurons: Vec<String>,
}

impl Run {
    fn of(engine: Engine, passes: usize) -> Self {
        Self {
            creature: engine.creature,
            tags: engine.tags,
            passes,
            removed_neurons: engine.removed_neurons,
            removed_synapses: engine.removed_synapses,
            folded_neurons: engine.folded_neurons,
            rescaled_constants: engine.rescaled_constants,
            merged_constants: engine.merged_constants,
            downgraded_if_neurons: engine.downgraded_if_neurons,
            static_if_neurons: engine.static_if_neurons,
            restored_if_roles: engine.restored_if_roles,
            spliced_neurons: engine.spliced_neurons,
        }
    }
}

type Repair = fn(&mut Engine) -> Result<bool, CleanupError>;

/// `cleanup_creature_impl`'s pass loop with `repair` in the `IF` slot. The
/// result is a `Debug` string on error, since `CleanupError` has no `Eq`.
fn run_loop(
    creature: &CreatureExport,
    options: CleanupOptions,
    tags: Option<&CompactionTags>,
    repair: Repair,
) -> Result<Run, String> {
    let mut engine = Engine::new(creature.clone(), options);
    engine.tags = tags.cloned();
    let cap = 8 + 4 * (creature.neurons.len() + creature.synapses.len());
    let mut passes = 0usize;
    let step = |engine: &mut Engine| -> Result<bool, CleanupError> {
        let mut changed = repair(engine)?;
        changed |= engine.remove_dead_structure()?;
        changed |= engine.normalise_constants()?;
        changed |= engine.fold_zero_inward_hidden()?;
        changed |= engine.canonicalise()?;
        changed |= engine.splice_identity_neurons()?;
        Ok(changed)
    };
    loop {
        if passes >= cap {
            return Err(format!("{:?}", CleanupError::NotStable { passes }));
        }
        passes += 1;
        if !step(&mut engine).map_err(|e| format!("{e:?}"))? {
            break;
        }
    }
    Ok(Run::of(engine, passes))
}

fn production_repair(engine: &mut Engine) -> Result<bool, CleanupError> {
    engine.repair_if_neurons()
}

// ---------------------------------------------------------------------------
// Generated creatures.
// ---------------------------------------------------------------------------

/// splitmix64: deterministic and dependency-free.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }

    fn chance(&mut self, percent: usize) -> bool {
        self.below(100) < percent
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }
}

/// One generated case: a creature, maybe with caller tags.
struct Case {
    creature: CreatureExport,
    tags: Option<CompactionTags>,
}

fn listed(neuron_type: &str, uuid: String, squash: Option<&str>, bias: f64) -> NeuronExport {
    NeuronExport {
        id: None,
        neuron_type: neuron_type.to_string(),
        uuid,
        bias,
        squash: squash.map(str::to_string),
        tags: None,
        frozen: None,
    }
}

/// A small creature dense in `IF` neurons with every shape the repair
/// distinguishes: conditions read from observations, from fed neurons, from
/// constants (forward and back edges) and from unfed hidden neurons; arms
/// missing, doubled or fed by the condition's own source; untyped edges into
/// an `IF`; exact duplicate rows; frozen marks; tagged edges whose tags merge
/// when a role is stripped.
fn generate(seed: u64) -> Case {
    let mut rng = Rng(seed);
    let inputs = 1 + rng.below(3);
    let outputs = 1 + rng.below(2);
    let forward_only = rng.chance(50);

    let mut body: Vec<NeuronExport> = Vec::new();
    for c in 0..rng.below(4) {
        let bias = rng.pick(&[0.0, 1.0, -0.5, 2.0, 0.25]);
        body.push(listed("constant", format!("c-{c}"), None, bias));
    }
    for h in 0..2 + rng.below(8) {
        let squash = rng.pick(&["IF", "IF", "IF", "TANH", "IDENTITY", "MINIMUM", "LOGISTIC"]);
        let bias = rng.pick(&[0.0, 0.1, -0.3, 0.7]);
        body.push(listed("hidden", format!("h-{h}"), Some(squash), bias));
    }
    // Constants anywhere in the listing, so a condition can read one through
    // a back edge.
    for i in (1..body.len()).rev() {
        let j = rng.below(i + 1);
        body.swap(i, j);
    }
    for o in 0..outputs {
        let squash = rng.pick(&["IDENTITY", "TANH", "IF"]);
        body.push(listed("output", format!("output-{o}"), Some(squash), 0.0));
    }

    let roles: [Option<&str>; 5] = [
        Some("condition"),
        Some("positive"),
        Some("negative"),
        None,
        Some("condition"),
    ];
    let mut synapses: Vec<SynapseExport> = Vec::new();
    for (t, target) in body.iter().enumerate() {
        if target.neuron_type == "constant" {
            continue;
        }
        let is_if = target.squash.as_deref() == Some("IF");
        let fan = rng.below(if is_if { 6 } else { 4 });
        for _ in 0..fan {
            // Sources: an observation, or a listed non-output neuron (earlier
            // only in a forward-only creature).
            let limit = if forward_only { t } else { body.len() };
            let candidates: Vec<usize> = (0..limit)
                .filter(|&s| s != t && body[s].neuron_type != "output")
                .collect();
            let from = if candidates.is_empty() || rng.chance(30) {
                format!("input-{}", rng.below(inputs))
            } else {
                body[rng.pick(&candidates)].uuid.clone()
            };
            let role = if is_if { rng.pick(&roles) } else { None };
            synapses.push(SynapseExport {
                from_uuid: from,
                to_uuid: target.uuid.clone(),
                weight: rng.pick(&[1.0, -1.0, 0.5, 2.0, -0.25, 0.0]),
                synapse_type: role.map(str::to_string),
                frozen: None,
            });
        }
    }
    // Same-source rows: an exact duplicate, or the same pair under a new role.
    for _ in 0..rng.below(4) {
        if synapses.is_empty() {
            break;
        }
        let mut copy = synapses[rng.below(synapses.len())].clone();
        if rng.chance(50) {
            copy.synapse_type = rng.pick(&roles).map(str::to_string);
        }
        copy.weight = rng.pick(&[1.0, 0.5, -2.0]);
        let at = rng.below(synapses.len() + 1);
        synapses.insert(at, copy);
    }
    // Every hidden neuron feeds something, so not every case collapses into
    // the dead-structure sweep.
    for neuron in &body {
        if neuron.neuron_type == "hidden" && rng.chance(60) {
            synapses.push(SynapseExport {
                from_uuid: neuron.uuid.clone(),
                to_uuid: format!("output-{}", rng.below(outputs)),
                weight: 1.0,
                synapse_type: None,
                frozen: None,
            });
        }
    }
    // The pushes above can put a back edge into a forward-only creature.
    if forward_only {
        let position = listing_positions_of(&body);
        synapses.retain(
            |s| match (position.get(&s.from_uuid), position.get(&s.to_uuid)) {
                (Some(from), Some(to)) => from < to,
                _ => true,
            },
        );
    }

    for neuron in &mut body {
        if rng.chance(8) {
            neuron.frozen = Some(true);
        }
    }
    for synapse in &mut synapses {
        if rng.chance(8) {
            synapse.frozen = Some(true);
        }
    }

    let tags = rng.chance(60).then(|| {
        let mut tags = CompactionTags::default();
        for (n, synapse) in synapses.iter().enumerate() {
            if rng.chance(50) {
                tags.synapses
                    .entry(CompactionTags::synapse_key(synapse))
                    .or_default()
                    .push(CompactTag {
                        name: format!("tag-{}", n % 3),
                        value: format!("{n}"),
                    });
            }
            if rng.chance(10) {
                tags.frozen_synapses
                    .insert(CompactionTags::synapse_key(synapse));
            }
        }
        for neuron in &body {
            if rng.chance(10) {
                tags.frozen_neurons.insert(neuron.uuid.clone());
            }
        }
        tags
    });

    Case {
        creature: CreatureExport {
            input: inputs,
            output: outputs,
            neurons: body,
            synapses,
            semantic_version: Some("4.0.0".to_string()),
            forward_only,
            memetic: None,
        },
        tags,
    }
}

fn listing_positions_of(neurons: &[NeuronExport]) -> HashMap<String, usize> {
    neurons
        .iter()
        .enumerate()
        .map(|(i, n)| (n.uuid.clone(), i))
        .collect()
}

const CASES: u64 = 4_000;

const MODES: [IfRepair; 2] = [IfRepair::Downgrade, IfRepair::Rewrite];

fn options(if_repair: IfRepair) -> CleanupOptions {
    CleanupOptions {
        if_repair,
        splice_identity: true,
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// How often the generated cases armed each branch the repair takes, so a
/// generator that stopped producing one fails here instead of passing
/// vacuously (oracle rule 3).
#[derive(Default, Debug)]
struct Coverage {
    downgraded: usize,
    flattened_positive: usize,
    flattened_negative: usize,
    restored: usize,
    tagged_runs: usize,
    errors: usize,
    validated: usize,
}

#[test]
fn indexed_repair_cleans_every_generated_creature_exactly_as_the_scan_did() {
    let mut coverage = Coverage::default();
    for seed in 0..CASES {
        let case = generate(seed);
        if check_references(&case.creature).is_err() {
            continue;
        }
        for if_repair in MODES {
            let expected = run_loop(
                &case.creature,
                options(if_repair),
                case.tags.as_ref(),
                reference_repair_if_neurons,
            );
            let actual = run_loop(
                &case.creature,
                options(if_repair),
                case.tags.as_ref(),
                production_repair,
            );
            assert_eq!(
                actual, expected,
                "seed {seed}, {if_repair:?}: the indexed repair diverged from the scan"
            );
            // The harness is `cleanup_creature_impl`'s loop: wherever the real
            // cleanup returns a creature, it is the one the harness reached.
            let production = match case.tags.clone() {
                Some(mut tags) => cleanup_creature_with_tags_unchecked(
                    &case.creature,
                    options(if_repair),
                    &mut tags,
                ),
                None => cleanup_creature_with_unchecked(&case.creature, options(if_repair)),
            };
            if let (Ok(outcome), Ok(run)) = (&production, &actual) {
                coverage.validated += 1;
                assert_eq!(outcome.creature, run.creature, "seed {seed}, {if_repair:?}");
                assert_eq!(outcome.passes, run.passes, "seed {seed}, {if_repair:?}");
                assert_eq!(
                    outcome.downgraded_if_neurons, run.downgraded_if_neurons,
                    "seed {seed}, {if_repair:?}"
                );
                assert_eq!(
                    outcome.static_if_neurons, run.static_if_neurons,
                    "seed {seed}, {if_repair:?}"
                );
                assert_eq!(
                    outcome.restored_if_roles, run.restored_if_roles,
                    "seed {seed}, {if_repair:?}"
                );
            }
            match &expected {
                Ok(run) => {
                    coverage.downgraded += run.downgraded_if_neurons.len();
                    coverage.restored += run.restored_if_roles.len();
                    for rewrite in &run.static_if_neurons {
                        match rewrite.branch {
                            SynapseType::Negative => coverage.flattened_negative += 1,
                            _ => coverage.flattened_positive += 1,
                        }
                    }
                    if run.tags.is_some()
                        && !(run.downgraded_if_neurons.is_empty()
                            && run.static_if_neurons.is_empty())
                    {
                        coverage.tagged_runs += 1;
                    }
                }
                Err(_) => coverage.errors += 1,
            }
        }
    }
    // Each branch is armed many times over (at 4,000 seeds: 5,642 downgrades,
    // 330 positive and 3,988 negative flattens, 3,219 restored arms, 2,737
    // tagged repairs, 2,553 errors). The floors are about a tenth of that, so
    // they fail only if a shape disappears from the generator.
    eprintln!("COVERAGE {coverage:?}");
    assert!(coverage.downgraded >= 500, "{coverage:?}");
    assert!(coverage.flattened_positive >= 30, "{coverage:?}");
    assert!(coverage.flattened_negative >= 400, "{coverage:?}");
    assert!(coverage.restored >= 300, "{coverage:?}");
    assert!(coverage.tagged_runs >= 250, "{coverage:?}");
    assert!(coverage.errors >= 250, "{coverage:?}");
    assert!(coverage.validated >= 250, "{coverage:?}");
}

/// One repair call, on the creature as generated and on the creature after
/// each later pass, compared state for state — the loop-level test above can
/// only see a divergence that survives to the fixed point.
#[test]
fn indexed_repair_rewrites_each_pass_exactly_as_the_scan_did() {
    let mut multi_flatten_calls = 0usize;
    for seed in 0..CASES {
        let case = generate(seed);
        if check_references(&case.creature).is_err() {
            continue;
        }
        for if_repair in MODES {
            let mut current = case.creature.clone();
            for pass in 0..4 {
                let fresh = |repair: Repair| {
                    let mut engine = Engine::new(current.clone(), options(if_repair));
                    engine.tags = case.tags.clone();
                    let changed = repair(&mut engine).map_err(|e| format!("{e:?}"));
                    (changed, Run::of(engine, 0))
                };
                let (expected_changed, expected) = fresh(reference_repair_if_neurons);
                let (actual_changed, actual) = fresh(production_repair);
                if expected.static_if_neurons.len() >= 2 {
                    // A later flatten in the same call reads rows the
                    // earlier one renumbered.
                    multi_flatten_calls += 1;
                }
                assert_eq!(
                    (actual_changed, &actual),
                    (expected_changed.clone(), &expected),
                    "seed {seed}, {if_repair:?}, pass {pass}"
                );
                if expected_changed.is_err() {
                    break;
                }
                // Advance through one whole pass so the next comparison starts
                // from a creature the other rules have reshaped.
                let mut engine = Engine::new(expected.creature, options(if_repair));
                let advanced = engine
                    .remove_dead_structure()
                    .and_then(|_| engine.normalise_constants())
                    .and_then(|_| engine.fold_zero_inward_hidden())
                    .and_then(|_| engine.canonicalise())
                    .and_then(|_| engine.splice_identity_neurons());
                if advanced.is_err() {
                    break;
                }
                current = engine.creature;
            }
        }
    }
    // Guards the generator: a call that flattens more than one `IF` is the
    // only place the index renumbers rows mid-call (1,634 such calls at 4,000
    // seeds; the floor fails only if the shape disappears).
    eprintln!("MULTI-FLATTEN CALLS {multi_flatten_calls}");
    assert!(multi_flatten_calls >= 100, "{multi_flatten_calls}");
}

/// The free readers the rewrite policy shares with `prune_neuron` and the
/// corpus flatten answer as the pre-change scans did, for every neuron and
/// observation of every generated creature, through both lookups.
#[test]
fn static_condition_and_fixed_activation_answer_as_the_scan_did() {
    let mut decided = 0usize;
    let mut undecided = 0usize;
    for seed in 0..CASES {
        let case = generate(seed);
        if check_references(&case.creature).is_err() {
            continue;
        }
        let creature = &case.creature;
        let index = InwardIndex::of(creature);
        let observations = (0..creature.input).map(input_wire_uuid);
        let uuids: Vec<String> = creature
            .neurons
            .iter()
            .map(|n| n.uuid.clone())
            .chain(observations)
            .collect();
        for uuid in &uuids {
            let expected = format!("{:?}", reference_fixed_activation(creature, uuid));
            assert_eq!(
                format!("{:?}", fixed_activation(creature, uuid)),
                expected,
                "seed {seed}: fixed_activation({uuid})"
            );
            let expected = reference_static_condition_branch(creature, uuid);
            let expected_text = format!("{expected:?}");
            assert_eq!(
                format!("{:?}", static_condition_branch(creature, uuid)),
                expected_text,
                "seed {seed}: static_condition_branch({uuid})"
            );
            assert_eq!(
                format!("{:?}", index.static_condition_branch(creature, uuid)),
                expected_text,
                "seed {seed}: InwardIndex::static_condition_branch({uuid})"
            );
            let is_if = creature
                .neurons
                .iter()
                .any(|n| &n.uuid == uuid && n.squash.as_deref() == Some("IF"));
            if is_if {
                match expected {
                    Ok(Some(_)) => decided += 1,
                    Ok(None) => undecided += 1,
                    Err(_) => {}
                }
            }
        }
    }
    // 5,460 decided and 5,888 undecided at 4,000 seeds; the floors are a tenth.
    assert!(
        decided >= 500 && undecided >= 500,
        "decided {decided}, undecided {undecided}"
    );
}

/// Two `IF`s share every source; only the one short of a negative arm is
/// repaired, and an untyped edge into an `IF` counts as its positive arm.
#[test]
fn only_the_if_short_of_a_role_is_repaired() {
    let creature = crate::parse_creature_json(
        r#"{
  "semanticVersion":"4.0.0","forwardOnly":true,"input":2,"output":1,
  "neurons":[
    {"type":"hidden","uuid":"h-a","bias":0.1,"squash":"TANH"},
    {"type":"hidden","uuid":"h-b","bias":0.2,"squash":"TANH"},
    {"type":"hidden","uuid":"if-whole","bias":0.0,"squash":"IF"},
    {"type":"hidden","uuid":"if-short","bias":0.0,"squash":"IF"},
    {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"weight":1.0,"fromUUID":"input-0","toUUID":"h-a"},
    {"weight":1.0,"fromUUID":"input-1","toUUID":"h-b"},
    {"weight":1.0,"fromUUID":"input-0","toUUID":"if-whole","type":"condition"},
    {"weight":2.0,"fromUUID":"h-a","toUUID":"if-whole"},
    {"weight":3.0,"fromUUID":"h-b","toUUID":"if-whole","type":"negative"},
    {"weight":1.0,"fromUUID":"input-0","toUUID":"if-short","type":"condition"},
    {"weight":4.0,"fromUUID":"h-a","toUUID":"if-short","type":"positive"},
    {"weight":1.0,"fromUUID":"if-whole","toUUID":"output-0"},
    {"weight":1.0,"fromUUID":"if-short","toUUID":"output-0"}
  ]
}"#,
    )
    .expect("fixture parses");

    let downgraded =
        cleanup_creature_with(&creature, options(IfRepair::Downgrade)).expect("cleanup succeeds");
    assert_eq!(
        downgraded.downgraded_if_neurons,
        vec!["if-short".to_string()]
    );

    let rewritten =
        cleanup_creature_with(&creature, options(IfRepair::Rewrite)).expect("cleanup succeeds");
    assert!(rewritten.downgraded_if_neurons.is_empty());
    assert!(rewritten.static_if_neurons.is_empty());
    assert_eq!(rewritten.restored_if_roles.len(), 1);
    assert_eq!(rewritten.restored_if_roles[0].to_uuid, "if-short");
    assert_eq!(rewritten.restored_if_roles[0].role, SynapseType::Negative);
}

/// A flatten that leaves an `IF` with no inward edge makes it a fixed source
/// at once: a later `IF` whose condition reads it is decided in the same
/// repair call, as the scan (which read the live creature) decided it.
///
/// `if-a` reads `c-one · -1 = -1`, so it always takes its negative branch,
/// which has no edge: it flattens to an `IDENTITY` with nothing reaching it,
/// emitting its bias `0.5`. `if-b` then reads `0.5 · 1 > 0` and always takes
/// its positive branch.
#[test]
fn an_if_flattened_to_nothing_decides_a_later_if_in_the_same_call() {
    let creature = crate::parse_creature_json(
        r#"{
  "semanticVersion":"4.0.0","forwardOnly":true,"input":1,"output":1,
  "neurons":[
    {"type":"constant","uuid":"c-one","bias":1.0},
    {"type":"hidden","uuid":"h","bias":0.1,"squash":"TANH"},
    {"type":"hidden","uuid":"if-a","bias":0.5,"squash":"IF"},
    {"type":"hidden","uuid":"if-b","bias":0.0,"squash":"IF"},
    {"type":"output","uuid":"output-0","bias":0.0,"squash":"IDENTITY"}
  ],
  "synapses":[
    {"weight":1.0,"fromUUID":"input-0","toUUID":"h"},
    {"weight":-1.0,"fromUUID":"c-one","toUUID":"if-a","type":"condition"},
    {"weight":2.0,"fromUUID":"input-0","toUUID":"if-a","type":"positive"},
    {"weight":1.0,"fromUUID":"if-a","toUUID":"if-b","type":"condition"},
    {"weight":3.0,"fromUUID":"input-0","toUUID":"if-b","type":"positive"},
    {"weight":4.0,"fromUUID":"h","toUUID":"if-b","type":"negative"},
    {"weight":1.0,"fromUUID":"if-b","toUUID":"output-0"}
  ]
}"#,
    )
    .expect("fixture parses");

    let expected = vec![
        StaticIfRewrite {
            uuid: "if-a".to_string(),
            branch: SynapseType::Negative,
        },
        StaticIfRewrite {
            uuid: "if-b".to_string(),
            branch: SynapseType::Positive,
        },
    ];
    for repair in [production_repair as Repair, reference_repair_if_neurons] {
        let mut engine = Engine::new(creature.clone(), options(IfRepair::Rewrite));
        assert!(repair(&mut engine).expect("the repair succeeds"));
        assert_eq!(engine.static_if_neurons, expected);
        // `if-a` kept no edge; `if-b` kept its positive arm as a plain edge.
        let into = |uuid: &str| {
            engine
                .creature
                .synapses
                .iter()
                .filter(|s| s.to_uuid == uuid)
                .map(|s| (s.from_uuid.as_str(), s.weight, s.synapse_type.as_deref()))
                .collect::<Vec<_>>()
        };
        assert_eq!(into("if-a"), vec![]);
        assert_eq!(into("if-b"), vec![("input-0", 3.0, None)]);
    }
}

/// The free flatten that compaction's constant-`IF` collapse and the corpus
/// flatten call (`flatten_static_if_with_tags`) now shares its edge rule with
/// the cleanup's deferred sweep; it still rewrites every neuron, to either
/// branch, with or without tags, exactly as the pre-change flatten did.
#[test]
fn the_free_flatten_rewrites_every_neuron_as_the_pre_change_flatten_did() {
    let mut dropped = 0usize;
    let mut tagged = 0usize;
    for seed in 0..CASES {
        let case = generate(seed);
        let uuids: Vec<String> = case
            .creature
            .neurons
            .iter()
            .map(|n| n.uuid.clone())
            .collect();
        for uuid in &uuids {
            for branch in [SynapseType::Positive, SynapseType::Negative] {
                let mut expected = case.creature.clone();
                let mut expected_tags = case.tags.clone();
                let expected_keys = reference_flatten_static_if_with_tags(
                    &mut expected,
                    uuid,
                    branch,
                    expected_tags.as_mut(),
                );
                let mut actual = case.creature.clone();
                let mut actual_tags = case.tags.clone();
                let actual_keys =
                    flatten_static_if_with_tags(&mut actual, uuid, branch, actual_tags.as_mut());
                assert_eq!(actual_keys, expected_keys, "seed {seed}: {uuid} {branch:?}");
                assert_eq!(actual, expected, "seed {seed}: {uuid} {branch:?}");
                assert_eq!(actual_tags, expected_tags, "seed {seed}: {uuid} {branch:?}");
                dropped += expected_keys.len();
                if expected_tags != case.tags {
                    tagged += 1;
                }
            }
        }
    }
    // 4,000 seeds drop tens of thousands of edges and move tags thousands of
    // times; the floors fail only if those shapes disappear.
    eprintln!("FREE FLATTEN dropped {dropped} tagged {tagged}");
    assert!(dropped >= 10_000, "{dropped}");
    assert!(tagged >= 1_000, "{tagged}");
}
