//! Bit-exact numeric parity between the wasm32 and wasm64 bundles.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;
use wasmtime::{Result, bail};

use crate::host::{Bundle, first};

/// Named observations from one bundle, as bit patterns.
pub type Observations = BTreeMap<String, Vec<String>>;

/// One synapse of the parity network.
#[derive(Debug, Clone)]
pub struct Synapse {
    /// Source neuron index.
    pub from: u16,
    /// Weight.
    pub weight: f64,
}

/// One non-input neuron of the parity network.
#[derive(Debug, Clone)]
pub struct Neuron {
    /// Bias.
    pub bias: f64,
    /// Squash code.
    pub squash: u8,
    /// Inward synapses.
    pub synapses: Vec<Synapse>,
}

/// One record of the packed batch.
#[derive(Debug, Clone)]
pub struct Record {
    /// Observations.
    pub input: Vec<f32>,
    /// Targets.
    pub targets: Vec<f32>,
}

/// The committed parity fixture.
#[derive(Debug, Clone)]
pub struct Fixture {
    /// Input count.
    pub num_inputs: u32,
    /// Output count.
    pub num_outputs: u32,
    /// Non-input neurons.
    pub neurons: Vec<Neuron>,
    /// Records.
    pub records: Vec<Record>,
    /// Loss exports compared.
    pub loss_entry_points: Vec<String>,
    /// Squash codes swept.
    pub squash_types: Vec<u8>,
    /// Values swept.
    pub sweep_values: Vec<f64>,
}

fn list<'a>(value: &'a Value, key: &str) -> std::result::Result<&'a [Value], String> {
    value[key]
        .as_array()
        .filter(|a| !a.is_empty())
        .map(Vec::as_slice)
        .ok_or_else(|| format!("\"{key}\" must be a non-empty list"))
}

fn number(value: &Value, what: &str) -> std::result::Result<f64, String> {
    value
        .as_f64()
        .ok_or_else(|| format!("{what} must be a number"))
}

fn integer<T: TryFrom<u64>>(value: &Value, what: &str) -> std::result::Result<T, String> {
    value
        .as_u64()
        .and_then(|n| T::try_from(n).ok())
        .ok_or_else(|| format!("{what} is not an integer in range"))
}

fn floats(value: &Value, key: &str, len: u32) -> std::result::Result<Vec<f32>, String> {
    let values = list(value, key)?;
    if values.len() != len as usize {
        return Err(format!("\"{key}\" has {} values, not {len}", values.len()));
    }
    values
        .iter()
        .map(|v| number(v, key).map(|n| n as f32))
        .collect()
}

impl Fixture {
    /// Parse the fixture, refusing one that would compare nothing.
    pub fn parse(text: &str, path: &str) -> std::result::Result<Self, String> {
        Self::read(text).map_err(|e| format!("{path}: {e}"))
    }

    fn read(text: &str) -> std::result::Result<Self, String> {
        let json: Value = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let num_inputs: u32 = integer(&json["numInputs"], "numInputs")?;
        let num_outputs: u32 = integer(&json["numOutputs"], "numOutputs")?;
        if num_inputs == 0 || num_outputs == 0 {
            return Err("numInputs and numOutputs must be at least 1".to_owned());
        }
        let neurons = list(&json, "neurons")?
            .iter()
            .map(|n| {
                let synapses = n["synapses"]
                    .as_array()
                    .ok_or("a neuron has no synapses list")?
                    .iter()
                    .map(|s| {
                        Ok(Synapse {
                            from: integer(&s["from"], "from")?,
                            weight: number(&s["weight"], "weight")?,
                        })
                    })
                    .collect::<std::result::Result<_, String>>()?;
                Ok(Neuron {
                    bias: number(&n["bias"], "bias")?,
                    squash: integer(&n["squash"], "squash")?,
                    synapses,
                })
            })
            .collect::<std::result::Result<_, String>>()?;
        let records = list(&json, "records")?
            .iter()
            .map(|r| {
                Ok(Record {
                    input: floats(r, "input", num_inputs)?,
                    targets: floats(r, "targets", num_outputs)?,
                })
            })
            .collect::<std::result::Result<_, String>>()?;
        let sweep = &json["squashSweep"];
        Ok(Self {
            num_inputs,
            num_outputs,
            neurons,
            records,
            loss_entry_points: list(&json, "lossEntryPoints")?
                .iter()
                .map(|v| v.as_str().map(str::to_owned))
                .collect::<Option<_>>()
                .ok_or("\"lossEntryPoints\" must hold names")?,
            squash_types: list(sweep, "squashTypes")?
                .iter()
                .map(|v| integer(v, "squashTypes"))
                .collect::<std::result::Result<_, _>>()?,
            sweep_values: list(sweep, "values")?
                .iter()
                .map(|v| number(v, "values"))
                .collect::<std::result::Result<_, _>>()?,
        })
    }

    /// The `CompiledNetwork::new` wire format: `u32` neurons, `u32` inputs, then
    /// per neuron `f64 bias, u8 squash, u8 is_constant, u16 synapses` and per
    /// synapse `u16 from, u8 type, u8 padding, f64 weight`.
    pub fn network_bytes(&self) -> Result<Vec<u8>> {
        let total = self.num_inputs as usize + self.neurons.len();
        let mut out = Vec::new();
        out.extend(u32::try_from(total)?.to_le_bytes());
        out.extend(self.num_inputs.to_le_bytes());
        for neuron in &self.neurons {
            out.extend(neuron.bias.to_le_bytes());
            out.extend([neuron.squash, 0]);
            out.extend(u16::try_from(neuron.synapses.len())?.to_le_bytes());
            for synapse in &neuron.synapses {
                out.extend(synapse.from.to_le_bytes());
                out.extend([0, 0]);
                out.extend(synapse.weight.to_le_bytes());
            }
        }
        Ok(out)
    }
}

fn le_f32(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn scalar_bits(value: f64) -> String {
    format!("{:016x}", value.to_bits())
}

fn activation(
    bundle: &mut Bundle,
    export: &str,
    network: f64,
    input: &[f32],
    outputs: u32,
) -> Result<Vec<String>> {
    let ptr = bundle.alloc(&le_f32(input), 4)?;
    let out = bundle.call_numbers(
        export,
        &[network, ptr, input.len() as f64, f64::from(outputs)],
    )?;
    let [ptr, len] = out.as_slice() else {
        bail!("{export} answered {} values, not an array", out.len());
    };
    let bytes = bundle.take(*ptr, *len as usize * 4, 4)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| format!("{:08x}", u32::from_le_bytes(*c)))
        .collect())
}

/// Take every observation of one bundle.
pub fn observe(bundle: &mut Bundle, fixture: &Fixture) -> Result<Observations> {
    let mut out = Observations::new();

    let bytes = fixture.network_bytes()?;
    let ptr = bundle.alloc(&bytes, 1)?;
    let built = bundle.call_numbers("compilednetwork_new", &[ptr, bytes.len() as f64])?;
    let [network, error, is_error] = built.as_slice() else {
        bail!("compilednetwork_new answered {} values", built.len());
    };
    if *is_error != 0.0 {
        let thrown = bundle.take_thrown(*error)?;
        bail!("compilednetwork_new refused the fixture: {thrown:?}");
    }
    let network = *network;

    let mut shape = Vec::new();
    for part in ["num_neurons", "num_inputs", "num_synapses"] {
        let name = format!("compilednetwork_{part}");
        let value = bundle.call_numbers(&name, &[network])?;
        shape.push(first(&value, &name)?.to_string());
    }
    out.insert("shape".to_owned(), shape);

    for (r, record) in fixture.records.iter().enumerate() {
        for kind in ["activate", "activate_view", "activate_and_trace"] {
            let values = activation(
                bundle,
                &format!("compilednetwork_{kind}"),
                network,
                &record.input,
                fixture.num_outputs,
            )?;
            out.insert(format!("{kind}[{r}]"), values);
        }
    }

    let packed: Vec<f32> = fixture
        .records
        .iter()
        .flat_map(|r| r.input.iter().chain(&r.targets).copied())
        .collect();
    for name in &fixture.loss_entry_points {
        let ptr = bundle.alloc(&le_f32(&packed), 4)?;
        let sum = bundle.call_numbers(
            name,
            &[
                network,
                ptr,
                packed.len() as f64,
                f64::from(fixture.num_inputs),
                f64::from(fixture.num_outputs),
                1.0,
            ],
        )?;
        out.insert(name.clone(), vec![scalar_bits(first(&sum, name)?)]);
    }

    let mut sweep = Vec::new();
    for squash in &fixture.squash_types {
        for x in &fixture.sweep_values {
            for name in ["squash", "derivative"] {
                let value = bundle.call_numbers(name, &[f64::from(*squash), *x])?;
                sweep.push(scalar_bits(first(&value, name)?));
            }
        }
    }
    out.insert("squash_derivative_sweep".to_owned(), sweep);

    Ok(out)
}

/// Every place the two bundles disagree; empty means bit-for-bit agreement.
pub fn compare(left: &Observations, right: &Observations) -> Vec<String> {
    let mut failures = Vec::new();
    let keys: BTreeSet<&String> = left.keys().chain(right.keys()).collect();
    for key in keys {
        match (left.get(key), right.get(key)) {
            (Some(a), Some(b)) if a.len() != b.len() => {
                failures.push(format!("{key}: length {} vs {}", a.len(), b.len()));
            }
            (Some(a), Some(b)) => {
                for (i, (a, b)) in a.iter().zip(b).enumerate() {
                    if a != b {
                        failures.push(format!("{key}[{i}]: 0x{a} vs 0x{b}"));
                    }
                }
            }
            _ => failures.push(format!("{key}: observed on only one arch")),
        }
    }
    failures
}
