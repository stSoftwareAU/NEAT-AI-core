//! Incumbent creature loading, checksum and equivalence (Issue #999).
//!
//! NEAT-AI-Forests, NEAT-AI-Ockham and NEAT-AI-Rebase each carried a copy of
//! this code: read the supplied creature once, checksum the exact bytes, round
//! trip it through core, and copy it byte-for-byte into a run workspace. This
//! module is the one copy. Each consumer keeps its own policy on top of it
//! (Ockham's forward-only and frozen guards, Forests' trailing-output rule) and
//! writes its own `incumbent.meta.json`, since those fields differ per
//! repository. Nothing here ever writes to the source path.
//!
//! File IO, so native only.

use std::fmt;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

use crate::{
    CreatureExport, compile_creature, creature_to_json, parse_creature_json,
    validate_no_duplicate_synapses,
};

/// SHA-256 digest of `bytes` as lower-case hex.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    // sha2 0.11 no longer implements `LowerHex` on the digest output.
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Errors establishing an incumbent.
#[derive(Debug)]
pub enum IncumbentError {
    /// Filesystem failure at the given path.
    Io(PathBuf, std::io::Error),
    /// Core rejected the creature.
    Creature(String),
    /// Serialise-then-parse did not reproduce the creature.
    RoundTrip(String),
    /// Checksum of the workspace copy differs from the source.
    CopyDrift {
        /// Expected (source) checksum.
        expected: String,
        /// Observed checksum of the copy.
        observed: String,
    },
}

impl fmt::Display for IncumbentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(p, e) => write!(f, "{}: {e}", p.display()),
            Self::Creature(m) => write!(f, "creature rejected by NEAT-AI-core: {m}"),
            Self::RoundTrip(m) => {
                write!(f, "creature does not round-trip through NEAT-AI-core: {m}")
            }
            Self::CopyDrift { expected, observed } => {
                write!(f, "workspace copy checksum {observed} != source {expected}")
            }
        }
    }
}

impl std::error::Error for IncumbentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(_, e) => Some(e),
            _ => None,
        }
    }
}

/// The immutable starting creature.
#[derive(Debug, Clone)]
pub struct Incumbent {
    /// Where it was read from (never written).
    pub source_path: PathBuf,
    /// Exact source bytes.
    pub text: String,
    /// SHA-256 of `text`.
    pub checksum: String,
    /// Parsed creature.
    pub creature: CreatureExport,
}

/// Validate a parsed creature: it compiles, carries no duplicate synapses and
/// round-trips through core's JSON.
///
/// Consumer-specific policy (forward-only, frozen marks, output placement) is
/// the caller's to apply afterwards.
///
/// # Errors
///
/// [`IncumbentError::Creature`] when core refuses to compile it or it repeats a
/// `(from, to)` synapse; [`IncumbentError::RoundTrip`] when serialising and
/// re-parsing does not reproduce it (see [`creatures_equivalent`]).
pub fn validate_creature(creature: &CreatureExport) -> Result<(), IncumbentError> {
    compile_creature(creature).map_err(|e| IncumbentError::Creature(e.to_string()))?;
    // NEAT-AI's TypeScript loader silently drops repeated (from, to) synapses,
    // so a creature carrying them means two different creatures to the two
    // judges. Refuse rather than optimise something the fleet cannot score.
    validate_no_duplicate_synapses(creature)
        .map_err(|e| IncumbentError::Creature(e.to_string()))?;
    let json = creature_to_json(creature).map_err(|e| IncumbentError::RoundTrip(e.to_string()))?;
    let again = parse_creature_json(&json).map_err(|e| IncumbentError::RoundTrip(e.to_string()))?;
    creatures_equivalent(creature, &again).map_err(IncumbentError::RoundTrip)
}

fn close(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
}

/// Structural equality with a 1e-12 relative tolerance on weights and biases,
/// and the `frozen` mark compared exactly on every neuron and synapse.
///
/// # Errors
///
/// A message naming the first difference found.
pub fn creatures_equivalent(a: &CreatureExport, b: &CreatureExport) -> Result<(), String> {
    if a.input != b.input
        || a.output != b.output
        || a.forward_only != b.forward_only
        || a.semantic_version != b.semantic_version
    {
        return Err("header differs".into());
    }
    if a.neurons.len() != b.neurons.len() || a.synapses.len() != b.synapses.len() {
        return Err("neuron/synapse counts differ".into());
    }
    for (x, y) in a.neurons.iter().zip(&b.neurons) {
        if x.uuid != y.uuid
            || x.neuron_type != y.neuron_type
            || x.squash != y.squash
            || !close(x.bias, y.bias)
            || x.frozen != y.frozen
        {
            return Err(format!("neuron `{}` differs", x.uuid));
        }
    }
    for (x, y) in a.synapses.iter().zip(&b.synapses) {
        if x.from_uuid != y.from_uuid
            || x.to_uuid != y.to_uuid
            || x.synapse_type != y.synapse_type
            || !close(x.weight, y.weight)
            || x.frozen != y.frozen
        {
            return Err(format!("synapse `{}`→`{}` differs", x.from_uuid, x.to_uuid));
        }
    }
    Ok(())
}

/// Load and validate the incumbent at `path` without modifying it.
///
/// The checksum is of the exact bytes read.
///
/// # Errors
///
/// [`IncumbentError::Io`] when unreadable, [`IncumbentError::Creature`] when
/// not a creature core accepts, otherwise whatever [`validate_creature`] says.
pub fn load_incumbent(path: &Path) -> Result<Incumbent, IncumbentError> {
    let text =
        std::fs::read_to_string(path).map_err(|e| IncumbentError::Io(path.to_path_buf(), e))?;
    let creature =
        parse_creature_json(&text).map_err(|e| IncumbentError::Creature(e.to_string()))?;
    validate_creature(&creature)?;
    Ok(Incumbent {
        source_path: path.to_path_buf(),
        checksum: sha256_hex(text.as_bytes()),
        text,
        creature,
    })
}

impl Incumbent {
    /// Build an incumbent from an in-memory creature (for example after an
    /// accepted candidate); `label` stands in for the source path.
    ///
    /// # Errors
    ///
    /// As [`validate_creature`], plus [`IncumbentError::Creature`] if it cannot
    /// be serialised.
    pub fn from_creature(creature: CreatureExport, label: &str) -> Result<Self, IncumbentError> {
        validate_creature(&creature)?;
        let text =
            creature_to_json(&creature).map_err(|e| IncumbentError::Creature(e.to_string()))?;
        Ok(Self {
            source_path: PathBuf::from(label),
            checksum: sha256_hex(text.as_bytes()),
            text,
            creature,
        })
    }

    /// First 12 characters of the checksum, for file names and logs.
    pub fn short_checksum(&self) -> &str {
        &self.checksum[..12]
    }

    /// Copy the incumbent byte-for-byte to `workspace/incumbent.json` (creating
    /// `workspace`), re-read it and verify its checksum. Returns the copy's path.
    ///
    /// The caller writes any metadata file beside it.
    ///
    /// # Errors
    ///
    /// [`IncumbentError::Io`] on a filesystem failure, [`IncumbentError::CopyDrift`]
    /// when the copy's checksum differs from the source's.
    pub fn write_copy(&self, workspace: &Path) -> Result<PathBuf, IncumbentError> {
        std::fs::create_dir_all(workspace)
            .map_err(|e| IncumbentError::Io(workspace.to_path_buf(), e))?;
        let copy = workspace.join("incumbent.json");
        std::fs::write(&copy, &self.text).map_err(|e| IncumbentError::Io(copy.clone(), e))?;
        let observed =
            sha256_hex(&std::fs::read(&copy).map_err(|e| IncumbentError::Io(copy.clone(), e))?);
        if observed != self.checksum {
            return Err(IncumbentError::CopyDrift {
                expected: self.checksum.clone(),
                observed,
            });
        }
        Ok(copy)
    }
}

/// Current unix time in seconds (0 if the clock is before the epoch).
pub fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}
