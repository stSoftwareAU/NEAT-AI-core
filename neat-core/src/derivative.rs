//! Derivative functions for neural network activation functions.
//!
//! The slope maths lives in the dependency-free `neat-compact-f32` crate beside
//! the squashes, so other consumers can share it without pulling in `neat-core`;
//! this module re-exports it, keeping every existing path stable.

pub use neat_compact_f32::derivative::*;
