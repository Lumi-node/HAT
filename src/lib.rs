//! # arms-hat: Hierarchical Attention Tree
//!
//! A vector index for chat and agent memory. The caller groups embeddings into
//! sessions, documents and chunks;
//! [`HatIndex`](adapters::index::HatIndex) keeps the mean of the embeddings
//! under every session and document, and answers a query by scoring every
//! session, then the documents of the best few sessions, then the chunks of the
//! best few documents. It stores vectors and ids only.
//!
//! Research prototype: recall and build time have been measured only on
//! synthetic data built in the same tree shape that the index is given. The
//! [README](https://github.com/Lumi-node/HAT#results) lists the results and
//! their conditions.
//!
//! ```
//! use arms_hat::adapters::index::{HatConfig, HatIndex};
//! use arms_hat::{Id, Near, Point};
//!
//! let mut index = HatIndex::cosine(3).with_config(HatConfig::default().with_beam_width(5));
//!
//! index.new_session(); // a new conversation
//! index.new_document(); // a new topic inside it
//! let first = Id::now();
//! index.add(first, &Point::new(vec![1.0, 0.0, 0.0])).unwrap();
//! index.add(Id::now(), &Point::new(vec![0.9, 0.1, 0.0])).unwrap();
//!
//! index.new_document();
//! index.add(Id::now(), &Point::new(vec![0.0, 1.0, 0.0])).unwrap();
//!
//! let results = index.near(&Point::new(vec![1.0, 0.05, 0.0]), 2).unwrap();
//! assert_eq!(results.len(), 2);
//! assert_eq!(results[0].id, first);
//! ```
//!
//! ## Layout
//!
//! - [`core`]: points, ids, similarity and mean functions
//! - [`ports`]: the `Place`, `Near` and `Latency` traits
//! - [`adapters`]: `HatIndex` and the exact `FlatIndex`, in-memory storage, a
//!   serialization format for stored messages, and the PyO3 bindings (feature
//!   `python`)
//! - [`engine`]: `Arms`, which pairs a storage adapter with an index
//!   (`MemoryStorage` and `FlatIndex` by default)

// ============================================================================
// MODULES
// ============================================================================

/// Core domain - pure math, no I/O
/// Contains: Point, Id, Blob, Proximity trait, Merge trait
pub mod core;

/// Port definitions - trait contracts for adapters
/// Contains: Place trait, Near trait, Latency trait
pub mod ports;

/// Adapter implementations - swappable components
/// Contains: storage, index, python submodules
pub mod adapters;

/// Engine - orchestration layer
/// Contains: Arms main struct
pub mod engine;

// ============================================================================
// PYTHON BINDINGS (when enabled)
// ============================================================================

#[cfg(feature = "python")]
pub use adapters::python::*;

// ============================================================================
// RE-EXPORTS (public API)
// ============================================================================

// Core types
pub use crate::core::{Point, Id, Blob, PlacedPoint};
pub use crate::core::proximity::{Proximity, Cosine, Euclidean, DotProduct};
pub use crate::core::merge::{Merge, Mean, WeightedMean, MaxPool};
pub use crate::core::config::ArmsConfig;

// Port traits
pub use crate::ports::{Place, Near, Latency};

// Engine
pub use crate::engine::Arms;

// Compile and run the Rust example in README.md as a doctest.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

// ============================================================================
// CRATE-LEVEL DOCUMENTATION
// ============================================================================

/// The five primitives of ARMS:
///
/// 1. **Point**: `Vec<f32>` - Any dimensionality
/// 2. **Proximity**: `fn(a, b) -> f32` - How related?
/// 3. **Merge**: `fn(points) -> point` - Compose together
/// 4. **Place**: `fn(point, data) -> id` - Exist in space
/// 5. **Near**: `fn(point, k) -> ids` - What's related?
///
/// Everything else is configuration or adapters.
#[doc(hidden)]
pub const _PRIMITIVES: () = ();
