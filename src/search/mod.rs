//! Index names, sparse identifiers and document sets.
//!
//! Use [`ArtMap`] for mutable names or [`LoudsDictionary`] for an immutable
//! vocabulary with ordered IDs. [`FrozenMapU64`] turns external integer IDs
//! into row numbers. [`StrataBitmap`] intersects sets of matching rows.
//! [`HybridBitVec`] indexes a row mask and [`EliasFano`] stores sorted IDs.
//!
//! ```
//! use mouklib::search::{LoudsDictionary, StrataBitmap};
//!
//! let tags = LoudsDictionary::from_keys(&["audio", "books"]);
//! let sets = [StrataBitmap::from_sorted(&[2, 3]), StrataBitmap::from_sorted(&[1, 3])];
//! let audio = &sets[tags.get(b"audio").unwrap() as usize];
//! let books = &sets[tags.get(b"books").unwrap() as usize];
//! assert_eq!(audio.intersection_len(books), 1);
//! ```

pub use crate::art::ArtMap;
pub use crate::dictionary::LoudsDictionary;
pub use crate::elias_fano::EliasFano;
pub use crate::frozen::{BuildError as FrozenBuildError, FrozenMapU64, FrozenSetU64, MphfU64};
pub use crate::hybrid::HybridBitVec;
pub use crate::strata::{Layout, StrataBitmap};
