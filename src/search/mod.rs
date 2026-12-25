//! Index names, sparse identifiers and document sets.
//!
//! Use [`InvertedIndex`] to find documents matching multiple tags or tokens.
//! A [`PostingList`] exposes the sorted IDs for one term. [`StrataBitmap`]
//! can filter the results by availability or access rights.
//!
//! Use [`ArtMap`] for mutable names or [`LoudsDictionary`] for an immutable
//! vocabulary with ordered IDs. [`FrozenMapU64`] turns external integer IDs
//! into row numbers. [`HybridBitVec`] indexes a row mask and [`EliasFano`]
//! stores sorted IDs.
//!
//! ```
//! use mouklib::search::InvertedIndex;
//!
//! let tags = InvertedIndex::from_pairs(&[
//!     ("audio", 2), ("audio", 3), ("books", 1), ("books", 3),
//! ]);
//! assert_eq!(tags.intersection_len(b"audio", b"books"), 1);
//! assert_eq!(tags.search_all(&["audio", "books"]), [3]);
//! ```

pub use crate::art::ArtMap;
pub use crate::dictionary::LoudsDictionary;
pub use crate::elias_fano::EliasFano;
pub use crate::frozen::{BuildError as FrozenBuildError, FrozenMapU64, FrozenSetU64, MphfU64};
pub use crate::hybrid::HybridBitVec;
pub use crate::strata::{Layout, StrataBitmap};

mod inverted;
pub use inverted::{InvertedIndex, PostingList};
