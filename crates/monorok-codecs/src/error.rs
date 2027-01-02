//! Decode and container error shared by codecs and the `.mrk` asset crate.
//!
//! `monorok-assets` re-exports this type so existing `monorok_assets::AssetError` callers keep
//! the same type identity.

use std::error::Error;
use std::fmt;

/// Format version named by [`AssetError::UnsupportedVersion`]. Matches the `.mrk` container.
const MRK_FORMAT_VERSION: u32 = 1;

/// Actionable asset loading or cooking error (`GEN-010`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssetError {
    TruncatedHeader {
        actual_bytes: usize,
    },
    InvalidMagic {
        found: [u8; 4],
    },
    UnsupportedVersion {
        found: u32,
    },
    UnknownAssetKind {
        raw: u32,
    },
    PayloadOutOfBounds {
        offset: u64,
        len: u64,
        file_len: usize,
    },
    ChecksumMismatch {
        expected: u64,
        actual: u64,
    },
    InvalidTriangleCount {
        index_count: usize,
    },
    VertexIndexOutOfBounds {
        index: u32,
        vertex_count: usize,
    },
    UnsupportedCodec {
        codec: &'static str,
        detail: &'static str,
    },
}

impl fmt::Display for AssetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader { actual_bytes } => write!(
                f,
                "corrupt .mrk asset: expected at least 64 header bytes, got {actual_bytes}; re-run cooker"
            ),
            Self::InvalidMagic { found } => write!(
                f,
                "invalid .mrk magic {found:?}: file is not a cooked Monorok runtime asset"
            ),
            Self::UnsupportedVersion { found } => write!(
                f,
                "unsupported .mrk format version {found} (expected {MRK_FORMAT_VERSION}); re-cook assets"
            ),
            Self::UnknownAssetKind { raw } => {
                write!(f, "unrecognized .mrk asset kind tag {raw}")
            }
            Self::PayloadOutOfBounds {
                offset,
                len,
                file_len,
            } => write!(
                f,
                ".mrk payload slice [{offset}..{}) exceeds container size {file_len}",
                offset.saturating_add(*len)
            ),
            Self::ChecksumMismatch { expected, actual } => write!(
                f,
                ".mrk payload FNV-64 checksum mismatch: expected 0x{expected:016X}, got 0x{actual:016X}"
            ),
            Self::InvalidTriangleCount { index_count } => write!(
                f,
                "triangle index buffer length ({index_count}) must be a multiple of 3"
            ),
            Self::VertexIndexOutOfBounds {
                index,
                vertex_count,
            } => write!(
                f,
                "triangle index {index} exceeds vertex count {vertex_count}"
            ),
            Self::UnsupportedCodec { codec, detail } => {
                write!(f, "unsupported {codec} codec feature: {detail}")
            }
        }
    }
}

impl Error for AssetError {}
