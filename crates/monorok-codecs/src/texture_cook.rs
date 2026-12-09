//! BC7 mip payloads for PNG and JPEG, plus a compatibility `.mrk` wrapper.
//!
//! Image decoders stay in their own modules and do not write a container. The canonical packer
//! stays in `monorok-assets`. [`cook_png_to_mipmapped_bc7_mrk`] and
//! [`cook_jpeg_to_mipmapped_bc7_mrk`] keep the historical codecs entry points by writing the same
//! header bytes locally.

use monorok_core::{Fnv64Hasher, StableId};

use crate::jpeg_ogg::decode_jpeg_to_rgba8;
use crate::png_bc7::{
    compress_rgba8_to_bc7_mode6, decode_png_to_rgba8, generate_rgba8_mip_chain, DecodedRgba8Image,
};
use crate::AssetError;

/// `AssetKind::CompressedTextureBc`.
const COMPRESSED_TEXTURE_BC: u32 = 2;
const MRK_MAGIC: [u8; 4] = *b"MRK1";
const MRK_FORMAT_VERSION: u32 = 1;
const MRK_HEADER_LEN: usize = 64;
/// `BC7_UNORM` payload tag.
const BC7_FORMAT_TAG: u32 = 7;

fn bc7_mip_payload(
    width: u32,
    height: u32,
    mips: &[DecodedRgba8Image],
) -> Result<(Vec<u8>, u32), AssetError> {
    let mip_count = mips.len() as u32;
    let mut payload = Vec::new();
    payload.extend_from_slice(&width.to_le_bytes());
    payload.extend_from_slice(&height.to_le_bytes());
    payload.extend_from_slice(&mip_count.to_le_bytes());
    payload.extend_from_slice(&BC7_FORMAT_TAG.to_le_bytes());

    for mip in mips {
        let bc7 = compress_rgba8_to_bc7_mode6(mip.width, mip.height, &mip.rgba)?;
        payload.extend_from_slice(&(bc7.len() as u32).to_le_bytes());
        payload.extend_from_slice(&bc7);
    }
    Ok((payload, mip_count))
}

/// Decodes a `.png`, builds the RGBA8 mip chain, and compresses every level to BC7 Mode 6.
///
/// The returned bytes are the texture payload only. They are not an `.mrk` container.
///
/// # Errors
/// Returns [`AssetError`] if PNG decoding or mip/BC7 compression fails.
pub fn encode_png_to_bc7_mip_payload(png_bytes: &[u8]) -> Result<(Vec<u8>, u32), AssetError> {
    let img = decode_png_to_rgba8(png_bytes)?;
    let mips = generate_rgba8_mip_chain(img.width, img.height, &img.rgba)?;
    bc7_mip_payload(img.width, img.height, &mips)
}

/// Decodes a baseline JPEG, builds the RGBA8 mip chain, and compresses every level to BC7 Mode 6.
///
/// The returned bytes are the texture payload only. They are not an `.mrk` container.
///
/// # Errors
/// Returns [`AssetError`] if JPEG decoding or mip/BC7 compression fails.
pub fn encode_jpeg_to_bc7_mip_payload(jpeg_bytes: &[u8]) -> Result<(Vec<u8>, u32), AssetError> {
    let img = decode_jpeg_to_rgba8(jpeg_bytes)?;
    let mips = generate_rgba8_mip_chain(img.width, img.height, &img.rgba)?;
    bc7_mip_payload(img.width, img.height, &mips)
}

/// Writes a `.mrk` `CompressedTextureBc` blob with the same layout as the asset container packer.
fn pack_compressed_texture_bc(stable_id: StableId, payload: &[u8]) -> Vec<u8> {
    let mut hasher = Fnv64Hasher::new();
    hasher.write_bytes(payload);
    let checksum = hasher.finish();
    let payload_len = payload.len() as u64;

    let mut out = Vec::with_capacity(MRK_HEADER_LEN + payload.len());
    out.extend_from_slice(&MRK_MAGIC);
    out.extend_from_slice(&MRK_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&COMPRESSED_TEXTURE_BC.to_le_bytes());
    out.extend_from_slice(&(MRK_HEADER_LEN as u32).to_le_bytes());
    out.extend_from_slice(&stable_id.0.to_le_bytes());
    out.extend_from_slice(&payload_len.to_le_bytes());
    out.extend_from_slice(&checksum.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]);
    debug_assert_eq!(out.len(), MRK_HEADER_LEN);
    out.extend_from_slice(payload);
    out
}

/// Decodes a `.png` file, builds its full RGBA8 mipmap chain, compresses every mip level into
/// GPU `BC7` Mode 6 blocks, and packs the result into a `.mrk` `CompressedTextureBc` container (`AST-003`).
///
/// # Errors
/// Returns [`AssetError`] if PNG decoding or mip/BC7 compression fails.
pub fn cook_png_to_mipmapped_bc7_mrk(
    stable_id: StableId,
    png_bytes: &[u8],
) -> Result<(Vec<u8>, u32), AssetError> {
    let (payload, mip_count) = encode_png_to_bc7_mip_payload(png_bytes)?;
    Ok((pack_compressed_texture_bc(stable_id, &payload), mip_count))
}

/// Decodes a baseline `.jpg`/`.jpeg` texture, generates its RGBA8 mip chain, compresses every mip
/// into GPU `BC7` Mode 6 blocks, and packs a `.mrk` container (`AST-001`, `AST-003`).
///
/// # Errors
/// Returns [`AssetError`] if JPEG decoding or mip/BC7 compression fails.
pub fn cook_jpeg_to_mipmapped_bc7_mrk(
    stable_id: StableId,
    jpeg_bytes: &[u8],
) -> Result<(Vec<u8>, u32), AssetError> {
    let (payload, mip_count) = encode_jpeg_to_bc7_mip_payload(jpeg_bytes)?;
    Ok((pack_compressed_texture_bc(stable_id, &payload), mip_count))
}
