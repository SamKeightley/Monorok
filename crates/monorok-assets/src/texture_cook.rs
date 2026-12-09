//! Packs PNG and JPEG BC7 mip payloads into `.mrk` `CompressedTextureBc` containers.
//!
//! Decode, mip generation, and block compression stay in `monorok-codecs`. This module only
//! applies [`crate::pack_mrk_container`].

use monorok_codecs::{encode_jpeg_to_bc7_mip_payload, encode_png_to_bc7_mip_payload};
use monorok_core::StableId;

use crate::{pack_mrk_container, AssetError, AssetKind};

/// Decodes a `.png`, compresses its mip chain to BC7, and wraps a `.mrk` container (`AST-003`).
///
/// # Errors
/// Returns [`AssetError`] if PNG decoding or mip/BC7 compression fails.
pub fn cook_png_to_mipmapped_bc7_mrk(
    stable_id: StableId,
    png_bytes: &[u8],
) -> Result<(Vec<u8>, u32), AssetError> {
    let (payload, mip_count) = encode_png_to_bc7_mip_payload(png_bytes)?;
    Ok((
        pack_mrk_container(AssetKind::CompressedTextureBc, stable_id, &payload),
        mip_count,
    ))
}

/// Decodes a baseline JPEG, compresses its mip chain to BC7, and wraps a `.mrk` container (`AST-003`).
///
/// # Errors
/// Returns [`AssetError`] if JPEG decoding or mip/BC7 compression fails.
pub fn cook_jpeg_to_mipmapped_bc7_mrk(
    stable_id: StableId,
    jpeg_bytes: &[u8],
) -> Result<(Vec<u8>, u32), AssetError> {
    let (payload, mip_count) = encode_jpeg_to_bc7_mip_payload(jpeg_bytes)?;
    Ok((
        pack_mrk_container(AssetKind::CompressedTextureBc, stable_id, &payload),
        mip_count,
    ))
}

#[cfg(test)]
mod tests {
    use monorok_codecs::cook_jpeg_to_mipmapped_bc7_mrk as codec_cook_jpeg;
    use monorok_codecs::cook_png_to_mipmapped_bc7_mrk as codec_cook_png;
    use monorok_core::StableId;

    use super::*;
    use crate::{map_mrk_slice, AssetKind};

    #[test]
    fn asset_container_matches_codec_compatibility_wrappers() {
        let rgba = [10u8, 20, 30, 255].repeat(16);
        let png = monorok_codecs::encode_rgba8_to_png(4, 4, &rgba).unwrap();
        let jpeg = monorok_codecs::encode_rgba8_to_jpeg(8, 8, &[40u8, 50, 60, 255].repeat(64), 90)
            .unwrap();

        let png_id = StableId::from_path("tex/stone.png");
        let jpeg_id = StableId::from_path("tex/brick.jpg");
        let from_assets_png = cook_png_to_mipmapped_bc7_mrk(png_id, &png).unwrap();
        let from_codecs_png = codec_cook_png(png_id, &png).unwrap();
        assert_eq!(from_assets_png, from_codecs_png);
        let png_view = map_mrk_slice(&from_assets_png.0, true).unwrap();
        assert_eq!(png_view.header.kind, AssetKind::CompressedTextureBc);
        assert_eq!(png_view.header.stable_id, png_id);
        assert_eq!(png_view.header.payload_offset, 64);

        let from_assets_jpeg = cook_jpeg_to_mipmapped_bc7_mrk(jpeg_id, &jpeg).unwrap();
        let from_codecs_jpeg = codec_cook_jpeg(jpeg_id, &jpeg).unwrap();
        assert_eq!(from_assets_jpeg, from_codecs_jpeg);
        let jpeg_view = map_mrk_slice(&from_assets_jpeg.0, true).unwrap();
        assert_eq!(jpeg_view.header.kind, AssetKind::CompressedTextureBc);
        assert_eq!(jpeg_view.header.stable_id, jpeg_id);
        assert_eq!(jpeg_view.header.payload_offset, 64);
    }
}
