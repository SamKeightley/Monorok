#![forbid(unsafe_code)]
//! `monorok-codecs`: Clean-room zero-dependency source asset codecs (`PNG`, `JPEG`, `WAV`,
//! `OggS` IMA-ADPCM, Radiance `.hdr` `RGBE`, glTF 2.0 `.glb` meshes/scenes/skins/animations),
//! procedural `RGBA8` image synthesis (`ProceduralImage`), and GPU `BC1`/`BC6H`/`BC7` block
//! compressors (`AST-001`, `AST-003`).

mod error;
mod meshlet;
mod texture_cook;

pub mod gltf_mesh;
pub mod gltf_scene_anim;
pub mod hdr_bc6h;
pub mod image_gen;
pub mod jpeg_ogg;
pub mod png_bc7;
pub mod video;
pub mod wav_bc1;

pub use error::AssetError;
pub use gltf_mesh::{encode_glb_mesh, extract_glb_mesh, ExtractedGlbMesh};
pub use gltf_scene_anim::{
    encode_glb_skinned_scene, extract_glb_scene, ExtractedGlbScene, GlbAnimChannel, GlbAnimPath,
    GlbAnimation, GlbNode, GlbPbrMaterial, GlbSkin,
};
pub use hdr_bc6h::{
    compress_hdr_to_bc6h_uf16, decode_radiance_hdr, encode_radiance_hdr, f32_to_uf16_bits,
    uf16_bits_to_f32,
};
pub use image_gen::ProceduralImage;
pub use jpeg_ogg::{
    decode_jpeg_to_rgba8, decode_ogg_audio, encode_ogg_adpcm, encode_rgba8_to_jpeg, ogg_crc32,
};
pub use meshlet::{pack_meshlet_set_binary, unpack_meshlet_set_binary, MeshletCluster};
pub use png_bc7::{
    compress_rgba8_to_bc7_mode6, decode_bc7_mode6_block, decode_png_to_rgba8, encode_rgba8_to_png,
    generate_rgba8_mip_chain, DecodedRgba8Image,
};
pub use texture_cook::{
    cook_jpeg_to_mipmapped_bc7_mrk, cook_png_to_mipmapped_bc7_mrk, encode_jpeg_to_bc7_mip_payload,
    encode_png_to_bc7_mip_payload,
};
pub use video::{encode_mrkvid, MrkVideoHeader, VideoStreamDecoder, MRKVID_MAGIC, MRKVID_VERSION};
pub use wav_bc1::{
    compress_rgba8_to_bc1, decode_wav_any, decode_wav_pcm16, downmix_and_resample_mono,
    encode_wav_pcm16, parse_glb_chunks, DecodedWav, GlbChunks,
};

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_core::{Fnv64Hasher, StableId};
    use monorok_math::{Vec2, Vec3, Vec4};

    fn assert_cooked_bc7_mrk(mrk: &[u8], stable_id: StableId) {
        assert!(mrk.len() >= 64);
        assert_eq!(&mrk[..4], b"MRK1");
        assert_eq!(u32::from_le_bytes([mrk[4], mrk[5], mrk[6], mrk[7]]), 1);
        // `AssetKind::CompressedTextureBc`.
        assert_eq!(u32::from_le_bytes([mrk[8], mrk[9], mrk[10], mrk[11]]), 2);
        assert_eq!(u32::from_le_bytes([mrk[12], mrk[13], mrk[14], mrk[15]]), 64);
        let mut id = [0u8; 16];
        id.copy_from_slice(&mrk[16..32]);
        assert_eq!(u128::from_le_bytes(id), stable_id.0);
        let mut len_bytes = [0u8; 8];
        len_bytes.copy_from_slice(&mrk[32..40]);
        let payload_len = u64::from_le_bytes(len_bytes) as usize;
        assert_eq!(payload_len, mrk.len() - 64);
        let mut hash_bytes = [0u8; 8];
        hash_bytes.copy_from_slice(&mrk[40..48]);
        let mut hasher = Fnv64Hasher::new();
        hasher.write_bytes(&mrk[64..]);
        assert_eq!(hasher.finish(), u64::from_le_bytes(hash_bytes));
    }

    #[test]
    fn wav_pcm16_glb_and_bc1_codecs_roundtrip_cleanly() {
        let pcm_in = [0.0f32, 0.5, -0.5, 0.95];
        let wav = encode_wav_pcm16(48_000, 2, &pcm_in);
        let decoded = decode_wav_pcm16(&wav).unwrap();
        assert_eq!(decoded.sample_rate_hz, 48_000);
        assert_eq!(decoded.channels, 2);
        assert!((decoded.samples[1] - 0.5).abs() < 1e-3);

        let rgba = [255u8; 4 * 4 * 4];
        let bc1 = compress_rgba8_to_bc1(4, 4, &rgba).unwrap();
        assert_eq!(bc1.len(), 8);

        let json_bytes = br#"{"asset":{"version":"2.0"}} "#;
        let mut glb = Vec::new();
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&(20 + json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
        glb.extend_from_slice(json_bytes);
        let chunks = parse_glb_chunks(&glb).unwrap();
        assert_eq!(chunks.json, json_bytes);
    }

    #[test]
    fn full_glb_mesh_extractor_png_deflate_mipmaps_and_bc7_mode6_roundtrip() {
        let src_mesh = ExtractedGlbMesh {
            positions: vec![
                Vec3::new(-1.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(1.0, 2.0, 0.0),
                Vec3::new(-1.0, 2.0, 0.0),
            ],
            normals: vec![Vec3::Z; 4],
            uvs: vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(1.0, 0.0),
                Vec2::new(1.0, 1.0),
                Vec2::new(0.0, 1.0),
            ],
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
            indices: vec![0, 1, 2, 0, 2, 3],
        };
        let glb_blob = encode_glb_mesh(&src_mesh);
        let decoded_mesh = extract_glb_mesh(&glb_blob).unwrap();
        assert_eq!(decoded_mesh.positions, src_mesh.positions);
        assert_eq!(decoded_mesh.normals, src_mesh.normals);
        assert_eq!(decoded_mesh.uvs, src_mesh.uvs);
        assert_eq!(decoded_mesh.indices, src_mesh.indices);

        let clusters = vec![MeshletCluster {
            unique_vertices: (0..decoded_mesh.positions.len() as u32).collect(),
            local_triangles: decoded_mesh.indices.iter().map(|i| *i as u8).collect(),
            bound_center: Vec3::new(0.0, 1.0, 0.0),
            bound_radius: 2.0,
            cone_axis: Vec3::Z,
            cone_cutoff_cos: 1.0,
        }];
        let packed_clusters = pack_meshlet_set_binary(&clusters);
        let unpacked_clusters = unpack_meshlet_set_binary(&packed_clusters).unwrap();
        assert_eq!(clusters, unpacked_clusters);

        let mut gradient = Vec::with_capacity(8 * 8 * 4);
        for y in 0..8u8 {
            for x in 0..8u8 {
                gradient.extend_from_slice(&[x * 30, y * 30, 180, 255]);
            }
        }
        let png = encode_rgba8_to_png(8, 8, &gradient).unwrap();
        let decoded_png = decode_png_to_rgba8(&png).unwrap();
        assert_eq!(decoded_png.width, 8);
        assert_eq!(decoded_png.height, 8);
        assert_eq!(decoded_png.rgba, gradient);

        let mips = generate_rgba8_mip_chain(8, 8, &decoded_png.rgba).unwrap();
        assert_eq!(mips.len(), 4);
        assert_eq!((mips[3].width, mips[3].height), (1, 1));

        let mut block_rgba = [0u8; 4 * 4 * 4];
        for (i, px) in block_rgba.chunks_exact_mut(4).enumerate() {
            let v = (i as u8) * 16;
            px.copy_from_slice(&[v, v, v, 255]);
        }
        let bc7 = compress_rgba8_to_bc7_mode6(4, 4, &block_rgba).unwrap();
        assert_eq!(bc7.len(), 16);
        let mut block16 = [0u8; 16];
        block16.copy_from_slice(&bc7);
        let recon = decode_bc7_mode6_block(&block16);
        for (i, texel) in recon.iter().enumerate() {
            let expected = (i as i32) * 16;
            assert!((i32::from(texel[0]) - expected).abs() <= 4);
            assert!(texel[3] >= 250);
        }

        let tex_id = StableId::from_path("tex/stone.png");
        let (mrk_tex, mip_count) = cook_png_to_mipmapped_bc7_mrk(tex_id, &png).unwrap();
        assert_eq!(mip_count, 4);
        assert_cooked_bc7_mrk(&mrk_tex, tex_id);

        let hdr_px = vec![Vec3::new(12.5, 4.0, 0.75); 16];
        let rgbe = encode_radiance_hdr(4, 4, &hdr_px);
        let (hw, hh, decoded_hdr) = decode_radiance_hdr(&rgbe).unwrap();
        assert_eq!((hw, hh), (4, 4));
        assert!((decoded_hdr[0].x - 12.5).abs() < 0.25);
        let bc6h = compress_hdr_to_bc6h_uf16(4, 4, &decoded_hdr);
        assert_eq!(bc6h.len(), 16);
        assert!((uf16_bits_to_f32(f32_to_uf16_bits(12.5)) - 12.5).abs() < 0.02);
    }

    #[test]
    fn gltf_scene_skin_anim_jpeg_idct_and_ogg_adpcm_crc32_roundtrip() {
        let mesh = ExtractedGlbMesh {
            positions: vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            normals: vec![Vec3::Z; 3],
            uvs: vec![Vec2::ZERO; 3],
            joint_indices: Vec::new(),
            joint_weights: Vec::new(),
            indices: vec![0, 1, 2],
        };
        let mat = GlbPbrMaterial {
            name: "ObsidianGold".to_string(),
            base_color_factor: Vec4::new(0.95, 0.78, 0.22, 1.0),
            metallic_factor: 0.9,
            roughness_factor: 0.25,
            emissive_factor: Vec3::ZERO,
        };
        let glb = encode_glb_skinned_scene(&mesh, &mat);
        let scene = extract_glb_scene(&glb).unwrap();
        assert_eq!(scene.nodes.len(), 3);
        assert_eq!(scene.materials[0].name, "ObsidianGold");
        assert!((scene.materials[0].metallic_factor - 0.9).abs() < 1e-4);
        assert_eq!(scene.skins[0].joints, vec![1, 2]);
        assert!((scene.skins[0].inverse_bind_matrices[1].cols[3][1] + 1.0).abs() < 1e-4);
        assert_eq!(scene.animations[0].name, "Walk");
        assert!((scene.animations[0].channels[0].translations[1].x - 1.5).abs() < 1e-4);

        let mut img = vec![0u8; 8 * 8 * 4];
        for px in img.chunks_exact_mut(4) {
            px.copy_from_slice(&[200, 120, 60, 255]);
        }
        let jpg = encode_rgba8_to_jpeg(8, 8, &img, 92).unwrap();
        let dec_jpg = decode_jpeg_to_rgba8(&jpg).unwrap();
        assert_eq!((dec_jpg.width, dec_jpg.height), (8, 8));
        assert!((i32::from(dec_jpg.rgba[0]) - 200).abs() <= 4);
        assert!((i32::from(dec_jpg.rgba[1]) - 120).abs() <= 4);
        assert!((i32::from(dec_jpg.rgba[2]) - 60).abs() <= 4);
        let jpg_id = StableId::from_path("tex/brick.jpg");
        let (mrk_jpg, mips) = cook_jpeg_to_mipmapped_bc7_mrk(jpg_id, &jpg).unwrap();
        assert_eq!(mips, 4);
        assert_cooked_bc7_mrk(&mrk_jpg, jpg_id);

        let sine: Vec<f32> = (0..512).map(|i| ((i as f32) * 0.08).sin() * 0.65).collect();
        let mut ogg = encode_ogg_adpcm(48_000, 1, &sine, 0xCAFE_1234);
        assert!(ogg.len() < sine.len() * 2);
        let dec_ogg = decode_ogg_audio(&ogg).unwrap();
        assert_eq!(dec_ogg.sample_rate_hz, 48_000);
        assert_eq!(dec_ogg.samples.len(), sine.len());
        let rmse = (sine
            .iter()
            .zip(&dec_ogg.samples)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            / (sine.len() as f32))
            .sqrt();
        assert!(rmse < 0.05);

        let last = ogg.len() - 1;
        ogg[last] ^= 0x40;
        assert!(matches!(
            decode_ogg_audio(&ogg),
            Err(AssetError::ChecksumMismatch { .. })
        ));

        let mut wav_f32 = Vec::new();
        let stereo_samples: [f32; 8] = [0.5, -0.5, 0.8, 0.2, -0.4, -0.4, 0.0, 0.6];
        let data_len = (stereo_samples.len() * 4) as u32;
        wav_f32.extend_from_slice(b"RIFF");
        wav_f32.extend_from_slice(&(36u32 + data_len).to_le_bytes());
        wav_f32.extend_from_slice(b"WAVEfmt ");
        wav_f32.extend_from_slice(&16u32.to_le_bytes());
        wav_f32.extend_from_slice(&3u16.to_le_bytes());
        wav_f32.extend_from_slice(&2u16.to_le_bytes());
        wav_f32.extend_from_slice(&24_000u32.to_le_bytes());
        wav_f32.extend_from_slice(&(24_000u32 * 8).to_le_bytes());
        wav_f32.extend_from_slice(&8u16.to_le_bytes());
        wav_f32.extend_from_slice(&32u16.to_le_bytes());
        wav_f32.extend_from_slice(b"data");
        wav_f32.extend_from_slice(&data_len.to_le_bytes());
        for s in stereo_samples {
            wav_f32.extend_from_slice(&s.to_le_bytes());
        }
        let dec_wav = decode_wav_any(&wav_f32).unwrap();
        assert_eq!(dec_wav.channels, 2);
        assert_eq!(dec_wav.sample_rate_hz, 24_000);
        let mono_48k = downmix_and_resample_mono(&dec_wav, 48_000);
        assert_eq!(mono_48k.len(), 8);
        assert!(mono_48k[0].abs() < 1e-5);
        assert!((mono_48k[2] - 0.5).abs() < 0.15);
    }
}
