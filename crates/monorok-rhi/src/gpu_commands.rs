//! Per-frame GPU command packets (`SHD-004`, `REN-M09`, `REN-H07`).
//!
//! `#[repr(C)]` uploads and their sibling particle/decal/fog/VSM packets. They used to
//! live in `monorok-core` and now sit beside the renderer POD types.

use monorok_core::{Quat, Vec3};

/// Immutable packed effect-definition, action, and Perlin noise lookup tables for GPU particle compute.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuXrayParticleStaticTables {
    pub epoch: u64,
    pub actions_offset: u32,
    pub noise_perm_offset: u32,
    pub noise_grad_offset: u32,
    pub words: Vec<u32>,
}

/// Packed spatial grid collision regions, cells, and triangles for GPU particle ray-picks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuXrayParticleCollisionTables {
    pub epoch: u64,
    pub cells_offset: u32,
    pub cell_tris_offset: u32,
    pub tris_offset: u32,
    pub words: Vec<u32>,
}

/// Maps simulated GPU particle `slot_first..slot_first + slot_count` into a deformable quad pool mesh.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuXrayParticleQuadSpan {
    pub mesh_id_or_slot: u32,
    pub quad_offset: u32,
    pub slot_first: u32,
    pub slot_count: u32,
    pub total_quads: u32,
}

/// Collapses unused tail quads `active_quads..total_quads` in a deformable quad pool mesh on GPU.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuXrayParticlePoolClear {
    pub mesh_id_or_slot: u32,
    pub active_quads: u32,
    pub total_quads: u32,
}

/// Complete single-frame GPU compute particle simulation + deformable `BLAS` quad-expansion command packet.
#[derive(Clone, Debug, Default)]
pub struct GpuXrayParticleDispatch {
    pub epoch: u64,
    pub reset_state: bool,
    pub emitter_capacity: u32,
    pub action_state_dwords: u32,
    pub particle_capacity: u32,
    pub player_capacity: u32,
    pub item_capacity: u32,
    pub pool_capacity: u32,
    pub static_tables: Option<GpuXrayParticleStaticTables>,
    pub collision_tables: Option<GpuXrayParticleCollisionTables>,
    pub write_count: u32,
    pub commands_offset: u32,
    pub command_count: u32,
    pub effects_offset: u32,
    pub effect_count: u32,
    pub children_offset: u32,
    pub child_count: u32,
    pub players_offset: u32,
    pub player_list_count: u32,
    pub force_render: u32,
    pub frame_input_words: Vec<u32>,
    pub cam_right_xray: [f32; 3],
    pub cam_up_xray: [f32; 3],
    pub cam_fwd_xray: [f32; 3],
    pub quad_spans: Vec<GpuXrayParticleQuadSpan>,
    pub pool_clears: Vec<GpuXrayParticlePoolClear>,
}

/// Persistent `DEVICE_LOCAL` GPU compute VFX particle pool capacity (`65,536` particles, `SHD-004`).
pub const GPU_VFX_POOL_CAPACITY: u32 = 65_536;

/// Maximum concurrent GPU compute VFX emitters dispatched per frame (`SHD-004`).
pub const MAX_GPU_VFX_EMITTERS: usize = 64;

/// 128-byte `#[repr(C, align(16))]` GPU compute VFX emitter command uploaded per frame (`0` per-particle CPU work).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuVfxEmitterCmd {
    /// `xyz = world_origin`, `w = spread_cone_rad`.
    pub origin_spread: [f32; 4],
    /// `xyz = emit_direction`, `w = initial_speed_min`.
    pub dir_speed_min: [f32; 4],
    /// `xyz = gravity`, `w = initial_speed_max`.
    pub gravity_speed_max: [f32; 4],
    /// `x = drag`, `y = curl_strength`, `z = curl_frequency`, `w = restitution`.
    pub physics_params: [f32; 4],
    /// `x = lifetime_sec`, `y = start_size`, `z = end_size`, `w = floor_y` (`< -1e8` disables plane floor).
    pub life_size_floor: [f32; 4],
    /// `xyz = linear_rgb_plus_emissive`, `w = opacity`.
    pub tint_rgba: [f32; 4],
    /// `[pool_first, pool_capacity, spawn_cursor, spawn_count]`.
    pub pool_range: [u32; 4],
    /// `[velocity_stretch_bits, seed, blend_mode, flags]`.
    pub stretch_seed_blend: [u32; 4],
}
const _: () = assert!(core::mem::size_of::<GpuVfxEmitterCmd>() == 128);

/// Maximum GPU projected `DBuffer` decals active per frame (`REN-M09`).
pub const MAX_GPU_DECALS: usize = 512;

/// 96-byte `#[repr(C, align(16))]` oriented bounding-box (`OBB`) GPU projected `DBuffer` decal command.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuDecalCmd {
    /// Row 0 of world-to-unit-OBB (`[-0.5, 0.5]^3`) affine transform.
    pub inv_obb_row0: [f32; 4],
    /// Row 1 of world-to-unit-OBB (`[-0.5, 0.5]^3`) affine transform.
    pub inv_obb_row1: [f32; 4],
    /// Row 2 of world-to-unit-OBB (`[-0.5, 0.5]^3`) affine transform (`-Z` / `-Y` projection axis).
    pub inv_obb_row2: [f32; 4],
    /// `xyz = linear_albedo_tint`, `w = opacity` (`[0.0, 1.0]`).
    pub albedo_opacity: [f32; 4],
    /// `xyz = hdr_emissive`, `w = roughness_override` (`< 0.0` preserves underlying surface roughness).
    pub emissive_roughness: [f32; 4],
    /// `[albedo_atlas_tile (u32::MAX = procedural radial), normal_atlas_tile, blend_mode, normal_fade_cos_bits]`.
    pub atlas_and_fade: [u32; 4],
}
const _: () = assert!(core::mem::size_of::<GpuDecalCmd>() == 96);

impl Default for GpuDecalCmd {
    fn default() -> Self {
        Self::from_box(
            Vec3::ZERO,
            Quat::IDENTITY,
            Vec3::splat(0.5),
            [0.1, 0.1, 0.1, 0.85],
            -1.0,
            u32::MAX,
            0,
        )
    }
}

impl GpuDecalCmd {
    /// Builds an OBB projected decal mapping world points around `center` into `[-0.5, 0.5]^3`.
    #[must_use]
    pub fn from_box(
        center: Vec3,
        rotation: Quat,
        half_extents: Vec3,
        albedo_opacity: [f32; 4],
        roughness_override: f32,
        albedo_tile: u32,
        blend_mode: u32,
    ) -> Self {
        let inv_rot = rotation.conjugate();
        let rx = inv_rot * Vec3::X;
        let ry = inv_rot * Vec3::Y;
        let rz = inv_rot * Vec3::Z;
        let sx = 0.5 / half_extents.x.abs().max(1e-3);
        let sy = 0.5 / half_extents.y.abs().max(1e-3);
        let sz = 0.5 / half_extents.z.abs().max(1e-3);
        let r0 = rx * sx;
        let r1 = ry * sy;
        let r2 = rz * sz;
        Self {
            inv_obb_row0: [r0.x, r0.y, r0.z, -r0.dot(center)],
            inv_obb_row1: [r1.x, r1.y, r1.z, -r1.dot(center)],
            inv_obb_row2: [r2.x, r2.y, r2.z, -r2.dot(center)],
            albedo_opacity,
            emissive_roughness: [0.0, 0.0, 0.0, roughness_override],
            atlas_and_fade: [albedo_tile, u32::MAX, blend_mode, (0.15_f32).to_bits()],
        }
    }
}

/// Maximum local volumetric fog / anomaly volumes injected into the 3D froxel grid per frame.
pub const MAX_GPU_FOG_VOLUMES: usize = 64;

/// 64-byte `#[repr(C, align(16))]` local volumetric fog or glowing anomaly volume (`REN-H07`).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuFogVolume {
    /// `xyz = world_center`, `w = sphere_radius_or_edge_softness_m`.
    pub center_radius: [f32; 4],
    /// `xyz = box_half_extents`, `w = shape` (`0.0 = sphere`, `1.0 = axis-aligned box`).
    pub half_extents_shape: [f32; 4],
    /// `xyz = single_scattering_albedo`, `w = extinction_sigma_t`.
    pub albedo_density: [f32; 4],
    /// `xyz = volumetric_emissive_radiance`, `w = anisotropy_g` (`[-0.9, 0.9]`).
    pub emissive_anisotropy: [f32; 4],
}
const _: () = assert!(core::mem::size_of::<GpuFogVolume>() == 64);

impl GpuFogVolume {
    /// Creates a soft spherical volumetric fog or glowing anomaly cloud.
    #[must_use]
    pub const fn sphere(
        center: Vec3,
        radius_m: f32,
        scattering_albedo: [f32; 3],
        density_sigma_t: f32,
        emissive_rgb: [f32; 3],
        anisotropy_g: f32,
    ) -> Self {
        Self {
            center_radius: [center.x, center.y, center.z, radius_m],
            half_extents_shape: [radius_m, radius_m, radius_m, 0.0],
            albedo_density: [
                scattering_albedo[0],
                scattering_albedo[1],
                scattering_albedo[2],
                density_sigma_t,
            ],
            emissive_anisotropy: [
                emissive_rgb[0],
                emissive_rgb[1],
                emissive_rgb[2],
                anisotropy_g,
            ],
        }
    }
}

/// Number of directional sun clipmap cascades in the Virtual Shadow Map (`VSM`) hierarchy.
pub const VSM_CLIPMAP_CASCADES: usize = 4;
/// Virtual page grid resolution per `VSM` cascade (`32 × 32 = 1,024` virtual pages/cascade).
pub const VSM_PAGE_GRID_DIM: u32 = 32;
/// Physical `R32_UINT` shadow texel resolution per allocated `VSM` page (`64 × 64` texels).
pub const VSM_PHYSICAL_PAGE_PX: u32 = 64;
/// Physical `VSM` page pool capacity (`256` pages × `64 × 64 × 4` B = `4.0 MiB` `DEVICE_LOCAL` VRAM).
pub const VSM_MAX_PHYSICAL_PAGES: u32 = 256;

/// 96-byte `#[repr(C, align(16))]` per-cascade directional Virtual Shadow Map (`VSM`) clipmap descriptor.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GpuVsmCascadeDesc {
    pub light_view_proj: [[f32; 4]; 4],
    /// `xyz = snapped_world_center`, `w = half_extent_m`.
    pub cascade_origin_scale: [f32; 4],
    /// `[virtual_page_base, cascade_index, depth_bias_bits, active_flag]`.
    pub page_offset_bias: [u32; 4],
}
const _: () = assert!(core::mem::size_of::<GpuVsmCascadeDesc>() == 96);
