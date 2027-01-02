//! Interactive 6-Scene `HighEnd` Ray-Tracing, Photon-Splatted Spectral Caustics, Thin-Film Iridescence,
//! Coupled `monorok-physics` Ripples/Snow Tracks & Signature Art-Style Showcase (`Monorok v6.0`).
//!
//! Launch live on desktop with:
//! `cargo run --release -p game-bastion -- --showcase`

use std::f32::consts::{PI, TAU};

use monorok::ai::{
    AcousticAiSensor, AcousticStimulusKind, AiAlertState, HeardEvent, NavMesh, NavMeshBuildConfig,
};
use monorok::{
    prelude::*, ArtStyleMode, AudioClipBinding, AudioClipId, EngineContext, RuntimeMaterialDesc,
    RuntimeMeshAsset, SurfaceInteractionStamp, WeatherMode,
};
use monorok_audio::{
    evaluate_listener_room_acoustics, extract_portals_from_wall_aabbs, AcousticMaterial,
    AcousticPortal, AcousticPortalGraph, DynamicRoomAcoustics, ListenerRoomProbe, ReverbZone3D,
    DEFAULT_SAMPLE_RATE,
};
use monorok_codecs::{encode_glb_skinned_scene, ExtractedGlbMesh, GlbPbrMaterial};
use monorok_ecs::AudioEmitter;
use monorok_input::InputEvent;
use monorok_physics::{
    Aabb, BodyHandle, ColliderShape, HeightFieldCollider, PhysicsWorld, RigidBodyDesc,
};
use monorok_rhi::GpuFogVolume;
use monorok_ui::{AccessRole, FlexDirection, Sprite, UiNodeId, UiStyle};

/// Six curated showcase scenes: 5 ray-tracing optical/weather benches + 1 subterranean acoustic tunnel lab.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShowcasePreset {
    #[default]
    OpticsAndCornellLab = 0,
    VolumetricLensBeams = 1,
    InfiniteMirrorHall = 2,
    TwinSpheresAndCandle = 3,
    WeatherCourtyard = 4,
    AcousticTunnels = 5,
}

impl ShowcasePreset {
    pub const ALL: [Self; 6] = [
        Self::OpticsAndCornellLab,
        Self::VolumetricLensBeams,
        Self::InfiniteMirrorHall,
        Self::TwinSpheresAndCandle,
        Self::WeatherCourtyard,
        Self::AcousticTunnels,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::OpticsAndCornellLab => "1 OPTICS & CORNELL",
            Self::VolumetricLensBeams => "2 LENS VOLUMETRICS",
            Self::InfiniteMirrorHall => "3 INFINITE MIRRORS",
            Self::TwinSpheresAndCandle => "4 TWIN GLASS & WAX",
            Self::WeatherCourtyard => "5 WEATHER COURTYARD",
            Self::AcousticTunnels => "6 ACOUSTIC TUNNELS",
        }
    }

    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::OpticsAndCornellLab => Self::VolumetricLensBeams,
            Self::VolumetricLensBeams => Self::InfiniteMirrorHall,
            Self::InfiniteMirrorHall => Self::TwinSpheresAndCandle,
            Self::TwinSpheresAndCandle => Self::WeatherCourtyard,
            Self::WeatherCourtyard => Self::AcousticTunnels,
            Self::AcousticTunnels => Self::OpticsAndCornellLab,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SliderParam {
    WeatherIntensity,
    SunElevationDeg,
    SunLuxKilo,
    LightPowerScale,
    GlassIor,
    SpectralDispersion,
    ThinFilmIridescence,
    GlassRoughness,
    FogDensity,
    GodRayIntensity,
    ExposureEv,
    BloomIntensity,
    DofAperture,
    FocusDistanceM,
    ChromaticAberration,
    VignetteIntensity,
    FilmGrain,
    MotionBlur,
}

impl SliderParam {
    const ALL: [Self; 18] = [
        Self::WeatherIntensity,
        Self::SunElevationDeg,
        Self::SunLuxKilo,
        Self::LightPowerScale,
        Self::GlassIor,
        Self::SpectralDispersion,
        Self::ThinFilmIridescence,
        Self::GlassRoughness,
        Self::FogDensity,
        Self::GodRayIntensity,
        Self::ExposureEv,
        Self::BloomIntensity,
        Self::DofAperture,
        Self::FocusDistanceM,
        Self::ChromaticAberration,
        Self::VignetteIntensity,
        Self::FilmGrain,
        Self::MotionBlur,
    ];

    const fn range(self) -> (f32, f32) {
        match self {
            Self::WeatherIntensity
            | Self::SpectralDispersion
            | Self::ThinFilmIridescence
            | Self::BloomIntensity
            | Self::MotionBlur => (0.0, 1.0),
            Self::SunElevationDeg => (2.0, 82.0),
            Self::SunLuxKilo => (0.0, 160.0),
            Self::LightPowerScale => (0.0, 3.0),
            Self::GlassIor => (1.05, 2.42),
            Self::GlassRoughness => (0.02, 0.45),
            Self::FogDensity | Self::FilmGrain => (0.0, 0.045),
            Self::GodRayIntensity | Self::DofAperture => (0.0, 2.5),
            Self::ExposureEv => (-3.0, 4.0),
            Self::FocusDistanceM => (1.5, 22.0),
            Self::ChromaticAberration => (0.0, 0.008),
            Self::VignetteIntensity => (0.0, 0.85),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ShowcaseMaterials {
    checker_floor: u32,
    wood_table: u32,
    matte_white: u32,
    cornell_red: u32,
    cornell_green: u32,
    clear_glass: u32,
    water_glass: u32,
    amber_goblet: u32,
    standing_mirror: u32,
    copper_reflector: u32,
    sculpted_gold: u32,
    brushed_steel: u32,
    iridescent_scarab: u32,
    crimson_clearcoat: u32,
    emerald_velvet: u32,
    subsurface_wax: u32,
    emissive_orb: u32,
    stone_wall: u32,
    emissive_cyan: u32,
    emissive_magenta: u32,
    courtyard_foliage: u32,
}

#[derive(Clone, Copy, Debug)]
struct ShowcaseAudioClips {
    steam_hiss: AudioClipId,
    footstep_cadence: AudioClipId,
    sonar_beacon: AudioClipId,
    doppler_drone: AudioClipId,
    sonar_clap: AudioClipId,
}

#[derive(Clone, Copy, Debug)]
struct ShowcaseMeshes {
    cube: u32,
    sphere: u32,
    lens: u32,
    goblet: u32,
    cylinder: u32,
    grass_tuft: u32,
}

#[derive(Clone, Copy, Debug)]
struct DynamicLightEntry {
    entity: Entity,
    base_pos: Vec3,
    base_lumens: f32,
    orbit_radius: f32,
    orbit_speed: f32,
    phase: f32,
    is_spot: bool,
}

#[derive(Clone, Copy, Debug)]
struct PhysicsOrbEntry {
    entity: Entity,
    body: BodyHandle,
    radius: f32,
    prev_vy: f32,
}

#[derive(Clone, Debug, Default)]
struct HudWidgetMap {
    btn_scene: Option<UiNodeId>,
    btn_weather: Option<UiNodeId>,
    btn_art_style: Option<UiNodeId>,
    btn_tonemap: Option<UiNodeId>,
    btn_auto_exp: Option<UiNodeId>,
    btn_rt_refl: Option<UiNodeId>,
    btn_god_rays: Option<UiNodeId>,
    btn_drop_orb: Option<UiNodeId>,
    btn_door_or_ping: Option<UiNodeId>,
    btn_orbit: Option<UiNodeId>,
    btn_reset: Option<UiNodeId>,
    btn_screenshot: Option<UiNodeId>,
    sliders: Vec<(UiNodeId, SliderParam)>,
}

/// Interactive 6-scene renderer, multi-path acoustic propagation, and AI stealth lab (`Game`).
#[derive(Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct InteractiveShowcase {
    preset: ShowcasePreset,
    meshes: ShowcaseMeshes,
    mats: ShowcaseMaterials,
    audio_clips: ShowcaseAudioClips,
    scene_entities: Vec<Entity>,
    floating_optics: Vec<(Entity, Vec3, f32)>,
    dynamic_lights: Vec<DynamicLightEntry>,
    physics_orbs: Vec<PhysicsOrbEntry>,
    wall_aabbs: Vec<(Vec3, Vec3)>,
    tunnel_door_open: bool,
    tunnel_door_entity: Option<Entity>,
    tunnel_door_body: Option<BodyHandle>,
    doppler_drone_entity: Option<Entity>,
    sentinel_body_entity: Option<Entity>,
    sentinel_halo_entity: Option<Entity>,
    sentinel_light_entity: Option<Entity>,
    sentinel_pos: Vec3,
    sentinel_yaw: f32,
    sentinel_patrol_idx: usize,
    sentinel_sensor: AcousticAiSensor,
    sentinel_prev_alert: AiAlertState,
    tunnel_navmesh: NavMesh,
    flashlight_entity: Option<Entity>,
    flashlight_on: bool,
    echolocation_dark_mode: bool,
    footstep_dist_accum: f32,
    footstep_left_foot: bool,
    last_room_probe: ListenerRoomProbe,
    last_room_acoustics: DynamicRoomAcoustics,
    last_primary_az_deg: f32,
    last_secondary_az_deg: Option<f32>,
    last_stereo_spread: f32,
    last_arrival_delay_ms: f32,
    viz_path_orbs: Vec<Entity>,
    show_acoustic_viz: bool,
    local_portal_graph: AcousticPortalGraph,
    last_acoustic_hud: String,
    music_muted_for_acoustics: bool,
    hud_visible: bool,
    orbit_lights_and_sun: bool,
    sun_azimuth_rad: f32,
    sun_elevation_deg: f32,
    light_power_scale: f32,
    glass_ior: f32,
    glass_roughness: f32,
    spectral_dispersion: f32,
    thin_film_iridescence: f32,
    cam_yaw: f32,
    cam_pitch: f32,
    fly_speed: f32,
    time_sec: f32,
    screenshot_counter: u32,
    prev_lmb_down: bool,
    active_drag_slider: Option<SliderParam>,
    hud_map: HudWidgetMap,
}

/// Generates a smooth analytical-normal UV sphere (`rings × sectors`) by delegating to [`RuntimeMeshAsset::uv_sphere`].
#[must_use]
pub fn build_uv_sphere_mesh(rings: u32, sectors: u32, radius: f32) -> RuntimeMeshAsset {
    RuntimeMeshAsset::uv_sphere(radius, rings, sectors)
}

/// Generates a smooth biconvex optical lens focusing collimated sun & spotlight beams into caustics.
#[must_use]
pub fn build_biconvex_lens_mesh(
    rings: u32,
    sectors: u32,
    radius: f32,
    thickness: f32,
) -> RuntimeMeshAsset {
    let r_cnt = rings.max(5);
    let s_cnt = sectors.max(12);
    let half_t = (thickness * 0.5).max(0.04);
    let r_cap = (radius * radius + half_t * half_t) / (2.0 * half_t);
    let center_offset = r_cap - half_t;

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    for side in [1.0_f32, -1.0_f32] {
        let base_vtx = positions.len() as u32;
        for r in 0..=r_cnt {
            let radial_t = (r as f32) / (r_cnt as f32);
            let rho = radial_t * radius;
            let cap_y = (r_cap * r_cap - rho * rho).max(0.0).sqrt() - center_offset;
            for s in 0..=s_cnt {
                let u = (s as f32) / (s_cnt as f32);
                let theta = u * TAU;
                let (sin_t, cos_t) = theta.sin_cos();
                let px = rho * cos_t;
                let py = side * cap_y;
                let pz = rho * sin_t;
                let n = Vec3::new(px, py + side * center_offset, pz).normalize_or_zero();
                positions.push([px, py, pz]);
                normals.push([n.x, n.y, n.z]);
                uvs.push([u, radial_t * 0.5]);
            }
        }
        let stride = s_cnt + 1;
        for r in 0..r_cnt {
            for s in 0..s_cnt {
                let i0 = base_vtx + r * stride + s;
                let i1 = i0 + 1;
                let i2 = base_vtx + (r + 1) * stride + s;
                let i3 = i2 + 1;
                if side > 0.0 {
                    indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
                } else {
                    indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
                }
            }
        }
    }

    RuntimeMeshAsset {
        positions,
        normals,
        uvs,
        indices,
        deformable: false,
    }
}

/// Generates a hollow fluted glass goblet/tumbler with outer facets & inner cavity.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn build_fluted_goblet_mesh(
    sectors: u32,
    rings: u32,
    radius: f32,
    height: f32,
) -> RuntimeMeshAsset {
    let s_cnt = sectors.max(16);
    let r_cnt = rings.max(6);
    let half_h = height * 0.5;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();

    let outer_base = positions.len() as u32;
    for r in 0..=r_cnt {
        let vt = (r as f32) / (r_cnt as f32);
        let y = -half_h + vt * height;
        let taper = 0.76 + 0.24 * vt;
        let flute_amp = 0.055 * (1.0 - (vt - 0.5).abs() * 0.6);
        for s in 0..=s_cnt {
            let ut = (s as f32) / (s_cnt as f32);
            let theta = ut * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            let flute = (theta * 12.0).cos();
            let d_flute = -12.0 * (theta * 12.0).sin();
            let rad = radius * taper * (1.0 + flute_amp * flute);
            positions.push([rad * cos_t, y, rad * sin_t]);
            let tang = Vec3::new(
                -rad * sin_t + radius * taper * flute_amp * d_flute * cos_t,
                0.0,
                rad * cos_t + radius * taper * flute_amp * d_flute * sin_t,
            );
            let up_slope = Vec3::new(0.24 * radius * cos_t, height, 0.24 * radius * sin_t);
            let n = up_slope.cross(tang).normalize_or_zero();
            normals.push([n.x, n.y, n.z]);
            uvs.push([ut, vt]);
        }
    }
    let stride = s_cnt + 1;
    for r in 0..r_cnt {
        for s in 0..s_cnt {
            let i0 = outer_base + r * stride + s;
            let i1 = i0 + 1;
            let i2 = outer_base + (r + 1) * stride + s;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }

    let inner_base = positions.len() as u32;
    let floor_y = -half_h * 0.62;
    for r in 0..=r_cnt {
        let vt = (r as f32) / (r_cnt as f32);
        let y = floor_y + vt * (half_h - floor_y);
        let rad = radius * (0.60 + 0.24 * vt);
        for s in 0..=s_cnt {
            let ut = (s as f32) / (s_cnt as f32);
            let theta = ut * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            positions.push([rad * cos_t, y, rad * sin_t]);
            let n = Vec3::new(-cos_t, 0.18, -sin_t).normalize_or_zero();
            normals.push([n.x, n.y, n.z]);
            uvs.push([ut, vt]);
        }
    }
    for r in 0..r_cnt {
        for s in 0..s_cnt {
            let i0 = inner_base + r * stride + s;
            let i1 = i0 + 1;
            let i2 = inner_base + (r + 1) * stride + s;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }

    let rim_base = positions.len() as u32;
    for s in 0..=s_cnt {
        let ut = (s as f32) / (s_cnt as f32);
        let theta = ut * TAU;
        let (sin_t, cos_t) = theta.sin_cos();
        let r_out = radius * (1.0 + 0.038 * (theta * 12.0).cos());
        let r_in = radius * 0.84;
        positions.push([r_out * cos_t, half_h, r_out * sin_t]);
        normals.push([0.0, 1.0, 0.0]);
        uvs.push([ut, 1.0]);
        positions.push([r_in * cos_t, half_h, r_in * sin_t]);
        normals.push([0.0, 1.0, 0.0]);
        uvs.push([ut, 0.85]);
    }
    for s in 0..s_cnt {
        let b = rim_base + s * 2;
        indices.extend_from_slice(&[b, b + 2, b + 1, b + 1, b + 2, b + 3]);
    }

    for (cap_y, cap_r, ny, flip) in [
        (-half_h, radius * 0.76, -1.0_f32, false),
        (floor_y, radius * 0.60, 1.0_f32, true),
    ] {
        let c_idx = positions.len() as u32;
        positions.push([0.0, cap_y, 0.0]);
        normals.push([0.0, ny, 0.0]);
        uvs.push([0.5, 0.5]);
        for s in 0..=s_cnt {
            let theta = ((s as f32) / (s_cnt as f32)) * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            positions.push([cap_r * cos_t, cap_y, cap_r * sin_t]);
            normals.push([0.0, ny, 0.0]);
            uvs.push([0.5 + 0.5 * cos_t, 0.5 + 0.5 * sin_t]);
        }
        for s in 0..s_cnt {
            let a = c_idx + 1 + s;
            let b = a + 1;
            if flip {
                indices.extend_from_slice(&[c_idx, b, a]);
            } else {
                indices.extend_from_slice(&[c_idx, a, b]);
            }
        }
    }

    RuntimeMeshAsset {
        positions,
        normals,
        uvs,
        indices,
        deformable: false,
    }
}

/// Generates a smooth-normal cylinder (`[-height/2, +height/2]`) by delegating to [`RuntimeMeshAsset::cylinder`].
#[must_use]
pub fn build_smooth_cylinder_mesh(sectors: u32, radius: f32, height: f32) -> RuntimeMeshAsset {
    RuntimeMeshAsset::cylinder(radius, height, sectors)
}

/// Generates a 6-blade crossed grass tuft mesh (`y in [0.0, height]`) with curved blades for
/// courtyard foliage & backlit SSS showcase.
#[must_use]
pub fn build_grass_tuft_mesh(radius: f32, height: f32) -> RuntimeMeshAsset {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut indices = Vec::new();
    let blades = 6u32;
    for b in 0..blades {
        let ang = ((b as f32) / (blades as f32)) * TAU + (b as f32) * 0.37;
        let (sa, ca) = ang.sin_cos();
        let half_w = radius * 0.24;
        let lean = radius * 0.42;
        let h_blade = height * (0.78 + 0.26 * ((b as f32) * 1.9).sin().abs());
        let base_idx = positions.len() as u32;
        let n = Vec3::new(-sa * 0.35, 0.92, ca * 0.35).normalize_or_zero();
        // 3 vertical tiers tapering to a blade tip.
        let p0 = [
            -sa * half_w + ca * radius * 0.14,
            0.0,
            ca * half_w + sa * radius * 0.14,
        ];
        let p1 = [
            sa * half_w + ca * radius * 0.14,
            0.0,
            -ca * half_w + sa * radius * 0.14,
        ];
        let p2 = [
            -sa * (half_w * 0.62) + ca * (radius * 0.14 + lean * 0.45),
            h_blade * 0.52,
            ca * (half_w * 0.62) + sa * (radius * 0.14 + lean * 0.45),
        ];
        let p3 = [
            sa * (half_w * 0.62) + ca * (radius * 0.14 + lean * 0.45),
            h_blade * 0.52,
            -ca * (half_w * 0.62) + sa * (radius * 0.14 + lean * 0.45),
        ];
        let tip = [
            ca * (radius * 0.14 + lean),
            h_blade,
            sa * (radius * 0.14 + lean),
        ];
        positions.extend_from_slice(&[p0, p1, p2, p3, tip]);
        normals.extend_from_slice(&[[n.x, n.y, n.z]; 5]);
        uvs.extend_from_slice(&[
            [0.0, 1.0],
            [1.0, 1.0],
            [0.18, 0.48],
            [0.82, 0.48],
            [0.5, 0.0],
        ]);
        indices.extend_from_slice(&[
            base_idx,
            base_idx + 1,
            base_idx + 2,
            base_idx + 1,
            base_idx + 3,
            base_idx + 2,
            base_idx + 2,
            base_idx + 3,
            base_idx + 4,
        ]);
    }
    RuntimeMeshAsset {
        positions,
        normals,
        uvs,
        indices,
        deformable: false,
    }
}

fn build_height_to_normal_rgba8(size: u32, heights: &[f32], strength: f32) -> Vec<u8> {
    let s = size as usize;
    let mut out = Vec::with_capacity(s * s * 4);
    for y in 0..s {
        let ym = (y + s - 1) % s;
        let yp = (y + 1) % s;
        for x in 0..s {
            let xm = (x + s - 1) % s;
            let xp = (x + 1) % s;
            let tl = heights[ym * s + xm];
            let tc = heights[ym * s + x];
            let tr = heights[ym * s + xp];
            let ml = heights[y * s + xm];
            let mr = heights[y * s + xp];
            let bl = heights[yp * s + xm];
            let bc = heights[yp * s + x];
            let br = heights[yp * s + xp];
            let dx = ((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) * strength;
            let dy = ((bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)) * strength;
            let n = Vec3::new(-dx, -dy, 1.0).normalize_or_zero();
            let rx = ((n.x * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            let ry = ((n.y * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            let rz = ((n.z * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            out.extend_from_slice(&[rx, ry, rz, 255]);
        }
    }
    out
}

/// Generates synchronized `size × size` (albedo, tangent-space normal, metallic-roughness) PBR
/// textures for beveled marble checkerboard flooring (`TILE_NEUTRAL_MR` green=128 baseline).
fn build_checkerboard_pbr_maps(
    size: u32,
    checks: u32,
    c0: [u8; 4],
    c1: [u8; 4],
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let n = checks.max(2);
    let tile_px = (size / n).max(4);
    let mut albedo = Vec::with_capacity((size * size * 4) as usize);
    let mut heights = vec![1.0_f32; (size * size) as usize];
    let mut mr = Vec::with_capacity((size * size * 4) as usize);

    for y in 0..size {
        let ty = y / tile_px;
        let ly = y % tile_px;
        let edge_y = ly.min(tile_px - 1 - ly);
        for x in 0..size {
            let tx = x / tile_px;
            let lx = x % tile_px;
            let edge_x = lx.min(tile_px - 1 - lx);
            let edge = edge_x.min(edge_y);
            let is_light = ((tx + ty) & 1) == 0;
            let base = if is_light { c0 } else { c1 };
            let uf = (x as f32) / (size as f32);
            let vf = (y as f32) / (size as f32);
            let vein = ((uf * 24.0 + (vf * 16.0).sin() * 1.4).sin() * 0.5 + 0.5).powf(2.0);
            let (col, h, rough_byte) = if edge <= 1 {
                // Recessed matte grout seam.
                ([76u8, 78u8, 82u8, 255u8], 0.25, 226u8)
            } else if edge <= 3 {
                // Chamfered tile bevel.
                let t = (edge as f32 - 1.0) / 3.0;
                let r = (f32::from(base[0]) * (0.86 + 0.14 * t)).clamp(0.0, 255.0) as u8;
                let g = (f32::from(base[1]) * (0.86 + 0.14 * t)).clamp(0.0, 255.0) as u8;
                let b = (f32::from(base[2]) * (0.86 + 0.14 * t)).clamp(0.0, 255.0) as u8;
                ([r, g, b, 255], 0.55 + 0.40 * t, 152u8)
            } else {
                let delta = (vein - 0.5) * 14.0;
                let r = (f32::from(base[0]) + delta).clamp(0.0, 255.0) as u8;
                let g = (f32::from(base[1]) + delta).clamp(0.0, 255.0) as u8;
                let b = (f32::from(base[2]) + delta * 0.9).clamp(0.0, 255.0) as u8;
                let rb = if is_light {
                    (104.0 + vein * 28.0) as u8
                } else {
                    (116.0 + vein * 34.0) as u8
                };
                ([r, g, b, 255], 0.94 + vein * 0.06, rb)
            };
            albedo.extend_from_slice(&col);
            heights[(y * size + x) as usize] = h;
            // R = AO (255), G = Roughness multiplier (128 = 1.0x), B = Metallic (128 = 1.0x).
            mr.extend_from_slice(&[if edge <= 1 { 170 } else { 255 }, rough_byte, 128, 255]);
        }
    }
    let normal = build_height_to_normal_rgba8(size, &heights, 1.35);
    (albedo, normal, mr)
}

/// Generates synchronized `size × size` (albedo, tangent-space normal, metallic-roughness) PBR
/// textures for planked hardwood grain.
fn build_wood_grain_pbr_maps(size: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut albedo = Vec::with_capacity((size * size * 4) as usize);
    let mut heights = vec![0.5_f32; (size * size) as usize];
    let mut mr = Vec::with_capacity((size * size * 4) as usize);
    let plank_w = (size / 4).max(8);

    for y in 0..size {
        let vf = (y as f32) / (size as f32);
        for x in 0..size {
            let uf = (x as f32) / (size as f32);
            let plank = x / plank_w;
            let px = x % plank_w;
            let seam = px <= 1 || px >= plank_w - 1;
            let shift = (plank as f32) * 0.37;
            let wobble = ((vf + shift) * 14.0).sin() * 0.08 + (uf * 34.0 + vf * 9.0).sin() * 0.035;
            let ring = ((uf * 22.0 + wobble * 16.0).sin() * 0.5 + 0.5).powf(1.5);
            let pores = ((vf * 160.0 + uf * 42.0).sin() * 0.5 + 0.5) * 0.14;
            let (col, h, rough_byte, ao) = if seam {
                ([56u8, 38u8, 22u8, 255u8], 0.12, 222u8, 160u8)
            } else {
                let r = (154.0 + ring * 66.0 - pores * 22.0).clamp(0.0, 255.0) as u8;
                let g = (102.0 + ring * 52.0 - pores * 18.0).clamp(0.0, 255.0) as u8;
                let b = (58.0 + ring * 34.0 - pores * 12.0).clamp(0.0, 255.0) as u8;
                let rb = (106.0 + (1.0 - ring) * 48.0 + pores * 42.0).clamp(80.0, 220.0) as u8;
                ([r, g, b, 255], 0.70 + ring * 0.24 - pores * 0.35, rb, 248u8)
            };
            albedo.extend_from_slice(&col);
            heights[(y * size + x) as usize] = h;
            mr.extend_from_slice(&[ao, rough_byte, 128, 255]);
        }
    }
    let normal = build_height_to_normal_rgba8(size, &heights, 1.55);
    (albedo, normal, mr)
}

/// Generates synchronized `size × size` (albedo, tangent-space normal, metallic-roughness) PBR
/// textures for chiseled ashlar stone masonry with recessed mortar joints.
fn build_stone_masonry_pbr_maps(size: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut albedo = Vec::with_capacity((size * size * 4) as usize);
    let mut heights = vec![0.5_f32; (size * size) as usize];
    let mut mr = Vec::with_capacity((size * size * 4) as usize);
    let rows = 8u32;
    let cols = 4u32;
    let row_px = (size / rows).max(4);
    let col_px = (size / cols).max(4);

    for y in 0..size {
        let row = y / row_px;
        let ry = y % row_px;
        let x_shift = if (row & 1) == 1 { col_px / 2 } else { 0 };
        for x in 0..size {
            let sx = (x + x_shift) % size;
            let cx = sx % col_px;
            let edge_y = ry.min(row_px - 1 - ry);
            let edge_x = cx.min(col_px - 1 - cx);
            let edge = edge_x.min(edge_y);
            let mortar = edge <= 1;
            let bevel = edge <= 4 && !mortar;
            let hash = ((x.wrapping_mul(73_856_093)) ^ (y.wrapping_mul(19_349_663))) & 31;
            let grit = (hash as i32) - 15;
            let uf = (x as f32) / (size as f32);
            let vf = (y as f32) / (size as f32);
            let chisel = ((uf * 48.0).sin() * (vf * 36.0).cos()) * 0.14;
            let base = if mortar {
                56
            } else {
                114 + ((row * 13 + (sx / col_px) * 7) % 24) as i32
            };
            let r = (base + grit).clamp(28, 188) as u8;
            let g = (base + grit - 2).clamp(28, 184) as u8;
            let b = (base + grit + 4).clamp(32, 194) as u8;
            albedo.extend_from_slice(&[r, g, b, 255]);
            let (h, rough_byte, ao) = if mortar {
                (0.14, 232u8, 145u8)
            } else if bevel {
                let t = (edge as f32 - 1.0) / 3.0;
                (0.35 + 0.45 * t, 178u8, 210u8)
            } else {
                let h_val = (0.82 + chisel + (grit as f32) * 0.008).clamp(0.4, 1.0);
                let rb = (122.0 + (1.0 - h_val) * 75.0).clamp(96.0, 210.0) as u8;
                (h_val, rb, 248u8)
            };
            heights[(y * size + x) as usize] = h;
            mr.extend_from_slice(&[ao, rough_byte, 128, 255]);
        }
    }
    let normal = build_height_to_normal_rgba8(size, &heights, 1.85);
    (albedo, normal, mr)
}

fn synthesize_showcase_acoustic_clips(ctx: &mut EngineContext) -> ShowcaseAudioClips {
    let sr = DEFAULT_SAMPLE_RATE;

    // 1. Broadband Steam Valve Hiss (`0.8s` seamless loop, rich `200 Hz .. 16 kHz` spectrum for corner lowpass testing!).
    let hiss_len = (sr * 0.80) as usize;
    let mut steam_hiss = Vec::with_capacity(hiss_len);
    let mut lfsr: u32 = 0xA341_316C;
    let mut lp_state = 0.0_f32;
    for i in 0..hiss_len {
        lfsr ^= lfsr << 13;
        lfsr ^= lfsr >> 17;
        lfsr ^= lfsr << 5;
        let white = ((lfsr & 0xFFFF) as f32 / 32768.0) - 1.0;
        lp_state = lp_state * 0.35 + white * 0.65;
        let hp_sizzle = white - lp_state * 0.55;
        let t = (i as f32) / sr;
        let pulse = 0.72 + 0.28 * (TAU * 2.5 * t).sin();
        let pipe_ring = (TAU * 2_450.0 * t).sin() * 0.08 + (TAU * 5_100.0 * t).sin() * 0.05;
        steam_hiss.push(((hp_sizzle * 0.36 + pipe_ring) * pulse).clamp(-0.85, 0.85));
    }

    // 2. Heavy Stone-Corridor Boot/Anvil Cadence (`1.1s` loop = 2 crisp steps with gravel transient + sub thud!).
    let step_len = (sr * 1.10) as usize;
    let half_step = step_len / 2;
    let mut footstep_cadence = Vec::with_capacity(step_len);
    for i in 0..step_len {
        let local_i = i % half_step;
        let t = (local_i as f32) / sr;
        lfsr = lfsr.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let grit = ((lfsr >> 16) as f32 / 32768.0) - 1.0;
        let click_env = (-t * 58.0).exp();
        let thud_env = (-t * 19.0).exp();
        let pitch = if i < half_step { 98.0 } else { 86.0 };
        let sample = (TAU * pitch * t).sin() * 0.58 * thud_env
            + (TAU * (pitch * 2.4) * t).sin() * 0.22 * click_env
            + grit * 0.48 * click_env;
        footstep_cadence.push(sample.clamp(-0.92, 0.92));
    }

    // 3. Harmonic Sonar Beacon (`1.25s` loop: `0.26s` broadband ping + `0.99s` pure silence so reverb tail shines!).
    let sonar_len = (sr * 1.25) as usize;
    let mut sonar_beacon = Vec::with_capacity(sonar_len);
    for i in 0..sonar_len {
        let t = (i as f32) / sr;
        if t < 0.28 {
            let env = (-t * 14.5).exp();
            let transient = (-t * 95.0).exp() * (TAU * 6_400.0 * t).sin() * 0.32;
            let chord = (TAU * 523.25 * t).sin() * 0.42
                + (TAU * 1_046.5 * t).sin() * 0.28
                + (TAU * 2_093.0 * t).sin() * 0.18
                + (TAU * 4_186.0 * t).sin() * 0.12;
            sonar_beacon.push(((chord * env) + transient).clamp(-0.92, 0.92));
        } else {
            sonar_beacon.push(0.0);
        }
    }

    // 4. Patrolling Doppler Chime Drone (`0.50s` seamless harmonic chord: integer cycles over 0.5s!).
    let drone_len = (sr * 0.50) as usize;
    let mut doppler_drone = Vec::with_capacity(drone_len);
    for i in 0..drone_len {
        let t = (i as f32) / sr;
        let s = (TAU * 140.0 * t).sin() * 0.34
            + (TAU * 280.0 * t).sin() * 0.24
            + (TAU * 560.0 * t).sin() * 0.16
            + (TAU * 1_120.0 * t).sin() * 0.10
            + (TAU * 2_240.0 * t).sin() * 0.06;
        doppler_drone.push(s.clamp(-0.85, 0.85));
    }

    // 5. One-Shot Acoustic Impulse / Handclap (`0.16s` crisp broadband transient for `F` key slapback testing!).
    let clap_len = (sr * 0.16) as usize;
    let mut sonar_clap = Vec::with_capacity(clap_len);
    for i in 0..clap_len {
        let t = (i as f32) / sr;
        lfsr = lfsr.wrapping_mul(22_695_477).wrapping_add(1);
        let noise = ((lfsr >> 16) as f32 / 32768.0) - 1.0;
        let burst = ((-t * 72.0).exp() + 0.45 * (-(t - 0.011).max(0.0) * 90.0).exp()) * 0.65;
        let ping = (TAU * 1_320.0 * t).sin() * (-t * 28.0).exp() * 0.35;
        sonar_clap.push((noise * burst + ping).clamp(-0.95, 0.95));
    }

    ShowcaseAudioClips {
        steam_hiss: ctx.register_audio_pcm_48k(steam_hiss),
        footstep_cadence: ctx.register_audio_pcm_48k(footstep_cadence),
        sonar_beacon: ctx.register_audio_pcm_48k(sonar_beacon),
        doppler_drone: ctx.register_audio_pcm_48k(doppler_drone),
        sonar_clap: ctx.register_audio_pcm_48k(sonar_clap),
    }
}

impl InteractiveShowcase {
    #[must_use]
    pub const fn active_preset(&self) -> ShowcasePreset {
        self.preset
    }

    #[must_use]
    pub const fn glass_ior(&self) -> f32 {
        self.glass_ior
    }

    #[must_use]
    pub fn physics_orb_count(&self) -> usize {
        self.physics_orbs.len()
    }

    fn spawn_prop(
        &mut self,
        ctx: &mut EngineContext,
        pos: Vec3,
        rot: Quat,
        scale: Vec3,
        mesh_id: u32,
        mat_slot: u32,
    ) -> Entity {
        let e = ctx.spawn_lit_mesh(pos, mesh_id);
        if let Some(tr) = ctx.world.transforms.get_mut(e) {
            tr.rotation = rot;
            tr.scale = scale;
        }
        if let Some(r) = ctx.world.renderables.get_mut(e) {
            r.material_slot = mat_slot;
        }
        self.scene_entities.push(e);
        e
    }

    /// Spawns a live 6-DOF `monorok-physics` rigid-body sphere coupled to GPU water ripples & snow tracks!
    pub fn spawn_physics_orb(
        &mut self,
        ctx: &mut EngineContext,
        pos: Vec3,
        velocity: Vec3,
        radius: f32,
        mat_slot: u32,
    ) {
        let r = radius.clamp(0.18, 1.2);
        let e = self.spawn_prop(
            ctx,
            pos,
            Quat::IDENTITY,
            Vec3::splat(r * 2.0),
            self.meshes.sphere,
            mat_slot,
        );
        ctx.world.init_resource::<PhysicsWorld>();
        let Some(pw) = ctx.world.resource_mut::<PhysicsWorld>() else {
            return;
        };
        let body = pw.add_shaped_body(
            RigidBodyDesc {
                position: pos,
                velocity,
                half_extents: Vec3::splat(r),
                inv_mass: 1.0 / 6.5,
                restitution: 0.62,
                friction: 0.28,
            },
            ColliderShape::Sphere { radius: r },
        );
        self.physics_orbs.push(PhysicsOrbEntry {
            entity: e,
            body,
            radius: r,
            prev_vy: velocity.y,
        });
    }

    fn drop_interactive_orb(&mut self, ctx: &mut EngineContext) {
        let (sin_p, cos_p) = self.cam_pitch.sin_cos();
        let (sin_y, cos_y) = self.cam_yaw.sin_cos();
        let fwd = Vec3::new(sin_y * cos_p, sin_p, -cos_y * cos_p).normalize_or_zero();
        let spawn_pos = (ctx.environment.camera_eye + fwd * 2.6 + Vec3::Y * 0.9)
            .max(Vec3::new(-9.0, 0.8, -10.0));
        let mat = if (self.physics_orbs.len() & 1) == 0 {
            self.mats.iridescent_scarab
        } else {
            self.mats.clear_glass
        };
        self.spawn_physics_orb(
            ctx,
            spawn_pos,
            Vec3::new(fwd.x * 3.4, -1.4, fwd.z * 3.4),
            0.42,
            mat,
        );
        ctx.play_sfx_3d(AudioClipId::CHIME_PING, spawn_pos, Vec3::ZERO, -6.0);
    }

    #[allow(clippy::too_many_arguments)]
    fn add_point_light(
        &mut self,
        ctx: &mut EngineContext,
        pos: Vec3,
        color: Vec3,
        lumens: f32,
        range_m: f32,
        orbit_radius: f32,
        orbit_speed: f32,
        phase: f32,
    ) {
        let e = ctx.spawn_point_light(
            pos,
            PointLight {
                color,
                intensity_lumens: lumens * self.light_power_scale,
                range_m,
                source_radius_m: 0.07,
                cast_shadows: true,
            },
        );
        self.scene_entities.push(e);
        self.dynamic_lights.push(DynamicLightEntry {
            entity: e,
            base_pos: pos,
            base_lumens: lumens,
            orbit_radius,
            orbit_speed,
            phase,
            is_spot: false,
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn add_spot_light(
        &mut self,
        ctx: &mut EngineContext,
        pos: Vec3,
        dir: Vec3,
        color: Vec3,
        lumens: f32,
        range_m: f32,
        inner_cone: f32,
        outer_cone: f32,
    ) {
        let e = ctx.spawn_spot_light(
            pos,
            dir,
            SpotLight {
                color,
                intensity_lumens: lumens * self.light_power_scale,
                range_m,
                inner_cone_rad: inner_cone,
                outer_cone_rad: outer_cone,
                source_radius_m: 0.05,
                cast_shadows: true,
            },
        );
        self.scene_entities.push(e);
        self.dynamic_lights.push(DynamicLightEntry {
            entity: e,
            base_pos: pos,
            base_lumens: lumens,
            orbit_radius: 0.0,
            orbit_speed: 0.0,
            phase: 0.0,
            is_spot: true,
        });
    }

    fn spawn_static_wall(
        &mut self,
        ctx: &mut EngineContext,
        pos: Vec3,
        scale: Vec3,
        mat_slot: u32,
        record_walk_collider: bool,
    ) -> (Entity, BodyHandle) {
        let ent = self.spawn_prop(ctx, pos, Quat::IDENTITY, scale, self.meshes.cube, mat_slot);
        let half = scale * 0.5;
        ctx.world.init_resource::<PhysicsWorld>();
        let body = ctx
            .world
            .resource_mut::<PhysicsWorld>()
            .expect("PhysicsWorld resource")
            .add_body(RigidBodyDesc {
                position: pos,
                velocity: Vec3::ZERO,
                half_extents: half,
                inv_mass: 0.0,
                restitution: 0.45,
                friction: 0.55,
            });
        if record_walk_collider {
            self.wall_aabbs.push((pos - half, pos + half));
        }
        (ent, body)
    }

    fn spawn_spatial_emitter_beacon(
        &mut self,
        ctx: &mut EngineContext,
        pos: Vec3,
        clip: AudioClipId,
        gain_db: f32,
        attenuation: f32,
        orb_mat: u32,
    ) -> Entity {
        let e = self.spawn_prop(
            ctx,
            pos,
            Quat::IDENTITY,
            Vec3::splat(0.46),
            self.meshes.sphere,
            orb_mat,
        );
        ctx.world.audio_emitters.insert(
            e,
            AudioEmitter {
                bus_id: 2, // Sfx bus
                gain_db,
                occluded: false,
                attenuation,
            },
        );
        ctx.world.insert_custom(e, AudioClipBinding(clip));
        e
    }

    fn toggle_tunnel_bulkhead_door(&mut self, ctx: &mut EngineContext) {
        if self.preset != ShowcasePreset::AcousticTunnels {
            self.fire_sonar_clap(ctx);
            return;
        }
        self.tunnel_door_open = !self.tunnel_door_open;
        let target_x = if self.tunnel_door_open { 3.15 } else { 0.0 };
        let door_pos = Vec3::new(target_x, 1.8, -2.5);
        if let Some(ent) = self.tunnel_door_entity {
            if let Some(tr) = ctx.world.transforms.get_mut(ent) {
                tr.position = door_pos;
            }
        }
        if let Some(bh) = self.tunnel_door_body {
            if let Some(pw) = ctx.world.resource_mut::<PhysicsWorld>() {
                if let Some(b) = pw.body_mut(bh) {
                    b.position = door_pos;
                    b.prev_position = door_pos;
                }
            }
        }
        ctx.set_acoustic_portal_open(10, self.tunnel_door_open);
        let _ = self
            .local_portal_graph
            .set_portal_open(10, self.tunnel_door_open);
        self.local_portal_graph.mark_visibility_dirty();
        self.rebuild_tunnel_navmesh_obstacles();
        let door_sound_pos = Vec3::new(0.0, 1.6, -2.5);
        ctx.play_sfx_3d(AudioClipId::MODAL_METAL, door_sound_pos, Vec3::ZERO, -1.5);
        ctx.push_surface_stamp(SurfaceInteractionStamp::sonar_wavefront(
            door_sound_pos,
            18.0,
            0.75,
        ));
        self.emit_ai_acoustic_stimulus(
            ctx,
            door_sound_pos,
            74.0,
            AcousticStimulusKind::DoorMechanism,
        );
    }

    fn fire_sonar_clap(&mut self, ctx: &mut EngineContext) {
        let (sin_p, cos_p) = self.cam_pitch.sin_cos();
        let (sin_y, cos_y) = self.cam_yaw.sin_cos();
        let fwd = Vec3::new(sin_y * cos_p, sin_p, -cos_y * cos_p).normalize_or_zero();
        let src = ctx.environment.camera_eye + fwd * 1.4;
        ctx.play_sfx_3d(self.audio_clips.sonar_clap, src, Vec3::ZERO, 0.0);
        ctx.push_surface_stamp(SurfaceInteractionStamp::sonar_wavefront(src, 26.0, 1.0));
        self.emit_ai_acoustic_stimulus(ctx, src, 84.0, AcousticStimulusKind::SonarClap);
    }

    fn emit_ai_acoustic_stimulus(
        &mut self,
        ctx: &mut EngineContext,
        source_pos: Vec3,
        power_db: f32,
        kind: AcousticStimulusKind,
    ) {
        if self.preset != ShowcasePreset::AcousticTunnels || self.sentinel_body_entity.is_none() {
            return;
        }
        let agent_pos = self.sentinel_pos + Vec3::Y * 1.5;
        let agent_right = Vec3::new(self.sentinel_yaw.cos(), 0.0, self.sentinel_yaw.sin());
        let pw_opt = ctx.world.resource::<PhysicsWorld>();
        let prop = self.local_portal_graph.solve_propagation_with_material(
            agent_pos,
            agent_right,
            source_pos,
            AcousticMaterial::Stone,
            |o, d| {
                let delta = d - o;
                let dist = delta.length();
                dist > 0.06
                    && pw_opt.is_some_and(|pw| pw.cast_ray(o, delta / dist, dist - 0.03).is_some())
            },
        );
        let dist_loss_db = 20.0 * (1.0 + prop.path_distance_m * 0.42).log10();
        let diff_loss_db = -20.0 * prop.dry_transmission_gain.max(0.02).log10();
        let sealed_penalty_db = if prop.sealed { 22.0 } else { 0.0 };
        let perceived_db = power_db - dist_loss_db - diff_loss_db - sealed_penalty_db;
        // Portal mouth nearest the sentinel (`waypoints[len - 2]`) when the path diffracts.
        let apparent = if prop.portal_hops > 0 && prop.waypoints.len() >= 3 {
            prop.waypoints[prop.waypoints.len() - 2]
        } else {
            source_pos
        };
        let heard = HeardEvent {
            position: apparent,
            true_source: source_pos,
            kind,
            loudness_db: perceived_db,
            portal_hops: prop.portal_hops,
            sealed: prop.sealed,
            arrival_delay_ms: prop.arrival_delay_ms,
        };
        let _ = self.sentinel_sensor.ingest_stimulus(&heard);
        if self.sentinel_sensor.alert_state != self.sentinel_prev_alert {
            let new_state = self.sentinel_sensor.alert_state;
            self.sentinel_prev_alert = new_state;
            match new_state {
                AiAlertState::Hunting => {
                    ctx.play_sfx_3d(
                        AudioClipId::ALERT_PULSE,
                        self.sentinel_pos + Vec3::Y * 1.6,
                        Vec3::ZERO,
                        -1.0,
                    );
                }
                AiAlertState::Suspicious => {
                    ctx.play_sfx_3d(
                        AudioClipId::CHIME_PING,
                        self.sentinel_pos + Vec3::Y * 1.6,
                        Vec3::ZERO,
                        -4.0,
                    );
                }
                AiAlertState::Patrol => {}
            }
        }
    }

    fn rebuild_tunnel_navmesh_obstacles(&mut self) {
        if self.tunnel_navmesh.polys.is_empty() {
            return;
        }
        self.tunnel_navmesh.clear_carved_obstacles();
        for &(bmin, bmax) in &self.wall_aabbs {
            if bmin.y <= 1.2 && bmax.y >= 0.4 {
                let _ = self.tunnel_navmesh.carve_aabb_obstacle(&Aabb {
                    min: bmin - Vec3::new(0.28, 0.5, 0.28),
                    max: bmax + Vec3::new(0.28, 0.5, 0.28),
                });
            }
        }
        if !self.tunnel_door_open {
            let _ = self.tunnel_navmesh.carve_aabb_obstacle(&Aabb {
                min: Vec3::new(-1.8, -0.5, -2.85),
                max: Vec3::new(1.8, 3.8, -2.15),
            });
        }
    }

    fn clear_active_scene(&mut self, ctx: &mut EngineContext) {
        for e in self.scene_entities.drain(..) {
            let _ = ctx.world.despawn(e);
        }
        self.floating_optics.clear();
        self.dynamic_lights.clear();
        self.physics_orbs.clear();
        self.wall_aabbs.clear();
        self.tunnel_door_entity = None;
        self.tunnel_door_body = None;
        self.doppler_drone_entity = None;
        self.sentinel_body_entity = None;
        self.sentinel_halo_entity = None;
        self.sentinel_light_entity = None;
        self.sentinel_sensor = AcousticAiSensor::default();
        self.sentinel_prev_alert = AiAlertState::Patrol;
        self.tunnel_navmesh = NavMesh::new();
        self.flashlight_entity = None;
        self.echolocation_dark_mode = false;
        self.viz_path_orbs.clear();
        self.local_portal_graph.clear();
        self.last_acoustic_hud.clear();
        ctx.assets.clear_surface_stamps();
        ctx.assets.set_fog_volumes(Vec::new());
        ctx.clear_reverb_zones();
        ctx.set_acoustic_portals(Vec::new());

        let mut pw = PhysicsWorld::new();
        // Static ground slab with top surface at `y = 0.0`.
        let _ = pw.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, -1.0, -2.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(28.0, 1.0, 28.0),
            inv_mass: 0.0,
            restitution: 0.55,
            friction: 0.35,
        });
        ctx.world.insert_resource(pw);
    }

    fn sync_optical_materials(&self, ctx: &mut EngineContext) {
        let mut clear = RuntimeMaterialDesc::dielectric_glass(
            [0.96, 0.99, 1.0],
            self.glass_ior,
            self.glass_roughness,
            0.05,
        );
        clear.spectral_dispersion = self.spectral_dispersion;
        clear.thin_film_iridescence = (self.thin_film_iridescence * 0.25).clamp(0.0, 0.45);
        clear.thin_film_thickness_nm = 440.0;
        let _ = ctx.assets.update_material(self.mats.clear_glass, clear);

        let mut water = RuntimeMaterialDesc::dielectric_glass(
            [0.84, 0.96, 1.0],
            (self.glass_ior * 0.88).clamp(1.03, 2.40),
            self.glass_roughness,
            0.06,
        );
        water.spectral_dispersion = (self.spectral_dispersion * 0.78).clamp(0.0, 1.0);
        let _ = ctx.assets.update_material(self.mats.water_glass, water);

        let mut amber = RuntimeMaterialDesc::dielectric_glass(
            [1.0, 0.80, 0.52],
            (self.glass_ior * 1.03).clamp(1.05, 2.50),
            (self.glass_roughness + 0.01).min(0.50),
            0.08,
        );
        amber.spectral_dispersion = (self.spectral_dispersion * 1.1).clamp(0.0, 1.0);
        let _ = ctx.assets.update_material(self.mats.amber_goblet, amber);

        let _ = ctx.assets.update_material(
            self.mats.iridescent_scarab,
            RuntimeMaterialDesc::iridescent_metal(
                [0.86, 0.92, 0.98],
                0.065,
                self.thin_film_iridescence,
                475.0,
            ),
        );
        let mut copper = RuntimeMaterialDesc::mirror_metal([0.96, 0.62, 0.40], 0.085);
        copper.thin_film_iridescence = (self.thin_film_iridescence * 0.42).clamp(0.0, 1.0);
        copper.thin_film_thickness_nm = 530.0;
        let _ = ctx
            .assets
            .update_material(self.mats.copper_reflector, copper);
    }

    fn update_sun_vector(&self, ctx: &mut EngineContext) {
        let elev = self.sun_elevation_deg.to_radians();
        let (sin_e, cos_e) = elev.sin_cos();
        let (sin_a, cos_a) = self.sun_azimuth_rad.sin_cos();
        let to_sun = Vec3::new(cos_e * sin_a, sin_e, cos_e * cos_a).normalize_or_zero();
        ctx.environment.sun_direction = -to_sun;
        let sunset = (1.0 - (self.sun_elevation_deg / 42.0)).clamp(0.0, 1.0);
        ctx.environment.sun_color = Vec3::new(1.0, 0.96 - sunset * 0.28, 0.90 - sunset * 0.52);
    }

    #[allow(clippy::too_many_lines)]
    fn build_acoustic_tunnels_scene(&mut self, ctx: &mut EngineContext) {
        ctx.environment.weather_mode = WeatherMode::Clear;
        ctx.environment.weather_intensity = 0.0;
        ctx.environment.sky_intensity = 0.06;
        ctx.environment.sun_illuminance_lux = 0.0;
        ctx.environment.volumetric_fog_density = 0.009;
        ctx.environment.god_ray_intensity = 1.25;
        ctx.environment.camera_eye = Vec3::new(0.0, 1.68, 6.8);
        ctx.environment.fov_y_degrees = 68.0;
        self.cam_yaw = 0.0;
        self.cam_pitch = -0.06;
        self.tunnel_door_open = false;

        // Floor + Low Corridor Ceiling (`y = 3.6m`) + High North Rotunda Vault Ceiling (`y = 5.6m`).
        self.spawn_prop(
            ctx,
            Vec3::new(0.0, -0.25, -4.5),
            Quat::IDENTITY,
            Vec3::new(22.0, 0.5, 28.0),
            self.meshes.cube,
            self.mats.checker_floor,
        );
        let _ = self.spawn_static_wall(
            ctx,
            Vec3::new(0.0, 3.85, 0.2),
            Vec3::new(20.0, 0.5, 18.0),
            self.mats.stone_wall,
            false,
        );
        let _ = self.spawn_static_wall(
            ctx,
            Vec3::new(0.0, 5.85, -13.5),
            Vec3::new(20.0, 0.5, 9.8),
            self.mats.stone_wall,
            false,
        );
        let _ = self.spawn_static_wall(
            ctx,
            Vec3::new(0.0, 4.75, -8.8),
            Vec3::new(20.0, 1.9, 0.5),
            self.mats.stone_wall,
            false,
        );

        // Outer Subterranean Perimeter Walls + North Rotunda Standing Mirror!
        for (pos, scale) in [
            (Vec3::new(-9.2, 2.8, -4.5), Vec3::new(0.6, 6.2, 26.5)),
            (Vec3::new(9.2, 2.8, -4.5), Vec3::new(0.6, 6.2, 26.5)),
            (Vec3::new(0.0, 2.8, 8.4), Vec3::new(19.0, 6.2, 0.6)),
            (Vec3::new(0.0, 2.8, -17.4), Vec3::new(19.0, 6.2, 0.6)),
        ] {
            let _ = self.spawn_static_wall(ctx, pos, scale, self.mats.stone_wall, true);
        }
        self.spawn_prop(
            ctx,
            Vec3::new(0.0, 2.5, -16.95),
            Quat::IDENTITY,
            Vec3::new(6.8, 4.6, 0.16),
            self.meshes.cube,
            self.mats.standing_mirror,
        );

        // West & East Massive Stone Core Blocks creating 3 parallel subterranean routes:
        // 1) West L-Bend Maintenance Tunnel (`x = -8.9 .. -4.8`)
        // 2) Central Spine Observation Tunnel (`x = -1.7 .. +1.7`, gated by Sliding Bulkhead Door!)
        // 3) East Double-Chicane Baffle Corridor (`x = +4.8 .. +8.9`)
        let _ = self.spawn_static_wall(
            ctx,
            Vec3::new(-3.25, 1.8, -3.4),
            Vec3::new(3.1, 3.6, 9.8),
            self.mats.stone_wall,
            true,
        );
        let _ = self.spawn_static_wall(
            ctx,
            Vec3::new(3.25, 1.8, -3.4),
            Vec3::new(3.1, 3.6, 9.8),
            self.mats.stone_wall,
            true,
        );

        // Architectural tunnel ribs along the West Maintenance Tunnel (`x = -8.6` & `x = -5.0`).
        for z in [1.2_f32, -2.7, -6.6] {
            self.spawn_prop(
                ctx,
                Vec3::new(-8.65, 1.8, z),
                Quat::IDENTITY,
                Vec3::new(0.35, 3.6, 0.35),
                self.meshes.cylinder,
                self.mats.brushed_steel,
            );
        }

        // Staggered Chicane Stone Baffle Walls inside the East Corridor (`2`-bend acoustic weave!).
        let _ = self.spawn_static_wall(
            ctx,
            Vec3::new(5.90, 1.8, 0.2),
            Vec3::new(2.2, 3.6, 0.55),
            self.mats.stone_wall,
            true,
        );
        let _ = self.spawn_static_wall(
            ctx,
            Vec3::new(7.80, 1.8, -4.2),
            Vec3::new(2.2, 3.6, 0.55),
            self.mats.stone_wall,
            true,
        );

        // Interactive Central Sliding Acoustic Bulkhead Door (`G` key toggles Open <-> Closed!).
        let (door_ent, door_bh) = self.spawn_static_wall(
            ctx,
            Vec3::new(0.0, 1.8, -2.5),
            Vec3::new(3.4, 3.6, 0.44),
            self.mats.copper_reflector,
            false,
        );
        self.tunnel_door_entity = Some(door_ent);
        self.tunnel_door_body = Some(door_bh);

        // Decorative Glass Acoustic Observation Window beside North Rotunda pedestal!
        self.spawn_prop(
            ctx,
            Vec3::new(0.0, 0.55, -13.0),
            Quat::IDENTITY,
            Vec3::new(1.5, 1.1, 1.5),
            self.meshes.cylinder,
            self.mats.sculpted_gold,
        );
        self.spawn_prop(
            ctx,
            Vec3::new(0.0, 1.75, -13.0),
            Quat::IDENTITY,
            Vec3::splat(1.15),
            self.meshes.sphere,
            self.mats.clear_glass,
        );

        // Build walkable subterranean `NavMesh` & auto-extract doorway/corridor `AcousticPortal`s!
        let hf = HeightFieldCollider::new(21, 29, 1.0, &[0.0; 21 * 29]);
        let mut nav = NavMesh::build_from_heightfield(&hf, &NavMeshBuildConfig::default());
        // Shift heightfield navmesh center from `(0, 0, 0)` to `(0, 0, -4.5)` covering `z in [-18.5, 9.5]`.
        for poly in &mut nav.polys {
            poly.center.z -= 4.5;
            for v in &mut poly.vertices {
                v.z -= 4.5;
            }
        }
        self.tunnel_navmesh = nav;
        self.rebuild_tunnel_navmesh_obstacles();

        let mut portals = extract_portals_from_wall_aabbs(
            Vec3::new(-9.0, 0.0, -17.0),
            Vec3::new(9.0, 4.0, 8.0),
            &self.wall_aabbs,
            1.5,
        );
        for np in self.tunnel_navmesh.extract_acoustic_portals(4.6, 2.4, 1.5) {
            if portals.len() < 48
                && !portals
                    .iter()
                    .any(|p| (p.position - np.position).length_sq() < 2.2 * 2.2)
            {
                portals.push(AcousticPortal::new(np.id, np.position, np.half_width));
            }
        }
        // Remove any auto-portal overlapping the dynamic Bulkhead Door (`id = 10` at `(0, 1.5, -2.5)`),
        // then insert explicit key junction portals + gateable Bulkhead Door `id = 10`!
        portals.retain(|p| (p.position - Vec3::new(0.0, 1.5, -2.5)).length_sq() > 2.0 * 2.0);
        for fixed in [
            AcousticPortal::new(1, Vec3::new(-5.8, 1.5, 2.2), 1.3),
            AcousticPortal::new(2, Vec3::new(-6.8, 1.5, -3.4), 1.3),
            AcousticPortal::new(3, Vec3::new(-5.8, 1.5, -8.8), 1.3),
            AcousticPortal::new(4, Vec3::new(5.8, 1.5, 2.2), 1.3),
            AcousticPortal::new(5, Vec3::new(8.0, 1.5, 0.2), 0.85),
            AcousticPortal::new(6, Vec3::new(5.7, 1.5, -4.2), 0.85),
            AcousticPortal::new(7, Vec3::new(5.8, 1.5, -8.8), 1.3),
            AcousticPortal::new(10, Vec3::new(0.0, 1.5, -2.5), 1.4),
            AcousticPortal::new(11, Vec3::new(0.0, 1.5, -8.6), 1.4),
        ] {
            portals.retain(|p| (p.position - fixed.position).length_sq() > 1.6 * 1.6);
            portals.push(fixed);
        }
        portals.truncate(monorok_audio::MAX_ACOUSTIC_PORTALS);
        for p in &mut portals {
            if p.id == 10 {
                p.open = self.tunnel_door_open;
            }
        }
        self.local_portal_graph = AcousticPortalGraph::from_portals(portals.clone());
        ctx.set_acoustic_portals(portals);
        self.flashlight_on = true;

        // Spawn Patrolling `AcousticAiSensor` Subterranean Sentinel Construct (`Thief`/`Alien` AI)!
        self.sentinel_pos = Vec3::new(-5.8, 0.0, -11.2);
        self.sentinel_yaw = 1.57;
        self.sentinel_patrol_idx = 0;
        self.sentinel_sensor = AcousticAiSensor::new(31.0, 56.0);
        let s_body = self.spawn_prop(
            ctx,
            self.sentinel_pos + Vec3::Y * 0.95,
            Quat::IDENTITY,
            Vec3::new(0.68, 1.55, 0.68),
            self.meshes.cylinder,
            self.mats.brushed_steel,
        );
        let s_halo = self.spawn_prop(
            ctx,
            self.sentinel_pos + Vec3::Y * 1.98,
            Quat::IDENTITY,
            Vec3::splat(0.42),
            self.meshes.sphere,
            self.mats.emissive_cyan,
        );
        let s_light = ctx.spawn_spot_light(
            self.sentinel_pos + Vec3::Y * 1.65,
            Vec3::X,
            SpotLight {
                color: Vec3::new(0.35, 0.90, 1.0),
                intensity_lumens: 38.0,
                range_m: 16.0,
                inner_cone_rad: 0.16,
                outer_cone_rad: 0.44,
                source_radius_m: 0.06,
                cast_shadows: true,
            },
        );
        self.scene_entities.push(s_light);
        self.sentinel_body_entity = Some(s_body);
        self.sentinel_halo_entity = Some(s_halo);
        self.sentinel_light_entity = Some(s_light);

        // Spawn First-Person Handheld Volumetric Flashlight (`L` toggles)!
        let fl_ent = ctx.spawn_spot_light(
            ctx.environment.camera_eye,
            Vec3::NEG_Z,
            SpotLight {
                color: Vec3::new(1.0, 0.94, 0.82),
                intensity_lumens: 58.0,
                range_m: 24.0,
                inner_cone_rad: 0.15,
                outer_cone_rad: 0.42,
                source_radius_m: 0.04,
                cast_shadows: true,
            },
        );
        self.scene_entities.push(fl_ent);
        self.flashlight_entity = Some(fl_ent);

        // Register 3 Distinct 3D Reverb Volumes (`Entry Gallery`, `Slapback Tunnels`, `Echo Rotunda`)!
        ctx.add_reverb_zone(ReverbZone3D {
            center: Vec3::new(0.0, 1.8, 5.5),
            half_extents: Vec3::new(8.5, 2.0, 2.8),
            blend_margin_m: 1.5,
            wet_mix: 0.34,
            feedback: 0.70,
            priority: 1,
        });
        ctx.add_reverb_zone(ReverbZone3D {
            center: Vec3::new(-6.8, 1.8, -2.7),
            half_extents: Vec3::new(2.2, 1.9, 6.2),
            blend_margin_m: 1.4,
            wet_mix: 0.54,
            feedback: 0.78,
            priority: 2,
        });
        ctx.add_reverb_zone(ReverbZone3D {
            center: Vec3::new(6.8, 1.8, -2.7),
            half_extents: Vec3::new(2.2, 1.9, 6.2),
            blend_margin_m: 1.4,
            wet_mix: 0.56,
            feedback: 0.80,
            priority: 2,
        });
        ctx.add_reverb_zone(ReverbZone3D {
            center: Vec3::new(0.0, 2.8, -13.2),
            half_extents: Vec3::new(8.8, 3.0, 4.2),
            blend_margin_m: 2.2,
            wet_mix: 0.84,
            feedback: 0.91,
            priority: 3,
        });

        // 4 Spatial Sound Propagation Test Sources:
        // (1) West Tunnel Steam Valve (`(-6.8, 1.4, -2.7)` — broadband hiss for corner lowpass!)
        let _ = self.spawn_spatial_emitter_beacon(
            ctx,
            Vec3::new(-6.8, 1.45, -2.7),
            self.audio_clips.steam_hiss,
            -2.5,
            0.09,
            self.mats.emissive_cyan,
        );
        // (2) East Chicane Echoing Boot/Anvil Cadence (`(6.8, 1.1, -6.2)` — behind 2 stone baffles!)
        let _ = self.spawn_spatial_emitter_beacon(
            ctx,
            Vec3::new(6.8, 1.15, -6.2),
            self.audio_clips.footstep_cadence,
            -1.0,
            0.08,
            self.mats.emissive_magenta,
        );
        // (3) North Rotunda Harmonic Sonar Core (`(0.0, 1.75, -13.0)` — gated by Bulkhead Door `G`!)
        let _ = self.spawn_spatial_emitter_beacon(
            ctx,
            Vec3::new(0.0, 2.55, -13.0),
            self.audio_clips.sonar_beacon,
            0.5,
            0.06,
            self.mats.emissive_orb,
        );
        // (4) Patrolling Cross-Tunnel Doppler Drone (`z = -10.2`, shuttling `-6.5 <-> +6.5`!)
        let drone = self.spawn_spatial_emitter_beacon(
            ctx,
            Vec3::new(0.0, 1.95, -10.2),
            self.audio_clips.doppler_drone,
            -4.5,
            0.08,
            self.mats.iridescent_scarab,
        );
        ctx.world
            .velocities
            .insert(drone, Velocity::from_linear(Vec3::ZERO));
        self.doppler_drone_entity = Some(drone);

        // Pre-spawn 6 glowing 3D Wavefront Path Indicator Orbs (`V` toggles visibility)!
        for _ in 0..6 {
            let p_orb = self.spawn_prop(
                ctx,
                Vec3::new(0.0, -10.0, 0.0),
                Quat::IDENTITY,
                Vec3::splat(0.22),
                self.meshes.sphere,
                self.mats.emissive_cyan,
            );
            self.viz_path_orbs.push(p_orb);
        }

        // Atmospheric Subterranean Sconce & Vault Lighting (`ReSTIR DI` + `ReSTIR GI` + Volumetric Shafts)!
        self.add_point_light(
            ctx,
            Vec3::new(0.0, 2.85, 5.2),
            Vec3::new(1.0, 0.76, 0.42),
            28.0,
            15.0,
            0.0,
            0.0,
            0.0,
        );
        self.add_point_light(
            ctx,
            Vec3::new(-6.8, 2.6, 2.5),
            Vec3::new(0.35, 0.85, 1.0),
            24.0,
            14.0,
            0.0,
            0.0,
            0.0,
        );
        self.add_point_light(
            ctx,
            Vec3::new(-6.8, 2.6, -6.5),
            Vec3::new(0.25, 0.78, 1.0),
            26.0,
            14.0,
            0.0,
            0.0,
            0.0,
        );
        self.add_point_light(
            ctx,
            Vec3::new(6.8, 2.6, 2.5),
            Vec3::new(1.0, 0.55, 0.85),
            24.0,
            14.0,
            0.0,
            0.0,
            0.0,
        );
        self.add_point_light(
            ctx,
            Vec3::new(6.8, 2.6, -6.5),
            Vec3::new(1.0, 0.48, 0.78),
            26.0,
            14.0,
            0.0,
            0.0,
            0.0,
        );
        self.add_point_light(
            ctx,
            Vec3::new(0.0, 2.6, -0.5),
            Vec3::new(1.0, 0.68, 0.30),
            22.0,
            12.0,
            0.0,
            0.0,
            0.0,
        );
        self.add_point_light(
            ctx,
            Vec3::new(0.0, 4.4, -12.8),
            Vec3::new(0.65, 0.88, 1.0),
            48.0,
            20.0,
            0.0,
            0.0,
            0.0,
        );

        // Localized 3D froxel volumetric fog pockets for the damp subterranean corridors & vents!
        ctx.assets.set_fog_volumes(vec![
            GpuFogVolume {
                center_radius: [0.0, 1.7, -4.5, 1.6],
                half_extents_shape: [9.2, 2.4, 12.5, 1.0],
                albedo_density: [0.76, 0.84, 0.90, 0.018],
                emissive_anisotropy: [0.0, 0.0, 0.0, 0.62],
            },
            GpuFogVolume::sphere(
                Vec3::new(-6.8, 1.4, -2.7),
                2.8,
                [0.65, 0.92, 1.0],
                0.065,
                [0.018, 0.075, 0.11],
                0.55,
            ),
            GpuFogVolume::sphere(
                Vec3::new(6.8, 1.3, -6.2),
                2.5,
                [0.95, 0.62, 0.88],
                0.055,
                [0.075, 0.020, 0.065],
                0.50,
            ),
            GpuFogVolume::sphere(
                Vec3::new(0.0, 2.2, -13.0),
                4.2,
                [0.75, 0.88, 1.0],
                0.042,
                [0.024, 0.040, 0.065],
                0.68,
            ),
        ]);
    }

    #[allow(clippy::too_many_lines)]
    pub fn load_preset(&mut self, ctx: &mut EngineContext, preset: ShowcasePreset) {
        self.clear_active_scene(ctx);
        self.preset = preset;
        ctx.environment.sky_intensity = 0.85;
        ctx.environment.fov_y_degrees = 60.0;
        ctx.environment.rain_wetness_override = -1.0;
        ctx.environment.puddle_coverage_override = -1.0;
        ctx.environment.wind_velocity = [0.0, 0.0];
        ctx.environment.wind_gust_strength = 0.0;

        if preset == ShowcasePreset::AcousticTunnels {
            if !self.music_muted_for_acoustics {
                ctx.stop_music(0.25);
                self.music_muted_for_acoustics = true;
            }
        } else if self.music_muted_for_acoustics {
            ctx.play_music_loop(AudioClipId::WARM_PAD_LOOP, -10.0, 0.6);
            self.music_muted_for_acoustics = false;
        }

        match preset {
            ShowcasePreset::OpticsAndCornellLab => {
                ctx.environment.weather_mode = WeatherMode::Clear;
                ctx.environment.weather_intensity = 0.0;
                ctx.environment.sun_illuminance_lux = 108_000.0;
                ctx.environment.volumetric_fog_density = 0.0055;
                ctx.environment.god_ray_intensity = 0.95;
                self.sun_elevation_deg = 48.0;
                self.sun_azimuth_rad = 0.52;
                ctx.environment.camera_eye = Vec3::new(0.0, 2.75, 5.8);
                self.cam_yaw = 0.0;
                self.cam_pitch = -0.24;

                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, -0.25, -2.5),
                    Quat::IDENTITY,
                    Vec3::new(14.0, 0.5, 14.0),
                    self.meshes.cube,
                    self.mats.checker_floor,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 0.04, -2.2),
                    Quat::IDENTITY,
                    Vec3::new(6.8, 0.08, 3.2),
                    self.meshes.cube,
                    self.mats.matte_white,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(-5.6, 2.6, -2.5),
                    Quat::IDENTITY,
                    Vec3::new(0.35, 5.6, 12.0),
                    self.meshes.cube,
                    self.mats.cornell_red,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(5.6, 2.6, -2.5),
                    Quat::IDENTITY,
                    Vec3::new(0.35, 5.6, 12.0),
                    self.meshes.cube,
                    self.mats.cornell_green,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 2.5, -7.8),
                    Quat::IDENTITY,
                    Vec3::new(7.5, 4.8, 0.22),
                    self.meshes.cube,
                    self.mats.standing_mirror,
                );

                // Floating dispersive optical row casting true photon-splatted spectral caustics!
                let s_ent = self.spawn_prop(
                    ctx,
                    Vec3::new(-2.1, 1.35, -2.1),
                    Quat::IDENTITY,
                    Vec3::splat(1.0),
                    self.meshes.sphere,
                    self.mats.clear_glass,
                );
                let c_ent = self.spawn_prop(
                    ctx,
                    Vec3::new(-0.7, 1.35, -2.1),
                    Quat::from_rotation_y(0.35),
                    Vec3::splat(0.86),
                    self.meshes.cube,
                    self.mats.water_glass,
                );
                let l_ent = self.spawn_prop(
                    ctx,
                    Vec3::new(0.75, 1.35, -2.1),
                    Quat::from_axis_angle(Vec3::X, 0.22),
                    Vec3::splat(1.0),
                    self.meshes.lens,
                    self.mats.clear_glass,
                );
                let _ = self.spawn_prop(
                    ctx,
                    Vec3::new(2.15, 0.68, -2.0),
                    Quat::IDENTITY,
                    Vec3::splat(1.0),
                    self.meshes.goblet,
                    self.mats.amber_goblet,
                );
                self.floating_optics
                    .push((s_ent, Vec3::new(-2.1, 1.35, -2.1), 0.0));
                self.floating_optics
                    .push((c_ent, Vec3::new(-0.7, 1.35, -2.1), 1.4));
                self.floating_optics
                    .push((l_ent, Vec3::new(0.75, 1.35, -2.1), 2.8));

                // Foreground multi-lobe + Belcour-Barla Airy Thin-Film Iridescent Scarab Orb!
                self.spawn_prop(
                    ctx,
                    Vec3::new(-3.2, 0.55, -0.5),
                    Quat::IDENTITY,
                    Vec3::splat(1.05),
                    self.meshes.sphere,
                    self.mats.crimson_clearcoat,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 0.52, -0.15),
                    Quat::IDENTITY,
                    Vec3::splat(0.96),
                    self.meshes.sphere,
                    self.mats.iridescent_scarab,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(3.2, 0.55, -0.5),
                    Quat::IDENTITY,
                    Vec3::splat(1.05),
                    self.meshes.sphere,
                    self.mats.emerald_velvet,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(-3.4, 0.9, -4.6),
                    Quat::IDENTITY,
                    Vec3::new(0.9, 1.8, 0.9),
                    self.meshes.cylinder,
                    self.mats.sculpted_gold,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(-3.4, 2.35, -4.6),
                    Quat::IDENTITY,
                    Vec3::splat(0.95),
                    self.meshes.sphere,
                    self.mats.clear_glass,
                );

                self.spawn_prop(
                    ctx,
                    Vec3::new(3.3, 0.42, -4.4),
                    Quat::IDENTITY,
                    Vec3::new(0.42, 0.84, 0.42),
                    self.meshes.cylinder,
                    self.mats.subsurface_wax,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(3.3, 0.62, -4.4),
                    Quat::from_rotation_y(0.28),
                    Vec3::splat(1.22),
                    self.meshes.cube,
                    self.mats.clear_glass,
                );

                self.add_point_light(
                    ctx,
                    Vec3::new(3.3, 1.05, -4.4),
                    Vec3::new(1.0, 0.66, 0.25),
                    24.0,
                    14.0,
                    0.08,
                    2.6,
                    0.0,
                );
                self.add_point_light(
                    ctx,
                    Vec3::new(0.0, 3.1, -1.2),
                    Vec3::new(1.0, 0.88, 0.72),
                    20.0,
                    18.0,
                    2.4,
                    0.85,
                    1.2,
                );
                self.add_spot_light(
                    ctx,
                    Vec3::new(-3.8, 4.4, 0.8),
                    Vec3::new(0.58, -0.74, -0.45),
                    Vec3::new(1.0, 0.82, 0.56),
                    42.0,
                    22.0,
                    0.20,
                    0.48,
                );
            }
            ShowcasePreset::VolumetricLensBeams => {
                ctx.environment.weather_mode = WeatherMode::OvercastFog;
                ctx.environment.weather_intensity = 0.15;
                ctx.environment.sky_intensity = 0.18;
                ctx.environment.sun_illuminance_lux = 12_000.0;
                ctx.environment.volumetric_fog_density = 0.026;
                ctx.environment.god_ray_intensity = 2.15;
                self.sun_elevation_deg = 28.0;
                self.sun_azimuth_rad = -0.85;
                ctx.environment.camera_eye = Vec3::new(0.0, 2.05, 4.9);
                self.cam_yaw = 0.0;
                self.cam_pitch = -0.14;

                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, -0.25, -2.0),
                    Quat::IDENTITY,
                    Vec3::new(14.0, 0.5, 10.0),
                    self.meshes.cube,
                    self.mats.matte_white,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 2.8, -5.2),
                    Quat::IDENTITY,
                    Vec3::new(12.0, 6.2, 0.3),
                    self.meshes.cube,
                    self.mats.checker_floor,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(3.8, 1.4, -2.6),
                    Quat::from_rotation_y(-0.55),
                    Vec3::new(2.2, 2.8, 0.18),
                    self.meshes.cube,
                    self.mats.copper_reflector,
                );

                let l0 = self.spawn_prop(
                    ctx,
                    Vec3::new(-2.4, 2.25, -1.8),
                    Quat::from_axis_angle(Vec3::Z, -0.68),
                    Vec3::splat(1.25),
                    self.meshes.lens,
                    self.mats.clear_glass,
                );
                let l1 = self.spawn_prop(
                    ctx,
                    Vec3::new(-0.6, 1.35, -1.8),
                    Quat::from_axis_angle(Vec3::Z, 0.45),
                    Vec3::splat(1.15),
                    self.meshes.sphere,
                    self.mats.clear_glass,
                );
                let l2 = self.spawn_prop(
                    ctx,
                    Vec3::new(1.1, 1.55, -1.8),
                    Quat::from_axis_angle(Vec3::X, 0.35),
                    Vec3::splat(1.25),
                    self.meshes.lens,
                    self.mats.water_glass,
                );
                let _ = self.spawn_prop(
                    ctx,
                    Vec3::new(2.3, 0.68, -1.6),
                    Quat::IDENTITY,
                    Vec3::splat(1.1),
                    self.meshes.goblet,
                    self.mats.amber_goblet,
                );
                self.floating_optics
                    .push((l0, Vec3::new(-2.4, 2.25, -1.8), 0.0));
                self.floating_optics
                    .push((l1, Vec3::new(-0.6, 1.35, -1.8), 1.1));
                self.floating_optics
                    .push((l2, Vec3::new(1.1, 1.55, -1.8), 2.2));

                self.add_spot_light(
                    ctx,
                    Vec3::new(-4.5, 4.3, -1.8),
                    Vec3::new(0.74, -0.66, 0.0),
                    Vec3::new(1.0, 0.85, 0.60),
                    75.0,
                    24.0,
                    0.12,
                    0.28,
                );
                self.add_spot_light(
                    ctx,
                    Vec3::new(0.2, 4.6, -1.8),
                    Vec3::new(0.18, -0.96, 0.0),
                    Vec3::new(0.75, 0.90, 1.0),
                    62.0,
                    22.0,
                    0.14,
                    0.30,
                );
                self.add_point_light(
                    ctx,
                    Vec3::new(2.3, 1.9, -1.4),
                    Vec3::new(1.0, 0.65, 0.30),
                    22.0,
                    12.0,
                    0.6,
                    1.2,
                    0.5,
                );

                // Dusty optical-chamber 3D froxel haze volumes for crisp volumetric beam scattering!
                ctx.assets.set_fog_volumes(vec![
                    GpuFogVolume {
                        center_radius: [0.0, 1.85, -1.8, 1.2],
                        half_extents_shape: [5.4, 2.6, 3.2, 1.0],
                        albedo_density: [0.92, 0.90, 0.86, 0.032],
                        emissive_anisotropy: [0.0, 0.0, 0.0, 0.72],
                    },
                    GpuFogVolume::sphere(
                        Vec3::new(2.3, 1.15, -1.6),
                        2.1,
                        [1.0, 0.86, 0.68],
                        0.048,
                        [0.032, 0.018, 0.006],
                        0.64,
                    ),
                ]);
            }
            ShowcasePreset::InfiniteMirrorHall => {
                ctx.environment.weather_mode = WeatherMode::Clear;
                ctx.environment.weather_intensity = 0.0;
                ctx.environment.sun_illuminance_lux = 42_000.0;
                ctx.environment.volumetric_fog_density = 0.004;
                ctx.environment.god_ray_intensity = 0.55;
                self.sun_elevation_deg = 54.0;
                ctx.environment.camera_eye = Vec3::new(-0.55, 1.85, 4.2);
                self.cam_yaw = 0.08;
                self.cam_pitch = -0.06;

                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, -0.25, -1.5),
                    Quat::IDENTITY,
                    Vec3::new(7.0, 0.5, 16.0),
                    self.meshes.cube,
                    self.mats.matte_white,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 4.35, -1.5),
                    Quat::IDENTITY,
                    Vec3::new(7.0, 0.4, 16.0),
                    self.meshes.cube,
                    self.mats.matte_white,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(-3.4, 2.0, -1.5),
                    Quat::IDENTITY,
                    Vec3::new(0.3, 4.6, 16.0),
                    self.meshes.cube,
                    self.mats.matte_white,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(3.4, 2.0, -1.5),
                    Quat::IDENTITY,
                    Vec3::new(0.3, 4.6, 16.0),
                    self.meshes.cube,
                    self.mats.matte_white,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 2.0, -8.8),
                    Quat::IDENTITY,
                    Vec3::new(5.6, 4.1, 0.2),
                    self.meshes.cube,
                    self.mats.standing_mirror,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 2.0, 5.8),
                    Quat::IDENTITY,
                    Vec3::new(5.6, 4.1, 0.2),
                    self.meshes.cube,
                    self.mats.standing_mirror,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(-3.15, 1.9, -2.5),
                    Quat::from_rotation_y(0.06),
                    Vec3::new(0.15, 3.4, 4.5),
                    self.meshes.cube,
                    self.mats.standing_mirror,
                );

                for i in 0..4 {
                    let z = 1.2 - (i as f32) * 2.3;
                    self.spawn_prop(
                        ctx,
                        Vec3::new(0.2, 0.55, z),
                        Quat::IDENTITY,
                        Vec3::new(0.65, 1.1, 0.65),
                        self.meshes.cylinder,
                        self.mats.sculpted_gold,
                    );
                    self.spawn_prop(
                        ctx,
                        Vec3::new(0.2, 1.48, z),
                        Quat::IDENTITY,
                        Vec3::splat(0.75),
                        self.meshes.sphere,
                        if i == 1 {
                            self.mats.iridescent_scarab
                        } else {
                            self.mats.sculpted_gold
                        },
                    );
                    let orb = self.spawn_prop(
                        ctx,
                        Vec3::new(-1.45, 1.25, z - 0.6),
                        Quat::IDENTITY,
                        Vec3::splat(0.72),
                        self.meshes.sphere,
                        self.mats.clear_glass,
                    );
                    self.floating_optics
                        .push((orb, Vec3::new(-1.45, 1.25, z - 0.6), i as f32));
                }
                self.add_point_light(
                    ctx,
                    Vec3::new(2.2, 3.1, 1.0),
                    Vec3::new(1.0, 0.88, 0.68),
                    26.0,
                    16.0,
                    0.4,
                    0.9,
                    0.0,
                );
                self.add_point_light(
                    ctx,
                    Vec3::new(-2.0, 3.1, -3.5),
                    Vec3::new(0.82, 0.92, 1.0),
                    26.0,
                    16.0,
                    0.4,
                    0.9,
                    2.1,
                );
                self.add_point_light(
                    ctx,
                    Vec3::new(1.8, 2.8, -6.8),
                    Vec3::new(1.0, 0.78, 0.48),
                    24.0,
                    15.0,
                    0.3,
                    1.1,
                    4.0,
                );
            }
            ShowcasePreset::TwinSpheresAndCandle => {
                ctx.environment.weather_mode = WeatherMode::GoldenHour;
                ctx.environment.weather_intensity = 0.55;
                ctx.environment.sun_illuminance_lux = 76_000.0;
                ctx.environment.volumetric_fog_density = 0.006;
                ctx.environment.god_ray_intensity = 0.90;
                self.sun_elevation_deg = 28.0;
                self.sun_azimuth_rad = 0.45;
                ctx.environment.camera_eye = Vec3::new(0.0, 1.85, 3.85);
                self.cam_yaw = 0.0;
                self.cam_pitch = -0.16;

                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, -0.25, -1.8),
                    Quat::IDENTITY,
                    Vec3::new(12.0, 0.5, 12.0),
                    self.meshes.cube,
                    self.mats.wood_table,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(-3.8, 2.2, -4.5),
                    Quat::from_rotation_y(0.25),
                    Vec3::new(0.35, 4.6, 7.0),
                    self.meshes.cube,
                    self.mats.cornell_red,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(3.8, 2.2, -4.5),
                    Quat::from_rotation_y(-0.25),
                    Vec3::new(0.35, 4.6, 7.0),
                    self.meshes.cube,
                    self.mats.cornell_green,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 1.8, -5.8),
                    Quat::IDENTITY,
                    Vec3::new(4.8, 3.6, 0.22),
                    self.meshes.cube,
                    self.mats.copper_reflector,
                );

                // Twin large foreground Cauchy-dispersive refractive spheres!
                self.spawn_prop(
                    ctx,
                    Vec3::new(-1.12, 1.02, 0.35),
                    Quat::IDENTITY,
                    Vec3::splat(1.38),
                    self.meshes.sphere,
                    self.mats.water_glass,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(1.12, 1.02, 0.35),
                    Quat::IDENTITY,
                    Vec3::splat(1.38),
                    self.meshes.sphere,
                    self.mats.clear_glass,
                );

                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 0.65, -3.6),
                    Quat::IDENTITY,
                    Vec3::splat(0.62),
                    self.meshes.sphere,
                    self.mats.emissive_orb,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(-1.95, 0.65, -3.2),
                    Quat::IDENTITY,
                    Vec3::splat(1.15),
                    self.meshes.sphere,
                    self.mats.crimson_clearcoat,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(1.45, 0.55, -1.55),
                    Quat::IDENTITY,
                    Vec3::splat(0.88),
                    self.meshes.sphere,
                    self.mats.iridescent_scarab,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(1.95, 0.85, -3.2),
                    Quat::IDENTITY,
                    Vec3::new(0.48, 1.7, 0.48),
                    self.meshes.cylinder,
                    self.mats.brushed_steel,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 0.45, -1.55),
                    Quat::IDENTITY,
                    Vec3::new(0.46, 0.90, 0.46),
                    self.meshes.cylinder,
                    self.mats.subsurface_wax,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 0.68, -1.55),
                    Quat::from_rotation_y(0.42),
                    Vec3::splat(1.32),
                    self.meshes.cube,
                    self.mats.clear_glass,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(-1.45, 0.65, -1.55),
                    Quat::IDENTITY,
                    Vec3::splat(0.95),
                    self.meshes.goblet,
                    self.mats.amber_goblet,
                );

                self.add_point_light(
                    ctx,
                    Vec3::new(0.0, 1.08, -1.55),
                    Vec3::new(1.0, 0.64, 0.22),
                    26.0,
                    14.0,
                    0.06,
                    3.1,
                    0.0,
                );
                self.add_point_light(
                    ctx,
                    Vec3::new(0.0, 0.95, -3.5),
                    Vec3::new(1.0, 0.84, 0.56),
                    34.0,
                    18.0,
                    0.25,
                    0.8,
                    1.5,
                );
            }
            ShowcasePreset::WeatherCourtyard => {
                ctx.environment.weather_mode = WeatherMode::HeavyRain;
                ctx.environment.weather_intensity = 0.84;
                ctx.environment.rain_wetness_override = 0.92;
                ctx.environment.puddle_coverage_override = 0.72;
                ctx.environment.wind_velocity = [2.4, 1.1];
                ctx.environment.wind_gust_strength = 0.65;
                ctx.environment.sun_illuminance_lux = 58_000.0;
                ctx.environment.volumetric_fog_density = 0.012;
                ctx.environment.god_ray_intensity = 1.15;
                self.sun_elevation_deg = 34.0;
                self.sun_azimuth_rad = 0.62;
                ctx.environment.camera_eye = Vec3::new(0.0, 3.1, 7.6);
                self.cam_yaw = 0.0;
                self.cam_pitch = -0.22;

                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, -0.25, -2.5),
                    Quat::IDENTITY,
                    Vec3::new(22.0, 0.5, 22.0),
                    self.meshes.cube,
                    self.mats.checker_floor,
                );
                for side in [-1.0_f32, 1.0_f32] {
                    for idx in 0..4 {
                        let z = 1.5 - (idx as f32) * 3.2;
                        self.spawn_prop(
                            ctx,
                            Vec3::new(side * 5.2, 1.8, z),
                            Quat::IDENTITY,
                            Vec3::new(0.65, 3.6, 0.65),
                            self.meshes.cylinder,
                            self.mats.matte_white,
                        );
                    }
                    self.spawn_prop(
                        ctx,
                        Vec3::new(side * 5.2, 3.85, -3.3),
                        Quat::IDENTITY,
                        Vec3::new(1.1, 0.55, 11.5),
                        self.meshes.cube,
                        self.mats.matte_white,
                    );
                }
                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 0.55, -2.8),
                    Quat::IDENTITY,
                    Vec3::new(2.2, 1.1, 2.2),
                    self.meshes.cylinder,
                    self.mats.sculpted_gold,
                );
                let centerpiece = self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 2.05, -2.8),
                    Quat::IDENTITY,
                    Vec3::splat(1.45),
                    self.meshes.sphere,
                    self.mats.clear_glass,
                );
                self.floating_optics
                    .push((centerpiece, Vec3::new(0.0, 2.05, -2.8), 0.0));
                self.spawn_prop(
                    ctx,
                    Vec3::new(-2.6, 0.72, -1.6),
                    Quat::IDENTITY,
                    Vec3::splat(1.15),
                    self.meshes.sphere,
                    self.mats.crimson_clearcoat,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(2.6, 0.72, -1.6),
                    Quat::IDENTITY,
                    Vec3::splat(1.15),
                    self.meshes.sphere,
                    self.mats.emerald_velvet,
                );
                self.spawn_prop(
                    ctx,
                    Vec3::new(0.0, 2.2, -9.2),
                    Quat::IDENTITY,
                    Vec3::new(7.5, 4.4, 0.25),
                    self.meshes.cube,
                    self.mats.standing_mirror,
                );

                // Courtyard perimeter grass tufts showcasing backlit foliage SSS & wet courtyard edge!
                for side in [-1.0_f32, 1.0_f32] {
                    for idx in 0..8 {
                        let z = 3.2 - (idx as f32) * 1.55;
                        let x_off = ((idx as f32) * 1.7 + side).sin() * 0.42;
                        let yaw = (idx as f32) * 0.95 + side * 0.4;
                        let s = 0.85 + 0.35 * ((idx as f32) * 2.1).cos().abs();
                        self.spawn_prop(
                            ctx,
                            Vec3::new(side * 4.45 + x_off, 0.0, z),
                            Quat::from_rotation_y(yaw),
                            Vec3::new(s, s * 1.05, s),
                            self.meshes.grass_tuft,
                            self.mats.courtyard_foliage,
                        );
                    }
                }
                for gx in [-3.4_f32, -2.2, 2.2, 3.4] {
                    self.spawn_prop(
                        ctx,
                        Vec3::new(gx, 0.0, -8.35),
                        Quat::from_rotation_y(gx * 0.8),
                        Vec3::splat(1.15),
                        self.meshes.grass_tuft,
                        self.mats.courtyard_foliage,
                    );
                }

                // Courtyard low rain-mist sheet + warm lantern vapor halos for 3D froxel fog!
                ctx.assets.set_fog_volumes(vec![
                    GpuFogVolume {
                        center_radius: [0.0, 0.65, -2.5, 1.5],
                        half_extents_shape: [10.0, 1.15, 10.0, 1.0],
                        albedo_density: [0.76, 0.82, 0.90, 0.024],
                        emissive_anisotropy: [0.0, 0.0, 0.0, 0.56],
                    },
                    GpuFogVolume::sphere(
                        Vec3::new(-3.6, 2.0, -1.5),
                        2.6,
                        [1.0, 0.78, 0.52],
                        0.042,
                        [0.036, 0.018, 0.005],
                        0.62,
                    ),
                    GpuFogVolume::sphere(
                        Vec3::new(3.6, 2.0, -1.5),
                        2.6,
                        [1.0, 0.78, 0.52],
                        0.042,
                        [0.036, 0.018, 0.005],
                        0.62,
                    ),
                ]);

                // Live `monorok-physics` bouncing & rolling spheres generating real 3D water wave
                // packets in HeavyRain and carving compressed glazed tracks in SnowBlizzard!
                self.spawn_physics_orb(
                    ctx,
                    Vec3::new(-1.8, 1.45, 1.3),
                    Vec3::new(2.8, -2.6, -1.4),
                    0.46,
                    self.mats.iridescent_scarab,
                );
                self.spawn_physics_orb(
                    ctx,
                    Vec3::new(1.6, 1.95, 0.8),
                    Vec3::new(-2.4, -2.2, 1.5),
                    0.48,
                    self.mats.clear_glass,
                );
                self.spawn_physics_orb(
                    ctx,
                    Vec3::new(-0.35, 0.50, 2.6),
                    Vec3::new(3.6, -0.5, -2.1),
                    0.44,
                    self.mats.sculpted_gold,
                );

                self.add_point_light(
                    ctx,
                    Vec3::new(-3.6, 2.2, -1.5),
                    Vec3::new(1.0, 0.60, 0.20),
                    34.0,
                    18.0,
                    0.5,
                    1.1,
                    0.0,
                );
                self.add_point_light(
                    ctx,
                    Vec3::new(3.6, 2.2, -1.5),
                    Vec3::new(1.0, 0.60, 0.20),
                    34.0,
                    18.0,
                    0.5,
                    1.1,
                    PI,
                );
                self.add_spot_light(
                    ctx,
                    Vec3::new(0.0, 6.2, 1.5),
                    Vec3::new(0.0, -0.82, -0.57),
                    Vec3::new(0.55, 0.78, 1.0),
                    58.0,
                    26.0,
                    0.22,
                    0.52,
                );
            }
            ShowcasePreset::AcousticTunnels => {
                self.build_acoustic_tunnels_scene(ctx);
            }
        }

        // Spawn an animated `.glb` rig so hardware deformable `BLAS` refitting runs live alongside!
        let skinned_glb = encode_glb_skinned_scene(
            &ExtractedGlbMesh {
                positions: vec![
                    Vec3::new(-0.35, 0.0, 0.0),
                    Vec3::new(0.35, 0.0, 0.0),
                    Vec3::new(0.0, 1.65, 0.0),
                ],
                normals: vec![Vec3::Z; 3],
                uvs: vec![Vec2::ZERO, Vec2::new(1.0, 0.0), Vec2::new(0.5, 1.0)],
                joint_indices: Vec::new(),
                joint_weights: Vec::new(),
                indices: vec![0, 1, 2],
            },
            &GlbPbrMaterial::default(),
        );
        if let Ok(spawned) = ctx.spawn_glb_scene_hierarchy(
            &skinned_glb,
            Transform::from_xyz(0.0, -6.0, -18.0),
            90,
            None,
        ) {
            self.scene_entities.extend(spawned.entities);
        }

        self.sync_optical_materials(ctx);
        self.update_sun_vector(ctx);
        self.sync_camera_target(ctx);
    }

    fn reset_visual_defaults(&mut self, ctx: &mut EngineContext) {
        self.light_power_scale = 1.0;
        self.glass_ior = 1.52;
        self.glass_roughness = 0.025;
        self.spectral_dispersion = 0.62;
        self.thin_film_iridescence = 0.78;
        self.orbit_lights_and_sun = true;
        ctx.environment.auto_exposure = true;
        ctx.environment.exposure_ev100 = 0.30;
        ctx.environment.enable_rt_reflections = true;
        ctx.environment.enable_volumetric_god_rays = true;
        ctx.environment.bloom_intensity = 0.24;
        ctx.environment.aperture_coc_scale = 0.0;
        ctx.environment.focus_distance_m = 6.5;
        ctx.environment.chromatic_aberration = 0.0012;
        ctx.environment.vignette_intensity = 0.22;
        ctx.environment.film_grain = 0.005;
        ctx.environment.motion_blur_strength = 0.25;
        ctx.environment.tonemap_mode = DisplayTonemap::AgxPunchy;
        ctx.environment.art_style = ArtStyleMode::Physical;
        let current = self.preset;
        self.load_preset(ctx, current);
    }

    fn sync_camera_target(&self, ctx: &mut EngineContext) {
        let (sin_p, cos_p) = self.cam_pitch.sin_cos();
        let (sin_y, cos_y) = self.cam_yaw.sin_cos();
        let fwd = Vec3::new(sin_y * cos_p, sin_p, -cos_y * cos_p).normalize_or_zero();
        ctx.environment.camera_target = ctx.environment.camera_eye + fwd * 8.0;
    }

    fn step_coupled_physics_stamps(&mut self, ctx: &mut EngineContext, dt: f32) {
        if self.physics_orbs.is_empty() {
            return;
        }
        if let Some(pw) = ctx.world.resource_mut::<PhysicsWorld>() {
            let _ = pw.step_deterministic(dt);
        }
        let is_snow = ctx.environment.weather_mode == WeatherMode::SnowBlizzard;
        let is_wet = matches!(
            ctx.environment.weather_mode,
            WeatherMode::HeavyRain | WeatherMode::Thunderstorm
        );

        let mut pending_ai_impacts: Vec<(Vec3, f32)> = Vec::new();
        for orb in &mut self.physics_orbs {
            let Some(st) = ctx
                .world
                .resource::<PhysicsWorld>()
                .and_then(|pw| pw.body(orb.body).copied())
            else {
                continue;
            };
            if let Some(tr) = ctx.world.transforms.get_mut(orb.entity) {
                tr.position = st.position;
                tr.rotation = st.orientation;
            }
            let near_ground = st.position.y <= orb.radius + 0.22;
            let bounced = orb.prev_vy < -0.55 && st.velocity.y > 0.08 && near_ground;
            let horiz_speed = Vec2::new(st.velocity.x, st.velocity.z).length();

            if bounced {
                let impact_strength = ((-orb.prev_vy) * 0.24).clamp(0.42, 1.0);
                if self.preset == ShowcasePreset::AcousticTunnels {
                    ctx.push_surface_stamp(SurfaceInteractionStamp::sonar_wavefront(
                        Vec3::new(st.position.x, 0.15, st.position.z),
                        16.0 * impact_strength.max(0.6),
                        impact_strength,
                    ));
                    pending_ai_impacts.push((st.position, 52.0 + impact_strength * 24.0));
                } else {
                    ctx.push_surface_stamp(SurfaceInteractionStamp {
                        position: Vec3::new(st.position.x, 0.0, st.position.z),
                        radius_m: if is_snow { orb.radius * 1.65 } else { 3.6 },
                        age_sec: 0.0,
                        strength: impact_strength,
                        is_snow_track: is_snow,
                        is_sonar_wavefront: false,
                    });
                }
            } else if near_ground && horiz_speed > 0.18 {
                if is_snow {
                    ctx.push_surface_stamp(SurfaceInteractionStamp {
                        position: Vec3::new(st.position.x, 0.0, st.position.z),
                        radius_m: orb.radius * 1.45,
                        age_sec: 0.0,
                        strength: 0.94,
                        is_snow_track: true,
                        is_sonar_wavefront: false,
                    });
                } else if is_wet {
                    ctx.push_surface_stamp(SurfaceInteractionStamp {
                        position: Vec3::new(st.position.x, 0.0, st.position.z),
                        radius_m: 2.4,
                        age_sec: 0.0,
                        strength: (horiz_speed * 0.18).clamp(0.32, 0.85),
                        is_snow_track: false,
                        is_sonar_wavefront: false,
                    });
                }
            }
            orb.prev_vy = st.velocity.y;
        }
        for (imp_pos, imp_db) in pending_ai_impacts {
            self.emit_ai_acoustic_stimulus(
                ctx,
                imp_pos,
                imp_db,
                AcousticStimulusKind::PhysicsImpact,
            );
        }
    }

    fn slider_value(&self, env: &SceneEnvironment, param: SliderParam) -> f32 {
        match param {
            SliderParam::WeatherIntensity => env.weather_intensity,
            SliderParam::SunElevationDeg => self.sun_elevation_deg,
            SliderParam::SunLuxKilo => env.sun_illuminance_lux / 1_000.0,
            SliderParam::LightPowerScale => self.light_power_scale,
            SliderParam::GlassIor => self.glass_ior,
            SliderParam::SpectralDispersion => self.spectral_dispersion,
            SliderParam::ThinFilmIridescence => self.thin_film_iridescence,
            SliderParam::GlassRoughness => self.glass_roughness,
            SliderParam::FogDensity => env.volumetric_fog_density,
            SliderParam::GodRayIntensity => env.god_ray_intensity,
            SliderParam::ExposureEv => env.exposure_ev100,
            SliderParam::BloomIntensity => env.bloom_intensity,
            SliderParam::DofAperture => env.aperture_coc_scale,
            SliderParam::FocusDistanceM => env.focus_distance_m,
            SliderParam::ChromaticAberration => env.chromatic_aberration,
            SliderParam::VignetteIntensity => env.vignette_intensity,
            SliderParam::FilmGrain => env.film_grain,
            SliderParam::MotionBlur => env.motion_blur_strength,
        }
    }

    fn apply_slider_normalized(
        &mut self,
        ctx: &mut EngineContext,
        param: SliderParam,
        norm_01: f32,
    ) {
        let (lo, hi) = param.range();
        let val = lo + (hi - lo) * norm_01.clamp(0.0, 1.0);
        match param {
            SliderParam::WeatherIntensity => {
                ctx.environment.weather_intensity = val;
                if ctx.environment.weather_mode == WeatherMode::Clear && val > 0.05 {
                    ctx.environment.weather_mode = WeatherMode::HeavyRain;
                }
            }
            SliderParam::SunElevationDeg => {
                self.sun_elevation_deg = val;
                self.update_sun_vector(ctx);
            }
            SliderParam::SunLuxKilo => ctx.environment.sun_illuminance_lux = val * 1_000.0,
            SliderParam::LightPowerScale => self.light_power_scale = val,
            SliderParam::GlassIor => {
                self.glass_ior = val;
                self.sync_optical_materials(ctx);
            }
            SliderParam::SpectralDispersion => {
                self.spectral_dispersion = val;
                self.sync_optical_materials(ctx);
            }
            SliderParam::ThinFilmIridescence => {
                self.thin_film_iridescence = val;
                self.sync_optical_materials(ctx);
            }
            SliderParam::GlassRoughness => {
                self.glass_roughness = val;
                self.sync_optical_materials(ctx);
            }
            SliderParam::FogDensity => ctx.environment.volumetric_fog_density = val,
            SliderParam::GodRayIntensity => ctx.environment.god_ray_intensity = val,
            SliderParam::ExposureEv => {
                ctx.environment.auto_exposure = false;
                ctx.environment.exposure_ev100 = val;
            }
            SliderParam::BloomIntensity => ctx.environment.bloom_intensity = val,
            SliderParam::DofAperture => ctx.environment.aperture_coc_scale = val,
            SliderParam::FocusDistanceM => ctx.environment.focus_distance_m = val,
            SliderParam::ChromaticAberration => ctx.environment.chromatic_aberration = val,
            SliderParam::VignetteIntensity => ctx.environment.vignette_intensity = val,
            SliderParam::FilmGrain => ctx.environment.film_grain = val,
            SliderParam::MotionBlur => ctx.environment.motion_blur_strength = val,
        }
    }

    fn format_slider_label(&self, env: &SceneEnvironment, param: SliderParam) -> String {
        let v = self.slider_value(env, param);
        let pct = v * 100.0;
        match param {
            SliderParam::WeatherIntensity => format!("WEATHER INT: {pct:.0}%"),
            SliderParam::SunElevationDeg => format!("SUN ELEV: {v:.0} DEG"),
            SliderParam::SunLuxKilo => format!("SUN LUX: {v:.0} KLUX"),
            SliderParam::LightPowerScale => format!("LIGHT POWER: {v:.2}X"),
            SliderParam::GlassIor => format!("GLASS IOR: {v:.2}"),
            SliderParam::SpectralDispersion => format!("DISPERSION: {pct:.0}%"),
            SliderParam::ThinFilmIridescence => format!("IRIDESCENCE: {pct:.0}%"),
            SliderParam::GlassRoughness => format!("GLASS ROUGH: {v:.2}"),
            SliderParam::FogDensity => format!("FOG DENSITY: {v:.3}"),
            SliderParam::GodRayIntensity => format!("GODRAY SHAFT: {v:.2}"),
            SliderParam::ExposureEv => format!("EXPOSURE EV: {v:+.2}"),
            SliderParam::BloomIntensity => format!("BLOOM: {v:.2}"),
            SliderParam::DofAperture => format!("DOF APERTURE: {v:.2}"),
            SliderParam::FocusDistanceM => format!("FOCUS DIST: {v:.1}M"),
            SliderParam::ChromaticAberration => format!("CHROM ABERR: {v:.4}"),
            SliderParam::VignetteIntensity => format!("VIGNETTE: {v:.2}"),
            SliderParam::FilmGrain => format!("FILM GRAIN: {v:.3}"),
            SliderParam::MotionBlur => format!("MOTION BLUR: {v:.2}"),
        }
    }

    #[allow(clippy::too_many_lines)]
    fn rebuild_hud_and_handle_ui_input(&mut self, ctx: &mut EngineContext) {
        let (vw, vh) = ctx.window_size();
        let (mx, my) = ctx.cursor_position_px();
        let rmb_down = ctx.is_mouse_down(MouseButton::Right);
        let lmb_down = ctx.is_mouse_down(MouseButton::Left) && !rmb_down;
        let lmb_just_pressed = lmb_down && !self.prev_lmb_down;
        if !lmb_down {
            self.active_drag_slider = None;
        }

        if self.hud_visible && (lmb_just_pressed || lmb_down) {
            if lmb_just_pressed {
                let pt = Vec2::new(mx, my);
                let hit = ctx.ui_tree.hit_test(pt);
                if hit.is_some() && hit == self.hud_map.btn_scene {
                    let next = self.preset.next();
                    self.load_preset(ctx, next);
                } else if hit.is_some() && hit == self.hud_map.btn_weather {
                    ctx.environment.weather_mode = ctx.environment.weather_mode.next();
                    if ctx.environment.weather_mode != WeatherMode::Clear
                        && ctx.environment.weather_intensity < 0.25
                    {
                        ctx.environment.weather_intensity = 0.78;
                    }
                } else if hit.is_some() && hit == self.hud_map.btn_art_style {
                    ctx.environment.art_style = ctx.environment.art_style.next();
                } else if hit.is_some() && hit == self.hud_map.btn_tonemap {
                    ctx.environment.tonemap_mode = ctx.environment.tonemap_mode.next();
                } else if hit.is_some() && hit == self.hud_map.btn_auto_exp {
                    ctx.environment.auto_exposure = !ctx.environment.auto_exposure;
                } else if hit.is_some() && hit == self.hud_map.btn_rt_refl {
                    ctx.environment.enable_rt_reflections = !ctx.environment.enable_rt_reflections;
                } else if hit.is_some() && hit == self.hud_map.btn_god_rays {
                    ctx.environment.enable_volumetric_god_rays =
                        !ctx.environment.enable_volumetric_god_rays;
                } else if hit.is_some() && hit == self.hud_map.btn_drop_orb {
                    self.drop_interactive_orb(ctx);
                } else if hit.is_some() && hit == self.hud_map.btn_door_or_ping {
                    if self.preset == ShowcasePreset::AcousticTunnels {
                        self.toggle_tunnel_bulkhead_door(ctx);
                    } else {
                        self.fire_sonar_clap(ctx);
                    }
                } else if hit.is_some() && hit == self.hud_map.btn_orbit {
                    self.orbit_lights_and_sun = !self.orbit_lights_and_sun;
                } else if hit.is_some() && hit == self.hud_map.btn_reset {
                    self.reset_visual_defaults(ctx);
                } else if hit.is_some() && hit == self.hud_map.btn_screenshot {
                    self.screenshot_counter += 1;
                    let cnt = self.screenshot_counter;
                    ctx.request_screenshot(format!("showcase_shot_{cnt:03}.png"));
                } else if let Some(hit_id) = hit {
                    for &(sid, param) in &self.hud_map.sliders {
                        if sid == hit_id {
                            self.active_drag_slider = Some(param);
                            break;
                        }
                    }
                }
            }

            if let Some(drag_param) = self.active_drag_slider {
                if let Some(&(sid, _)) =
                    self.hud_map.sliders.iter().find(|&&(_, p)| p == drag_param)
                {
                    if let Some(rect) = ctx.ui_tree.rect(sid) {
                        let norm = ((mx - rect.x) / rect.width.max(1.0)).clamp(0.0, 1.0);
                        self.apply_slider_normalized(ctx, drag_param, norm);
                    }
                }
            }
        }
        self.prev_lmb_down = lmb_down;

        ctx.ui_tree.clear();
        self.hud_map = HudWidgetMap::default();
        if !self.hud_visible {
            return;
        }

        ctx.ui_tree.set_root_style(UiStyle {
            direction: FlexDirection::Row,
            padding: 10.0,
            gap: 0.0,
            ..UiStyle::default()
        });
        let panel = ctx.ui_tree.add_child(
            UiNodeId(0),
            AccessRole::Panel,
            "",
            UiStyle {
                direction: FlexDirection::Column,
                padding: 6.0,
                gap: 3.0,
                fixed_width: Some(314.0),
                fixed_height: Some(554.0),
                flex_grow: 0.0,
            },
            false,
        );

        let _ = ctx.ui_tree.add_child(
            panel,
            AccessRole::Heading,
            "MONOROK V6.2 renderer LAB",
            UiStyle {
                fixed_height: Some(21.0),
                ..UiStyle::default()
            },
            false,
        );

        let btn_style = UiStyle {
            fixed_height: Some(19.0),
            ..UiStyle::default()
        };
        self.hud_map.btn_scene = Some(ctx.ui_tree.add_child(
            panel,
            AccessRole::Button,
            format!("SCENE: {}", self.preset.label()),
            btn_style,
            true,
        ));
        self.hud_map.btn_weather = Some(ctx.ui_tree.add_child(
            panel,
            AccessRole::Button,
            format!("WEATHER: {}", ctx.environment.weather_mode.label()),
            btn_style,
            true,
        ));
        self.hud_map.btn_art_style = Some(ctx.ui_tree.add_child(
            panel,
            AccessRole::Button,
            format!("ART (Y): {}", ctx.environment.art_style.label()),
            btn_style,
            true,
        ));
        self.hud_map.btn_tonemap = Some(ctx.ui_tree.add_child(
            panel,
            AccessRole::Button,
            format!("TONEMAP: {}", ctx.environment.tonemap_mode.label()),
            btn_style,
            true,
        ));

        let row_style = UiStyle {
            direction: FlexDirection::Row,
            padding: 0.0,
            gap: 4.0,
            fixed_height: Some(19.0),
            flex_grow: 0.0,
            ..UiStyle::default()
        };
        let pill_style = UiStyle {
            fixed_height: Some(19.0),
            flex_grow: 1.0,
            ..UiStyle::default()
        };
        let toggle_row = ctx
            .ui_tree
            .add_child(panel, AccessRole::Panel, "", row_style, false);
        self.hud_map.btn_auto_exp = Some(ctx.ui_tree.add_child(
            toggle_row,
            AccessRole::Button,
            if ctx.environment.auto_exposure {
                "AUTOEV ON"
            } else {
                "AUTOEV OFF"
            },
            pill_style,
            true,
        ));
        self.hud_map.btn_rt_refl = Some(ctx.ui_tree.add_child(
            toggle_row,
            AccessRole::Button,
            if ctx.environment.enable_rt_reflections {
                "RTREFL ON"
            } else {
                "RTREFL OFF"
            },
            pill_style,
            true,
        ));
        self.hud_map.btn_god_rays = Some(ctx.ui_tree.add_child(
            toggle_row,
            AccessRole::Button,
            if ctx.environment.enable_volumetric_god_rays {
                "GODRAY ON"
            } else {
                "GODRAY OFF"
            },
            pill_style,
            true,
        ));

        let util_row = ctx
            .ui_tree
            .add_child(panel, AccessRole::Panel, "", row_style, false);
        self.hud_map.btn_drop_orb =
            Some(
                ctx.ui_tree
                    .add_child(util_row, AccessRole::Button, "ORB(B)", pill_style, true),
            );
        let door_label = if self.preset == ShowcasePreset::AcousticTunnels {
            if self.tunnel_door_open {
                "DR:OPN"
            } else {
                "DR:SHT"
            }
        } else {
            "PING"
        };
        self.hud_map.btn_door_or_ping =
            Some(
                ctx.ui_tree
                    .add_child(util_row, AccessRole::Button, door_label, pill_style, true),
            );
        self.hud_map.btn_orbit = Some(ctx.ui_tree.add_child(
            util_row,
            AccessRole::Button,
            if self.orbit_lights_and_sun {
                "ORBIT"
            } else {
                "PAUSE"
            },
            pill_style,
            true,
        ));
        self.hud_map.btn_reset =
            Some(
                ctx.ui_tree
                    .add_child(util_row, AccessRole::Button, "RST", pill_style, true),
            );
        self.hud_map.btn_screenshot =
            Some(
                ctx.ui_tree
                    .add_child(util_row, AccessRole::Button, "PNG", pill_style, true),
            );

        let slider_style = UiStyle {
            fixed_height: Some(17.0),
            ..UiStyle::default()
        };
        for param in SliderParam::ALL {
            let label = self.format_slider_label(&ctx.environment, param);
            let sid = ctx
                .ui_tree
                .add_child(panel, AccessRole::Slider, label, slider_style, true);
            self.hud_map.sliders.push((sid, param));
        }

        let footer_text = if self.preset == ShowcasePreset::AcousticTunnels
            && !self.last_acoustic_hud.is_empty()
        {
            self.last_acoustic_hud.clone()
        } else {
            "1-6 SCENE | G DOOR | F PING | V VIZ".to_string()
        };
        let _ = ctx.ui_tree.add_child(
            panel,
            AccessRole::Label,
            footer_text,
            UiStyle {
                fixed_height: Some(17.0),
                ..UiStyle::default()
            },
            false,
        );

        ctx.ui_tree.compute_layout(vw as f32, vh as f32);
        let hovered = if rmb_down {
            None
        } else {
            ctx.ui_tree.hit_test(Vec2::new(mx, my))
        };
        ctx.ui_tree.set_focused_node(hovered);

        for (idx, &(sid, param)) in self.hud_map.sliders.iter().enumerate() {
            if let Some(r) = ctx.ui_tree.rect(sid) {
                let (lo, hi) = param.range();
                let val = self.slider_value(&ctx.environment, param);
                let fill_t = ((val - lo) / (hi - lo).max(1e-5)).clamp(0.0, 1.0);
                let fill_w = ((r.width - 4.0) * fill_t).max(0.0);
                if fill_w > 0.5 {
                    let tint = if self.active_drag_slider == Some(param) {
                        Vec4::new(0.96, 0.52, 0.18, 0.78)
                    } else if idx < 8 {
                        Vec4::new(0.18, 0.58, 0.88, 0.62)
                    } else if idx < 10 {
                        Vec4::new(0.20, 0.72, 0.62, 0.62)
                    } else {
                        Vec4::new(0.46, 0.42, 0.86, 0.62)
                    };
                    ctx.sprite_batcher.push(Sprite {
                        position: Vec2::new(r.x + 2.0, r.y + 2.0),
                        size: Vec2::new(fill_w, (r.height - 4.0).max(2.0)),
                        uv_min: Vec2::ZERO,
                        uv_max: Vec2::ONE,
                        tint,
                        layer: 10,
                        z_order: idx as i32,
                        atlas_texture_id: u32::MAX,
                        ..Sprite::default()
                    });
                }
            }
        }

        // Render Bottom-Right Live Binaural Polar Azimuth + Sabine Impulse-Response Scope in Scene 6!
        if self.preset == ShowcasePreset::AcousticTunnels && vw >= 680 && vh >= 360 {
            let box_w = 276.0_f32;
            let box_h = 104.0_f32;
            let bx = (vw as f32) - box_w - 14.0;
            let by = (vh as f32) - box_h - 14.0;

            // Scope backdrop + subtle top status accent bar (`Cyan` Patrol, `Gold` Suspicious, `Crimson` Hunting).
            ctx.sprite_batcher.push(Sprite {
                position: Vec2::new(bx, by),
                size: Vec2::new(box_w, box_h),
                uv_min: Vec2::ZERO,
                uv_max: Vec2::ONE,
                tint: Vec4::new(0.04, 0.06, 0.09, 0.82),
                layer: 11,
                z_order: 0,
                atlas_texture_id: u32::MAX,
                ..Sprite::default()
            });
            let alert_tint = match self.sentinel_sensor.alert_state {
                AiAlertState::Patrol => Vec4::new(0.18, 0.85, 0.98, 0.92),
                AiAlertState::Suspicious => Vec4::new(0.98, 0.76, 0.20, 0.95),
                AiAlertState::Hunting => Vec4::new(0.98, 0.22, 0.42, 0.96),
            };
            ctx.sprite_batcher.push(Sprite {
                position: Vec2::new(bx, by),
                size: Vec2::new(box_w, 3.0),
                uv_min: Vec2::ZERO,
                uv_max: Vec2::ONE,
                tint: alert_tint,
                layer: 11,
                z_order: 1,
                atlas_texture_id: u32::MAX,
                ..Sprite::default()
            });

            // 1. Binaural Azimuth & Multi-Path Stereo-Spread Track (`[-90 deg .. +90 deg]`).
            let track_x = bx + 12.0;
            let track_y = by + 16.0;
            let track_w = box_w - 24.0;
            ctx.sprite_batcher.push(Sprite {
                position: Vec2::new(track_x, track_y),
                size: Vec2::new(track_w, 8.0),
                uv_min: Vec2::ZERO,
                uv_max: Vec2::ONE,
                tint: Vec4::new(0.14, 0.20, 0.28, 0.90),
                layer: 11,
                z_order: 2,
                atlas_texture_id: u32::MAX,
                ..Sprite::default()
            });
            let az_norm = ((self.last_primary_az_deg / 90.0) * 0.5 + 0.5).clamp(0.0, 1.0);
            let spread_px = (self.last_stereo_spread * track_w * 0.65).max(6.0);
            let center_px = track_x + az_norm * track_w;
            let band_x = (center_px - spread_px * 0.5).clamp(track_x, track_x + track_w - 4.0);
            let band_w = spread_px.min(track_x + track_w - band_x);
            ctx.sprite_batcher.push(Sprite {
                position: Vec2::new(band_x, track_y + 1.0),
                size: Vec2::new(band_w, 6.0),
                uv_min: Vec2::ZERO,
                uv_max: Vec2::ONE,
                tint: Vec4::new(0.18, 0.75, 0.95, 0.50),
                layer: 11,
                z_order: 3,
                atlas_texture_id: u32::MAX,
                ..Sprite::default()
            });
            if let Some(sec_az) = self.last_secondary_az_deg {
                let sec_norm = ((sec_az / 90.0) * 0.5 + 0.5).clamp(0.0, 1.0);
                ctx.sprite_batcher.push(Sprite {
                    position: Vec2::new(track_x + sec_norm * (track_w - 5.0), track_y - 1.0),
                    size: Vec2::new(5.0, 10.0),
                    uv_min: Vec2::ZERO,
                    uv_max: Vec2::ONE,
                    tint: Vec4::new(0.95, 0.35, 0.85, 0.92),
                    layer: 11,
                    z_order: 4,
                    atlas_texture_id: u32::MAX,
                    ..Sprite::default()
                });
            }
            ctx.sprite_batcher.push(Sprite {
                position: Vec2::new(
                    (center_px - 3.0).clamp(track_x, track_x + track_w - 6.0),
                    track_y - 2.0,
                ),
                size: Vec2::new(6.0, 12.0),
                uv_min: Vec2::ZERO,
                uv_max: Vec2::ONE,
                tint: Vec4::new(0.35, 0.98, 1.0, 1.0),
                layer: 11,
                z_order: 5,
                atlas_texture_id: u32::MAX,
                ..Sprite::default()
            });

            // 2. Impulse-Response Stem Plot (`Direct`, `6-Ray L/R Early Reflections`, + `Sabine RT60` Tail).
            let ir_base_y = by + box_h - 10.0;
            let ir_max_h = 56.0_f32;
            let time_window_ms = 120.0_f32;
            ctx.sprite_batcher.push(Sprite {
                position: Vec2::new(track_x, ir_base_y),
                size: Vec2::new(track_w, 2.0),
                uv_min: Vec2::ZERO,
                uv_max: Vec2::ONE,
                tint: Vec4::new(0.28, 0.36, 0.46, 0.90),
                layer: 11,
                z_order: 2,
                atlas_texture_id: u32::MAX,
                ..Sprite::default()
            });

            let direct_ms = self.last_arrival_delay_ms.clamp(2.0, 95.0);
            let tap_l_ms = direct_ms + self.last_room_acoustics.tap_left_sec * 1_000.0;
            let tap_r_ms = direct_ms + self.last_room_acoustics.tap_right_sec * 1_000.0;
            let stems = [
                (direct_ms, 0.95_f32, Vec4::new(0.30, 0.96, 1.0, 0.98)),
                (
                    tap_l_ms,
                    (self.last_room_acoustics.slapback_mix * 1.45).clamp(0.22, 0.82),
                    Vec4::new(0.98, 0.72, 0.28, 0.92),
                ),
                (
                    tap_r_ms,
                    (self.last_room_acoustics.slapback_mix * 1.35).clamp(0.20, 0.78),
                    Vec4::new(0.96, 0.42, 0.84, 0.92),
                ),
            ];
            for (si, &(t_ms, amp, col)) in stems.iter().enumerate() {
                let u = (t_ms / time_window_ms).clamp(0.02, 0.94);
                let h = (amp * ir_max_h).max(4.0);
                ctx.sprite_batcher.push(Sprite {
                    position: Vec2::new(track_x + u * (track_w - 4.0), ir_base_y - h),
                    size: Vec2::new(4.0, h),
                    uv_min: Vec2::ZERO,
                    uv_max: Vec2::ONE,
                    tint: col,
                    layer: 11,
                    z_order: 6 + si as i32,
                    atlas_texture_id: u32::MAX,
                    ..Sprite::default()
                });
            }

            let rt60 = self.last_room_acoustics.estimated_rt60_sec.max(0.15);
            for ti in 0..10 {
                let tail_ms = tap_l_ms.max(tap_r_ms) + 6.0 + (ti as f32) * 8.0;
                if tail_ms > time_window_ms {
                    break;
                }
                let u = (tail_ms / time_window_ms).clamp(0.05, 0.98);
                let decay = (-((ti as f32) * 0.08) / (rt60 * 0.35)).exp();
                let h = (self.last_room_acoustics.reverb_wet * decay * ir_max_h * 0.78).max(3.0);
                ctx.sprite_batcher.push(Sprite {
                    position: Vec2::new(track_x + u * (track_w - 3.0), ir_base_y - h),
                    size: Vec2::new(3.0, h),
                    uv_min: Vec2::ZERO,
                    uv_max: Vec2::ONE,
                    tint: Vec4::new(
                        alert_tint.x * 0.75,
                        alert_tint.y * 0.75,
                        alert_tint.z * 0.85,
                        0.58,
                    ),
                    layer: 11,
                    z_order: 5,
                    atlas_texture_id: u32::MAX,
                    ..Sprite::default()
                });
            }
        }
    }
}

impl Game for InteractiveShowcase {
    #[allow(clippy::too_many_lines)]
    fn setup(ctx: &mut EngineContext) -> Self {
        let (checker_rgba, checker_nrm, checker_mr) =
            build_checkerboard_pbr_maps(256, 8, [232, 228, 218, 255], [52, 58, 68, 255]);
        let (wood_rgba, wood_nrm, wood_mr) = build_wood_grain_pbr_maps(256);
        let (stone_rgba, stone_nrm, stone_mr) = build_stone_masonry_pbr_maps(256);
        let checker_tex = ctx.assets.register_rgba8_texture(256, 256, checker_rgba);
        let checker_nrm_tex = ctx.assets.register_rgba8_texture(256, 256, checker_nrm);
        let checker_mr_tex = ctx.assets.register_rgba8_texture(256, 256, checker_mr);
        let wood_tex = ctx.assets.register_rgba8_texture(256, 256, wood_rgba);
        let wood_nrm_tex = ctx.assets.register_rgba8_texture(256, 256, wood_nrm);
        let wood_mr_tex = ctx.assets.register_rgba8_texture(256, 256, wood_mr);
        let stone_tex = ctx.assets.register_rgba8_texture(256, 256, stone_rgba);
        let stone_nrm_tex = ctx.assets.register_rgba8_texture(256, 256, stone_nrm);
        let stone_mr_tex = ctx.assets.register_rgba8_texture(256, 256, stone_mr);
        let audio_clips = synthesize_showcase_acoustic_clips(ctx);

        let sphere_id = ctx.assets.register_mesh(build_uv_sphere_mesh(20, 36, 0.5));
        let lens_id = ctx
            .assets
            .register_mesh(build_biconvex_lens_mesh(12, 32, 0.52, 0.24));
        let goblet_id = ctx
            .assets
            .register_mesh(build_fluted_goblet_mesh(36, 10, 0.46, 1.05));
        let cylinder_id = ctx
            .assets
            .register_mesh(build_smooth_cylinder_mesh(28, 0.5, 1.0));
        let grass_tuft_id = ctx.assets.register_mesh(build_grass_tuft_mesh(0.45, 0.72));

        let mats =
            ShowcaseMaterials {
                checker_floor: ctx.assets.register_material(RuntimeMaterialDesc {
                    base_color: [0.96, 0.95, 0.93, 1.0],
                    roughness: 0.42,
                    metallic: 0.04,
                    uv_scale: 5.0,
                    clearcoat: 0.14,
                    clearcoat_roughness: 0.12,
                    albedo_texture: Some(checker_tex),
                    normal_texture: Some(checker_nrm_tex),
                    metallic_roughness_texture: Some(checker_mr_tex),
                    ..RuntimeMaterialDesc::default()
                }),
                wood_table: ctx.assets.register_material(RuntimeMaterialDesc {
                    base_color: [0.95, 0.90, 0.84, 1.0],
                    roughness: 0.34,
                    metallic: 0.02,
                    uv_scale: 3.0,
                    clearcoat: 0.28,
                    clearcoat_roughness: 0.10,
                    albedo_texture: Some(wood_tex),
                    normal_texture: Some(wood_nrm_tex),
                    metallic_roughness_texture: Some(wood_mr_tex),
                    ..RuntimeMaterialDesc::default()
                }),
                matte_white: ctx.assets.register_material(RuntimeMaterialDesc {
                    base_color: [0.90, 0.89, 0.86, 1.0],
                    roughness: 0.78,
                    metallic: 0.02,
                    ..RuntimeMaterialDesc::default()
                }),
                cornell_red: ctx.assets.register_material(RuntimeMaterialDesc {
                    base_color: [0.85, 0.12, 0.10, 1.0],
                    roughness: 0.72,
                    metallic: 0.02,
                    ..RuntimeMaterialDesc::default()
                }),
                cornell_green: ctx.assets.register_material(RuntimeMaterialDesc {
                    base_color: [0.14, 0.75, 0.18, 1.0],
                    roughness: 0.72,
                    metallic: 0.02,
                    ..RuntimeMaterialDesc::default()
                }),
                clear_glass: ctx
                    .assets
                    .register_material(RuntimeMaterialDesc::dielectric_glass(
                        [0.96, 0.99, 1.0],
                        1.52,
                        0.025,
                        0.05,
                    )),
                water_glass: ctx
                    .assets
                    .register_material(RuntimeMaterialDesc::dielectric_glass(
                        [0.84, 0.96, 1.0],
                        1.33,
                        0.025,
                        0.06,
                    )),
                amber_goblet: ctx
                    .assets
                    .register_material(RuntimeMaterialDesc::dielectric_glass(
                        [1.0, 0.80, 0.52],
                        1.56,
                        0.035,
                        0.08,
                    )),
                standing_mirror: ctx
                    .assets
                    .register_material(RuntimeMaterialDesc::mirror_metal([0.96, 0.97, 0.99], 0.03)),
                copper_reflector: ctx
                    .assets
                    .register_material(RuntimeMaterialDesc::mirror_metal(
                        [0.96, 0.62, 0.40],
                        0.085,
                    )),
                sculpted_gold: ctx
                    .assets
                    .register_material(RuntimeMaterialDesc::mirror_metal([0.98, 0.79, 0.30], 0.16)),
                brushed_steel: ctx
                    .assets
                    .register_material(RuntimeMaterialDesc::mirror_metal([0.80, 0.83, 0.88], 0.22)),
                iridescent_scarab: ctx.assets.register_material(
                    RuntimeMaterialDesc::iridescent_metal([0.86, 0.92, 0.98], 0.065, 0.78, 475.0),
                ),
                crimson_clearcoat: ctx.assets.register_material(RuntimeMaterialDesc {
                    base_color: [0.82, 0.06, 0.08, 1.0],
                    roughness: 0.34,
                    metallic: 0.08,
                    clearcoat: 1.0,
                    clearcoat_roughness: 0.035,
                    ..RuntimeMaterialDesc::default()
                }),
                emerald_velvet: ctx.assets.register_material(RuntimeMaterialDesc {
                    base_color: [0.08, 0.48, 0.24, 1.0],
                    roughness: 0.82,
                    metallic: 0.0,
                    sheen_intensity: 0.95,
                    sheen_roughness: 0.28,
                    ..RuntimeMaterialDesc::default()
                }),
                subsurface_wax: ctx
                    .assets
                    .register_material(RuntimeMaterialDesc::subsurface_wax(
                        [0.98, 0.90, 0.76],
                        [0.52, 0.24, 0.06],
                        0.92,
                    )),
                emissive_orb: ctx.assets.register_material(RuntimeMaterialDesc {
                    base_color: [1.0, 0.96, 0.88, 1.0],
                    emissive: [9.5, 7.2, 4.2],
                    roughness: 0.15,
                    ..RuntimeMaterialDesc::default()
                }),
                stone_wall: ctx.assets.register_material(RuntimeMaterialDesc {
                    base_color: [0.84, 0.82, 0.80, 1.0],
                    roughness: 0.72,
                    metallic: 0.03,
                    uv_scale: 4.0,
                    clearcoat: 0.10,
                    clearcoat_roughness: 0.25,
                    albedo_texture: Some(stone_tex),
                    normal_texture: Some(stone_nrm_tex),
                    metallic_roughness_texture: Some(stone_mr_tex),
                    ..RuntimeMaterialDesc::default()
                }),
                emissive_cyan: ctx.assets.register_material(RuntimeMaterialDesc {
                    base_color: [0.30, 0.95, 1.0, 1.0],
                    emissive: [1.8, 7.5, 9.5],
                    roughness: 0.18,
                    ..RuntimeMaterialDesc::default()
                }),
                emissive_magenta: ctx.assets.register_material(RuntimeMaterialDesc {
                    base_color: [1.0, 0.35, 0.85, 1.0],
                    emissive: [8.5, 1.8, 6.8],
                    roughness: 0.18,
                    ..RuntimeMaterialDesc::default()
                }),
                courtyard_foliage: ctx.assets.register_material(RuntimeMaterialDesc {
                    base_color: [0.18, 0.44, 0.15, 1.0],
                    roughness: 0.56,
                    metallic: 0.0,
                    subsurface: 0.74,
                    ..RuntimeMaterialDesc::default()
                }),
            };

        ctx.play_music_loop(AudioClipId::WARM_PAD_LOOP, -10.0, 0.8);

        let mut showcase = Self {
            preset: ShowcasePreset::OpticsAndCornellLab,
            meshes: ShowcaseMeshes {
                cube: 0,
                sphere: sphere_id,
                lens: lens_id,
                goblet: goblet_id,
                cylinder: cylinder_id,
                grass_tuft: grass_tuft_id,
            },
            mats,
            audio_clips,
            scene_entities: Vec::new(),
            floating_optics: Vec::new(),
            dynamic_lights: Vec::new(),
            physics_orbs: Vec::new(),
            wall_aabbs: Vec::new(),
            tunnel_door_open: false,
            tunnel_door_entity: None,
            tunnel_door_body: None,
            doppler_drone_entity: None,
            sentinel_body_entity: None,
            sentinel_halo_entity: None,
            sentinel_light_entity: None,
            sentinel_pos: Vec3::new(-5.8, 0.0, -11.2),
            sentinel_yaw: 0.0,
            sentinel_patrol_idx: 0,
            sentinel_sensor: AcousticAiSensor::default(),
            sentinel_prev_alert: AiAlertState::Patrol,
            tunnel_navmesh: NavMesh::new(),
            flashlight_entity: None,
            flashlight_on: true,
            echolocation_dark_mode: false,
            footstep_dist_accum: 0.0,
            footstep_left_foot: false,
            last_room_probe: ListenerRoomProbe::default(),
            last_room_acoustics: evaluate_listener_room_acoustics(&ListenerRoomProbe::default()),
            last_primary_az_deg: 0.0,
            last_secondary_az_deg: None,
            last_stereo_spread: 0.0,
            last_arrival_delay_ms: 0.0,
            viz_path_orbs: Vec::new(),
            show_acoustic_viz: true,
            local_portal_graph: AcousticPortalGraph::new(),
            last_acoustic_hud: String::new(),
            music_muted_for_acoustics: false,
            hud_visible: true,
            orbit_lights_and_sun: true,
            sun_azimuth_rad: 0.52,
            sun_elevation_deg: 48.0,
            light_power_scale: 1.0,
            glass_ior: 1.52,
            glass_roughness: 0.025,
            spectral_dispersion: 0.62,
            thin_film_iridescence: 0.78,
            cam_yaw: 0.0,
            cam_pitch: -0.24,
            fly_speed: 5.5,
            time_sec: 0.0,
            screenshot_counter: 0,
            prev_lmb_down: false,
            active_drag_slider: None,
            hud_map: HudWidgetMap::default(),
        };
        let start_preset = INITIAL_SHOWCASE_PRESET
            .lock()
            .ok()
            .and_then(|g| *g)
            .unwrap_or(ShowcasePreset::OpticsAndCornellLab);
        showcase.load_preset(ctx, start_preset);
        showcase.rebuild_hud_and_handle_ui_input(ctx);
        showcase
    }

    #[allow(clippy::too_many_lines)]
    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        let clamped_dt = dt.clamp(1.0 / 240.0, 0.1);
        self.time_sec += clamped_dt;

        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }

        let mut pending_chars = Vec::new();
        for ev in ctx.input_events() {
            if let InputEvent::TextInput(ch) = *ev {
                pending_chars.push(ch);
            }
        }
        for ch in pending_chars {
            match ch.to_ascii_lowercase() {
                '1' => self.load_preset(ctx, ShowcasePreset::OpticsAndCornellLab),
                '2' => self.load_preset(ctx, ShowcasePreset::VolumetricLensBeams),
                '3' => self.load_preset(ctx, ShowcasePreset::InfiniteMirrorHall),
                '4' => self.load_preset(ctx, ShowcasePreset::TwinSpheresAndCandle),
                '5' => self.load_preset(ctx, ShowcasePreset::WeatherCourtyard),
                '6' => self.load_preset(ctx, ShowcasePreset::AcousticTunnels),
                'g' => self.toggle_tunnel_bulkhead_door(ctx),
                'f' => self.fire_sonar_clap(ctx),
                'l' => self.flashlight_on = !self.flashlight_on,
                'n' => {
                    if self.preset == ShowcasePreset::AcousticTunnels {
                        self.echolocation_dark_mode = !self.echolocation_dark_mode;
                        self.light_power_scale = if self.echolocation_dark_mode {
                            0.08
                        } else {
                            1.0
                        };
                    }
                }
                'v' => self.show_acoustic_viz = !self.show_acoustic_viz,
                'h' | '\t' => self.hud_visible = !self.hud_visible,
                'm' => {
                    ctx.environment.weather_mode = ctx.environment.weather_mode.next();
                    if ctx.environment.weather_mode != WeatherMode::Clear
                        && ctx.environment.weather_intensity < 0.25
                    {
                        ctx.environment.weather_intensity = 0.78;
                    }
                }
                'y' => ctx.environment.art_style = ctx.environment.art_style.next(),
                'b' => self.drop_interactive_orb(ctx),
                't' => ctx.environment.tonemap_mode = ctx.environment.tonemap_mode.next(),
                'o' => self.orbit_lights_and_sun = !self.orbit_lights_and_sun,
                'r' => self.reset_visual_defaults(ctx),
                'p' => {
                    self.screenshot_counter += 1;
                    let cnt = self.screenshot_counter;
                    ctx.request_screenshot(format!("showcase_shot_{cnt:03}.png"));
                }
                _ => {}
            }
        }

        let rmb_down = ctx.is_mouse_down(MouseButton::Right);
        ctx.set_cursor_locked(rmb_down);
        if rmb_down {
            let (mdx, mdy) = ctx.mouse_delta();
            self.cam_yaw += mdx * 0.0032;
            self.cam_pitch = (self.cam_pitch - mdy * 0.0032).clamp(-1.45, 1.45);
        }
        let wheel = ctx.scroll_delta();
        if wheel.abs() > 0.01 {
            self.fly_speed = (self.fly_speed + wheel * 0.8).clamp(1.2, 24.0);
        }

        let (sin_p, cos_p) = self.cam_pitch.sin_cos();
        let (sin_y, cos_y) = self.cam_yaw.sin_cos();
        let fwd = Vec3::new(sin_y * cos_p, sin_p, -cos_y * cos_p).normalize_or_zero();
        let right = fwd.cross(Vec3::Y).normalize_or_zero();

        let mut move_vec = Vec3::ZERO;
        if ctx.is_key_down(KeyCode::KeyW) {
            move_vec += fwd;
        }
        if ctx.is_key_down(KeyCode::KeyS) {
            move_vec -= fwd;
        }
        if ctx.is_key_down(KeyCode::KeyD) {
            move_vec += right;
        }
        if ctx.is_key_down(KeyCode::KeyA) {
            move_vec -= right;
        }
        if ctx.is_key_down(KeyCode::KeyE) || ctx.is_key_down(KeyCode::Space) {
            move_vec += Vec3::Y;
        }
        if ctx.is_key_down(KeyCode::KeyQ) || ctx.is_key_down(KeyCode::ShiftLeft) {
            move_vec -= Vec3::Y;
        }
        let prev_cam_eye = ctx.environment.camera_eye;
        if move_vec.length_sq() > 1e-5 {
            let boost = if ctx.is_key_down(KeyCode::ControlLeft) {
                2.5
            } else {
                1.0
            };
            ctx.environment.camera_eye +=
                move_vec.normalize_or_zero() * (self.fly_speed * boost * clamped_dt);
        }

        // First-person stone tunnel wall sliding & floor/ceiling clamping in Scene 6 (`AcousticTunnels`)!
        if self.preset == ShowcasePreset::AcousticTunnels && ctx.environment.camera_eye.y < 5.4 {
            let ceil_limit = if ctx.environment.camera_eye.z < -9.0 {
                5.15
            } else {
                3.15
            };
            ctx.environment.camera_eye.y = ctx.environment.camera_eye.y.clamp(0.75, ceil_limit);
            let player_r = 0.44_f32;
            let mut all_boxes = self.wall_aabbs.clone();
            if !self.tunnel_door_open {
                all_boxes.push((Vec3::new(-1.7, 0.0, -2.72), Vec3::new(1.7, 3.6, -2.28)));
            }
            for (bmin, bmax) in all_boxes {
                let eye = ctx.environment.camera_eye;
                if eye.y >= bmin.y - 0.2 && eye.y <= bmax.y + 0.2 {
                    let cx = eye.x.clamp(bmin.x, bmax.x);
                    let cz = eye.z.clamp(bmin.z, bmax.z);
                    let dx = eye.x - cx;
                    let dz = eye.z - cz;
                    let d2 = dx * dx + dz * dz;
                    if d2 < player_r * player_r {
                        let d = d2.sqrt();
                        if d > 1e-4 {
                            let push = (player_r - d) / d;
                            ctx.environment.camera_eye.x += dx * push;
                            ctx.environment.camera_eye.z += dz * push;
                        } else {
                            ctx.environment.camera_eye.z += player_r;
                        }
                    }
                }
            }
        }

        self.sync_camera_target(ctx);
        self.step_coupled_physics_stamps(ctx, clamped_dt);

        // Update first-person handheld volumetric spotlight (`L`)!
        if let Some(fl_ent) = self.flashlight_entity {
            let up = right.cross(fwd).normalize_or_zero();
            let fl_pos = ctx.environment.camera_eye + right * 0.20 - up * 0.14;
            if let Some(tr) = ctx.world.transforms.get_mut(fl_ent) {
                tr.position = fl_pos;
                let fwd_n = fwd.normalize_or_zero();
                let cos_a = Vec3::NEG_Z.dot(fwd_n).clamp(-1.0, 1.0);
                let axis = Vec3::NEG_Z.cross(fwd_n);
                tr.rotation = if axis.length_sq() < 1e-8 {
                    if cos_a > 0.0 {
                        Quat::IDENTITY
                    } else {
                        Quat::from_rotation_y(PI)
                    }
                } else {
                    Quat::from_axis_angle(axis, cos_a.acos())
                };
            }
            if let Some(sl) = ctx.world.spot_lights.get_mut(fl_ent) {
                sl.intensity_lumens = if self.flashlight_on { 62.0 } else { 0.0 };
            }
        }

        // Step Scene 6: 6-Ray Room Probe, Footsteps, Patrolling `AcousticAiSensor` Sentinel, & Multi-Path HUD!
        if self.preset == ShowcasePreset::AcousticTunnels {
            // 1. Player rhythmic footsteps (`WASD` walk vs `Ctrl` sprint vs `Shift` stealth crouch)!
            let horiz_delta = Vec2::new(
                ctx.environment.camera_eye.x - prev_cam_eye.x,
                ctx.environment.camera_eye.z - prev_cam_eye.z,
            )
            .length();
            if horiz_delta > 1e-4 && ctx.environment.camera_eye.y < 3.5 {
                self.footstep_dist_accum += horiz_delta;
                let sprinting = ctx.is_key_down(KeyCode::ControlLeft);
                let crouching =
                    ctx.is_key_down(KeyCode::ShiftLeft) || ctx.is_key_down(KeyCode::KeyQ);
                let stride = if sprinting { 2.35 } else { 1.85 };
                if self.footstep_dist_accum >= stride {
                    self.footstep_dist_accum %= stride;
                    self.footstep_left_foot = !self.footstep_left_foot;
                    let foot_pos = Vec3::new(
                        ctx.environment.camera_eye.x
                            + right.x * if self.footstep_left_foot { -0.16 } else { 0.16 },
                        0.08,
                        ctx.environment.camera_eye.z
                            + right.z * if self.footstep_left_foot { -0.16 } else { 0.16 },
                    );
                    let (gain_db, stim_db) = if sprinting {
                        (-3.5, 68.0)
                    } else if crouching {
                        (-15.0, 34.0)
                    } else {
                        (-8.5, 53.0)
                    };
                    let pitch = if self.footstep_left_foot { 0.96 } else { 1.05 };
                    ctx.play_sfx_3d_pitched(
                        AudioClipId::FOOTSTEP_STONE,
                        foot_pos,
                        Vec3::ZERO,
                        gain_db,
                        pitch,
                    );
                    if sprinting || self.echolocation_dark_mode {
                        ctx.push_surface_stamp(SurfaceInteractionStamp::sonar_wavefront(
                            foot_pos + Vec3::Y * 0.1,
                            if sprinting { 14.0 } else { 8.5 },
                            if sprinting { 0.65 } else { 0.38 },
                        ));
                    }
                    self.emit_ai_acoustic_stimulus(
                        ctx,
                        foot_pos + Vec3::Y * 0.4,
                        stim_db,
                        AcousticStimulusKind::Footstep,
                    );
                }
            }

            // 2. 6-Ray Listener Geometry Probe (`+R, -R, +U, -U, +F, -F`) for live HUD Impulse-Response!
            let up_v = right.cross(fwd).normalize_or_zero();
            let dirs = [right, -right, up_v, -up_v, fwd, -fwd];
            let mut probe = ListenerRoomProbe::default();
            for (di, &dir) in dirs.iter().enumerate() {
                if let Some(hit) = ctx
                    .world
                    .resource::<PhysicsWorld>()
                    .and_then(|pw| pw.cast_ray(ctx.environment.camera_eye, dir, 28.0))
                {
                    probe.wall_distances_m[di] = hit.distance;
                    probe.wall_materials[di] = AcousticMaterial::Stone;
                }
            }
            self.last_room_probe = probe;
            self.last_room_acoustics = evaluate_listener_room_acoustics(&probe);

            // 3. Step Patrolling / Investigating `AcousticAiSensor` Subterranean Sentinel!
            self.sentinel_sensor.step_decay(clamped_dt);
            let patrol_pts = [
                Vec3::new(-5.8, 0.0, -11.2),
                Vec3::new(5.8, 0.0, -11.2),
                Vec3::new(6.6, 0.0, -7.2),
                Vec3::new(-6.6, 0.0, -7.2),
            ];
            let goal_pos = if let Some(inv_target) = self.sentinel_sensor.investigate_target {
                Vec3::new(inv_target.x, 0.0, inv_target.z)
            } else {
                let wp = patrol_pts[self.sentinel_patrol_idx % patrol_pts.len()];
                if (Vec2::new(self.sentinel_pos.x - wp.x, self.sentinel_pos.z - wp.z)).length()
                    < 0.65
                {
                    self.sentinel_patrol_idx = (self.sentinel_patrol_idx + 1) % patrol_pts.len();
                }
                patrol_pts[self.sentinel_patrol_idx % patrol_pts.len()]
            };

            let next_steer = self
                .tunnel_navmesh
                .find_path(self.sentinel_pos, goal_pos)
                .and_then(|p| p.waypoints.get(1).map(|w| w.position))
                .unwrap_or(goal_pos);
            let to_steer = Vec3::new(
                next_steer.x - self.sentinel_pos.x,
                0.0,
                next_steer.z - self.sentinel_pos.z,
            );
            let steer_len = to_steer.length();
            let sentinel_speed = match self.sentinel_sensor.alert_state {
                AiAlertState::Patrol => 2.1,
                AiAlertState::Suspicious => 3.2,
                AiAlertState::Hunting => 4.8,
            };
            if steer_len > 0.12 {
                let dir_xz = to_steer / steer_len;
                self.sentinel_pos += dir_xz * (sentinel_speed * clamped_dt).min(steer_len);
                self.sentinel_yaw = dir_xz.x.atan2(-dir_xz.z);
            } else if self.sentinel_sensor.investigate_target.is_some() {
                self.sentinel_yaw = (self.sentinel_yaw + clamped_dt * 1.8) % TAU;
            }

            let bob = (self.time_sec * 3.2).sin() * 0.07;
            if let Some(sb) = self.sentinel_body_entity {
                if let Some(tr) = ctx.world.transforms.get_mut(sb) {
                    tr.position = self.sentinel_pos + Vec3::Y * (0.95 + bob);
                    tr.rotation = Quat::from_rotation_y(-self.sentinel_yaw);
                }
            }
            let (halo_mat, cone_col) = match self.sentinel_sensor.alert_state {
                AiAlertState::Patrol => (self.mats.emissive_cyan, Vec3::new(0.30, 0.88, 1.0)),
                AiAlertState::Suspicious => (self.mats.emissive_orb, Vec3::new(1.0, 0.74, 0.22)),
                AiAlertState::Hunting => (self.mats.emissive_magenta, Vec3::new(1.0, 0.22, 0.45)),
            };
            if let Some(sh) = self.sentinel_halo_entity {
                if let Some(tr) = ctx.world.transforms.get_mut(sh) {
                    tr.position = self.sentinel_pos + Vec3::Y * (1.98 + bob);
                }
                if let Some(r) = ctx.world.renderables.get_mut(sh) {
                    r.material_slot = halo_mat;
                }
            }
            if let Some(sl_ent) = self.sentinel_light_entity {
                let s_fwd = Vec3::new(self.sentinel_yaw.sin(), -0.18, -self.sentinel_yaw.cos())
                    .normalize_or_zero();
                if let Some(tr) = ctx.world.transforms.get_mut(sl_ent) {
                    tr.position = self.sentinel_pos + Vec3::Y * (1.65 + bob);
                    let axis = Vec3::NEG_Z.cross(s_fwd);
                    let cos_a = Vec3::NEG_Z.dot(s_fwd).clamp(-1.0, 1.0);
                    if axis.length_sq() > 1e-8 {
                        tr.rotation = Quat::from_axis_angle(axis, cos_a.acos());
                    }
                }
                if let Some(sl) = ctx.world.spot_lights.get_mut(sl_ent) {
                    sl.color = cone_col;
                }
            }

            if let Some(drone) = self.doppler_drone_entity {
                let omega = 1.35_f32;
                let amp = 6.2_f32;
                let x = (self.time_sec * omega).sin() * amp;
                let vx = (self.time_sec * omega).cos() * (amp * omega);
                if let Some(tr) = ctx.world.transforms.get_mut(drone) {
                    tr.position = Vec3::new(x, 1.95, -10.2);
                }
                if let Some(vel) = ctx.world.velocities.get_mut(drone) {
                    vel.linear = Vec3::new(vx, 0.0, 0.0);
                }
            }

            let beacon_pos = Vec3::new(0.0, 1.65, -13.0);
            let pw_opt = ctx.world.resource::<PhysicsWorld>();
            let prop = self.local_portal_graph.solve_propagation(
                ctx.environment.camera_eye,
                right,
                beacon_pos,
                |o, d| {
                    let delta = d - o;
                    let dist = delta.length();
                    dist > 0.06
                        && pw_opt
                            .is_some_and(|pw| pw.cast_ray(o, delta / dist, dist - 0.03).is_some())
                },
            );
            let (az_primary, _) = monorok_audio::spatialize_emitter_3d(
                ctx.environment.camera_eye,
                right,
                prop.apparent_position,
                0.06,
            );
            self.last_primary_az_deg = az_primary;
            self.last_secondary_az_deg = prop.secondary_apparent_position.map(|sp| {
                monorok_audio::spatialize_emitter_3d(ctx.environment.camera_eye, right, sp, 0.06).0
            });
            self.last_stereo_spread = prop.stereo_spread;
            self.last_arrival_delay_ms = prop.arrival_delay_ms;

            let door_str = if self.tunnel_door_open { "OPN" } else { "SHT" };
            let ai_short = match self.sentinel_sensor.alert_state {
                AiAlertState::Patrol => "PAT",
                AiAlertState::Suspicious => "SUS",
                AiAlertState::Hunting => "HNT",
            };
            self.last_acoustic_hud = format!(
                "{}P/{}H {:.0}HZ RT{:.1}S AI:{} D:{}",
                prop.multi_path_count,
                prop.portal_hops,
                prop.lowpass_cutoff_hz,
                self.last_room_acoustics.estimated_rt60_sec,
                ai_short,
                door_str
            );

            let orb_mat = if prop.sealed {
                self.mats.crimson_clearcoat
            } else if prop.portal_hops == 0 {
                self.mats.emissive_cyan
            } else if prop.portal_hops == 1 {
                self.mats.emissive_orb
            } else {
                self.mats.emissive_magenta
            };

            // Distribute the 6 pulsing wavefront orbs along the active polyline `[emitter..portals..listener]`!
            let total_seg_len = prop
                .waypoints
                .windows(2)
                .map(|w| (w[1] - w[0]).length())
                .sum::<f32>()
                .max(0.1);
            let wave_phase = (self.time_sec * 0.65).fract();
            for (oi, &orb_ent) in self.viz_path_orbs.iter().enumerate() {
                if !self.show_acoustic_viz || prop.waypoints.len() < 2 {
                    if let Some(tr) = ctx.world.transforms.get_mut(orb_ent) {
                        tr.position.y = -12.0;
                    }
                    continue;
                }
                let u = ((oi as f32 + wave_phase) / (self.viz_path_orbs.len() as f32))
                    .clamp(0.04, 0.92);
                let target_d = u * total_seg_len;
                let mut acc = 0.0_f32;
                let mut sample_pt = prop.waypoints[0];
                for w in prop.waypoints.windows(2) {
                    let seg = w[1] - w[0];
                    let slen = seg.length();
                    if acc + slen >= target_d && slen > 1e-4 {
                        sample_pt = w[0] + seg * ((target_d - acc) / slen);
                        break;
                    }
                    acc += slen;
                }
                if let Some(tr) = ctx.world.transforms.get_mut(orb_ent) {
                    tr.position = Vec3::new(sample_pt.x, 1.05, sample_pt.z);
                }
                if let Some(r) = ctx.world.renderables.get_mut(orb_ent) {
                    r.material_slot = orb_mat;
                }
            }
        }

        if self.orbit_lights_and_sun {
            self.sun_azimuth_rad = (self.sun_azimuth_rad + clamped_dt * 0.16) % TAU;
            self.update_sun_vector(ctx);
            for &(ent, base_pos, phase) in &self.floating_optics {
                if let Some(tr) = ctx.world.transforms.get_mut(ent) {
                    tr.position.y = base_pos.y + (self.time_sec * 1.4 + phase).sin() * 0.08;
                }
            }
        }
        for dl in &self.dynamic_lights {
            if self.orbit_lights_and_sun && dl.orbit_radius > 0.01 {
                if let Some(tr) = ctx.world.transforms.get_mut(dl.entity) {
                    let ang = self.time_sec * dl.orbit_speed + dl.phase;
                    tr.position.x = dl.base_pos.x + ang.cos() * dl.orbit_radius;
                    tr.position.z = dl.base_pos.z + ang.sin() * dl.orbit_radius;
                }
            }
            if dl.is_spot {
                if let Some(sl) = ctx.world.spot_lights.get_mut(dl.entity) {
                    sl.intensity_lumens = dl.base_lumens * self.light_power_scale;
                }
            } else if let Some(pl) = ctx.world.point_lights.get_mut(dl.entity) {
                pl.intensity_lumens = dl.base_lumens * self.light_power_scale;
            }
        }

        ctx.set_window_title(format!(
            "Monorok v6.2 Showcase — {} | {} | [1-6] Scene [G] Door [F] Sonar [L] Light [N] Dark [V] Viz",
            self.preset.label(),
            if self.preset == ShowcasePreset::AcousticTunnels {
                self.last_acoustic_hud.as_str()
            } else {
                ctx.environment.weather_mode.label()
            },
        ));

        self.rebuild_hud_and_handle_ui_input(ctx);
    }
}

#[derive(Clone, Debug)]
struct GalleryCaptureConfig {
    preset: ShowcasePreset,
    weather_override: Option<(WeatherMode, f32)>,
    art_style: ArtStyleMode,
    dof_override: Option<(f32, f32)>,
    show_hud: bool,
    warmup_frames: u32,
    out_path: std::path::PathBuf,
}

static INITIAL_SHOWCASE_PRESET: std::sync::Mutex<Option<ShowcasePreset>> =
    std::sync::Mutex::new(None);

/// Overrides the starting [`ShowcasePreset`] when launching `InteractiveShowcase`.
pub fn set_initial_showcase_preset(preset: Option<ShowcasePreset>) {
    if let Ok(mut slot) = INITIAL_SHOWCASE_PRESET.lock() {
        *slot = preset;
    }
}

static ACTIVE_GALLERY_CFG: std::sync::Mutex<Option<GalleryCaptureConfig>> =
    std::sync::Mutex::new(None);

struct GalleryCaptureRunner {
    inner: InteractiveShowcase,
    frame_idx: u32,
    warmup_frames: u32,
    out_path: std::path::PathBuf,
}

impl Game for GalleryCaptureRunner {
    fn setup(ctx: &mut EngineContext) -> Self {
        let cfg = ACTIVE_GALLERY_CFG
            .lock()
            .ok()
            .and_then(|g| g.clone())
            .unwrap_or(GalleryCaptureConfig {
                preset: ShowcasePreset::OpticsAndCornellLab,
                weather_override: None,
                art_style: ArtStyleMode::Physical,
                dof_override: None,
                show_hud: true,
                warmup_frames: 24,
                out_path: std::path::PathBuf::from("showcase_shot.png"),
            });
        let mut inner = InteractiveShowcase::setup(ctx);
        inner.orbit_lights_and_sun = false;
        inner.hud_visible = cfg.show_hud;
        inner.load_preset(ctx, cfg.preset);
        ctx.environment.art_style = cfg.art_style;
        if let Some((w_mode, w_int)) = cfg.weather_override {
            ctx.environment.weather_mode = w_mode;
            ctx.environment.weather_intensity = w_int;
        }
        if let Some((aperture, focus_m)) = cfg.dof_override {
            ctx.environment.aperture_coc_scale = aperture;
            ctx.environment.focus_distance_m = focus_m;
        }
        inner.rebuild_hud_and_handle_ui_input(ctx);
        Self {
            inner,
            frame_idx: 0,
            warmup_frames: cfg.warmup_frames,
            out_path: cfg.out_path,
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if self.inner.preset == ShowcasePreset::AcousticTunnels && self.frame_idx == 8 {
            self.inner.fire_sonar_clap(ctx);
        }
        self.inner.update(ctx, dt);
        self.frame_idx += 1;
        if self.frame_idx == self.warmup_frames {
            ctx.request_screenshot(self.out_path.clone());
        }
    }
}

/// Renders an 8-image `1600×900` hardware ray-traced Monorok v6.0 PNG showcase gallery to `out_dir`.
///
/// # Errors
/// Returns an error string if off-screen window creation or PNG writing fails.
#[allow(clippy::too_many_lines)]
pub fn render_showcase_gallery(
    out_dir: &std::path::Path,
) -> Result<Vec<std::path::PathBuf>, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| {
        format!(
            "failed to create gallery directory {}: {e}",
            out_dir.display()
        )
    })?;

    let shots = [
        (
            "showcase_1_optics_cornell_hud.png",
            ShowcasePreset::OpticsAndCornellLab,
            None,
            ArtStyleMode::Physical,
            None,
            true,
            24u32,
        ),
        (
            "showcase_2_volumetric_lens_beams.png",
            ShowcasePreset::VolumetricLensBeams,
            None,
            ArtStyleMode::Physical,
            None,
            false,
            24,
        ),
        (
            "showcase_3_infinite_mirrors.png",
            ShowcasePreset::InfiniteMirrorHall,
            None,
            ArtStyleMode::Physical,
            None,
            false,
            24,
        ),
        (
            "showcase_4_twin_spheres_candle.png",
            ShowcasePreset::TwinSpheresAndCandle,
            None,
            ArtStyleMode::Physical,
            None,
            false,
            24,
        ),
        (
            "showcase_5_weather_heavy_rain.png",
            ShowcasePreset::WeatherCourtyard,
            Some((WeatherMode::HeavyRain, 0.88)),
            ArtStyleMode::Physical,
            None,
            true,
            44,
        ),
        (
            "showcase_6_weather_snow_blizzard.png",
            ShowcasePreset::WeatherCourtyard,
            Some((WeatherMode::SnowBlizzard, 0.94)),
            ArtStyleMode::Physical,
            Some((1.10, 6.2)),
            false,
            52,
        ),
        (
            "showcase_7_art_painterly_kuwahara.png",
            ShowcasePreset::OpticsAndCornellLab,
            None,
            ArtStyleMode::PainterlyKuwahara,
            None,
            false,
            24,
        ),
        (
            "showcase_8_art_physical_cel_ink.png",
            ShowcasePreset::TwinSpheresAndCandle,
            None,
            ArtStyleMode::PhysicalCelInk,
            None,
            false,
            24,
        ),
        (
            "showcase_9_acoustic_tunnels_lab.png",
            ShowcasePreset::AcousticTunnels,
            None,
            ArtStyleMode::Physical,
            None,
            true,
            28,
        ),
    ];

    let engine = Engine {
        window: monorok_platform::WindowConfig {
            title: "Monorok v6.0 — Gallery Capture".to_string(),
            width: 1600,
            height: 900,
            borderless_fullscreen: false,
            dpi_scale_percent: 100,
            hdr_scrgb: false,
        },
        fixed_dt_nanos: FixedClock::HZ_60_NANOS,
    };

    let mut written = Vec::with_capacity(shots.len());
    for (filename, preset, weather_override, art_style, dof_override, show_hud, warmup) in shots {
        let out_path = out_dir.join(filename);
        if let Ok(mut slot) = ACTIVE_GALLERY_CFG.lock() {
            *slot = Some(GalleryCaptureConfig {
                preset,
                weather_override,
                art_style,
                dof_override,
                show_hud,
                warmup_frames: warmup,
                out_path: out_path.clone(),
            });
        }
        let _ = engine.run_windowed::<GalleryCaptureRunner>(false, Some(u64::from(warmup) + 1))?;
        written.push(out_path);
    }
    Ok(written)
}

/// Renders a single `1600×900` preview PNG of [`ShowcasePreset::AcousticTunnels`] to `out_path`.
///
/// # Errors
/// Returns an error string if off-screen window creation or PNG writing fails.
pub fn render_acoustic_tunnels_preview(out_path: &std::path::Path) -> Result<(), String> {
    if let Ok(mut slot) = ACTIVE_GALLERY_CFG.lock() {
        *slot = Some(GalleryCaptureConfig {
            preset: ShowcasePreset::AcousticTunnels,
            weather_override: None,
            art_style: ArtStyleMode::Physical,
            dof_override: None,
            show_hud: true,
            warmup_frames: 28,
            out_path: out_path.to_path_buf(),
        });
    }
    let engine = Engine {
        window: monorok_platform::WindowConfig {
            title: "Monorok v6.1 — Acoustic Tunnels Preview".to_string(),
            width: 1600,
            height: 900,
            borderless_fullscreen: false,
            dpi_scale_percent: 100,
            hdr_scrgb: false,
        },
        fixed_dt_nanos: FixedClock::HZ_60_NANOS,
    };
    let _ = engine.run_windowed::<GalleryCaptureRunner>(false, Some(29))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn procedural_256_pbr_maps_produce_valid_normals_and_roughness() {
        let (c_alb, c_nrm, c_mr) =
            build_checkerboard_pbr_maps(256, 8, [232, 228, 218, 255], [52, 58, 68, 255]);
        let (w_alb, w_nrm, w_mr) = build_wood_grain_pbr_maps(256);
        let (s_alb, s_nrm, s_mr) = build_stone_masonry_pbr_maps(256);

        let expected = 256 * 256 * 4;
        for (alb, nrm, mr) in [
            (&c_alb, &c_nrm, &c_mr),
            (&w_alb, &w_nrm, &w_mr),
            (&s_alb, &s_nrm, &s_mr),
        ] {
            assert_eq!(alb.len(), expected);
            assert_eq!(nrm.len(), expected);
            assert_eq!(mr.len(), expected);
            // Tangent-space normal Z channel must point outward (> 127) and carry real slope detail.
            let min_z = nrm.chunks_exact(4).map(|p| p[2]).min().unwrap();
            let min_x = nrm.chunks_exact(4).map(|p| p[0]).min().unwrap();
            let max_x = nrm.chunks_exact(4).map(|p| p[0]).max().unwrap();
            assert!(min_z > 128, "normal Z channel should remain +Z hemisphere");
            assert!(
                max_x - min_x >= 16,
                "normal map should contain surface relief"
            );
            // Roughness channel should vary across surface vs seams/grain.
            let min_r = mr.chunks_exact(4).map(|p| p[1]).min().unwrap();
            let max_r = mr.chunks_exact(4).map(|p| p[1]).max().unwrap();
            assert!(
                max_r - min_r >= 32,
                "MR green channel should encode roughness variation"
            );
        }
    }

    #[test]
    fn showcase_scenes_populate_fog_volumes_puddles_and_foliage() {
        let mut ctx = EngineContext::default();
        let mut sc = InteractiveShowcase::setup(&mut ctx);

        // Scene 1: no fog volumes, auto rain/puddles.
        sc.load_preset(&mut ctx, ShowcasePreset::OpticsAndCornellLab);
        assert_eq!(ctx.assets.fog_volumes(), []);
        assert!(ctx.environment.rain_wetness_override < 0.0);

        // Scene 2: optical chamber volumetric haze volumes.
        sc.load_preset(&mut ctx, ShowcasePreset::VolumetricLensBeams);
        assert_eq!(ctx.assets.fog_volumes().len(), 2);

        // Scene 5: rain wetness + puddle overrides, courtyard foliage, and mist fog volumes.
        sc.load_preset(&mut ctx, ShowcasePreset::WeatherCourtyard);
        assert!(ctx.environment.rain_wetness_override > 0.8);
        assert!(ctx.environment.puddle_coverage_override > 0.6);
        assert_eq!(ctx.assets.fog_volumes().len(), 3);

        // Scene 6: subterranean damp tunnel fog + anomaly vapor volumes.
        sc.load_preset(&mut ctx, ShowcasePreset::AcousticTunnels);
        assert_eq!(ctx.assets.fog_volumes().len(), 4);
        assert!(ctx.environment.rain_wetness_override < 0.0);
    }
}
