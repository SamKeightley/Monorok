#![forbid(unsafe_code)]
//! 3D Counterpart to `audio_synth_and_panning_2d` (spatial 3D Doppler + UTD portal diffraction +
//! GPU 3D echolocation wavefront rings!).
//!
//! Run with: `cargo run --release -p monorok-examples --example audio_spatial_doppler_3d`

use monorok::ecs::AudioEmitter;
use monorok::prelude::*;
use monorok::{AudioClipBinding, AudioClipId};

#[derive(Debug)]
struct AudioSpatialDoppler3D {
    orbiter: Entity,
    orbiter_light: Entity,
    door_entity: Entity,
    door_body: BodyHandle,
    door_open: bool,
    sonar_timer: f32,
    time_sec: f32,
}

impl Game for AudioSpatialDoppler3D {
    #[allow(clippy::too_many_lines)]
    fn setup(ctx: &mut EngineContext) -> Self {
        ctx.environment.camera_eye = Vec3::new(0.0, 6.2, 8.8);
        ctx.environment.camera_target = Vec3::new(0.0, 1.0, -1.6);
        ctx.environment.sun_illuminance_lux = 4_800.0;
        ctx.environment.sky_intensity = 0.22;
        ctx.stop_music(0.0);

        let floor_id = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::plane(20.0, 20.0, 2, 2));
        let sphere_id = ctx
            .assets
            .register_mesh(RuntimeMeshAsset::uv_sphere(0.45, 20, 30));
        let _ = ctx.spawn_pbr_prop(
            Vec3::ZERO,
            Vec3::ONE,
            floor_id,
            Color::rgba8(46, 52, 64, 255),
            0.05,
            0.70,
        );

        // Left & right stone baffle walls leaving a central doorway (`x in [-1.5, 1.5]`) and two outer corridors!
        for x in [-4.0_f32, 4.0_f32] {
            let _ = ctx.spawn_pbr_prop(
                Vec3::new(x, 1.6, 0.0),
                Vec3::new(5.0, 3.2, 0.5),
                0,
                Color::GRAY,
                0.05,
                0.78,
            );
            let _ = ctx.physics_mut().add_body(RigidBodyDesc {
                position: Vec3::new(x, 1.6, 0.0),
                velocity: Vec3::ZERO,
                half_extents: Vec3::new(2.5, 1.6, 0.25),
                inv_mass: 0.0,
                restitution: 0.2,
                friction: 0.7,
            });
        }

        let door_entity = ctx.spawn_pbr_prop(
            Vec3::new(0.0, 1.6, 0.0),
            Vec3::new(3.0, 3.2, 0.36),
            0,
            Color::ORANGE,
            0.85,
            0.20,
        );
        let door_body = ctx.physics_mut().add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 1.6, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(1.5, 1.6, 0.18),
            inv_mass: 0.0,
            restitution: 0.4,
            friction: 0.5,
        });

        let mut portals = vec![
            AcousticPortal::new(1, Vec3::new(0.0, 1.5, 0.0), 1.4),
            AcousticPortal::new(2, Vec3::new(-7.2, 1.5, 0.0), 1.4),
            AcousticPortal::new(3, Vec3::new(7.2, 1.5, 0.0), 1.4),
        ];
        portals[0].open = false;
        ctx.set_acoustic_portals(portals);

        // Synthesize a continuous harmonic chord for unmistakable 3D Doppler & lowpass occlusion!
        let sr = 48_000.0_f32;
        let len = 24_000usize;
        let mut chord = Vec::with_capacity(len);
        let tau = std::f32::consts::TAU;
        for i in 0..len {
            let t = (i as f32) / sr;
            let s = (tau * 220.0 * t).sin() * 0.32
                + (tau * 440.0 * t).sin() * 0.22
                + (tau * 880.0 * t).sin() * 0.16
                + (tau * 1760.0 * t).sin() * 0.12;
            chord.push(s);
        }
        let drone_clip = ctx.register_audio_pcm_48k(chord);

        let orbiter_mat = ctx.assets.register_material(RuntimeMaterialDesc {
            base_color: Color::CYAN.to_array(),
            emissive: [0.4, 2.6, 3.4],
            metallic: 0.1,
            roughness: 0.2,
            ..RuntimeMaterialDesc::default()
        });
        let orbiter = ctx.spawn_mesh_with_material(
            Vec3::new(0.0, 1.5, -4.2),
            Vec3::ONE,
            sphere_id,
            orbiter_mat,
        );
        let orbiter_light = ctx.spawn_point_light(
            Vec3::new(0.0, 2.0, -4.0),
            PointLight {
                color: Vec3::new(0.2, 0.85, 1.0),
                intensity_lumens: 120.0,
                range_m: 12.0,
                source_radius_m: 0.2,
                cast_shadows: true,
            },
        );
        ctx.world
            .velocities
            .insert(orbiter, Velocity::from_linear(Vec3::ZERO));
        ctx.world.audio_emitters.insert(
            orbiter,
            AudioEmitter {
                bus_id: 2,
                gain_db: -2.0,
                occluded: false,
                attenuation: 0.07,
            },
        );
        ctx.world
            .insert_custom(orbiter, AudioClipBinding(drone_clip));
        ctx.push_surface_stamp(SurfaceInteractionStamp::sonar_wavefront(
            Vec3::new(0.0, 0.6, -3.6),
            22.0,
            1.0,
        ));

        Self {
            orbiter,
            orbiter_light,
            door_entity,
            door_body,
            door_open: false,
            sonar_timer: 1.8,
            time_sec: 0.0,
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }
        self.time_sec += dt;
        self.sonar_timer -= dt;

        if ctx.key_just_pressed(KeyCode::KeyG) {
            self.door_open = !self.door_open;
            let x = if self.door_open { 2.8 } else { 0.0 };
            let p = Vec3::new(x, 1.6, 0.0);
            if let Some(tr) = ctx.world.transforms.get_mut(self.door_entity) {
                tr.position = p;
            }
            if let Some(b) = ctx.physics_mut().body_mut(self.door_body) {
                b.position = p;
                b.prev_position = p;
            }
            ctx.set_acoustic_portal_open(1, self.door_open);
            ctx.play_sfx_3d(
                AudioClipId::MODAL_METAL,
                Vec3::new(0.0, 1.5, 0.0),
                Vec3::ZERO,
                -2.0,
            );
        }
        if ctx.key_just_pressed(KeyCode::KeyF) || ctx.key_just_pressed(KeyCode::Space) {
            let p = Vec3::new(0.0, 1.2, 4.5);
            ctx.play_sfx_3d(AudioClipId::MODAL_GLASS, p, Vec3::ZERO, -1.0);
            ctx.push_surface_stamp(SurfaceInteractionStamp::sonar_wavefront(p, 22.0, 1.0));
        }

        let omega = 1.65_f32;
        let x = (self.time_sec * omega).sin() * 6.8;
        let vx = (self.time_sec * omega).cos() * (6.8 * omega);
        if let Some(tr) = ctx.world.transforms.get_mut(self.orbiter) {
            tr.position = Vec3::new(x, 1.5, -4.0);
        }
        if let Some(tr) = ctx.world.transforms.get_mut(self.orbiter_light) {
            tr.position = Vec3::new(x, 2.2, -3.8);
        }
        if let Some(v) = ctx.world.velocities.get_mut(self.orbiter) {
            v.linear = Vec3::new(vx, 0.0, 0.0);
        }
        if self.sonar_timer <= 0.0 {
            self.sonar_timer = 1.8;
            ctx.push_surface_stamp(SurfaceInteractionStamp::sonar_wavefront(
                Vec3::new(x, 0.6, -3.8),
                22.0,
                1.0,
            ));
        }

        ctx.canvas_2d.text(
            format!(
                "3D DOPPLER, MULTI-PORTAL DIFFRACTION & SONAR | [G] DOOR: {} | [F/SPACE] SONAR PULSE",
                if self.door_open { "OPEN" } else { "SEALED" }
            ),
            Vec2::new(24.0, 20.0),
            16.5,
            Color::RAYWHITE,
        );
    }
}

fn main() {
    monorok_examples::run_example::<AudioSpatialDoppler3D>(
        "Monorok Example [3D] — Doppler, Portal Diffraction & Sonar Wavefronts",
    );
}
