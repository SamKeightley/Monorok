#![forbid(unsafe_code)]
//! 3D Counterpart to `audio_synth_and_panning_2d` (spatial 3D Doppler + UTD portal diffraction +
//! GPU 3D echolocation wavefront rings!).
//!
//! Run with: `cargo run --release -p monorok-examples --example audio_spatial_doppler_3d`

use monorok::ecs::AudioEmitter;
use monorok::input::InputEvent;
use monorok::physics::{BodyHandle, JoltWorld, RigidBodyDesc};
use monorok::prelude::*;
use monorok::{AudioClipBinding, AudioClipId};

#[derive(Debug)]
struct AudioSpatialDoppler3D {
    orbiter: Entity,
    door_entity: Entity,
    door_body: BodyHandle,
    jolt: JoltWorld,
    door_open: bool,
    time_sec: f32,
}

impl Game for AudioSpatialDoppler3D {
    #[allow(clippy::too_many_lines)]
    fn setup(ctx: &mut EngineContext) -> Self {
        ctx.environment.camera_eye = Vec3::new(0.0, 2.8, 7.8);
        ctx.environment.camera_target = Vec3::new(0.0, 1.4, -2.0);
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

        let mut jolt = JoltWorld::new();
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
            let _ = jolt.add_body(RigidBodyDesc {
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
        let door_body = jolt.add_body(RigidBodyDesc {
            position: Vec3::new(0.0, 1.6, 0.0),
            velocity: Vec3::ZERO,
            half_extents: Vec3::new(1.5, 1.6, 0.18),
            inv_mass: 0.0,
            restitution: 0.4,
            friction: 0.5,
        });
        ctx.world.insert_resource(jolt.clone());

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

        let orbiter = ctx.spawn_pbr_prop(
            Vec3::new(0.0, 1.5, -4.2),
            Vec3::ONE,
            sphere_id,
            Color::CYAN,
            0.2,
            0.2,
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

        Self {
            orbiter,
            door_entity,
            door_body,
            jolt,
            door_open: false,
            time_sec: 0.0,
        }
    }

    fn update(&mut self, ctx: &mut EngineContext, dt: f32) {
        if ctx.is_key_down(KeyCode::Escape) {
            ctx.request_quit();
            return;
        }
        self.time_sec += dt;

        for ev in ctx.input_events().to_vec() {
            if let InputEvent::TextInput(ch) = ev {
                match ch.to_ascii_lowercase() {
                    'g' => {
                        self.door_open = !self.door_open;
                        let x = if self.door_open { 2.8 } else { 0.0 };
                        let p = Vec3::new(x, 1.6, 0.0);
                        if let Some(tr) = ctx.world.transforms.get_mut(self.door_entity) {
                            tr.position = p;
                        }
                        if let Some(b) = self.jolt.body_mut(self.door_body) {
                            b.position = p;
                            b.prev_position = p;
                        }
                        ctx.set_acoustic_portal_open(1, self.door_open);
                        ctx.world.insert_resource(self.jolt.clone());
                        ctx.play_sfx_3d(
                            AudioClipId::MODAL_METAL,
                            Vec3::new(0.0, 1.5, 0.0),
                            Vec3::ZERO,
                            -2.0,
                        );
                    }
                    'f' | ' ' => {
                        let p = Vec3::new(0.0, 1.2, 4.5);
                        ctx.play_sfx_3d(AudioClipId::MODAL_GLASS, p, Vec3::ZERO, -1.0);
                        ctx.push_surface_stamp(SurfaceInteractionStamp::sonar_wavefront(
                            p, 22.0, 1.0,
                        ));
                    }
                    _ => {}
                }
            }
        }

        let omega = 1.65_f32;
        let x = (self.time_sec * omega).sin() * 6.8;
        let vx = (self.time_sec * omega).cos() * (6.8 * omega);
        if let Some(tr) = ctx.world.transforms.get_mut(self.orbiter) {
            tr.position = Vec3::new(x, 1.5, -4.0);
        }
        if let Some(v) = ctx.world.velocities.get_mut(self.orbiter) {
            v.linear = Vec3::new(vx, 0.0, 0.0);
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
