use std::path::{Path, PathBuf};

use monorok_core::{ArtStyleMode, PhysicalSubstance, Vec3, WeatherMode};
use monorok_scene::{PluvialCanopyHydrology, RuntimeMaterialDesc, SynopticFrontTarget};

use super::{
    import_editor_scene_mrks, CreatorEditor, EditorObject, GameplayRole, LuauBehaviorKind,
    MeshPrimitiveKind,
};
use crate::EngineContext;

impl CreatorEditor {
    /// Overrides the default `.mrks` save target (`scenes/creator_playground.mrks`).
    pub fn set_save_path(&mut self, path: impl Into<PathBuf>) {
        let p = path.into();
        self.asset_shelf.custom_asset_path = p.display().to_string();
        self.scene_save_path = p;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn spawn_editor_object(
        &mut self,
        ctx: &mut EngineContext,
        name: impl Into<String>,
        primitive: MeshPrimitiveKind,
        role: GameplayRole,
        position: Vec3,
        scale: Vec3,
        rgb: [f32; 3],
        metallic: f32,
        roughness: f32,
    ) -> u64 {
        let uid = self.next_uid;
        self.next_uid += 1;
        let mesh_id = self.meshes.mesh_for(primitive);
        let mat_slot = ctx.assets.register_material(RuntimeMaterialDesc {
            base_color: [rgb[0], rgb[1], rgb[2], 1.0],
            metallic,
            roughness,
            ..RuntimeMaterialDesc::default()
        });
        let entity = ctx.spawn_mesh_with_material(position, scale, mesh_id, mat_slot);
        let emissive = match role {
            GameplayRole::GoalOrb => 1.8,
            GameplayRole::BouncyPad => 0.9,
            GameplayRole::PlayerSpawn => 0.7,
            GameplayRole::PointLightNode => 3.5,
            _ => 0.0,
        };
        let obj = EditorObject {
            uid,
            parent_uid: None,
            entity,
            name: name.into(),
            visible: true,
            primitive,
            custom_mesh_id: None,
            role,
            position,
            rotation_deg: Vec3::ZERO,
            scale,
            material_slot: mat_slot,
            base_rgb: rgb,
            metallic,
            roughness,
            clearcoat: if roughness < 0.25 { 0.5 } else { 0.05 },
            emissive_strength: emissive,
            mass_kg: 12.0,
            bounciness: if role == GameplayRole::BouncyPad {
                0.95
            } else if role == GameplayRole::DynamicRigidBody {
                0.06
            } else {
                0.15
            },
            spin_deg_s: if role == GameplayRole::GoalOrb {
                90.0
            } else {
                0.0
            },
            light_lumens: if role == GameplayRole::PointLightNode {
                1_600.0
            } else {
                0.0
            },
            light_range_m: 14.0,
            behavior: LuauBehaviorKind::None,
            behavior_speed: 1.0,
            behavior_amplitude: 1.2,
        };
        obj.sync_to_engine(ctx);
        self.objects.push(obj);
        self.selected_uid = Some(uid);
        self.multi_selected = vec![uid];
        uid
    }

    #[allow(clippy::too_many_lines)]
    pub(super) fn build_starter_courtyard(&mut self, ctx: &mut EngineContext) {
        let _ = self.spawn_editor_object(
            ctx,
            "Courtyard_Floor",
            MeshPrimitiveKind::Cube,
            GameplayRole::StaticCollider,
            Vec3::new(0.0, -0.25, 0.0),
            Vec3::new(18.0, 0.5, 18.0),
            [0.24, 0.27, 0.33],
            0.08,
            0.28,
        );
        let _ = self.spawn_editor_object(
            ctx,
            "Player_Spawn_Pad",
            MeshPrimitiveKind::Cylinder,
            GameplayRole::PlayerSpawn,
            Vec3::new(0.0, 0.08, 5.2),
            Vec3::new(1.6, 0.16, 1.6),
            [0.22, 0.76, 0.66],
            0.35,
            0.24,
        );
        let _ = self.spawn_editor_object(
            ctx,
            "Bouncy_Launch_Pad",
            MeshPrimitiveKind::Cylinder,
            GameplayRole::BouncyPad,
            Vec3::new(-2.8, 0.18, 1.2),
            Vec3::new(1.8, 0.36, 1.8),
            [0.72, 0.38, 0.96],
            0.30,
            0.20,
        );
        let terrace_uid = self.spawn_editor_object(
            ctx,
            "Upper_Terrace",
            MeshPrimitiveKind::Cube,
            GameplayRole::StaticCollider,
            Vec3::new(-2.8, 2.4, -2.8),
            Vec3::new(3.6, 0.45, 3.6),
            [0.32, 0.36, 0.44],
            0.15,
            0.35,
        );
        // Grounded 2+1 physics crate pyramid (`y = 0.45` flush on floor, `y = 1.35` flush on top) —
        // zero air-drop bounce at `t = 0` and zero initial interpenetration!
        for (i, pos) in [
            Vec3::new(-0.55, 0.45, 0.2),
            Vec3::new(0.55, 0.45, 0.2),
            Vec3::new(0.0, 1.35, 0.2),
        ]
        .into_iter()
        .enumerate()
        {
            let _ = self.spawn_editor_object(
                ctx,
                format!("Physics_Crate_{}", i + 1),
                MeshPrimitiveKind::Cube,
                GameplayRole::DynamicRigidBody,
                pos,
                Vec3::splat(0.9),
                [0.91, 0.38, 0.18],
                0.20,
                0.38,
            );
        }
        let _ = self.spawn_editor_object(
            ctx,
            "Goal_Orb_Low",
            MeshPrimitiveKind::Sphere,
            GameplayRole::GoalOrb,
            Vec3::new(3.2, 1.15, 0.5),
            Vec3::splat(0.75),
            [0.95, 0.76, 0.26],
            0.92,
            0.12,
        );
        let orb_high = self.spawn_editor_object(
            ctx,
            "Goal_Orb_Terrace",
            MeshPrimitiveKind::Sphere,
            GameplayRole::GoalOrb,
            Vec3::new(-2.8, 3.55, -2.8),
            Vec3::splat(0.80),
            [0.95, 0.76, 0.26],
            0.92,
            0.12,
        );
        // Parent `Goal_Orb_Terrace` under `Upper_Terrace` out of the box so hierarchy lines & child G/R/S work immediately!
        if let Some(orb) = self.objects.iter_mut().find(|o| o.uid == orb_high) {
            orb.parent_uid = Some(terrace_uid);
        }
        let _ = self.spawn_editor_object(
            ctx,
            "Sanctuary_KeyLight",
            MeshPrimitiveKind::Sphere,
            GameplayRole::PointLightNode,
            Vec3::new(2.6, 4.2, 2.2),
            Vec3::splat(0.38),
            [1.0, 0.82, 0.54],
            0.10,
            0.15,
        );
        self.selected_uid = Some(5); // Select first Physics Crate!
        self.multi_selected = vec![5];
    }

    pub(super) fn apply_atmosphere(&mut self, ctx: &mut EngineContext) {
        let az = self.sun_azimuth_deg.to_radians();
        let el = self.sun_elevation_deg.to_radians();
        ctx.environment.sun_direction =
            Vec3::new(az.cos() * el.cos(), -el.sin(), az.sin() * el.cos()).normalize_or_zero();

        // Advance `#72 SynopticWeatherFrontContinuum` & `#73 CryogenicSurfaceGlazing` toward selected front!
        let target_front = match self.weather_idx {
            1 => SynopticFrontTarget::WarmHumidOverrunning,
            2 => SynopticFrontTarget::SharpColdFrontSquall,
            3 => SynopticFrontTarget::ArcticPolarOutbreak,
            _ => SynopticFrontTarget::FairHighPressure,
        };
        let mut wx_rep = self.weather_continuum.evaluate();
        for _ in 0..8 {
            wx_rep = self.weather_continuum.step_toward_front(target_front, 45.0);
        }
        if self.weather_idx == 2 {
            self.surface_glazing.liquid_water_mm = 2.0;
            self.surface_glazing.glazed_ice_mm = 0.0;
            self.surface_glazing.surface_temp_kelvin = 281.0;
        } else if self.weather_idx == 3 {
            self.surface_glazing.liquid_water_mm = 1.6;
            for _ in 0..45 {
                let _ = self
                    .surface_glazing
                    .step_freeze_thaw(269.0, 0.1, 0.0, 6.0, 2.5, 60.0);
            }
        } else {
            self.surface_glazing.liquid_water_mm = 0.0;
            self.surface_glazing.glazed_ice_mm = 0.0;
            self.surface_glazing.snow_depth_mm = 0.0;
            self.surface_glazing.surface_temp_kelvin = 291.0;
        }

        ctx.environment.weather_mode = match self.weather_idx {
            1 => WeatherMode::GoldenHour,
            2 => WeatherMode::HeavyRain,
            3 => WeatherMode::SnowBlizzard,
            _ => WeatherMode::Clear,
        };
        ctx.environment.weather_intensity = if self.weather_idx == 0 {
            0.0
        } else {
            wx_rep.cloud_cover_0_1.max(0.72)
        };
        ctx.environment.art_style = match self.art_style_idx {
            1 => ArtStyleMode::PainterlyKuwahara,
            2 => ArtStyleMode::PhysicalCelInk,
            3 => ArtStyleMode::RetroBlueNoiseDither,
            _ => ArtStyleMode::Physical,
        };

        // Couple `#71 PluvialCanopyHydrology` Lekner porous wet darkening & `#73` ice glaze onto Courtyard Floor!
        let wet_sat = if self.weather_idx == 2 { 1.0 } else { 0.0 };
        let wet_look = PluvialCanopyHydrology::evaluate_wet_appearance(
            &PhysicalSubstance::REINFORCED_CONCRETE,
            wet_sat,
            self.surface_glazing.liquid_water_mm,
        );
        let glaze = self.surface_glazing.evaluate();
        if let Some(floor) = self
            .objects
            .iter_mut()
            .find(|o| o.name == "Courtyard_Floor")
        {
            floor.base_rgb = if self.weather_idx == 2 {
                [
                    wet_look.darkened_albedo_rgb[0] * 0.72,
                    wet_look.darkened_albedo_rgb[1] * 0.76,
                    wet_look.darkened_albedo_rgb[2] * 0.88,
                ]
            } else if self.weather_idx == 3 {
                [0.62, 0.70, 0.80]
            } else {
                [0.24, 0.27, 0.33]
            };
            floor.roughness = if self.weather_idx == 2 {
                wet_look.effective_roughness.clamp(0.06, 0.35)
            } else if self.weather_idx == 3 {
                0.08
            } else {
                0.28
            };
            floor.clearcoat = wet_look
                .clearcoat_water_film
                .max(glaze.specular_ice_glaze_0_1);
            floor.sync_to_engine(ctx);
        }
    }

    pub(super) fn restore_from_snapshot(
        &mut self,
        ctx: &mut EngineContext,
        snap_objs: Vec<EditorObject>,
        sel: Option<u64>,
    ) {
        for old in &self.objects {
            let _ = ctx.world.despawn(old.entity);
        }
        self.objects.clear();
        for mut item in snap_objs {
            let mesh_id = item
                .custom_mesh_id
                .unwrap_or_else(|| self.meshes.mesh_for(item.primitive));
            item.entity = ctx.spawn_mesh_with_material(
                item.position,
                item.scale,
                mesh_id,
                item.material_slot,
            );
            item.sync_to_engine(ctx);
            self.objects.push(item);
        }
        self.selected_uid = sel;
        self.multi_selected = sel.into_iter().collect();
    }

    /// Loads a `.mrks` file from disk, replacing current scene objects (undoable with `Ctrl+Z`!).
    ///
    /// # Errors
    /// Returns a descriptive `String` if `path` cannot be read or contains no valid scene nodes.
    pub fn load_scene_from_mrks(
        &mut self,
        ctx: &mut EngineContext,
        path: &Path,
    ) -> Result<usize, String> {
        let imported = import_editor_scene_mrks(path)?;
        self.undo
            .record_discrete("Load .mrks Scene", &self.objects, self.selected_uid);
        for old in &self.objects {
            let _ = ctx.world.despawn(old.entity);
        }
        self.objects.clear();
        let mut max_uid = 1u64;
        for node in imported {
            max_uid = max_uid.max(node.uid + 1);
            let mesh_id = self.meshes.mesh_for(node.primitive);
            let mat_slot = ctx.assets.register_material(RuntimeMaterialDesc {
                base_color: [node.base_rgb[0], node.base_rgb[1], node.base_rgb[2], 1.0],
                metallic: node.metallic,
                roughness: node.roughness,
                ..RuntimeMaterialDesc::default()
            });
            let entity = ctx.spawn_mesh_with_material(node.position, node.scale, mesh_id, mat_slot);
            let obj = EditorObject {
                uid: node.uid,
                parent_uid: node.parent_uid,
                entity,
                name: node.name,
                visible: true,
                primitive: node.primitive,
                custom_mesh_id: None,
                role: node.role,
                position: node.position,
                rotation_deg: node.rotation_deg,
                scale: node.scale,
                material_slot: mat_slot,
                base_rgb: node.base_rgb,
                metallic: node.metallic,
                roughness: node.roughness,
                clearcoat: node.clearcoat,
                emissive_strength: node.emissive_strength,
                mass_kg: 12.0,
                bounciness: if node.role == GameplayRole::BouncyPad {
                    0.95
                } else {
                    0.06
                },
                spin_deg_s: if node.role == GameplayRole::GoalOrb {
                    90.0
                } else {
                    0.0
                },
                light_lumens: if node.role == GameplayRole::PointLightNode {
                    1_600.0
                } else {
                    0.0
                },
                light_range_m: 14.0,
                behavior: node.behavior,
                behavior_speed: node.behavior_speed,
                behavior_amplitude: node.behavior_amplitude,
            };
            obj.sync_to_engine(ctx);
            self.objects.push(obj);
        }
        self.next_uid = self.next_uid.max(max_uid);
        self.selected_uid = self.objects.last().map(|o| o.uid);
        self.multi_selected = self.selected_uid.into_iter().collect();
        Ok(self.objects.len())
    }
}
