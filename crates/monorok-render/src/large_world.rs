//! Camera-relative large-world render extraction (`SPEC.md MATH-003`, `DESIGN.md D-018`)
//! eliminating `f32` vertex/matrix jitter at planetary coordinates (`> 10 km` to `> 1,000,000 km`).

use monorok_core::WorldPos64;
use monorok_ecs::{Transform, World};

use crate::{ExtractedRenderInstance, RenderExtractPacket};

impl RenderExtractPacket {
    /// Extracts visible `Renderable` instances in **camera-relative** `f32` space (`entity - camera_origin`)
    /// using 64-bit sector + sub-sector [`WorldPos64`] coordinates when present, preserving sub-millimetre
    /// GPU matrix precision arbitrarily far from the world origin (`MATH-003`).
    pub fn extract_camera_relative(
        &mut self,
        world: &World,
        camera_origin: WorldPos64,
        prev_camera_origin: WorldPos64,
        alpha: f32,
    ) {
        self.instances.clear();
        let origin_zero = WorldPos64::default();
        let cam_f32_fallback = camera_origin.relative_to(origin_zero);
        let prev_cam_f32_fallback = prev_camera_origin.relative_to(origin_zero);

        for (entity, rend) in world.renderables.iter() {
            if !rend.visible || rend.culled {
                continue;
            }
            let base_curr = world
                .interpolated_transform(entity, alpha)
                .unwrap_or(Transform::IDENTITY);
            let base_prev = world
                .previous_transforms
                .get(entity)
                .map_or(base_curr, |p| p.0);

            let (rel_curr_pos, rel_prev_pos) =
                if let Some(&wp64) = world.world_positions_64.get(entity) {
                    (
                        wp64.relative_to(camera_origin),
                        wp64.relative_to(prev_camera_origin),
                    )
                } else {
                    (
                        base_curr.position - cam_f32_fallback,
                        base_prev.position - prev_cam_f32_fallback,
                    )
                };

            let curr_rel = Transform {
                position: rel_curr_pos,
                rotation: base_curr.rotation,
                scale: base_curr.scale,
            };
            let prev_rel = Transform {
                position: rel_prev_pos,
                rotation: base_prev.rotation,
                scale: base_prev.scale,
            };

            self.instances.push(ExtractedRenderInstance {
                world_from_local: curr_rel.to_matrix(),
                prev_world_from_local: prev_rel.to_matrix(),
                meshlet_asset_id: rend.meshlet_asset_id,
                material_slot: rend.material_slot,
                cast_shadows: u32::from(rend.cast_shadows),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use monorok_ecs::Renderable;

    #[test]
    fn camera_relative_extract_preserves_sub_millimetre_precision_at_1000_km() {
        let mut world = World::new();
        let ship = world.spawn();
        // Place camera at 1,000,000.000 m (1,000 km) and target ship 3.125 m ahead along -Z!
        // Naive `f32` at 1,000,000 m has ULP spacing of 0.0625 m (62.5 mm jitter!).
        let cam_pos = WorldPos64::from_f64(1_000_000.0, 250_000.0, -1_000_000.0);
        let ship_pos = WorldPos64::from_f64(1_000_000.125, 250_001.5, -1_000_003.125);

        world.transforms.insert(ship, Transform::IDENTITY);
        world.world_positions_64.insert(ship, ship_pos);
        world.renderables.insert(
            ship,
            Renderable {
                meshlet_asset_id: 1,
                material_slot: 0,
                cast_shadows: true,
                visible: true,
                culled: false,
            },
        );

        let mut pkt = RenderExtractPacket::default();
        pkt.extract_camera_relative(&world, cam_pos, cam_pos, 1.0);
        assert_eq!(pkt.instances.len(), 1);
        let m = pkt.instances[0].world_from_local;
        let tx = m.cols[3][0];
        let ty = m.cols[3][1];
        let tz = m.cols[3][2];
        assert!((tx - 0.125).abs() < 1e-5);
        assert!((ty - 1.500).abs() < 1e-5);
        assert!((tz + 3.125).abs() < 1e-5);
    }
}
