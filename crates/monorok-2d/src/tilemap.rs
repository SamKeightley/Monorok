//! Orthogonal and `2:1` Isometric Diamond multi-layer tilemaps with animated flipbooks,
//! destructible tile hitpoints/rubble, exact screen-to-tile mouse picking, and frustum-culled
//! `SpriteBatcher` instancing (`Cannon Fodder` & 2D/isometric RTS class).

use std::collections::BTreeMap;

use monorok_math::{Vec2, Vec4};

use crate::{Sprite, SpriteBatcher};

/// Coordinate projection for a [`TilemapLayer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TilemapProjection {
    Orthogonal,
    /// Classic `2:1` isometric diamond projection (`screen_x = (tx - ty) * w/2`, `screen_y = (tx + ty) * h/2`).
    IsometricDiamond,
}

impl TilemapProjection {
    /// Projects integer/fractional tile coordinates `(tx, ty)` into 2D world/screen space.
    #[must_use]
    pub fn tile_to_world(self, tx: f32, ty: f32, tile_size: Vec2) -> Vec2 {
        match self {
            Self::Orthogonal => Vec2::new(tx * tile_size.x, ty * tile_size.y),
            Self::IsometricDiamond => Vec2::new(
                (tx - ty) * (tile_size.x * 0.5),
                (tx + ty) * (tile_size.y * 0.5),
            ),
        }
    }

    /// Inverse-projects a 2D world/screen cursor point back into integer tile coordinates `(tx, ty)`.
    #[must_use]
    pub fn world_to_tile(self, world_pt: Vec2, tile_size: Vec2) -> (i32, i32) {
        let wx = tile_size.x.max(1e-4);
        let wy = tile_size.y.max(1e-4);
        match self {
            Self::Orthogonal => (
                (world_pt.x / wx).floor() as i32,
                (world_pt.y / wy).floor() as i32,
            ),
            Self::IsometricDiamond => {
                let half_w = wx * 0.5;
                let half_h = wy * 0.5;
                let tx = f32::midpoint(world_pt.x / half_w, world_pt.y / half_h);
                let ty = f32::midpoint(world_pt.y / half_h, -(world_pt.x / half_w));
                (tx.floor() as i32, ty.floor() as i32)
            }
        }
    }
}

/// Flipbook animation descriptor for animated water, lava, or hazard tiles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileFlipbook {
    pub base_tile_id: u16,
    pub frame_count: u16,
    pub fps: f32,
}

/// Destructible, flipbook-animated 2D/isometric tile layer (`0` = empty transparent cell).
#[derive(Clone, Debug)]
pub struct TilemapLayer {
    pub cols: usize,
    pub rows: usize,
    pub layer_sort: i16,
    pub atlas_texture_id: u32,
    pub tiles: Vec<u16>,
    pub hitpoints: Vec<u8>,
    pub rubble_tile_id: u16,
    pub flipbooks: BTreeMap<u16, TileFlipbook>,
}

impl TilemapLayer {
    #[must_use]
    pub fn new(cols: usize, rows: usize, layer_sort: i16, atlas_texture_id: u32) -> Self {
        let c = cols.max(1);
        let r = rows.max(1);
        Self {
            cols: c,
            rows: r,
            layer_sort,
            atlas_texture_id,
            tiles: vec![0; c * r],
            hitpoints: vec![0; c * r],
            rubble_tile_id: 1,
            flipbooks: BTreeMap::new(),
        }
    }

    pub fn set_tile(&mut self, tx: usize, ty: usize, tile_id: u16, destructible_hp: u8) {
        if tx < self.cols && ty < self.rows {
            let idx = ty * self.cols + tx;
            self.tiles[idx] = tile_id;
            self.hitpoints[idx] = destructible_hp;
        }
    }

    pub fn register_flipbook(&mut self, flip: TileFlipbook) {
        if flip.frame_count > 1 {
            self.flipbooks.insert(flip.base_tile_id, flip);
        }
    }

    /// Applies splash explosion damage (`grenade` / `rocket`) around `(center_tx, center_ty)`,
    /// converting destroyed destructible tiles into `self.rubble_tile_id` and returning destroyed count.
    pub fn apply_explosion_damage(
        &mut self,
        center_tx: i32,
        center_ty: i32,
        radius_tiles: i32,
        damage: u8,
    ) -> usize {
        let r = radius_tiles.max(0);
        let r2 = r * r;
        let mut destroyed = 0usize;

        for dy in -r..=r {
            for dx in -r..=r {
                if dx * dx + dy * dy > r2 {
                    continue;
                }
                let tx = center_tx + dx;
                let ty = center_ty + dy;
                if tx < 0 || ty < 0 || tx >= self.cols as i32 || ty >= self.rows as i32 {
                    continue;
                }
                let idx = (ty as usize) * self.cols + (tx as usize);
                if self.hitpoints[idx] > 0 && self.tiles[idx] != 0 {
                    if damage >= self.hitpoints[idx] {
                        self.hitpoints[idx] = 0;
                        self.tiles[idx] = self.rubble_tile_id;
                        destroyed += 1;
                    } else {
                        self.hitpoints[idx] -= damage;
                    }
                }
            }
        }
        destroyed
    }

    /// Emits view-culled, flipbook-animated, depth-sorted [`Sprite`] instances into `batcher`.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_visible_sprites(
        &self,
        projection: TilemapProjection,
        tile_size: Vec2,
        view_min: Vec2,
        view_max: Vec2,
        time_secs: f32,
        atlas_cols: u32,
        atlas_rows: u32,
        batcher: &mut SpriteBatcher,
    ) -> usize {
        let a_cols = atlas_cols.max(1);
        let a_rows = atlas_rows.max(1);
        let inv_cols = 1.0 / (a_cols as f32);
        let inv_rows = 1.0 / (a_rows as f32);
        let mut emitted = 0usize;

        for ty in 0..self.rows {
            for tx in 0..self.cols {
                let raw_id = self.tiles[ty * self.cols + tx];
                if raw_id == 0 {
                    continue;
                }
                let pos = projection.tile_to_world(tx as f32, ty as f32, tile_size);
                if pos.x + tile_size.x < view_min.x
                    || pos.x - tile_size.x > view_max.x
                    || pos.y + tile_size.y < view_min.y
                    || pos.y - tile_size.y > view_max.y
                {
                    continue;
                }

                let resolved_id = if let Some(fb) = self.flipbooks.get(&raw_id) {
                    let frame = ((time_secs.max(0.0) * fb.fps.max(0.1)).floor() as u32)
                        % u32::from(fb.frame_count);
                    raw_id.saturating_add(frame as u16)
                } else {
                    raw_id
                };
                let zero_based = u32::from(resolved_id.saturating_sub(1));
                let u_idx = zero_based % a_cols;
                let v_idx = (zero_based / a_cols) % a_rows;
                let z_order = match projection {
                    TilemapProjection::Orthogonal => ty as i32,
                    TilemapProjection::IsometricDiamond => (tx + ty) as i32,
                };

                batcher.push(Sprite {
                    position: pos,
                    size: tile_size,
                    uv_min: Vec2::new((u_idx as f32) * inv_cols, (v_idx as f32) * inv_rows),
                    uv_max: Vec2::new(
                        ((u_idx + 1) as f32) * inv_cols,
                        ((v_idx + 1) as f32) * inv_rows,
                    ),
                    tint: Vec4::new(1.0, 1.0, 1.0, 1.0),
                    layer: self.layer_sort,
                    z_order,
                    atlas_texture_id: self.atlas_texture_id,
                    ..Sprite::default()
                });
                emitted += 1;
            }
        }
        emitted
    }
}
