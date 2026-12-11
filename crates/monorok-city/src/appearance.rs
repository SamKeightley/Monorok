//! Deterministic appearance from an agent id.
//!
//! The same person or car rebuilds the same height, palette, kit, and face
//! whenever their block streams back in. Nothing per citizen is stored.

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Appearance {
    pub height_m: f32,
    pub palette: u8,
    pub kit: u8,
    pub face: u8,
    pub vehicle_style: u8,
}

#[must_use]
pub fn appearance_from_seed(seed: u64) -> Appearance {
    let mixed = splitmix(seed);
    let height = 1.55 + ((mixed & 0x3F) as f32) / 100.0;
    Appearance {
        height_m: height.clamp(1.55, 2.05),
        palette: ((mixed >> 8) & 0x07) as u8,
        kit: ((mixed >> 12) & 0x0F) as u8,
        face: ((mixed >> 20) & 0x1F) as u8,
        vehicle_style: ((mixed >> 28) & 0x07) as u8,
    }
}

fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_seed_rebuilds_the_same_person_and_a_different_seed_does_not() {
        assert_eq!(appearance_from_seed(42), appearance_from_seed(42));
        assert_ne!(appearance_from_seed(1), appearance_from_seed(2));
        let look = appearance_from_seed(42);
        assert!((1.55..2.06).contains(&look.height_m));
        assert!(look.palette < 8);
    }
}
