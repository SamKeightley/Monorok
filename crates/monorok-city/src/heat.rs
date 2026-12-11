//! District heat and the squad that walks in from the edge of the bubble.
//!
//! Heat does not path every officer in the city. It picks a tier, and the
//! director spawns that tier on a sidewalk at the bubble radius.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StimulusKind {
    Gunshot,
    Explosion,
    SpeedingVehicle,
    Crime,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stimulus {
    pub kind: StimulusKind,
    pub position: monorok_core::Vec3,
    pub radius: f32,
    pub heat: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResponseTier {
    Quiet,
    Gangers,
    Police,
    Heavy,
}

impl ResponseTier {
    #[must_use]
    pub const fn squad_size(self) -> u32 {
        match self {
            Self::Quiet => 0,
            Self::Gangers => 2,
            Self::Police => 3,
            Self::Heavy => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeatDirector {
    pub heat: f32,
    pub decay_per_sec: f32,
}

impl Default for HeatDirector {
    fn default() -> Self {
        Self {
            heat: 0.0,
            decay_per_sec: 1.5,
        }
    }
}

impl HeatDirector {
    pub fn add(&mut self, amount: f32) {
        if amount > 0.0 {
            self.heat = (self.heat + amount).min(100.0);
        }
    }

    pub fn decay(&mut self, dt: f32) {
        if dt > 0.0 {
            self.heat = (self.heat - self.decay_per_sec * dt).max(0.0);
        }
    }

    #[must_use]
    pub fn tier(self) -> ResponseTier {
        if self.heat < 15.0 {
            ResponseTier::Quiet
        } else if self.heat < 40.0 {
            ResponseTier::Gangers
        } else if self.heat < 70.0 {
            ResponseTier::Police
        } else {
            ResponseTier::Heavy
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heat_crosses_tiers_and_decays_back_to_quiet() {
        let mut heat = HeatDirector::default();
        heat.add(20.0);
        assert_eq!(heat.tier(), ResponseTier::Gangers);
        heat.add(30.0);
        assert_eq!(heat.tier(), ResponseTier::Police);
        heat.add(40.0);
        assert_eq!(heat.tier(), ResponseTier::Heavy);
        heat.decay(80.0);
        assert_eq!(heat.tier(), ResponseTier::Quiet);
    }
}
