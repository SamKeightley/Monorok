//! Districts, the city clock, and the blocks that stream in around the player.
//!
//! Density is a property of the district and the time of day. A block that is
//! not resident does not contain ambient people.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DistrictId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlockId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CityLayer {
    Street,
    Interior,
    Roof,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DayPhase {
    Night,
    Morning,
    Day,
    Evening,
}

impl DayPhase {
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Night => 0,
            Self::Morning => 1,
            Self::Day => 2,
            Self::Evening => 3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CityClock {
    /// Seconds since midnight, wrapped into a 24 hour day.
    pub seconds: f32,
}

impl Default for CityClock {
    fn default() -> Self {
        Self {
            seconds: 18.0 * 3600.0,
        }
    }
}

impl CityClock {
    #[must_use]
    pub fn phase(self) -> DayPhase {
        let hour = (self.seconds / 3600.0).rem_euclid(24.0);
        if !(5.0..22.0).contains(&hour) {
            DayPhase::Night
        } else if hour < 10.0 {
            DayPhase::Morning
        } else if hour < 17.0 {
            DayPhase::Day
        } else {
            DayPhase::Evening
        }
    }

    pub fn advance(&mut self, dt: f32) {
        if dt > 0.0 {
            self.seconds = (self.seconds + dt).rem_euclid(86_400.0);
        }
    }
}

#[derive(Clone, Debug)]
pub struct District {
    pub id: DistrictId,
    pub name: &'static str,
    pub faction: &'static str,
    /// Ambient density for night, morning, day, and evening.
    pub density: [f32; 4],
    pub pedestrians: &'static [&'static str],
    pub vehicles: &'static [&'static str],
}

impl District {
    #[must_use]
    pub fn density_at(&self, phase: DayPhase) -> f32 {
        self.density[phase.index()].clamp(0.0, 1.0)
    }
}

#[derive(Clone, Debug)]
pub struct CityBlock {
    pub id: BlockId,
    pub district: DistrictId,
    pub cell: [i32; 2],
    pub layer: CityLayer,
    pub lanes: Vec<crate::LaneId>,
    pub resident: bool,
    pub portal_to: Option<BlockId>,
}

/// What the audio engine should play for this block. Individual voices exist
/// only inside the bubble. Everyone else is one crowd bed. Sirens are both a
/// sound and a heat event.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CityAudioFrame {
    pub crowd_bed: f32,
    pub bubble_voices: u32,
    pub siren: bool,
    pub radio_in_vehicle: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evening_and_night_are_different_phases_of_the_same_clock() {
        let mut clock = CityClock {
            seconds: 19.0 * 3600.0,
        };
        assert_eq!(clock.phase(), DayPhase::Evening);
        clock.advance(6.0 * 3600.0);
        assert_eq!(clock.phase(), DayPhase::Night);
    }
}
