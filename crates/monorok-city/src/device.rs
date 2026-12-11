//! Networked city devices and the quickhack that applies a status to one of them.
//!
//! Cameras are perception sources for heat. A disabled camera sees nothing.

use monorok_core::Vec3;

use crate::BlockId;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceKind {
    Door,
    Camera,
    Turret,
    AccessPoint,
    Shop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HackEffect {
    Distract,
    Disable,
    Overload,
    Unlock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HackError {
    UnknownDevice,
    OutOfView,
}

#[derive(Clone, Debug)]
pub struct CityDevice {
    pub id: DeviceId,
    pub kind: DeviceKind,
    pub position: Vec3,
    pub facing: Vec3,
    pub range: f32,
    pub fov_cos: f32,
    pub hack: Option<HackEffect>,
    pub block: BlockId,
}

#[derive(Clone, Debug, Default)]
pub struct DeviceGraph {
    devices: Vec<CityDevice>,
}

impl DeviceGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(
        &mut self,
        kind: DeviceKind,
        position: Vec3,
        facing: Vec3,
        range: f32,
        block: BlockId,
    ) -> DeviceId {
        let id = DeviceId(self.devices.len() as u32);
        self.devices.push(CityDevice {
            id,
            kind,
            position,
            facing: facing.normalize_or_zero(),
            range: range.max(0.5),
            fov_cos: 0.5,
            hack: None,
            block,
        });
        id
    }

    #[must_use]
    pub fn get(&self, id: DeviceId) -> Option<&CityDevice> {
        self.devices.get(id.0 as usize)
    }

    /// Applies `effect` when the device lies inside the player's view cone.
    ///
    /// # Errors
    ///
    /// Returns [`HackError::UnknownDevice`] when `id` is not in the graph, and
    /// [`HackError::OutOfView`] when the device is outside the view cone.
    pub fn quickhack(
        &mut self,
        id: DeviceId,
        effect: HackEffect,
        player: Vec3,
        view_dir: Vec3,
    ) -> Result<(), HackError> {
        let Some(device) = self.devices.get_mut(id.0 as usize) else {
            return Err(HackError::UnknownDevice);
        };
        if !in_view(player, view_dir, device.position, device.range, 0.6) {
            return Err(HackError::OutOfView);
        }
        device.hack = Some(effect);
        Ok(())
    }

    /// Cameras that can see `player`. A [`HackEffect::Disable`] camera cannot.
    #[must_use]
    pub fn cameras_seeing(&self, player: Vec3) -> Vec<DeviceId> {
        self.devices
            .iter()
            .filter(|device| device.kind == DeviceKind::Camera)
            .filter(|device| device.hack != Some(HackEffect::Disable))
            .filter(|device| {
                in_view(
                    device.position,
                    device.facing,
                    player,
                    device.range,
                    device.fov_cos,
                )
            })
            .map(|device| device.id)
            .collect()
    }
}

fn in_view(origin: Vec3, facing: Vec3, target: Vec3, range: f32, fov_cos: f32) -> bool {
    let to = target - origin;
    let flat = Vec3::new(to.x, 0.0, to.z);
    let distance = flat.length();
    if distance > range || distance < 1.0e-3 {
        return false;
    }
    let forward = Vec3::new(facing.x, 0.0, facing.z).normalize_or_zero();
    if forward.length_sq() < 1.0e-6 {
        return false;
    }
    (flat / distance).dot(forward) >= fov_cos
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quickhack_requires_the_device_in_view_and_a_disabled_camera_goes_blind() {
        let mut graph = DeviceGraph::new();
        let camera = graph.add(
            DeviceKind::Camera,
            Vec3::new(0.0, 2.0, 6.0),
            Vec3::new(0.0, 0.0, -1.0),
            20.0,
            BlockId(0),
        );
        let player = Vec3::ZERO;
        assert_eq!(graph.cameras_seeing(player), vec![camera]);

        let behind = Vec3::new(0.0, 1.6, 8.0);
        let look_away = Vec3::new(0.0, 0.0, 1.0);
        assert_eq!(
            graph.quickhack(camera, HackEffect::Disable, behind, look_away),
            Err(HackError::OutOfView)
        );
        assert!(graph
            .quickhack(
                camera,
                HackEffect::Disable,
                player,
                Vec3::new(0.0, 0.0, 1.0)
            )
            .is_ok());
        assert_eq!(graph.cameras_seeing(player), []);
    }
}
