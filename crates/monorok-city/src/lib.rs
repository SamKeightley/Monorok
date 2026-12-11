#![forbid(unsafe_code)]
//! Open-world city simulation for dense, populated districts.
//!
//! Almost nobody in the city has a brain. Ambient people and cars are a
//! distance along a lane. Inside the player's bubble they also avoid each
//! other. A bump, an aim, a witnessed crime, or a collision promotes that one
//! slot into a character. Heat picks a response tier and spawns it on the
//! sidewalk at the edge of the bubble.

mod appearance;
mod device;
mod district;
mod heat;
mod lane;
mod vehicle;

pub use appearance::{appearance_from_seed, Appearance};
pub use device::{CityDevice, DeviceGraph, DeviceId, DeviceKind, HackEffect, HackError};
pub use district::{
    BlockId, CityAudioFrame, CityBlock, CityClock, CityLayer, DayPhase, District, DistrictId,
};
pub use heat::{HeatDirector, ResponseTier, Stimulus, StimulusKind};
pub use lane::{
    Lane, LaneCursor, LaneGraph, LaneId, LaneKind, SignalId, SignalPhase, TrafficSignal,
    STOP_LINE_M,
};
pub use vehicle::PlayerVehicle;

use monorok_ai::CrowdSimulator;
use monorok_core::Vec3;
use monorok_ecs::Entity;

const BUBBLE_RADIUS_M: f32 = 16.0;
const DEMOTE_RADIUS_M: f32 = 22.0;
const BUMP_RADIUS_M: f32 = 1.25;
const AIM_RANGE_M: f32 = 12.0;
const AIM_COS: f32 = 0.85;
const PLAYER_RADIUS_M: f32 = 2.0;
const VEHICLE_RADIUS_M: f32 = 1.7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimBand {
    Ambient,
    Bubble,
    Promoted,
    Persistent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotRole {
    Pedestrian,
    Traffic,
    Parked,
    Response,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromoteReason {
    Bump,
    Aim,
    Witness,
    Impact,
    Script,
}

#[derive(Clone, Debug)]
pub struct CitySlot {
    pub id: u64,
    pub role: SlotRole,
    pub band: SimBand,
    pub cursor: LaneCursor,
    pub position: Vec3,
    pub velocity: Vec3,
    pub cruise: f32,
    pub seed: u64,
    pub block: Option<BlockId>,
    pub kinematic: bool,
    pub reason: Option<PromoteReason>,
    pub entity: Option<Entity>,
    pub response: Option<ResponseTier>,
    pub yaw: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct CityInput {
    pub dt: f32,
    pub position: Vec3,
    pub view_dir: Vec3,
    pub aim: bool,
    pub in_vehicle: bool,
    pub throttle: f32,
    pub brake: f32,
    pub steer: f32,
}

impl Default for CityInput {
    fn default() -> Self {
        Self {
            dt: 0.0,
            position: Vec3::ZERO,
            view_dir: Vec3::new(0.0, 0.0, 1.0),
            aim: false,
            in_vehicle: false,
            throttle: 0.0,
            brake: 0.0,
            steer: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CityStepReport {
    pub audio: CityAudioFrame,
    pub heat: f32,
    pub tier: ResponseTier,
    pub cameras_seeing: usize,
    pub ambient: usize,
    pub bubble: usize,
    pub promoted: usize,
}

#[derive(Debug)]
pub struct OpenCity {
    pub graph: LaneGraph,
    pub districts: Vec<District>,
    pub blocks: Vec<CityBlock>,
    pub slots: Vec<CitySlot>,
    pub heat: HeatDirector,
    pub devices: DeviceGraph,
    pub vehicle: PlayerVehicle,
    pub clock: CityClock,
    pub player: Vec3,
    pub view_dir: Vec3,
    aim: bool,
    in_vehicle: bool,
    stimuli: Vec<Stimulus>,
    speeding: bool,
    next_id: u64,
    crowd: CrowdSimulator,
}

impl Default for OpenCity {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenCity {
    #[must_use]
    pub fn new() -> Self {
        Self {
            graph: LaneGraph::new(),
            districts: Vec::new(),
            blocks: Vec::new(),
            slots: Vec::new(),
            heat: HeatDirector::default(),
            devices: DeviceGraph::new(),
            vehicle: PlayerVehicle::default(),
            clock: CityClock::default(),
            player: Vec3::ZERO,
            view_dir: Vec3::new(0.0, 0.0, 1.0),
            aim: false,
            in_vehicle: false,
            stimuli: Vec::new(),
            speeding: false,
            next_id: 1,
            crowd: CrowdSimulator::new(3.0),
        }
    }

    pub fn add_district(&mut self, mut district: District) -> DistrictId {
        let id = DistrictId(self.districts.len() as u32);
        district.id = id;
        self.districts.push(district);
        id
    }

    pub fn add_block(&mut self, mut block: CityBlock) -> BlockId {
        let id = BlockId(self.blocks.len() as u32);
        block.id = id;
        self.blocks.push(block);
        id
    }

    pub fn set_resident(&mut self, id: BlockId, resident: bool) {
        let Some(block) = self.blocks.get_mut(id.0 as usize) else {
            return;
        };
        if block.resident == resident {
            return;
        }
        block.resident = resident;
        if resident {
            self.fill_block(id);
        } else {
            self.slots.retain(|slot| !slot_leaves_with_block(slot, id));
        }
    }

    /// Streams the interior (or roof) linked from this block's door.
    pub fn activate_portal(&mut self, from: BlockId) -> Option<BlockId> {
        let to = self.blocks.get(from.0 as usize)?.portal_to?;
        self.set_resident(to, true);
        Some(to)
    }

    pub fn park(&mut self, block: BlockId, position: Vec3, yaw: f32, seed: u64) -> u64 {
        let id = self.allocate_id();
        self.slots.push(parked_slot(id, block, position, yaw, seed));
        id
    }

    pub fn emit(&mut self, stimulus: Stimulus) {
        self.stimuli.push(stimulus);
    }

    pub fn make_persistent(&mut self, id: u64) -> bool {
        let Some(slot) = self.slots.iter_mut().find(|slot| slot.id == id) else {
            return false;
        };
        slot.band = SimBand::Persistent;
        slot.reason = Some(PromoteReason::Script);
        true
    }

    pub fn bind_entity(&mut self, id: u64, entity: Entity) -> bool {
        let Some(slot) = self.slots.iter_mut().find(|slot| slot.id == id) else {
            return false;
        };
        slot.entity = Some(entity);
        true
    }

    #[must_use]
    pub fn slot(&self, id: u64) -> Option<&CitySlot> {
        self.slots.iter().find(|slot| slot.id == id)
    }

    /// Applies a quickhack using the view from the last [`Self::step`].
    ///
    /// # Errors
    ///
    /// Returns [`HackError::UnknownDevice`] when `id` is not in the graph, and
    /// [`HackError::OutOfView`] when the device is outside that view cone.
    pub fn quickhack(&mut self, id: DeviceId, effect: HackEffect) -> Result<(), HackError> {
        self.devices
            .quickhack(id, effect, self.player, self.view_dir)
    }

    pub fn step(&mut self, input: CityInput) -> CityStepReport {
        let previous = self.clock.phase();
        self.clock.advance(input.dt);
        self.graph.step_signals(input.dt);
        if self.clock.phase() != previous {
            self.refill_ambient();
        }
        self.consume_input(&input);
        self.note_speeding();
        self.apply_stimuli();
        self.sync_bands();
        self.advance_ambient(input.dt);
        self.advance_dynamic(input.dt);
        self.advance_crowd(input.dt);
        self.resolve_impacts();
        let cameras = self.devices.cameras_seeing(self.player);
        if !cameras.is_empty() {
            self.heat.add(4.0 * input.dt.max(0.0));
        }
        self.heat.decay(input.dt);
        self.sync_response();
        self.stimuli.clear();
        self.report(cameras.len())
    }

    fn consume_input(&mut self, input: &CityInput) {
        self.view_dir = input.view_dir;
        self.aim = input.aim;
        self.in_vehicle = input.in_vehicle;
        if input.in_vehicle {
            self.vehicle
                .step(input.throttle, input.brake, input.steer, input.dt);
            self.player = self.vehicle.position;
        } else {
            self.player = input.position;
        }
    }

    fn note_speeding(&mut self) {
        let fast = self.in_vehicle && self.vehicle.speed > 16.0;
        if fast && !self.speeding {
            self.stimuli.push(Stimulus {
                kind: StimulusKind::SpeedingVehicle,
                position: self.vehicle.position,
                radius: 16.0,
                heat: 8.0,
            });
        }
        self.speeding = fast;
    }

    fn apply_stimuli(&mut self) {
        let stimuli = self.stimuli.clone();
        for stimulus in stimuli {
            self.heat.add(stimulus.heat);
            for slot in &mut self.slots {
                if slot.role != SlotRole::Pedestrian || slot.band == SimBand::Persistent {
                    continue;
                }
                if flat_distance(slot.position, stimulus.position) <= stimulus.radius {
                    slot.band = SimBand::Promoted;
                    slot.reason = Some(PromoteReason::Witness);
                }
            }
        }
    }

    fn sync_bands(&mut self) {
        let player = self.player;
        let view = self.view_dir.normalize_or_zero();
        let aim = self.aim;
        for slot in &mut self.slots {
            if slot.role == SlotRole::Response
                || slot.band == SimBand::Persistent
                || !slot.kinematic
            {
                continue;
            }
            let to = Vec3::new(slot.position.x - player.x, 0.0, slot.position.z - player.z);
            let distance = to.length();
            if promote_from_player(slot, distance, to, view, aim) {
                continue;
            }
            demote_or_enter_bubble(slot, distance);
        }
        let snaps: Vec<(usize, Vec3, Vec3)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.band == SimBand::Ambient && slot.kinematic)
            .filter_map(|(index, slot)| {
                self.graph
                    .sample(slot.cursor.lane, slot.cursor.distance)
                    .map(|(position, tangent)| (index, position, tangent))
            })
            .collect();
        for (index, position, tangent) in snaps {
            let slot = &mut self.slots[index];
            slot.position = position;
            if slot.velocity.length_sq() < 1.0e-4 {
                slot.velocity = tangent * slot.cruise;
            }
        }
    }

    fn advance_ambient(&mut self, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        for slot in &mut self.slots {
            if !follows_lane_alone(slot) {
                continue;
            }
            let (cursor, held) =
                self.graph
                    .advance(slot.cursor.lane, slot.cursor.distance, slot.cruise * dt);
            slot.cursor = cursor;
            if let Some((position, tangent)) = self.graph.sample(cursor.lane, cursor.distance) {
                slot.position = position;
                slot.velocity = if held {
                    Vec3::ZERO
                } else {
                    tangent * slot.cruise
                };
                slot.yaw = tangent.x.atan2(tangent.z);
            }
        }
    }

    fn advance_dynamic(&mut self, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        let drag = (1.0 - 1.6 * dt).max(0.0);
        for slot in &mut self.slots {
            if slot.kinematic {
                continue;
            }
            slot.velocity *= drag;
            slot.position += slot.velocity * dt;
        }
    }

    fn advance_crowd(&mut self, dt: f32) {
        self.crowd.agents.clear();
        let mut members = Vec::new();
        for (index, slot) in self.slots.iter().enumerate() {
            if in_crowd(slot) {
                members.push(index);
            }
        }
        for index in &members {
            let slot = &self.slots[*index];
            let desired = desired_velocity(&self.graph, slot, self.player);
            let entity = slot.entity;
            let position = slot.position;
            let radius = body_radius(slot);
            let cruise = slot.cruise.max(0.5);
            let velocity = slot.velocity;
            let agent_id = self.crowd.add_agent(entity, position, radius, cruise);
            let agent = &mut self.crowd.agents[agent_id as usize];
            agent.velocity = velocity;
            agent.preferred_velocity = desired;
        }
        self.crowd.step(dt);
        let updates: Vec<(usize, Vec3, Vec3, Option<LaneCursor>)> = self
            .crowd
            .agents
            .iter()
            .zip(members.iter().copied())
            .map(|(agent, index)| {
                let slot = &self.slots[index];
                let cursor = if slot.role == SlotRole::Response {
                    None
                } else {
                    self.graph.project(slot.cursor.lane, agent.position)
                };
                (index, agent.position, agent.velocity, cursor)
            })
            .collect();
        for (index, position, velocity, cursor) in updates {
            let slot = &mut self.slots[index];
            slot.position = position;
            slot.velocity = velocity;
            if let Some(cursor) = cursor {
                slot.cursor = cursor;
            }
        }
    }

    fn resolve_impacts(&mut self) {
        if !self.in_vehicle {
            return;
        }
        let vehicle = self.vehicle;
        for slot in &mut self.slots {
            if !slot.kinematic || !matches!(slot.role, SlotRole::Traffic | SlotRole::Parked) {
                continue;
            }
            if !vehicle.overlaps(slot.position, VEHICLE_RADIUS_M, PLAYER_RADIUS_M) {
                continue;
            }
            slot.kinematic = false;
            slot.band = SimBand::Promoted;
            slot.role = SlotRole::Traffic;
            slot.reason = Some(PromoteReason::Impact);
            slot.velocity += vehicle.forward * vehicle.speed.max(3.0);
        }
    }

    fn sync_response(&mut self) {
        let tier = self.heat.tier();
        self.slots
            .retain(|slot| slot.role != SlotRole::Response || slot.response == Some(tier));
        if tier == ResponseTier::Quiet
            || self
                .slots
                .iter()
                .any(|slot| slot.role == SlotRole::Response)
        {
            return;
        }
        let edge = self.player + Vec3::new(BUBBLE_RADIUS_M, 0.0, 0.0);
        let origin = self.graph.nearest_sidewalk(edge).unwrap_or(LaneCursor {
            lane: LaneId(0),
            distance: 0.0,
        });
        for index in 0..tier.squad_size() {
            self.spawn_responder(tier, origin, index);
        }
    }

    fn spawn_responder(&mut self, tier: ResponseTier, mut cursor: LaneCursor, index: u32) {
        cursor.distance += index as f32 * 1.6;
        let fallback = self.player + Vec3::new(BUBBLE_RADIUS_M, 0.0, index as f32);
        let position = self
            .graph
            .sample(cursor.lane, cursor.distance)
            .map_or(fallback, |(position, _)| position);
        let id = self.allocate_id();
        self.slots.push(CitySlot {
            id,
            role: SlotRole::Response,
            band: SimBand::Promoted,
            cursor,
            position,
            velocity: Vec3::ZERO,
            cruise: 5.5,
            seed: id ^ 0xC177,
            block: None,
            kinematic: true,
            reason: Some(PromoteReason::Witness),
            entity: None,
            response: Some(tier),
            yaw: 0.0,
        });
    }

    fn refill_ambient(&mut self) {
        let resident: Vec<BlockId> = self
            .blocks
            .iter()
            .filter(|block| block.resident)
            .map(|block| block.id)
            .collect();
        for id in resident {
            self.slots.retain(|slot| !is_refillable_ambient(slot, id));
            self.fill_block(id);
        }
    }

    fn fill_block(&mut self, block_id: BlockId) {
        let Some(block) = self.blocks.get(block_id.0 as usize) else {
            return;
        };
        if !block.resident {
            return;
        }
        let lane_ids = block.lanes.clone();
        let district_id = block.district;
        let (density, pedestrians, vehicles) = {
            let Some(district) = self
                .districts
                .iter()
                .find(|district| district.id == district_id)
            else {
                return;
            };
            (
                district.density_at(self.clock.phase()),
                district.pedestrians,
                district.vehicles,
            )
        };
        if density < 0.05 {
            return;
        }
        let mut spawns = Vec::new();
        for lane_id in lane_ids {
            let Some((kind, length, speed)) = self
                .graph
                .lane(lane_id)
                .map(|lane| (lane.kind, lane.length, lane.speed))
            else {
                continue;
            };
            let (spacing, role, names) = match kind {
                LaneKind::Sidewalk => (7.0 / density, SlotRole::Pedestrian, pedestrians),
                LaneKind::Road => (18.0 / density, SlotRole::Traffic, vehicles),
                LaneKind::Crosswalk => continue,
            };
            if names.is_empty() {
                continue;
            }
            let mut distance = spacing * 0.5;
            let mut index = 0_u32;
            while distance < length {
                let name = names[(index as usize) % names.len()];
                let Some((position, tangent)) = self.graph.sample(lane_id, distance) else {
                    break;
                };
                spawns.push(LaneSpawn {
                    role,
                    cursor: LaneCursor {
                        lane: lane_id,
                        distance,
                    },
                    position,
                    cruise: speed,
                    seed: mix_seed(block_id.0, lane_id.0, index, name),
                    yaw: tangent.x.atan2(tangent.z),
                });
                distance += spacing;
                index += 1;
            }
        }
        for spawn in spawns {
            let id = self.allocate_id();
            self.slots.push(CitySlot {
                id,
                role: spawn.role,
                band: SimBand::Ambient,
                cursor: spawn.cursor,
                position: spawn.position,
                velocity: Vec3::ZERO,
                cruise: spawn.cruise,
                seed: spawn.seed,
                block: Some(block_id),
                kinematic: true,
                reason: None,
                entity: None,
                response: None,
                yaw: spawn.yaw,
            });
        }
    }

    fn report(&self, cameras_seeing: usize) -> CityStepReport {
        let mut ambient = 0_usize;
        let mut bubble = 0_usize;
        let mut promoted = 0_usize;
        let mut voices = 0_u32;
        let mut siren = false;
        for slot in &self.slots {
            match slot.band {
                SimBand::Ambient => ambient += 1,
                SimBand::Bubble => bubble += 1,
                SimBand::Promoted | SimBand::Persistent => promoted += 1,
            }
            if slot.role == SlotRole::Pedestrian
                && matches!(slot.band, SimBand::Bubble | SimBand::Promoted)
            {
                voices += 1;
            }
            if matches!(
                slot.response,
                Some(ResponseTier::Police | ResponseTier::Heavy)
            ) {
                siren = true;
            }
        }
        CityStepReport {
            audio: CityAudioFrame {
                crowd_bed: (ambient as f32 / 24.0).min(1.0),
                bubble_voices: voices,
                siren,
                radio_in_vehicle: self.in_vehicle,
            },
            heat: self.heat.heat,
            tier: self.heat.tier(),
            cameras_seeing,
            ambient,
            bubble,
            promoted,
        }
    }

    fn allocate_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }
}

struct LaneSpawn {
    role: SlotRole,
    cursor: LaneCursor,
    position: Vec3,
    cruise: f32,
    seed: u64,
    yaw: f32,
}

fn parked_slot(id: u64, block: BlockId, position: Vec3, yaw: f32, seed: u64) -> CitySlot {
    CitySlot {
        id,
        role: SlotRole::Parked,
        band: SimBand::Ambient,
        cursor: LaneCursor {
            lane: LaneId(0),
            distance: 0.0,
        },
        position,
        velocity: Vec3::ZERO,
        cruise: 0.0,
        seed,
        block: Some(block),
        kinematic: true,
        reason: None,
        entity: None,
        response: None,
        yaw,
    }
}

fn slot_leaves_with_block(slot: &CitySlot, id: BlockId) -> bool {
    slot.block == Some(id) && matches!(slot.band, SimBand::Ambient | SimBand::Bubble)
}

fn is_refillable_ambient(slot: &CitySlot, id: BlockId) -> bool {
    slot.block == Some(id)
        && slot.band == SimBand::Ambient
        && matches!(slot.role, SlotRole::Pedestrian | SlotRole::Traffic)
}

fn follows_lane_alone(slot: &CitySlot) -> bool {
    if !slot.kinematic || matches!(slot.role, SlotRole::Parked | SlotRole::Response) {
        return false;
    }
    match slot.role {
        SlotRole::Pedestrian | SlotRole::Traffic => slot.band == SimBand::Ambient,
        SlotRole::Parked | SlotRole::Response => false,
    }
}

fn in_crowd(slot: &CitySlot) -> bool {
    if !slot.kinematic {
        return false;
    }
    match slot.role {
        SlotRole::Response => true,
        SlotRole::Pedestrian => {
            matches!(
                slot.band,
                SimBand::Bubble | SimBand::Promoted | SimBand::Persistent
            )
        }
        SlotRole::Traffic => matches!(slot.band, SimBand::Bubble | SimBand::Promoted),
        SlotRole::Parked => false,
    }
}

fn promote_from_player(
    slot: &mut CitySlot,
    distance: f32,
    to: Vec3,
    view: Vec3,
    aim: bool,
) -> bool {
    if slot.role != SlotRole::Pedestrian {
        return false;
    }
    if distance < BUMP_RADIUS_M {
        slot.band = SimBand::Promoted;
        slot.reason = Some(PromoteReason::Bump);
        return true;
    }
    if aim && distance < AIM_RANGE_M && distance > 0.05 {
        let direction = to / distance;
        if direction.dot(view) > AIM_COS {
            slot.band = SimBand::Promoted;
            slot.reason = Some(PromoteReason::Aim);
            return true;
        }
    }
    false
}

fn demote_or_enter_bubble(slot: &mut CitySlot, distance: f32) {
    if slot.band == SimBand::Promoted && distance > DEMOTE_RADIUS_M {
        slot.band = SimBand::Ambient;
        slot.reason = None;
        return;
    }
    if slot.band == SimBand::Ambient && distance < BUBBLE_RADIUS_M {
        slot.band = SimBand::Bubble;
    } else if slot.band == SimBand::Bubble && distance > DEMOTE_RADIUS_M {
        slot.band = SimBand::Ambient;
    }
}

fn desired_velocity(graph: &LaneGraph, slot: &CitySlot, player: Vec3) -> Vec3 {
    if slot.role == SlotRole::Response {
        let to = Vec3::new(player.x - slot.position.x, 0.0, player.z - slot.position.z);
        let distance = to.length();
        if distance < 1.5 {
            return Vec3::ZERO;
        }
        return (to / distance) * 5.5;
    }
    let Some(lane) = graph.lane(slot.cursor.lane) else {
        return Vec3::ZERO;
    };
    if !graph.is_open(slot.cursor.lane) && lane.length - slot.cursor.distance <= STOP_LINE_M + 0.5 {
        return Vec3::ZERO;
    }
    let ahead = (slot.cursor.distance + 4.0).min(lane.length);
    let Some((target, tangent)) = graph.sample(slot.cursor.lane, ahead) else {
        return Vec3::ZERO;
    };
    let to = Vec3::new(target.x - slot.position.x, 0.0, target.z - slot.position.z);
    let distance = to.length();
    if distance < 0.2 {
        tangent * slot.cruise
    } else {
        (to / distance) * slot.cruise
    }
}

fn body_radius(slot: &CitySlot) -> f32 {
    match slot.role {
        SlotRole::Traffic | SlotRole::Parked => 1.6,
        SlotRole::Pedestrian | SlotRole::Response => 0.4,
    }
}

fn flat_distance(a: Vec3, b: Vec3) -> f32 {
    Vec3::new(a.x - b.x, 0.0, a.z - b.z).length()
}

fn mix_seed(block: u32, lane: u32, index: u32, name: &str) -> u64 {
    let mut hash = u64::from(block).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(lane).wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ u64::from(index);
    for byte in name.bytes() {
        hash = hash.wrapping_mul(0x100_0000_01B3) ^ u64::from(byte);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    fn watson() -> District {
        District {
            id: DistrictId(0),
            name: "Watson",
            faction: "Tyger",
            density: [0.15, 0.45, 0.7, 1.0],
            pedestrians: &["street", "vendor", "corp"],
            vehicles: &["sedan", "bike"],
        }
    }

    fn street() -> (OpenCity, BlockId, LaneId) {
        let mut city = OpenCity::new();
        let district = city.add_district(watson());
        let sidewalk = city.graph.add_lane(
            LaneKind::Sidewalk,
            vec![Vec3::new(0.0, 0.0, 5.0), Vec3::new(48.0, 0.0, 5.0)],
            2.0,
            1.4,
        );
        let road = city.graph.add_lane(
            LaneKind::Road,
            vec![Vec3::ZERO, Vec3::new(48.0, 0.0, 0.0)],
            3.5,
            11.0,
        );
        let block = city.add_block(CityBlock {
            id: BlockId(0),
            district,
            cell: [0, 0],
            layer: CityLayer::Street,
            lanes: vec![sidewalk, road],
            resident: false,
            portal_to: None,
        });
        city.set_resident(block, true);
        (city, block, sidewalk)
    }

    #[test]
    fn evening_fills_the_block_and_night_thins_the_ambient_crowd() {
        let (mut city, _, sidewalk) = street();
        assert_eq!(city.clock.phase(), DayPhase::Evening);
        let evening = city.slots.len();
        assert!(evening > 6);
        let before = city.slot(1).expect("first slot").position.x;
        city.step(CityInput {
            dt: 1.0,
            position: Vec3::new(200.0, 0.0, 200.0),
            ..CityInput::default()
        });
        let after = city
            .slots
            .iter()
            .find(|slot| slot.cursor.lane == sidewalk && slot.role == SlotRole::Pedestrian)
            .expect("pedestrian")
            .position
            .x;
        assert!(after > before);

        city.clock.seconds = 2.0 * 3600.0;
        city.step(CityInput {
            dt: 0.0,
            position: Vec3::new(200.0, 0.0, 200.0),
            ..CityInput::default()
        });
        // The clock does not change phase when dt is 0, so force the refill
        // the same way a phase boundary does.
        city.refill_ambient();
        let night = city
            .slots
            .iter()
            .filter(|slot| slot.band == SimBand::Ambient)
            .count();
        assert!(night < evening);
    }

    #[test]
    fn a_gunshot_promotes_a_witness_and_sends_gangers_from_the_bubble_edge() {
        let (mut city, _, _) = street();
        let witness = city
            .slots
            .iter()
            .find(|slot| slot.role == SlotRole::Pedestrian)
            .expect("pedestrian")
            .id;
        let at = city.slot(witness).expect("witness").position;
        city.emit(Stimulus {
            kind: StimulusKind::Gunshot,
            position: at,
            radius: 4.0,
            heat: 20.0,
        });
        let report = city.step(CityInput {
            dt: 0.1,
            position: at + Vec3::new(0.0, 0.0, 3.0),
            ..CityInput::default()
        });
        assert_eq!(
            city.slot(witness).expect("witness").reason,
            Some(PromoteReason::Witness)
        );
        assert_eq!(report.tier, ResponseTier::Gangers);
        assert!(report.heat >= 15.0);
        assert_eq!(
            city.slots
                .iter()
                .filter(|slot| slot.role == SlotRole::Response)
                .count(),
            2
        );
        assert!(!report.audio.siren);
    }

    #[test]
    fn police_heat_raises_a_siren_and_a_disabled_camera_does_not_add_heat() {
        let (mut city, block, _) = street();
        let camera = city.devices.add(
            DeviceKind::Camera,
            Vec3::new(0.0, 2.0, 8.0),
            Vec3::new(0.0, 0.0, -1.0),
            30.0,
            block,
        );
        let seen = city.step(CityInput {
            dt: 0.5,
            position: Vec3::new(0.0, 0.0, 1.0),
            view_dir: Vec3::new(0.0, 0.0, 1.0),
            ..CityInput::default()
        });
        assert_eq!(seen.cameras_seeing, 1);
        assert!(seen.heat > 0.0);
        city.heat.heat = 0.0;
        city.step(CityInput {
            dt: 0.0,
            position: Vec3::new(0.0, 0.0, 1.0),
            view_dir: Vec3::new(0.0, 0.0, 1.0),
            ..CityInput::default()
        });
        assert!(city.quickhack(camera, HackEffect::Disable).is_ok());
        let blind = city.step(CityInput {
            dt: 1.0,
            position: Vec3::new(0.0, 0.0, 1.0),
            ..CityInput::default()
        });
        assert_eq!(blind.cameras_seeing, 0);

        city.heat.heat = 50.0;
        let police = city.step(CityInput {
            dt: 0.05,
            position: Vec3::new(0.0, 0.0, 1.0),
            ..CityInput::default()
        });
        assert_eq!(police.tier, ResponseTier::Police);
        assert!(police.audio.siren);
        assert_eq!(
            city.slots
                .iter()
                .filter(|slot| slot.response == Some(ResponseTier::Police))
                .count(),
            3
        );
    }

    #[test]
    fn hitting_a_lane_car_promotes_only_that_car_into_a_dynamic_body() {
        let (mut city, block, _) = street();
        let parked = city.park(block, Vec3::new(4.0, 0.0, 2.0), 0.0, 9);
        let car_at = city
            .slots
            .iter()
            .find(|slot| slot.role == SlotRole::Traffic)
            .expect("traffic")
            .position;
        city.vehicle.position = car_at;
        let report = city.step(CityInput {
            dt: 0.05,
            in_vehicle: true,
            throttle: 0.0,
            ..CityInput::default()
        });
        assert!(report.audio.radio_in_vehicle);
        let wreck = city
            .slots
            .iter()
            .find(|slot| {
                slot.reason == Some(PromoteReason::Impact) && slot.role == SlotRole::Traffic
            })
            .expect("wreck");
        assert!(!wreck.kinematic);
        assert!(city.slot(parked).expect("parked").kinematic);
        let still_lane = city
            .slots
            .iter()
            .filter(|slot| slot.role == SlotRole::Traffic && slot.kinematic)
            .count();
        assert!(still_lane >= 1);
    }

    #[test]
    fn a_portal_streams_the_interior_and_a_persistent_character_survives_unload() {
        let (mut city, street_id, _) = street();
        let district = city.districts[0].id;
        let interior_lane = city.graph.add_lane(
            LaneKind::Sidewalk,
            vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(12.0, 0.0, 0.0)],
            2.0,
            1.2,
        );
        let interior = city.add_block(CityBlock {
            id: BlockId(0),
            district,
            cell: [0, 0],
            layer: CityLayer::Interior,
            lanes: vec![interior_lane],
            resident: false,
            portal_to: None,
        });
        city.blocks[street_id.0 as usize].portal_to = Some(interior);
        assert!(city.slots.iter().all(|slot| slot.block != Some(interior)));
        city.activate_portal(street_id);
        assert!(city.slots.iter().any(|slot| slot.block == Some(interior)));

        let hero = city
            .slots
            .iter()
            .find(|slot| slot.block == Some(street_id))
            .expect("street slot")
            .id;
        assert!(city.make_persistent(hero));
        city.set_resident(street_id, false);
        assert!(city.slot(hero).is_some());
        assert_eq!(city.slot(hero).expect("hero").band, SimBand::Persistent);
    }

    #[test]
    fn appearance_of_a_spawned_slot_is_stable() {
        let (city, _, _) = street();
        let slot = &city.slots[0];
        assert_eq!(
            appearance_from_seed(slot.seed),
            appearance_from_seed(slot.seed)
        );
    }
}
