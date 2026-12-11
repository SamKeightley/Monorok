//! Lane graph for sidewalks, roads, and signalized crossings.
//!
//! Cars and pedestrians are distances along a polyline. A navigation mesh is the
//! wrong tool for a lane: agents leave it only when they are promoted into a
//! chase, a crash, or a conversation.

use monorok_core::Vec3;

/// Stop line distance, in metres, at which a closed lane holds traffic.
pub const STOP_LINE_M: f32 = 2.5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LaneId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SignalId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneKind {
    Sidewalk,
    Road,
    Crosswalk,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaneCursor {
    pub lane: LaneId,
    pub distance: f32,
}

#[derive(Clone, Debug)]
pub struct Lane {
    pub id: LaneId,
    pub kind: LaneKind,
    pub points: Vec<Vec3>,
    pub width: f32,
    pub speed: f32,
    pub next: Option<LaneId>,
    pub signal: Option<SignalId>,
    pub length: f32,
    cumulative: Vec<f32>,
}

#[derive(Clone, Debug)]
pub struct SignalPhase {
    pub duration: f32,
    pub open: Vec<LaneId>,
}

#[derive(Clone, Debug)]
pub struct TrafficSignal {
    pub id: SignalId,
    pub phases: Vec<SignalPhase>,
    pub phase: usize,
    pub elapsed: f32,
}

#[derive(Clone, Debug, Default)]
pub struct LaneGraph {
    lanes: Vec<Lane>,
    signals: Vec<TrafficSignal>,
}

impl LaneGraph {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_lane(
        &mut self,
        kind: LaneKind,
        points: Vec<Vec3>,
        width: f32,
        speed: f32,
    ) -> LaneId {
        let id = LaneId(self.lanes.len() as u32);
        let (length, cumulative) = polyline_metrics(&points);
        self.lanes.push(Lane {
            id,
            kind,
            points,
            width: width.max(0.4),
            speed: speed.max(0.1),
            next: None,
            signal: None,
            length,
            cumulative,
        });
        id
    }

    pub fn link(&mut self, from: LaneId, to: LaneId) {
        if let Some(lane) = self.lanes.get_mut(from.0 as usize) {
            lane.next = Some(to);
        }
    }

    pub fn bind_signal(&mut self, lane: LaneId, signal: SignalId) {
        if let Some(lane) = self.lanes.get_mut(lane.0 as usize) {
            lane.signal = Some(signal);
        }
    }

    pub fn add_signal(&mut self, phases: Vec<SignalPhase>) -> SignalId {
        let id = SignalId(self.signals.len() as u32);
        self.signals.push(TrafficSignal {
            id,
            phases,
            phase: 0,
            elapsed: 0.0,
        });
        id
    }

    #[must_use]
    pub fn lane(&self, id: LaneId) -> Option<&Lane> {
        self.lanes.get(id.0 as usize)
    }

    #[must_use]
    pub fn lanes(&self) -> &[Lane] {
        &self.lanes
    }

    pub fn step_signals(&mut self, dt: f32) {
        if dt <= 0.0 {
            return;
        }
        for signal in &mut self.signals {
            if signal.phases.is_empty() {
                continue;
            }
            signal.elapsed += dt;
            let duration = signal.phases[signal.phase].duration.max(0.05);
            if signal.elapsed >= duration {
                signal.elapsed -= duration;
                signal.phase = (signal.phase + 1) % signal.phases.len();
            }
        }
    }

    /// A lane with no signal is always open. A bound signal is open only while
    /// the current phase lists that lane.
    #[must_use]
    pub fn is_open(&self, lane: LaneId) -> bool {
        let Some(lane) = self.lane(lane) else {
            return false;
        };
        let Some(signal_id) = lane.signal else {
            return true;
        };
        let Some(signal) = self.signals.get(signal_id.0 as usize) else {
            return true;
        };
        signal
            .phases
            .get(signal.phase)
            .is_some_and(|phase| phase.open.contains(&lane.id))
    }

    #[must_use]
    pub fn sample(&self, lane: LaneId, distance: f32) -> Option<(Vec3, Vec3)> {
        let lane = self.lane(lane)?;
        Some(sample_polyline(&lane.points, &lane.cumulative, distance))
    }

    /// Projects `point` onto `lane` and returns the along-lane distance.
    #[must_use]
    pub fn project(&self, lane: LaneId, point: Vec3) -> Option<LaneCursor> {
        let lane = self.lane(lane)?;
        if lane.points.len() < 2 {
            return None;
        }
        let mut best_d = f32::MAX;
        let mut best_s = 0.0_f32;
        for i in 0..lane.points.len() - 1 {
            let a = lane.points[i];
            let b = lane.points[i + 1];
            let ab = b - a;
            let len_sq = ab.length_sq().max(1.0e-8);
            let t = ((point - a).dot(ab) / len_sq).clamp(0.0, 1.0);
            let closest = a.lerp(b, t);
            let dist = Vec3::new(point.x - closest.x, 0.0, point.z - closest.z).length_sq();
            if dist < best_d {
                best_d = dist;
                best_s = lane.cumulative[i] + (lane.cumulative[i + 1] - lane.cumulative[i]) * t;
            }
        }
        Some(LaneCursor {
            lane: lane.id,
            distance: best_s,
        })
    }

    /// Walks `delta` metres. A closed signal holds the agent at the stop line
    /// instead of letting them enter the intersection.
    #[must_use]
    pub fn advance(
        &self,
        mut lane: LaneId,
        mut distance: f32,
        mut delta: f32,
    ) -> (LaneCursor, bool) {
        let mut held = false;
        if delta < 0.0 {
            delta = 0.0;
        }
        for _ in 0..4 {
            let Some(current) = self.lane(lane) else {
                break;
            };
            let room = (current.length - distance).max(0.0);
            if delta <= room {
                distance += delta;
                if !self.is_open(lane) && current.length - distance <= STOP_LINE_M {
                    distance = (current.length - STOP_LINE_M).max(0.0);
                    held = true;
                }
                return (LaneCursor { lane, distance }, held);
            }
            if !self.is_open(lane) {
                distance = (current.length - STOP_LINE_M).max(0.0);
                return (LaneCursor { lane, distance }, true);
            }
            let Some(next) = current.next else {
                return (
                    LaneCursor {
                        lane,
                        distance: current.length,
                    },
                    false,
                );
            };
            delta -= room;
            lane = next;
            distance = 0.0;
        }
        (LaneCursor { lane, distance }, held)
    }

    /// Closest sample on a sidewalk to `point`, used to drop a response squad
    /// at the edge of the player's bubble.
    #[must_use]
    pub fn nearest_sidewalk(&self, point: Vec3) -> Option<LaneCursor> {
        let mut best: Option<(f32, LaneCursor)> = None;
        for lane in &self.lanes {
            if lane.kind != LaneKind::Sidewalk || lane.length <= 0.5 {
                continue;
            }
            let mut s = 0.0_f32;
            while s <= lane.length {
                let (pos, _) = sample_polyline(&lane.points, &lane.cumulative, s);
                let d = Vec3::new(pos.x - point.x, 0.0, pos.z - point.z).length_sq();
                let cursor = LaneCursor {
                    lane: lane.id,
                    distance: s,
                };
                if best.is_none_or(|(best_d, _)| d < best_d) {
                    best = Some((d, cursor));
                }
                s += 2.0;
            }
        }
        best.map(|(_, cursor)| cursor)
    }
}

fn polyline_metrics(points: &[Vec3]) -> (f32, Vec<f32>) {
    let mut cumulative = Vec::with_capacity(points.len().max(1));
    cumulative.push(0.0);
    let mut total = 0.0_f32;
    for pair in points.windows(2) {
        total += (pair[1] - pair[0]).length();
        cumulative.push(total);
    }
    (total, cumulative)
}

fn sample_polyline(points: &[Vec3], cumulative: &[f32], distance: f32) -> (Vec3, Vec3) {
    if points.len() < 2 {
        let p = points.first().copied().unwrap_or(Vec3::ZERO);
        return (p, Vec3::new(0.0, 0.0, 1.0));
    }
    let end = *cumulative.last().unwrap_or(&0.0);
    let distance = distance.clamp(0.0, end);
    let mut index = cumulative
        .partition_point(|mark| *mark < distance)
        .saturating_sub(1);
    if index >= points.len() - 1 {
        index = points.len() - 2;
    }
    let span = (cumulative[index + 1] - cumulative[index]).max(1.0e-4);
    let t = ((distance - cumulative[index]) / span).clamp(0.0, 1.0);
    let position = points[index].lerp(points[index + 1], t);
    let tangent = (points[index + 1] - points[index]).normalize_or_zero();
    (position, tangent)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approach() -> (LaneGraph, LaneId, LaneId) {
        let mut graph = LaneGraph::new();
        let road = graph.add_lane(
            LaneKind::Road,
            vec![Vec3::new(0.0, 0.0, 0.0), Vec3::new(20.0, 0.0, 0.0)],
            3.5,
            12.0,
        );
        let exit = graph.add_lane(
            LaneKind::Road,
            vec![Vec3::new(20.0, 0.0, 0.0), Vec3::new(40.0, 0.0, 0.0)],
            3.5,
            12.0,
        );
        graph.link(road, exit);
        let signal = graph.add_signal(vec![
            SignalPhase {
                duration: 5.0,
                open: vec![],
            },
            SignalPhase {
                duration: 5.0,
                open: vec![road],
            },
        ]);
        graph.bind_signal(road, signal);
        (graph, road, exit)
    }

    #[test]
    fn red_signal_holds_at_the_stop_line_and_green_releases_into_the_next_lane() {
        let (mut graph, road, exit) = approach();
        let (held, stopped) = graph.advance(road, 0.0, 30.0);
        assert!(stopped);
        assert_eq!(held.lane, road);
        assert!((held.distance - (20.0 - STOP_LINE_M)).abs() < 1.0e-3);

        graph.step_signals(5.0);
        assert!(graph.is_open(road));
        let (gone, still) = graph.advance(road, held.distance, 8.0);
        assert!(!still);
        assert_eq!(gone.lane, exit);
        assert!(gone.distance > 1.0);
    }
}
