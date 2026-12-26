//! Deterministic Frame-Exact Sequencer Timeline & Cubic Hermite Curve Editor (`TOOL-012`).
//!
//! Unifies UE5 Sequencer and Godot `AnimationPlayer` with bit-exact fixed-frame evaluation
//! (`60 Hz` canonical tick grid) across Transform, Camera Cut, Material Scalar, Weather Blend,
//! and Luau Trigger tracks.

use monorok_core::Vec3;

/// Interpolation curve mode between consecutive [`ScalarKeyframe`] entries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KeyInterp {
    Step,
    Linear,
    #[default]
    CubicBezier,
}

/// Scalar keyframe with explicit incoming/outgoing Hermite tangents for smooth ease curves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScalarKeyframe {
    pub frame: u64,
    pub value: f32,
    pub in_tangent: f32,
    pub out_tangent: f32,
    pub interp: KeyInterp,
}

impl ScalarKeyframe {
    #[must_use]
    pub const fn smooth(frame: u64, value: f32) -> Self {
        Self {
            frame,
            value,
            in_tangent: 0.0,
            out_tangent: 0.0,
            interp: KeyInterp::CubicBezier,
        }
    }

    #[must_use]
    pub const fn linear(frame: u64, value: f32) -> Self {
        Self {
            frame,
            value,
            in_tangent: 0.0,
            out_tangent: 0.0,
            interp: KeyInterp::Linear,
        }
    }
}

/// Animated 1D scalar curve with deterministic sorting and Hermite/Bezier evaluation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AnimCurve {
    pub keys: Vec<ScalarKeyframe>,
}

impl AnimCurve {
    pub fn insert_key(&mut self, key: ScalarKeyframe) {
        if let Some(existing) = self.keys.iter_mut().find(|k| k.frame == key.frame) {
            *existing = key;
        } else {
            self.keys.push(key);
            self.keys.sort_by_key(|k| k.frame);
        }
    }

    #[must_use]
    pub fn evaluate(&self, frame: u64) -> Option<f32> {
        let first = self.keys.first()?;
        if frame <= first.frame {
            return Some(first.value);
        }
        let last = self.keys.last()?;
        if frame >= last.frame {
            return Some(last.value);
        }
        let idx = self
            .keys
            .partition_point(|k| k.frame <= frame)
            .saturating_sub(1);
        let a = self.keys[idx];
        let b = self.keys[idx + 1];
        if a.frame == b.frame {
            return Some(a.value);
        }
        let dt = (b.frame - a.frame) as f32;
        let t = ((frame - a.frame) as f32 / dt).clamp(0.0, 1.0);
        match a.interp {
            KeyInterp::Step => Some(a.value),
            KeyInterp::Linear => Some(a.value + (b.value - a.value) * t),
            KeyInterp::CubicBezier => {
                let t2 = t * t;
                let t3 = t2 * t;
                let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
                let h10 = t3 - 2.0 * t2 + t;
                let h01 = -2.0 * t3 + 3.0 * t2;
                let h11 = t3 - t2;
                Some(
                    h00 * a.value
                        + h10 * dt * a.out_tangent
                        + h01 * b.value
                        + h11 * dt * b.in_tangent,
                )
            }
        }
    }
}

/// Semantic target bound to a [`SequencerTrack`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TrackBinding {
    NodePosition { node_id: u32 },
    MaterialScalar { material_slot: u32, param: String },
    WeatherFront { param: String },
    CameraCut,
    LuauTrigger { script_fn: String },
}

/// Single animated track inside a [`StudioSequence`].
#[derive(Clone, Debug, PartialEq)]
pub struct SequencerTrack {
    pub id: String,
    pub binding: TrackBinding,
    pub muted: bool,
    pub curve_x: AnimCurve,
    pub curve_y: AnimCurve,
    pub curve_z: AnimCurve,
    pub trigger_frames: Vec<u64>,
}

/// Evaluated deterministic sample for a single frame of a [`StudioSequence`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SequencerFrameSample {
    pub frame: u64,
    pub node_positions: Vec<(u32, Vec3)>,
    pub material_scalars: Vec<(u32, String, f32)>,
    pub weather_scalars: Vec<(String, f32)>,
    pub active_camera_slot: Option<u32>,
    pub fired_luau_triggers: Vec<String>,
}

/// Complete deterministic Sequencer clip (UE5 Level Sequence + Godot `AnimationPlayer` parity).
#[derive(Clone, Debug, PartialEq)]
pub struct StudioSequence {
    pub name: String,
    pub fps: u32,
    pub duration_frames: u64,
    pub current_frame: u64,
    pub playing: bool,
    pub looping: bool,
    pub tracks: Vec<SequencerTrack>,
}

impl Default for StudioSequence {
    fn default() -> Self {
        Self::new("MainSequence", 300)
    }
}

impl StudioSequence {
    #[must_use]
    pub fn new(name: impl Into<String>, duration_frames: u64) -> Self {
        Self {
            name: name.into(),
            fps: 60,
            duration_frames: duration_frames.max(1),
            current_frame: 0,
            playing: false,
            looping: true,
            tracks: Vec::new(),
        }
    }

    pub fn add_position_track(
        &mut self,
        id: impl Into<String>,
        node_id: u32,
        keyframes: &[(u64, Vec3)],
    ) {
        let mut cx = AnimCurve::default();
        let mut cy = AnimCurve::default();
        let mut cz = AnimCurve::default();
        for &(frame, pos) in keyframes {
            cx.insert_key(ScalarKeyframe::smooth(frame, pos.x));
            cy.insert_key(ScalarKeyframe::smooth(frame, pos.y));
            cz.insert_key(ScalarKeyframe::smooth(frame, pos.z));
        }
        self.tracks.push(SequencerTrack {
            id: id.into(),
            binding: TrackBinding::NodePosition { node_id },
            muted: false,
            curve_x: cx,
            curve_y: cy,
            curve_z: cz,
            trigger_frames: Vec::new(),
        });
    }

    pub fn add_scalar_track(
        &mut self,
        id: impl Into<String>,
        binding: TrackBinding,
        keyframes: &[(u64, f32)],
    ) {
        let mut cx = AnimCurve::default();
        for &(frame, val) in keyframes {
            cx.insert_key(ScalarKeyframe::smooth(frame, val));
        }
        self.tracks.push(SequencerTrack {
            id: id.into(),
            binding,
            muted: false,
            curve_x: cx,
            curve_y: AnimCurve::default(),
            curve_z: AnimCurve::default(),
            trigger_frames: Vec::new(),
        });
    }

    pub fn add_luau_trigger_track(
        &mut self,
        id: impl Into<String>,
        script_fn: impl Into<String>,
        mut trigger_frames: Vec<u64>,
    ) {
        trigger_frames.sort_unstable();
        trigger_frames.dedup();
        self.tracks.push(SequencerTrack {
            id: id.into(),
            binding: TrackBinding::LuauTrigger {
                script_fn: script_fn.into(),
            },
            muted: false,
            curve_x: AnimCurve::default(),
            curve_y: AnimCurve::default(),
            curve_z: AnimCurve::default(),
            trigger_frames,
        });
    }

    /// Collects sorted deduplicated keyframe markers across all tracks for timeline scrubber display.
    #[must_use]
    pub fn keyframe_markers(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for t in &self.tracks {
            if t.muted {
                continue;
            }
            out.extend(t.curve_x.keys.iter().map(|k| k.frame));
            out.extend(t.trigger_frames.iter().copied());
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Advances playback by `delta_frames` (respecting `looping`) and returns the evaluated sample.
    pub fn step(&mut self, delta_frames: u64) -> SequencerFrameSample {
        if self.playing {
            let next = self.current_frame.saturating_add(delta_frames);
            self.current_frame = if self.looping {
                next % (self.duration_frames + 1)
            } else {
                next.min(self.duration_frames)
            };
        }
        self.evaluate_frame(self.current_frame)
    }

    /// Deterministically evaluates all non-muted tracks at exact `frame`.
    #[must_use]
    pub fn evaluate_frame(&self, frame: u64) -> SequencerFrameSample {
        let mut sample = SequencerFrameSample {
            frame,
            ..SequencerFrameSample::default()
        };
        for track in &self.tracks {
            if track.muted {
                continue;
            }
            match &track.binding {
                TrackBinding::NodePosition { node_id } => {
                    let x = track.curve_x.evaluate(frame).unwrap_or(0.0);
                    let y = track.curve_y.evaluate(frame).unwrap_or(0.0);
                    let z = track.curve_z.evaluate(frame).unwrap_or(0.0);
                    sample.node_positions.push((*node_id, Vec3::new(x, y, z)));
                }
                TrackBinding::MaterialScalar {
                    material_slot,
                    param,
                } => {
                    if let Some(v) = track.curve_x.evaluate(frame) {
                        sample
                            .material_scalars
                            .push((*material_slot, param.clone(), v));
                    }
                }
                TrackBinding::WeatherFront { param } => {
                    if let Some(v) = track.curve_x.evaluate(frame) {
                        sample.weather_scalars.push((param.clone(), v));
                    }
                }
                TrackBinding::CameraCut => {
                    if let Some(v) = track.curve_x.evaluate(frame) {
                        sample.active_camera_slot = Some(v.round().max(0.0) as u32);
                    }
                }
                TrackBinding::LuauTrigger { script_fn } => {
                    if track.trigger_frames.binary_search(&frame).is_ok() {
                        sample.fired_luau_triggers.push(script_fn.clone());
                    }
                }
            }
        }
        sample
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequencer_evaluates_cubic_position_and_exact_frame_triggers() {
        let mut seq = StudioSequence::new("IntroCutscene", 120);
        seq.add_position_track(
            "cam_dolly",
            1,
            &[
                (0, Vec3::new(0.0, 2.0, 10.0)),
                (120, Vec3::new(0.0, 4.0, 2.0)),
            ],
        );
        seq.add_luau_trigger_track("lightning_cue", "on_lightning_strike", vec![60]);

        let mid = seq.evaluate_frame(60);
        assert_eq!(mid.node_positions.len(), 1);
        assert!((mid.node_positions[0].1.y - 3.0).abs() < 1e-4);
        assert!((mid.node_positions[0].1.z - 6.0).abs() < 1e-4);
        assert_eq!(mid.fired_luau_triggers, vec!["on_lightning_strike"]);
        assert_eq!(seq.keyframe_markers(), vec![0, 60, 120]);
    }
}
