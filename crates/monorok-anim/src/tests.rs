use monorok_core::{Mat4, Quat, Vec3};
use monorok_ecs::Transform;

use crate::*;

#[test]
fn skeleton_pose_sampling_ik_and_dual_skinning_produce_valid_motion_deltas() {
    let mut skel = Skeleton::new();
    let root = skel
        .add_joint("Pelvis", None, Transform::IDENTITY, Mat4::IDENTITY)
        .unwrap();
    let knee = skel
        .add_joint(
            "Shin",
            Some(root),
            Transform::from_xyz(0.0, 1.0, 0.0),
            Mat4::from_scale_rotation_translation(
                Vec3::ONE,
                Quat::IDENTITY,
                Vec3::new(0.0, -1.0, 0.0),
            ),
        )
        .unwrap();

    let mut clip = AnimationClip::new("Stride", 1.0);
    clip.tracks.push(BoneTrack {
        bone: knee,
        translations: vec![
            Keyframe {
                time_sec: 0.0,
                value: Vec3::new(0.0, 1.0, 0.0),
            },
            Keyframe {
                time_sec: 1.0,
                value: Vec3::new(2.0, 1.0, 0.0),
            },
        ],
        rotations: Vec::new(),
    });

    let mut local_pose = Vec::new();
    let mut model_pose = Vec::new();
    let mut palette = Vec::new();
    let mut skinned = DualSkinnedMeshBuffer::with_vertex_count(1);
    let verts = [SkinVertex {
        bind_position: Vec3::new(0.0, 1.0, 0.0),
        bone_indices: [knee.0, 0, 0, 0],
        bone_weights: [1.0, 0.0, 0.0, 0.0],
    }];

    clip.sample(&skel, 0.0, false, &mut local_pose);
    skel.evaluate_skinning_palette(&local_pose, &mut model_pose, &mut palette)
        .unwrap();
    skinned.skin_frame(&verts, &palette);

    clip.sample(&skel, 0.5, false, &mut local_pose);
    skel.evaluate_skinning_palette(&local_pose, &mut model_pose, &mut palette)
        .unwrap();
    skinned.skin_frame(&verts, &palette);

    assert!((skinned.previous_positions[0].x - 0.0).abs() < 1e-4);
    assert!((skinned.current_positions[0].x - 1.0).abs() < 1e-4);

    let (mid, end) = solve_two_bone_ik_positions(
        Vec3::ZERO,
        1.0,
        1.0,
        Vec3::new(0.0, -1.4, 0.0),
        Vec3::new(0.0, -0.7, 1.0),
    );
    assert!((mid.distance(Vec3::ZERO) - 1.0).abs() < 1e-3);
    assert!((end.distance(mid) - 1.0).abs() < 1e-3);
    assert!(mid.z > 0.2);

    // Verify 1D blend space, inertialization, and damped Look-At (`ANIM-002`, `ANIM-004`).
    let mut idle_clip = AnimationClip::new("Idle", 1.0);
    idle_clip.tracks.push(BoneTrack {
        bone: knee,
        translations: vec![Keyframe {
            time_sec: 0.0,
            value: Vec3::new(0.0, 1.0, 0.0),
        }],
        rotations: Vec::new(),
    });
    let mut bs = BlendSpace1D::new();
    bs.add_sample(0.0, idle_clip);
    bs.add_sample(4.0, clip);

    let mut blended = Vec::new();
    bs.sample(&skel, 2.0, 0.5, &mut blended);
    assert!((blended[knee.0 as usize].position.x - 0.5).abs() < 1e-4);

    let mut cur_pose = skel.rest_pose();
    inertialize_pose_step(&mut cur_pose, &blended, 0.05, 0.05);
    assert!((cur_pose[knee.0 as usize].position.x - 0.25).abs() < 0.02);

    let look_q = solve_damped_look_at_quat(
        Quat::IDENTITY,
        Vec3::ZERO,
        Vec3::new(5.0, 0.0, -5.0),
        1.2,
        20.0,
        0.1,
    );
    let gazed = look_q * Vec3::NEG_Z;
    assert!(gazed.x > 0.3 && gazed.z < -0.3);
}

#[test]
fn bone_masks_2d_blend_spaces_and_root_motion_extract_accurately() {
    let mut skel = Skeleton::new();
    let root = skel
        .add_joint("Pelvis", None, Transform::IDENTITY, Mat4::IDENTITY)
        .unwrap();
    let knee = skel
        .add_joint(
            "Shin",
            Some(root),
            Transform::from_xyz(0.0, 1.0, 0.0),
            Mat4::IDENTITY,
        )
        .unwrap();
    let blended = vec![Transform::IDENTITY, Transform::from_xyz(0.5, 1.0, 0.0)];

    // Verify BoneMask, BlendSpace2D, and root-motion extraction (`ANIM-002`).
    let mut mask = BoneMask::uniform(skel.len(), 0.0);
    mask.set_bone_weight(knee, 1.0);
    let mut masked_out = Vec::new();
    blend_masked_poses(&skel.rest_pose(), &blended, &mask, 1.0, &mut masked_out);
    assert!((masked_out[knee.0 as usize].position.x - 0.5).abs() < 1e-4);

    let mut bs2d = BlendSpace2D::new();
    bs2d.add_sample(0.0, 0.0, AnimationClip::new("Stand", 1.0));
    bs2d.add_sample(1.0, 0.0, AnimationClip::new("StrafeR", 1.0));
    let mut p2d = Vec::new();
    bs2d.sample(&skel, 0.5, 0.0, 0.25, &mut p2d);
    assert_eq!(p2d.len(), 2);

    let mut root_clip = AnimationClip::new("RootAdvance", 1.0);
    root_clip.tracks.push(BoneTrack {
        bone: root,
        translations: vec![
            Keyframe {
                time_sec: 0.0,
                value: Vec3::ZERO,
            },
            Keyframe {
                time_sec: 1.0,
                value: Vec3::new(0.0, 0.0, -3.0),
            },
        ],
        rotations: Vec::new(),
    });
    let (rm_pos, _rm_rot) = extract_root_motion_delta(&root_clip, &skel, 0.0, 0.5);
    assert!((rm_pos.z + 1.5).abs() < 1e-4);
}

#[test]
#[allow(clippy::too_many_lines)]
fn foot_ik_pelvis_drop_and_active_ragdoll_pose_blend_work_accurately() {
    let mut skel = Skeleton::new();
    let pelvis = skel
        .add_joint(
            "Pelvis",
            None,
            Transform::from_xyz(0.0, 1.0, 0.0),
            Mat4::IDENTITY,
        )
        .unwrap();
    let hip_l = skel
        .add_joint(
            "HipL",
            Some(pelvis),
            Transform::from_xyz(-0.15, 0.0, 0.0),
            Mat4::IDENTITY,
        )
        .unwrap();
    let knee_l = skel
        .add_joint(
            "KneeL",
            Some(hip_l),
            Transform::from_xyz(0.0, -0.48, 0.0),
            Mat4::IDENTITY,
        )
        .unwrap();
    let ankle_l = skel
        .add_joint(
            "AnkleL",
            Some(knee_l),
            Transform::from_xyz(0.0, -0.44, 0.0),
            Mat4::IDENTITY,
        )
        .unwrap();
    let hip_r = skel
        .add_joint(
            "HipR",
            Some(pelvis),
            Transform::from_xyz(0.15, 0.0, 0.0),
            Mat4::IDENTITY,
        )
        .unwrap();
    let knee_r = skel
        .add_joint(
            "KneeR",
            Some(hip_r),
            Transform::from_xyz(0.0, -0.48, 0.0),
            Mat4::IDENTITY,
        )
        .unwrap();
    let ankle_r = skel
        .add_joint(
            "AnkleR",
            Some(knee_r),
            Transform::from_xyz(0.0, -0.44, 0.0),
            Mat4::IDENTITY,
        )
        .unwrap();

    let mut ik = FootIkRig::new(
        pelvis,
        vec![
            FootIkLeg {
                hip_bone: hip_l,
                knee_bone: knee_l,
                ankle_bone: ankle_l,
                pole_offset_local: Vec3::new(0.0, -0.2, -0.8),
                foot_sole_offset_m: 0.08,
                weight: 1.0,
            },
            FootIkLeg {
                hip_bone: hip_r,
                knee_bone: knee_r,
                ankle_bone: ankle_r,
                pole_offset_local: Vec3::new(0.0, -0.2, -0.8),
                foot_sole_offset_m: 0.08,
                weight: 1.0,
            },
        ],
    );

    // Left foot stands on a raised step (`y = +0.20`), right foot stands on a lower step (`y = -0.18`)!
    let mut pose = skel.rest_pose();
    for _ in 0..8 {
        pose = skel.rest_pose();
        let solved = ik
            .solve_foot_ik_and_pelvis(
                &skel,
                &Transform::IDENTITY,
                &mut pose,
                0.05,
                |orig, _dir, _max| {
                    let step_y = if orig.x < 0.0 { 0.20 } else { -0.18 };
                    let slope_n = Vec3::new(0.15, 0.98, 0.0).normalize_or_zero();
                    Some((orig.y - step_y, slope_n))
                },
            )
            .unwrap();
        assert_eq!(solved, 2);
    }
    assert!(
        ik.pelvis_offset_y() < -0.10,
        "expected pelvis to drop smoothly toward lower stance foot: {}",
        ik.pelvis_offset_y()
    );
    let mut model_pose = Vec::new();
    let mut skin_mats = Vec::new();
    skel.evaluate_skinning_palette(&pose, &mut model_pose, &mut skin_mats)
        .unwrap();
    assert!((model_pose[ankle_l.0 as usize].position.y - 0.28).abs() < 0.03);
    assert!((model_pose[ankle_r.0 as usize].position.y - (-0.10)).abs() < 0.04);

    // Active ragdoll partial-weight hit-reaction blend (`50%` ragdoll on right knee)
    let rag_rot = Quat::from_axis_angle(Vec3::X, 0.8);
    let blended = blend_pose_with_ragdoll(
        &skel,
        &Transform::IDENTITY,
        &mut pose,
        &[(knee_r, Vec3::new(0.35, 0.45, -0.20), rag_rot, 0.5)],
    )
    .unwrap();
    assert_eq!(blended, 1);
    skel.evaluate_skinning_palette(&pose, &mut model_pose, &mut skin_mats)
        .unwrap();
    assert!(model_pose[knee_r.0 as usize].position.x > 0.20);
}

#[test]
fn looping_root_motion_wrap_and_zero_weight_skinning_with_normals_work() {
    let mut skel = Skeleton::new();
    let root = skel
        .add_joint("Root", None, Transform::IDENTITY, Mat4::IDENTITY)
        .unwrap();

    let mut clip = AnimationClip::new("RunLoop", 1.0);
    clip.tracks.push(BoneTrack {
        bone: root,
        translations: vec![
            Keyframe {
                time_sec: 0.0,
                value: Vec3::ZERO,
            },
            Keyframe {
                time_sec: 1.0,
                value: Vec3::new(0.0, 0.0, -4.0),
            },
        ],
        rotations: vec![
            Keyframe {
                time_sec: 0.0,
                value: Quat::IDENTITY,
            },
            Keyframe {
                time_sec: 1.0,
                value: Quat::from_rotation_y(1.0),
            },
        ],
    });

    // Wrap from t=0.85s -> t=0.15s (0.30s forward across loop boundary):
    // expected delta_z = -0.30 * 4.0 = -1.2 (NOT +2.8 backward teleport!).
    let (delta_pos, delta_rot) = extract_root_motion_delta(&clip, &skel, 0.85, 0.15);
    assert!(
        (delta_pos.z + 1.2).abs() < 1e-4,
        "expected wrapped root delta_z=-1.2, got {}",
        delta_pos.z
    );
    let rot_angle = 2.0 * delta_rot.w.abs().clamp(0.0, 1.0).acos();
    assert!(
        (rot_angle - 0.30).abs() < 1e-3,
        "expected wrapped yaw delta ~0.30 rad, got {rot_angle}"
    );

    // Zero-weight vertex preserves bind pose instead of collapsing to Vec3::ZERO,
    // and non-uniform scaled/rotated normal is transformed via inverse-transpose cofactor.
    let mut buf = DualSkinnedMeshBuffer::with_vertex_count(2);
    let verts = [
        SkinVertex {
            bind_position: Vec3::new(1.5, 2.5, -3.5),
            bone_indices: [0, 0, 0, 0],
            bone_weights: [0.0, 0.0, 0.0, 0.0],
        },
        SkinVertex {
            bind_position: Vec3::new(1.0, 0.0, 0.0),
            bone_indices: [0, 0, 0, 0],
            bone_weights: [1.0, 0.0, 0.0, 0.0],
        },
    ];
    let bind_normals = [
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 1.0, 0.0).normalize_or_zero(),
    ];
    // Scale X by 2.0, Y by 1.0: normal (1, 1, 0)/sqrt(2) -> M^-T * n ~ (0.5, 1.0, 0) normalized!
    let skin_mat = Mat4::from_scale_rotation_translation(
        Vec3::new(2.0, 1.0, 1.0),
        Quat::IDENTITY,
        Vec3::new(5.0, 0.0, 0.0),
    );
    buf.skin_frame_with_normals(&verts, &bind_normals, &[skin_mat]);

    assert!(buf.current_positions[0].distance(Vec3::new(1.5, 2.5, -3.5)) < 1e-5);
    assert!(buf.current_normals[0].distance(Vec3::new(0.0, 0.0, 1.0)) < 1e-5);
    assert!(buf.current_positions[1].distance(Vec3::new(7.0, 0.0, 0.0)) < 1e-5);
    let expected_n = Vec3::new(0.5, 1.0, 0.0).normalize_or_zero();
    assert!(
        buf.current_normals[1].distance(expected_n) < 1e-4,
        "expected cofactor normal {expected_n:?}, got {:?}",
        buf.current_normals[1]
    );
}

#[test]
fn binary_search_keyframes_scale_tracks_and_parallel_rig_eval_match_sequential() {
    let mut skel = Skeleton::new();
    let root = skel
        .add_joint("Root", None, Transform::IDENTITY, Mat4::IDENTITY)
        .unwrap();
    let child = skel
        .add_joint(
            "Child",
            Some(root),
            Transform::from_xyz(0.0, 1.0, 0.0),
            Mat4::IDENTITY,
        )
        .unwrap();

    let mut clip = AnimationClip::new("DenseKeys", 10.0);
    let translations: Vec<Keyframe<Vec3>> = (0..=100)
        .map(|i| Keyframe {
            time_sec: (i as f32) * 0.1,
            value: Vec3::new((i as f32) * 0.25, 1.0, 0.0),
        })
        .collect();
    let scales: Vec<Keyframe<Vec3>> = vec![
        Keyframe {
            time_sec: 0.0,
            value: Vec3::ONE,
        },
        Keyframe {
            time_sec: 10.0,
            value: Vec3::new(3.0, 2.0, 1.0),
        },
    ];
    clip.tracks.push(BoneTrack {
        bone: child,
        translations,
        rotations: Vec::new(),
    });
    clip.add_scale_track(child, scales);

    let mut pose = Vec::new();
    clip.sample(&skel, 5.25, false, &mut pose);
    assert!((pose[child.0 as usize].position.x - 52.5 * 0.25).abs() < 1e-4);
    assert!((pose[child.0 as usize].scale.x - 2.05).abs() < 1e-4);
    assert!((pose[child.0 as usize].scale.y - 1.525).abs() < 1e-4);

    let requests: Vec<RigEvalRequest<'_>> = (0..24)
        .map(|i| RigEvalRequest {
            skeleton: &skel,
            clip: &clip,
            time_sec: (i as f32) * 0.4,
            looping: true,
        })
        .collect();
    let pool = monorok_core::JobPool::new(4);
    let par = evaluate_rigs_parallel(&pool, &requests);
    assert_eq!(par.len(), requests.len());
    for (req, out) in requests.iter().zip(&par) {
        let mut seq_lp = Vec::new();
        let mut seq_mp = Vec::new();
        let mut seq_mats = Vec::new();
        req.clip
            .sample(req.skeleton, req.time_sec, req.looping, &mut seq_lp);
        req.skeleton
            .evaluate_skinning_palette(&seq_lp, &mut seq_mp, &mut seq_mats)
            .unwrap();
        assert_eq!(out.local_pose, seq_lp);
        assert_eq!(out.skin_matrices, seq_mats);
    }
}
