use super::*;
use crate::Engine;

#[test]
fn creator_editor_supports_parenting_sculpting_mrks_roundtrip_and_zero_drift_pie() {
    let mut ctx = EngineContext::default();
    let mut editor = CreatorEditor::setup(&mut ctx);
    let initial_count = editor.objects.len();
    assert!(initial_count >= 8);

    // 1. Starter crates stay 100% motionless when untouched during Play-In-Editor (`F5`)!
    let crate1_init = editor
        .objects
        .iter()
        .find(|o| o.name == "Physics_Crate_1")
        .unwrap()
        .position;
    editor.execute_command(&mut ctx, CMD_TOGGLE_PIE, Vec3::ZERO);
    for _ in 0..30 {
        editor.update(&mut ctx, 1.0 / 60.0);
    }
    let crate1_live = ctx
        .world
        .transforms
        .get(
            editor
                .objects
                .iter()
                .find(|o| o.name == "Physics_Crate_1")
                .unwrap()
                .entity,
        )
        .unwrap()
        .position;
    assert!(
        (crate1_live.x - crate1_init.x).abs() < 0.01,
        "untouched crate must not drift in PIE!"
    );

    // Fire ballistic round + Friedlander blast inside PIE, then Stop & verify bit-exact restore!
    if let Some(ref mut pie) = editor.pie_session {
        pie.fire_ballistic_round(&mut ctx);
        pie.trigger_friedlander_blast(&mut ctx);
    }
    for _ in 0..10 {
        editor.update(&mut ctx, 1.0 / 60.0);
    }
    let pre_pie_positions: Vec<Vec3> = editor
        .pie_session
        .as_ref()
        .unwrap()
        .saved_objects
        .iter()
        .map(|o| o.position)
        .collect();
    editor.execute_command(&mut ctx, CMD_TOGGLE_PIE, Vec3::ZERO);
    assert!(editor.pie_session.is_none());
    let post_pie_positions: Vec<Vec3> = editor.objects.iter().map(|o| o.position).collect();
    assert_eq!(pre_pie_positions, post_pie_positions);

    // 2. Multi-selection parenting (`Ctrl+P`) & terrain brush sculpting:
    editor.multi_selected = vec![5, 6];
    editor.selected_uid = Some(5);
    editor.execute_command(&mut ctx, CMD_PARENT_SELECTION, Vec3::ZERO);
    assert_eq!(
        editor
            .objects
            .iter()
            .find(|o| o.uid == 6)
            .unwrap()
            .parent_uid,
        Some(5)
    );

    editor
        .sculpt
        .apply_brush_stroke(&mut ctx, Vec2::ZERO, false, 0.25);
    assert!(editor.sculpt.dirty_strokes >= 1);

    // 3. `.mrks` export + import roundtrip:
    let tmp_mrks = std::env::temp_dir().join("monorok_creator_roundtrip_test.mrks");
    editor.set_save_path(&tmp_mrks);
    editor.execute_command(&mut ctx, CMD_SAVE_SCENE, Vec3::ZERO);
    let loaded_n = editor.load_scene_from_mrks(&mut ctx, &tmp_mrks).unwrap();
    assert_eq!(loaded_n, initial_count);
    let _ = std::fs::remove_file(&tmp_mrks);

    // 4. Engine headless smoke run:
    let summary = Engine::default().run_headless::<CreatorEditor>(5);
    assert_eq!(summary.fixed_ticks_run, 5);
}

#[test]
fn pie_hero_walks_onto_and_jumps_onto_cylinder_bouncy_pad_without_getting_stuck_in_air() {
    let mut ctx = EngineContext::default();
    let mut editor = CreatorEditor::setup(&mut ctx);
    editor.execute_command(&mut ctx, CMD_TOGGLE_PIE, Vec3::ZERO);

    // Case A: Hero walks horizontally from ground (`x = -1.2, y = 0.68, z = 1.2`) into Bouncy_Launch_Pad (`-2.8, 0.18, 1.2`):
    {
        let pie = editor.pie_session.as_mut().unwrap();
        pie.hero_pos = Vec3::new(-1.35, 0.68, 1.2);
        pie.hero_vel = Vec3::new(-6.2, 0.0, 0.0);
        pie.hero_grounded = true;
    }
    let mut walk_peak_y = 0.0_f32;
    for _ in 0..45 {
        if let Some(ref mut pie) = editor.pie_session {
            if pie.hero_pos.x > -2.6 && pie.hero_pos.y < 1.2 {
                pie.hero_vel.x = -6.2;
            }
            walk_peak_y = walk_peak_y.max(pie.hero_pos.y);
        }
        editor.update(&mut ctx, 1.0 / 60.0);
    }
    assert!(
        walk_peak_y > 3.5,
        "walking into jump pad must climb & launch hero above 3.5 m (got {walk_peak_y}, final={:?})",
        editor.pie_session.as_ref().unwrap().hero_pos
    );

    // Case B: Hero drops straight down onto top of Bouncy_Launch_Pad from `y = 2.5 m` -> must launch high AND fall back down!
    {
        let pie = editor.pie_session.as_mut().unwrap();
        pie.hero_pos = Vec3::new(-2.8, 2.5, 1.2);
        pie.hero_vel = Vec3::ZERO;
        pie.hero_grounded = false;
    }
    let mut drop_peak_y = 0.0_f32;
    let mut min_after_peak_y = f32::INFINITY;
    let mut reached_apex = false;
    for _ in 0..110 {
        editor.update(&mut ctx, 1.0 / 60.0);
        let y = editor.pie_session.as_ref().unwrap().hero_pos.y;
        if y > 4.2 {
            reached_apex = true;
        }
        drop_peak_y = drop_peak_y.max(y);
        if reached_apex {
            min_after_peak_y = min_after_peak_y.min(y);
        }
    }
    assert!(
        drop_peak_y > 4.5 && min_after_peak_y < 2.2,
        "jumping onto jump pad must launch > 4.5 m and fall back down without sticking (peak={drop_peak_y}, min_after={min_after_peak_y})"
    );

    // Case C: Diagonal approach at 240 FPS (`dt = 1/240 s`, sub-skin-width micro-steps!) from spawn-side quadrant:
    {
        let pie = editor.pie_session.as_mut().unwrap();
        pie.hero_pos = Vec3::new(-1.65, 0.68, 2.35);
        pie.hero_vel = Vec3::ZERO;
        pie.hero_grounded = true;
    }
    let mut diag_peak_y = 0.0_f32;
    for _ in 0..160 {
        if let Some(ref mut pie) = editor.pie_session {
            if pie.hero_pos.y < 1.2 {
                let to_pad = (Vec3::new(-2.8, 0.68, 1.2) - pie.hero_pos).normalize_or_zero();
                pie.hero_vel.x = to_pad.x * 6.2;
                pie.hero_vel.z = to_pad.z * 6.2;
            }
            diag_peak_y = diag_peak_y.max(pie.hero_pos.y);
        }
        editor.update(&mut ctx, 1.0 / 240.0);
    }
    assert!(
        diag_peak_y > 3.5,
        "240 FPS diagonal walk into jump pad must launch hero > 3.5 m (got {diag_peak_y})"
    );
}
