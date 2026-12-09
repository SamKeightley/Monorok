//! Composable `Plugin` registration, `AppState<S>` finite state machines (`OnEnter` / `OnExit` /
//! `in_state`), and `AppBuilder` (`SPEC.md ENT-009`, `D-014` Bevy replacement ergonomics).

use std::collections::BTreeMap;
use std::fmt;

use monorok_ecs::{DeterministicSystem, Event, FrameSchedule, Resource, ScheduleStage, World};
use monorok_input::{ActionId, ActionKind, ActionMap, InputSource, KeyCode};

use crate::{EngineAssetStore, SceneEnvironment};

/// Blanket trait implemented for enum/unit game states (`ENT-009`).
pub trait AppState: Copy + Eq + Ord + fmt::Debug + Send + Sync + 'static {}
impl<S: Copy + Eq + Ord + fmt::Debug + Send + Sync + 'static> AppState for S {}

/// Singleton resource storing the active and queued next state `S` inside [`World`] (`ENT-009`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State<S: AppState> {
    current: S,
    next: Option<S>,
}

impl<S: AppState> State<S> {
    #[must_use]
    pub const fn new(initial: S) -> Self {
        Self {
            current: initial,
            next: None,
        }
    }

    #[must_use]
    pub const fn get(&self) -> S {
        self.current
    }

    #[must_use]
    pub const fn pending_next(&self) -> Option<S> {
        self.next
    }

    pub fn set_next(&mut self, next: S) {
        if next != self.current {
            self.next = Some(next);
        }
    }
}

type StateHook = Box<dyn FnMut(&mut World) + Send + Sync>;

/// Finite state machine managing `OnEnter(S)` and `OnExit(S)` transition hooks (`ENT-009`).
pub struct StateMachine<S: AppState> {
    on_enter: BTreeMap<S, Vec<StateHook>>,
    on_exit: BTreeMap<S, Vec<StateHook>>,
}

impl<S: AppState> Default for StateMachine<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: AppState> fmt::Debug for StateMachine<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StateMachine")
            .field("enter_states", &self.on_enter.len())
            .field("exit_states", &self.on_exit.len())
            .finish_non_exhaustive()
    }
}

impl<S: AppState> StateMachine<S> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            on_enter: BTreeMap::new(),
            on_exit: BTreeMap::new(),
        }
    }

    pub fn add_on_enter<F>(&mut self, state: S, hook: F) -> &mut Self
    where
        F: FnMut(&mut World) + Send + Sync + 'static,
    {
        self.on_enter.entry(state).or_default().push(Box::new(hook));
        self
    }

    pub fn add_on_exit<F>(&mut self, state: S, hook: F) -> &mut Self
    where
        F: FnMut(&mut World) + Send + Sync + 'static,
    {
        self.on_exit.entry(state).or_default().push(Box::new(hook));
        self
    }

    /// Initializes `State<S>` inside `world` and fires `OnEnter(initial)`.
    pub fn initialize(&mut self, world: &mut World, initial: S) {
        world.insert_resource(State::new(initial));
        if let Some(hooks) = self.on_enter.get_mut(&initial) {
            for hook in hooks {
                hook(world);
            }
        }
    }

    /// Applies any queued `State<S>::set_next` transition, running `OnExit(old)` then `OnEnter(new)`.
    pub fn apply_transitions(&mut self, world: &mut World) -> bool {
        let transition = world.resource_mut::<State<S>>().and_then(|st| {
            let next = st.next.take()?;
            let prev = st.current;
            st.current = next;
            Some((prev, next))
        });
        let Some((old_state, new_state)) = transition else {
            return false;
        };
        if let Some(exits) = self.on_exit.get_mut(&old_state) {
            for hook in exits {
                hook(world);
            }
        }
        if let Some(enters) = self.on_enter.get_mut(&new_state) {
            for hook in enters {
                hook(world);
            }
        }
        true
    }
}

/// System wrapper executing `inner` only while `State<S>::get() == required_state` (`ENT-009`).
#[derive(Debug)]
pub struct RunIfInState<S: AppState, Sys: DeterministicSystem> {
    required_state: S,
    inner: Sys,
}

impl<S: AppState, Sys: DeterministicSystem> RunIfInState<S, Sys> {
    #[must_use]
    pub const fn new(required_state: S, inner: Sys) -> Self {
        Self {
            required_state,
            inner,
        }
    }
}

impl<S: AppState, Sys: DeterministicSystem> DeterministicSystem for RunIfInState<S, Sys> {
    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn run(&mut self, world: &mut World, dt: f32) {
        if world
            .resource::<State<S>>()
            .is_some_and(|st| st.get() == self.required_state)
        {
            self.inner.run(world, dt);
        }
    }
}

/// Modular feature bundle mirroring Bevy's `Plugin` pattern without proc-macro/trait-solver overhead (`ENT-009`).
pub trait Plugin {
    fn build(&self, app: &mut AppBuilder);
}

fn default_app_actions() -> ActionMap {
    let mut actions = ActionMap::new();
    actions.register_action(ActionId(1), "MoveHorizontal", ActionKind::Axis, 0.12);
    actions.bind(ActionId(1), InputSource::Key(KeyCode::KeyD), 1.0);
    actions.bind(ActionId(1), InputSource::Key(KeyCode::KeyA), -1.0);
    actions.register_action(ActionId(2), "MoveVertical", ActionKind::Axis, 0.12);
    actions.bind(ActionId(2), InputSource::Key(KeyCode::KeyW), 1.0);
    actions.bind(ActionId(2), InputSource::Key(KeyCode::KeyS), -1.0);
    actions.register_action(ActionId(3), "Jump", ActionKind::Digital, 0.10);
    actions.bind(ActionId(3), InputSource::Key(KeyCode::Space), 1.0);
    actions
}

/// Singleton `World` resource shared by [`crate::EngineContext`] and Bevy-style [`Plugin`] systems
/// to control OS cursor lock/visibility, borderless fullscreen, window title, clean shutdown,
/// and PNG screenshot capture.
#[derive(Clone, Debug)]
#[allow(clippy::struct_excessive_bools)]
pub struct WindowHostControl {
    pub cursor_locked: bool,
    pub cursor_visible: bool,
    pub borderless_fullscreen: bool,
    pub render_backend: monorok_platform::WindowBackendPreference,
    pub hot_reload_dirs: Vec<std::path::PathBuf>,
    pub pending_window_title: Option<String>,
    pub quit_requested: bool,
    pub pending_screenshot: Option<std::path::PathBuf>,
}

impl Default for WindowHostControl {
    fn default() -> Self {
        let mut dirs = Vec::new();
        for cand in ["shaders", "scripts", "scenes"] {
            let p = std::path::Path::new(cand);
            if p.is_dir() {
                dirs.push(p.to_path_buf());
            }
        }
        Self {
            cursor_locked: false,
            cursor_visible: true,
            borderless_fullscreen: false,
            render_backend: monorok_platform::WindowBackendPreference::from_env(),
            hot_reload_dirs: dirs,
            pending_window_title: None,
            quit_requested: false,
            pending_screenshot: None,
        }
    }
}

impl WindowHostControl {
    pub fn set_render_backend(&mut self, backend: monorok_platform::WindowBackendPreference) {
        self.render_backend = backend;
    }

    pub fn watch_hot_reload_dir(&mut self, dir: impl Into<std::path::PathBuf>) {
        let d = dir.into();
        if !self.hot_reload_dirs.contains(&d) {
            self.hot_reload_dirs.push(d);
        }
    }

    pub fn set_window_title(&mut self, title: impl Into<String>) {
        self.pending_window_title = Some(title.into());
    }

    pub fn request_quit(&mut self) {
        self.quit_requested = true;
    }

    pub fn request_screenshot(&mut self, path: impl Into<std::path::PathBuf>) {
        self.pending_screenshot = Some(path.into());
    }

    pub(crate) fn sync_to_window(
        &mut self,
        window: &mut monorok_platform::Win32Window,
        alt_enter_toggled: bool,
    ) {
        if alt_enter_toggled {
            self.borderless_fullscreen = !self.borderless_fullscreen;
        }
        window.set_cursor_locked(self.cursor_locked);
        window.set_cursor_visible(self.cursor_visible);
        window.set_borderless_fullscreen(self.borderless_fullscreen);
        if let Some(new_title) = self.pending_window_title.take() {
            window.set_title(&new_title);
        }
    }
}

/// Composable application builder assembling [`Plugin`]s, resources, states, assets, UI, and systems
/// with full `Engine::run_app_windowed` renderer rendering and audio parity (`ENT-009`, `D-014`).
#[derive(Debug)]
pub struct AppBuilder {
    pub world: World,
    pub schedule: FrameSchedule,
    pub job_pool: monorok_core::JobPool,
    pub environment: SceneEnvironment,
    pub assets: EngineAssetStore,
    pub actions: ActionMap,
    #[cfg(feature = "ui")]
    pub ui_tree: monorok_ui::UiTree,
    #[cfg(feature = "ui")]
    pub sprite_batcher: monorok_ui::SpriteBatcher,
    #[cfg(feature = "ui")]
    pub canvas_2d: monorok_ui::Canvas2D,
    plugin_count: usize,
}

impl Default for AppBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl AppBuilder {
    #[must_use]
    pub fn new() -> Self {
        let workers = std::thread::available_parallelism().map_or(2, |n| n.get().clamp(2, 8));
        let mut world = World::new();
        world.insert_resource(WindowHostControl::default());
        #[cfg(feature = "audio")]
        world.insert_resource(crate::audio_bridge::AudioHostQueue::default());
        Self {
            world,
            schedule: FrameSchedule::new(),
            job_pool: monorok_core::JobPool::new(workers),
            environment: SceneEnvironment::default(),
            assets: EngineAssetStore::default(),
            actions: default_app_actions(),
            #[cfg(feature = "ui")]
            ui_tree: monorok_ui::UiTree::new(1.0),
            #[cfg(feature = "ui")]
            sprite_batcher: monorok_ui::SpriteBatcher::default(),
            #[cfg(feature = "ui")]
            canvas_2d: monorok_ui::Canvas2D::new(),
            plugin_count: 0,
        }
    }

    pub fn add_plugin<P: Plugin>(&mut self, plugin: &P) -> &mut Self {
        plugin.build(self);
        self.plugin_count += 1;
        self
    }

    pub fn insert_resource<R: Resource>(&mut self, resource: R) -> &mut Self {
        self.world.insert_resource(resource);
        self
    }

    pub fn init_state<S: AppState>(&mut self, initial: S) -> &mut Self {
        self.world.insert_resource(State::new(initial));
        self
    }

    pub fn send_event<E: Event>(&mut self, event: E) -> &mut Self {
        self.world.send_event(event);
        self
    }

    pub fn add_system<Sys: DeterministicSystem + 'static>(
        &mut self,
        stage: ScheduleStage,
        system: Sys,
    ) -> &mut Self {
        self.schedule.add_system(stage, system);
        self
    }

    pub fn add_system_in_state<S: AppState, Sys: DeterministicSystem + 'static>(
        &mut self,
        stage: ScheduleStage,
        state: S,
        system: Sys,
    ) -> &mut Self {
        self.schedule
            .add_system(stage, RunIfInState::new(state, system));
        self
    }

    #[must_use]
    pub const fn plugin_count(&self) -> usize {
        self.plugin_count
    }

    /// Steps one simulation tick of exactly `dt` through
    /// `Input -> FixedUpdate -> Update -> LateUpdate -> RenderExtract`.
    ///
    /// Hosts that receive a variable frame time accumulate with [`monorok_core::FixedClock`] and
    /// call this once per fixed tick (the same policy as headless and windowed `Game` loops).
    /// This method itself does not substep.
    pub fn step_frame(&mut self, dt: f32) {
        for stage in [
            ScheduleStage::Input,
            ScheduleStage::FixedUpdate,
            ScheduleStage::Update,
            ScheduleStage::LateUpdate,
            ScheduleStage::RenderExtract,
        ] {
            self.schedule.run_stage(stage, &mut self.world, dt);
        }
        #[cfg(feature = "animation")]
        let _ = self.assets.step_all_skinned_rigs(dt);
        self.assets.step_surface_stamps(dt);
        self.assets.step_vfx_emitters(dt);
        self.world.tick += 1;
        self.world.swap_event_buffers();
    }
}
