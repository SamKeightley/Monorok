//! Live filesystem hot-reload directory watcher (`BUD-006`, `BUD-007`, `AST-006`, `SCR-005`, `SHD-003`).
//!
//! Uses Win32 `FindFirstChangeNotificationW` + `WaitForMultipleObjects` with an explicit stop
//! event on Windows so background threads wake immediately on OS file writes and shut down in
//! `< 1 ms` on `Drop`, paired with content-hash diffing to suppress duplicate editor save events.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use monorok_core::Fnv64Hasher;

/// Category of source file modified during live development (`AST-006`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WatchedFileKind {
    LuauScript,
    SlangShader,
    TextScene,
    GlbMesh,
    PngTexture,
    WavAudio,
    Other,
}

impl WatchedFileKind {
    #[must_use]
    pub fn from_path(path: &Path) -> Self {
        match path.extension().and_then(|s| s.to_str()) {
            Some("luau") => Self::LuauScript,
            Some("slang") => Self::SlangShader,
            Some("mrks") => Self::TextScene,
            Some("glb" | "gltf") => Self::GlbMesh,
            Some("png") => Self::PngTexture,
            Some("wav") => Self::WavAudio,
            _ => Self::Other,
        }
    }
}

/// Deduplicated file modification notification emitted by [`DirectoryWatcher`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileChangeEvent {
    pub relative_path: String,
    pub full_path: PathBuf,
    pub kind: WatchedFileKind,
    pub content_fnv64: u64,
}

fn scan_directory_hashes(root: &Path, current: &Path, out: &mut BTreeMap<String, (PathBuf, u64)>) {
    let Ok(entries) = fs::read_dir(current) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            scan_directory_hashes(root, &p, out);
        } else if p.is_file() {
            if let Ok(bytes) = fs::read(&p) {
                let mut h = Fnv64Hasher::new();
                h.write_bytes(&bytes);
                let rel = p
                    .strip_prefix(root)
                    .unwrap_or(&p)
                    .to_string_lossy()
                    .replace('\\', "/");
                out.insert(rel, (p, h.finish()));
            }
        }
    }
}

fn diff_snapshots(
    prev: &mut BTreeMap<String, (PathBuf, u64)>,
    root: &Path,
    queue: &Mutex<VecDeque<FileChangeEvent>>,
) {
    let mut next = BTreeMap::new();
    scan_directory_hashes(root, root, &mut next);
    let mut emitted = Vec::new();
    for (rel, (full_path, hash)) in &next {
        let changed = prev.get(rel).is_none_or(|(_, old_hash)| *old_hash != *hash);
        if changed {
            emitted.push(FileChangeEvent {
                relative_path: rel.clone(),
                full_path: full_path.clone(),
                kind: WatchedFileKind::from_path(full_path),
                content_fnv64: *hash,
            });
        }
    }
    *prev = next;
    if !emitted.is_empty() {
        if let Ok(mut guard) = queue.lock() {
            guard.extend(emitted);
        }
    }
}

#[cfg(target_os = "windows")]
mod os_notify {
    use std::collections::{BTreeMap, VecDeque};
    use std::path::Path;
    use std::ptr::null;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use super::{diff_snapshots, scan_directory_hashes, FileChangeEvent};

    type Handle = isize;
    const INVALID_HANDLE_VALUE: Handle = -1;
    const FILE_NOTIFY_CHANGE_FILE_NAME: u32 = 0x0000_0001;
    const FILE_NOTIFY_CHANGE_SIZE: u32 = 0x0000_0008;
    const FILE_NOTIFY_CHANGE_LAST_WRITE: u32 = 0x0000_0010;
    const WAIT_OBJECT_0: u32 = 0;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateEventW(
            lp_event_attributes: *const std::ffi::c_void,
            b_manual_reset: i32,
            b_initial_state: i32,
            lp_name: *const u16,
        ) -> Handle;
        fn SetEvent(h_event: Handle) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
        fn FindFirstChangeNotificationW(
            lp_path_name: *const u16,
            b_watch_subtree: i32,
            dw_notify_filter: u32,
        ) -> Handle;
        fn FindNextChangeNotification(h_change_handle: Handle) -> i32;
        fn FindCloseChangeNotification(h_change_handle: Handle) -> i32;
        fn WaitForMultipleObjects(
            n_count: u32,
            lp_handles: *const Handle,
            b_wait_all: i32,
            dw_milliseconds: u32,
        ) -> u32;
    }

    pub(super) struct StopSignal {
        stop_event: Handle,
        stop_flag: AtomicBool,
    }

    impl StopSignal {
        pub(super) fn new() -> Self {
            // SAFETY: Creates an unnamed manual-reset Win32 event object.
            let ev = unsafe { CreateEventW(null(), 1, 0, null()) };
            Self {
                stop_event: ev,
                stop_flag: AtomicBool::new(false),
            }
        }

        pub(super) fn signal_stop(&self) {
            self.stop_flag.store(true, Ordering::Release);
            if self.stop_event != 0 {
                // SAFETY: Signals valid Win32 manual-reset event to wake `WaitForMultipleObjects`.
                unsafe {
                    let _ = SetEvent(self.stop_event);
                }
            }
        }
    }

    impl Drop for StopSignal {
        fn drop(&mut self) {
            if self.stop_event != 0 {
                // SAFETY: Closes owned event handle once all threads have joined.
                unsafe {
                    let _ = CloseHandle(self.stop_event);
                }
            }
        }
    }

    pub(super) fn run_watch_loop(
        root: &Path,
        stop: &Arc<StopSignal>,
        queue: &Arc<Mutex<VecDeque<FileChangeEvent>>>,
        ready: &Arc<AtomicBool>,
    ) {
        let mut baseline = BTreeMap::new();
        scan_directory_hashes(root, root, &mut baseline);

        let wide_path: Vec<u16> = root
            .as_os_str()
            .to_string_lossy()
            .encode_utf16()
            .chain(std::iter::once(0))
            .collect();
        let filter =
            FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_SIZE | FILE_NOTIFY_CHANGE_LAST_WRITE;
        // SAFETY: `wide_path` is NUL-terminated UTF-16 directory path.
        let notify = unsafe { FindFirstChangeNotificationW(wide_path.as_ptr(), 1, filter) };
        ready.store(true, Ordering::Release);

        if notify == INVALID_HANDLE_VALUE || notify == 0 {
            while !stop.stop_flag.load(Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(25));
                diff_snapshots(&mut baseline, root, queue);
            }
            return;
        }

        let handles = [stop.stop_event, notify];
        while !stop.stop_flag.load(Ordering::Acquire) {
            // SAFETY: Waits on valid `[stop_event, notify]` handles with 40ms poll fallback.
            let wait_res = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, 40) };
            if wait_res == WAIT_OBJECT_0 {
                break;
            }
            diff_snapshots(&mut baseline, root, queue);
            if wait_res == WAIT_OBJECT_0 + 1 {
                // SAFETY: Rearms `notify` handle for subsequent directory notifications.
                unsafe {
                    let _ = FindNextChangeNotification(notify);
                }
            }
        }

        // SAFETY: Closes owned `FindFirstChangeNotificationW` handle before thread exit.
        unsafe {
            let _ = FindCloseChangeNotification(notify);
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod os_notify {
    use std::collections::{BTreeMap, VecDeque};
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::{diff_snapshots, scan_directory_hashes, FileChangeEvent};

    pub(super) struct StopSignal {
        stop_flag: AtomicBool,
    }

    impl StopSignal {
        pub(super) const fn new() -> Self {
            Self {
                stop_flag: AtomicBool::new(false),
            }
        }

        pub(super) fn signal_stop(&self) {
            self.stop_flag.store(true, Ordering::Release);
        }
    }

    pub(super) fn run_watch_loop(
        root: &Path,
        stop: &Arc<StopSignal>,
        queue: &Arc<Mutex<VecDeque<FileChangeEvent>>>,
        ready: &Arc<AtomicBool>,
    ) {
        let mut baseline = BTreeMap::new();
        scan_directory_hashes(root, root, &mut baseline);
        ready.store(true, Ordering::Release);
        while !stop.stop_flag.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(20));
            diff_snapshots(&mut baseline, root, queue);
        }
    }
}

/// Background directory watcher delivering deduplicated [`FileChangeEvent`]s (`BUD-006`, `BUD-007`).
pub struct DirectoryWatcher {
    root: PathBuf,
    stop: Arc<os_notify::StopSignal>,
    queue: Arc<Mutex<VecDeque<FileChangeEvent>>>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for DirectoryWatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectoryWatcher")
            .field("root", &self.root)
            .finish_non_exhaustive()
    }
}

impl DirectoryWatcher {
    /// Starts watching `root` recursively, returning once the initial baseline snapshot is armed.
    #[must_use]
    pub fn watch(root: impl Into<PathBuf>) -> Self {
        let root_path = root.into();
        let stop = Arc::new(os_notify::StopSignal::new());
        let queue = Arc::new(Mutex::new(VecDeque::new()));
        let ready = Arc::new(AtomicBool::new(false));

        let thread_root = root_path.clone();
        let thread_stop = Arc::clone(&stop);
        let thread_queue = Arc::clone(&queue);
        let thread_ready = Arc::clone(&ready);

        let worker = thread::spawn(move || {
            os_notify::run_watch_loop(&thread_root, &thread_stop, &thread_queue, &thread_ready);
        });

        while !ready.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(1));
        }

        Self {
            root: root_path,
            stop,
            queue,
            worker: Some(worker),
        }
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Drains all pending file change notifications accumulated since the last poll.
    #[must_use]
    pub fn drain_events(&self) -> Vec<FileChangeEvent> {
        let Ok(mut guard) = self.queue.lock() else {
            return Vec::new();
        };
        guard.drain(..).collect()
    }
}

impl Drop for DirectoryWatcher {
    fn drop(&mut self) {
        self.stop.signal_stop();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        let _ = Duration::ZERO;
    }
}
