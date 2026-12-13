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
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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

#[derive(Clone, Debug)]
struct FileStamp {
    path: PathBuf,
    len: u64,
    mtime_key: u128,
    hash: u64,
}

fn mtime_key(meta: &fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t: SystemTime| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| {
            (u128::from(d.as_secs()) << 32) | u128::from(d.subsec_nanos())
        })
}

fn hash_file(path: &Path) -> Option<u64> {
    let bytes = fs::read(path).ok()?;
    let mut hasher = Fnv64Hasher::new();
    hasher.write_bytes(&bytes);
    Some(hasher.finish())
}

fn relative_key(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn scan_directory_hashes(
    root: &Path,
    current: &Path,
    prev: &BTreeMap<String, FileStamp>,
    out: &mut BTreeMap<String, FileStamp>,
) {
    let Ok(entries) = fs::read_dir(current) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            scan_directory_hashes(root, &p, prev, out);
        } else if p.is_file() {
            let Ok(meta) = fs::metadata(&p) else {
                continue;
            };
            let len = meta.len();
            let mtime = mtime_key(&meta);
            let rel = relative_key(root, &p);
            let hash = if let Some(old) = prev.get(&rel) {
                if old.len == len && old.mtime_key == mtime && mtime != 0 {
                    old.hash
                } else {
                    let Some(hash) = hash_file(&p) else {
                        continue;
                    };
                    hash
                }
            } else {
                let Some(hash) = hash_file(&p) else {
                    continue;
                };
                hash
            };
            out.insert(
                rel,
                FileStamp {
                    path: p,
                    len,
                    mtime_key: mtime,
                    hash,
                },
            );
        }
    }
}

fn diff_snapshots(
    prev: &mut BTreeMap<String, FileStamp>,
    root: &Path,
    queue: &Mutex<VecDeque<FileChangeEvent>>,
) {
    let mut next = BTreeMap::new();
    scan_directory_hashes(root, root, prev, &mut next);
    let mut emitted = Vec::new();
    for (rel, stamp) in &next {
        let changed = prev.get(rel).is_none_or(|old| old.hash != stamp.hash);
        if changed {
            emitted.push(FileChangeEvent {
                relative_path: rel.clone(),
                full_path: stamp.path.clone(),
                kind: WatchedFileKind::from_path(&stamp.path),
                content_fnv64: stamp.hash,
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

fn scan_stats(root: &Path, current: &Path, out: &mut BTreeMap<String, FileStamp>) {
    let Ok(entries) = fs::read_dir(current) else {
        return;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            scan_stats(root, &p, out);
        } else if p.is_file() {
            let Ok(meta) = fs::metadata(&p) else {
                continue;
            };
            out.insert(
                relative_key(root, &p),
                FileStamp {
                    path: p,
                    len: meta.len(),
                    mtime_key: mtime_key(&meta),
                    hash: 0,
                },
            );
        }
    }
}

/// Stats the tree, lets `watch()` return, then hashes. A write that lands after the stat and
/// before the hash is re-read and emitted so the first real change is not swallowed.
fn arm_baseline(
    root: &Path,
    queue: &Mutex<VecDeque<FileChangeEvent>>,
    ready: &AtomicBool,
) -> BTreeMap<String, FileStamp> {
    let mut stat_before = BTreeMap::new();
    scan_stats(root, root, &mut stat_before);
    ready.store(true, Ordering::Release);
    let mut baseline = BTreeMap::new();
    scan_directory_hashes(root, root, &BTreeMap::new(), &mut baseline);
    let mut stat_after = BTreeMap::new();
    scan_stats(root, root, &mut stat_after);
    let mut emitted = Vec::new();
    for (rel, after) in &stat_after {
        let changed = match stat_before.get(rel) {
            Some(before) => before.len != after.len || before.mtime_key != after.mtime_key,
            None => true,
        };
        if !changed {
            continue;
        }
        let Some(hash) = hash_file(&after.path) else {
            continue;
        };
        if let Some(slot) = baseline.get_mut(rel) {
            slot.len = after.len;
            slot.mtime_key = after.mtime_key;
            slot.hash = hash;
        } else {
            baseline.insert(
                rel.clone(),
                FileStamp {
                    path: after.path.clone(),
                    len: after.len,
                    mtime_key: after.mtime_key,
                    hash,
                },
            );
        }
        emitted.push(FileChangeEvent {
            relative_path: rel.clone(),
            full_path: after.path.clone(),
            kind: WatchedFileKind::from_path(&after.path),
            content_fnv64: hash,
        });
    }
    if !emitted.is_empty() {
        if let Ok(mut guard) = queue.lock() {
            guard.extend(emitted);
        }
    }
    baseline
}

#[cfg(target_os = "windows")]
mod os_notify {
    use std::collections::VecDeque;
    use std::path::Path;
    use std::ptr::null;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};

    use super::FileChangeEvent;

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
        let mut baseline = super::arm_baseline(root, queue, ready);

        if notify == INVALID_HANDLE_VALUE || notify == 0 {
            while !stop.stop_flag.load(Ordering::Acquire) {
                std::thread::sleep(std::time::Duration::from_millis(25));
                super::diff_snapshots(&mut baseline, root, queue);
            }
            return;
        }

        let handles = [stop.stop_event, notify];
        // Drain a notification that arrived while the baseline was hashing.
        // SAFETY: Non-blocking poll (`dw_milliseconds = 0`) on valid event and notification handles.
        let primed = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, 0) };
        if primed == WAIT_OBJECT_0 + 1 {
            super::diff_snapshots(&mut baseline, root, queue);
            // SAFETY: Rearms valid `notify` handle after draining initial notification.
            unsafe {
                let _ = FindNextChangeNotification(notify);
            }
        }
        while !stop.stop_flag.load(Ordering::Acquire) {
            // SAFETY: Waits until the directory changes or the stop event is signaled.
            let wait_res = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, 0xFFFF_FFFF) };
            if wait_res == WAIT_OBJECT_0 {
                break;
            }
            if wait_res == WAIT_OBJECT_0 + 1 {
                super::diff_snapshots(&mut baseline, root, queue);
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
    use std::collections::VecDeque;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::FileChangeEvent;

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
        let mut baseline = super::arm_baseline(root, queue, ready);
        while !stop.stop_flag.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(20));
            super::diff_snapshots(&mut baseline, root, queue);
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
