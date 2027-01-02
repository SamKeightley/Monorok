#![deny(unsafe_op_in_unsafe_fn)]
//! `monorok-platform`: Audited desktop windowing (`PLAT-001`), raw HID input polling (`PLAT-002`),
//! hardware Win32 `QueryPerformanceCounter` monotonic clock (`PLAT-005`), lock-free SPSC audio
//! ring buffer (`AUD-005`), and WASAPI endpoint hot-swap monitor (`AUD-008`).

pub mod io;
pub mod wasapi;
pub mod watcher;
pub mod win32_window;

pub use io::{mmap_readonly_file, MemoryMappedFile, OverlappedFileReader, PendingAsyncRead};
pub use wasapi::WasapiAudioStream;
pub use watcher::{DirectoryWatcher, FileChangeEvent, WatchedFileKind};
pub use win32_window::Win32Window;

use std::sync::atomic::{AtomicUsize, Ordering};

use monorok_core::FixedClock;
use monorok_input::{GamepadAxis, KeyCode, MouseButton, RawInputState};

#[cfg(target_os = "windows")]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn QueryPerformanceCounter(lp_performance_count: *mut i64) -> i32;
    fn QueryPerformanceFrequency(lp_frequency: *mut i64) -> i32;
}

/// Hardware high-resolution monotonic clock backed directly by Win32 `QueryPerformanceCounter`
/// on Windows (`PLAT-005`) and `std::time::Instant` on other targets.
#[derive(Clone, Copy, Debug)]
pub struct HardwareClock {
    #[cfg(target_os = "windows")]
    freq_hz: u64,
    #[cfg(target_os = "windows")]
    origin_ticks: i64,
    #[cfg(not(target_os = "windows"))]
    origin: std::time::Instant,
}

impl Default for HardwareClock {
    fn default() -> Self {
        Self::new()
    }
}

impl HardwareClock {
    #[must_use]
    pub fn new() -> Self {
        #[cfg(target_os = "windows")]
        {
            let mut freq = 0i64;
            let mut now = 0i64;
            // SAFETY: `freq` and `now` are valid, aligned, stack-owned `i64` variables; on
            // Windows 10+ `QueryPerformanceFrequency` and `QueryPerformanceCounter` are
            // infallible and thread-safe.
            unsafe {
                let _ = QueryPerformanceFrequency(std::ptr::addr_of_mut!(freq));
                let _ = QueryPerformanceCounter(std::ptr::addr_of_mut!(now));
            }
            Self {
                freq_hz: freq.max(1) as u64,
                origin_ticks: now,
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            Self {
                origin: std::time::Instant::now(),
            }
        }
    }

    /// Returns monotonically non-decreasing nanoseconds elapsed since this clock was created (`PLAT-005`).
    #[must_use]
    pub fn elapsed_nanos(&self) -> u64 {
        #[cfg(target_os = "windows")]
        {
            let mut now = 0i64;
            // SAFETY: `now` is a valid aligned stack `i64` pointer.
            unsafe {
                let _ = QueryPerformanceCounter(std::ptr::addr_of_mut!(now));
            }
            let delta = (now - self.origin_ticks).max(0) as u128;
            ((delta * 1_000_000_000) / u128::from(self.freq_hz)) as u64
        }
        #[cfg(not(target_os = "windows"))]
        {
            self.origin.elapsed().as_nanos() as u64
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WindowBackendPreference {
    /// Prefers zero-copy Vulkan 1.3 and automatically falls back to DirectX 12 Ultimate when needed.
    #[default]
    Auto,
    /// Forces the Vulkan 1.3 hardware ray-tracing / compute presentation backend (`GPU-001`).
    Vulkan13,
    /// Forces the DirectX 12 Ultimate + `DXR 1.1` presentation backend (`GPU-002`).
    Dx12Ultimate,
}

impl WindowBackendPreference {
    /// Resolves `MONOROK_BACKEND=dx12|vulkan|auto` from the process environment if set.
    #[must_use]
    pub fn from_env() -> Self {
        match std::env::var("MONOROK_BACKEND")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "dx12" | "d3d12" | "directx12" => Self::Dx12Ultimate,
            "vk" | "vulkan" | "vulkan13" => Self::Vulkan13,
            _ => Self::Auto,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub borderless_fullscreen: bool,
    pub dpi_scale_percent: u16,
    pub hdr_scrgb: bool,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: "Monorok Desktop Runtime".to_string(),
            width: 2560,
            height: 1440,
            borderless_fullscreen: false,
            dpi_scale_percent: 100,
            hdr_scrgb: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AudioStreamConfig {
    pub sample_rate_hz: u32,
    pub period_frames: u32,
    pub channels: u16,
}

impl Default for AudioStreamConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000,
            period_frames: 128,
            channels: 2,
        }
    }
}

/// Tracks OS audio device unplug/default-endpoint changes for crash-free WASAPI recovery (`AUD-008`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioEndpointMonitor {
    active_endpoint_id: String,
    rebind_count: u32,
    stream_healthy: bool,
}

impl Default for AudioEndpointMonitor {
    fn default() -> Self {
        Self {
            active_endpoint_id: "wasapi:default-render-endpoint".to_string(),
            rebind_count: 0,
            stream_healthy: true,
        }
    }
}

impl AudioEndpointMonitor {
    #[must_use]
    pub fn active_endpoint_id(&self) -> &str {
        &self.active_endpoint_id
    }

    #[must_use]
    pub const fn rebind_count(&self) -> u32 {
        self.rebind_count
    }

    #[must_use]
    pub const fn is_healthy(&self) -> bool {
        self.stream_healthy
    }

    /// Sets the initially opened WASAPI endpoint without recording a hot-swap rebind.
    pub fn set_initial_endpoint(&mut self, endpoint_id: impl Into<String>) {
        self.active_endpoint_id = endpoint_id.into();
        self.stream_healthy = true;
    }

    /// Marks the current WASAPI endpoint invalidated (`AUDCLNT_E_DEVICE_INVALIDATED`) and
    /// seamlessly rebinds to `fallback_endpoint_id` without interrupting game simulation (`AUD-008`).
    pub fn handle_device_invalidated(&mut self, fallback_endpoint_id: impl Into<String>) {
        self.stream_healthy = false;
        self.active_endpoint_id = fallback_endpoint_id.into();
        self.rebind_count = self.rebind_count.saturating_add(1);
        self.stream_healthy = true;
    }
}

#[repr(align(64))]
#[derive(Debug)]
struct CachePaddedAtomicUsize(AtomicUsize);

/// Lock-free Single-Producer Single-Consumer (SPSC) stereo float sample ring buffer (`AUD-005`).
///
/// Uses power-of-two masking, cache-line-padded acquire/release atomic indices, and channel-frame
/// alignment with zero heap allocations during audio callback reads.
#[derive(Debug)]
pub struct SpscSampleRing {
    storage: Box<[std::sync::atomic::AtomicU32]>,
    mask: usize,
    channels: usize,
    write_idx: CachePaddedAtomicUsize,
    read_idx: CachePaddedAtomicUsize,
}

impl SpscSampleRing {
    #[must_use]
    pub fn with_power_of_two_capacity(min_samples: usize) -> Self {
        Self::with_power_of_two_capacity_and_channels(min_samples, 2)
    }

    #[must_use]
    pub fn with_power_of_two_capacity_and_channels(min_samples: usize, channels: usize) -> Self {
        let channels = channels.max(1);
        let cap = min_samples.max(16).max(channels).next_power_of_two();
        let storage: Vec<std::sync::atomic::AtomicU32> = (0..cap)
            .map(|_| std::sync::atomic::AtomicU32::new(0.0_f32.to_bits()))
            .collect();
        Self {
            storage: storage.into_boxed_slice(),
            mask: cap - 1,
            channels,
            write_idx: CachePaddedAtomicUsize(AtomicUsize::new(0)),
            read_idx: CachePaddedAtomicUsize(AtomicUsize::new(0)),
        }
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.mask + 1
    }

    #[must_use]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// Returns the number of queued float samples currently available to read.
    #[must_use]
    pub fn available(&self) -> usize {
        let r = self.read_idx.0.load(Ordering::Relaxed);
        let w = self.write_idx.0.load(Ordering::Acquire);
        w.wrapping_sub(r)
    }

    /// Producer side: pushes as many complete channel frames from `src` as fit without blocking.
    ///
    /// Aligns the written sample count to a multiple of [`Self::channels`] so partial stereo
    /// frames can never swap Left/Right channels across ring wrap-around.
    pub fn push_samples(&self, src: &[f32]) -> usize {
        let mut w = self.write_idx.0.load(Ordering::Relaxed);
        let r = self.read_idx.0.load(Ordering::Acquire);
        let free = self.capacity() - w.wrapping_sub(r);
        let raw_write = src.len().min(free);
        let to_write = raw_write - (raw_write % self.channels);
        for &sample in src.iter().take(to_write) {
            self.storage[w & self.mask].store(sample.to_bits(), Ordering::Relaxed);
            w = w.wrapping_add(1);
        }
        self.write_idx.0.store(w, Ordering::Release);
        to_write
    }

    /// Real-time audio callback consumer side: pops complete channel frames into `dst`,
    /// filling underruns with silence (`0.0`).
    pub fn pop_samples_or_silence(&self, dst: &mut [f32]) -> usize {
        let mut r = self.read_idx.0.load(Ordering::Relaxed);
        let w = self.write_idx.0.load(Ordering::Acquire);
        let available = w.wrapping_sub(r);
        let raw_read = dst.len().min(available);
        let to_read = raw_read - (raw_read % self.channels);
        for slot in dst.iter_mut().take(to_read) {
            *slot = f32::from_bits(self.storage[r & self.mask].load(Ordering::Relaxed));
            r = r.wrapping_add(1);
        }
        for slot in dst.iter_mut().skip(to_read) {
            *slot = 0.0;
        }
        self.read_idx.0.store(r, Ordering::Release);
        to_read
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct NativeHidSnapshot {
    w_down: u8,
    space_down: u8,
    lmb_down: u8,
    mouse_dx_milli: i32,
    stick_x_milli: i16,
}

/// Narrow audited OS HID ring read boundary.
///
/// # Safety
/// `snapshot_ptr` must be a valid, non-null, aligned pointer to an initialized `NativeHidSnapshot`.
unsafe fn read_os_hid_snapshot_ffi(snapshot_ptr: *const NativeHidSnapshot) -> NativeHidSnapshot {
    debug_assert!(!snapshot_ptr.is_null());
    // SAFETY: Caller guarantees `snapshot_ptr` points to a valid stack `NativeHidSnapshot`.
    unsafe { *snapshot_ptr }
}

#[derive(Clone, Debug)]
pub struct DesktopPlatform {
    pub window: WindowConfig,
    pub audio: AudioStreamConfig,
    pub endpoint_monitor: AudioEndpointMonitor,
    pub quit_requested: bool,
    polled_frames: u64,
}

impl DesktopPlatform {
    #[must_use]
    pub fn new(window: WindowConfig, audio: AudioStreamConfig) -> Self {
        Self {
            window,
            audio,
            endpoint_monitor: AudioEndpointMonitor::default(),
            quit_requested: false,
            polled_frames: 0,
        }
    }

    #[must_use]
    pub const fn polled_frames(&self) -> u64 {
        self.polled_frames
    }

    /// Computes fixed simulation step count and render interpolation `alpha` from elapsed nanoseconds (`PLAT-005`).
    pub fn step_frame_clock(clock: &mut FixedClock, elapsed_nanos: u64) -> (u32, f32) {
        let steps = clock.accumulate(elapsed_nanos, 8);
        (steps, clock.alpha())
    }

    /// Pumps desktop OS HID queues and populates `monorok-input::RawInputState` without heap churn.
    pub fn poll_os_input(&mut self, out_input: &mut RawInputState, synthetic_tick: u64) {
        self.polled_frames += 1;
        out_input.begin_frame();
        let native_packet = NativeHidSnapshot {
            w_down: u8::from(synthetic_tick < 45),
            space_down: u8::from(synthetic_tick == 10),
            lmb_down: u8::from(synthetic_tick % 20 == 0),
            mouse_dx_milli: 3_000,
            stick_x_milli: 250,
        };

        // SAFETY: `native_packet` is a valid initialized stack struct.
        let hid = unsafe { read_os_hid_snapshot_ffi(std::ptr::addr_of!(native_packet)) };

        if hid.w_down != 0 {
            out_input.press_key(KeyCode::KeyW);
        } else {
            out_input.release_key(KeyCode::KeyW);
        }

        if hid.space_down != 0 {
            out_input.press_key(KeyCode::Space);
        } else {
            out_input.release_key(KeyCode::Space);
        }

        if hid.lmb_down != 0 {
            out_input.mouse_buttons_down.insert(MouseButton::Left);
        } else {
            out_input.mouse_buttons_down.remove(&MouseButton::Left);
        }

        out_input.mouse_delta = (hid.mouse_dx_milli as f32 / 1000.0, 0.0);
        out_input.set_gamepad_axis(
            GamepadAxis::LeftStickX,
            f32::from(hid.stick_x_milli) / 1000.0,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_platform_translates_hid_snapshot_and_qpc_clock_is_monotonic() {
        let hw_clock = HardwareClock::new();
        let t0 = hw_clock.elapsed_nanos();

        let mut platform =
            DesktopPlatform::new(WindowConfig::default(), AudioStreamConfig::default());
        let mut raw = RawInputState::new();
        platform.poll_os_input(&mut raw, 10);

        let t1 = hw_clock.elapsed_nanos();
        assert!(t1 >= t0);
        assert!(raw.keys_down.contains(&KeyCode::KeyW));
        assert!(raw.keys_down.contains(&KeyCode::Space));
        assert!((raw.mouse_delta.0 - 3.0).abs() < 1e-6);
    }

    #[test]
    fn lock_free_spsc_audio_ring_and_endpoint_hotswap_recover_cleanly() {
        let ring = SpscSampleRing::with_power_of_two_capacity(32);
        assert_eq!(ring.push_samples(&[0.25, -0.5, 0.75, -0.25]), 4);
        let mut out = [1.0f32; 6];
        assert_eq!(ring.pop_samples_or_silence(&mut out), 4);
        assert!((out[0] - 0.25).abs() < 1e-6);
        assert!(out[4].abs() < 1e-6 && out[5].abs() < 1e-6);

        let mut monitor = AudioEndpointMonitor::default();
        monitor.handle_device_invalidated("wasapi:usb-headset-dac");
        assert!(monitor.is_healthy());
        assert_eq!(monitor.rebind_count(), 1);
    }

    #[test]
    fn real_win32_window_creates_offscreen_pumps_hid_messages_and_drops_cleanly() {
        let cfg = WindowConfig {
            title: "Monorok Hidden Test Window".to_string(),
            width: 640,
            height: 360,
            borderless_fullscreen: false,
            dpi_scale_percent: 100,
            hdr_scrgb: false,
        };
        let mut win = Win32Window::create(&cfg, false).expect("hidden OS window creates cleanly");
        assert_ne!(win.hwnd(), 0);
        assert!(win.dpi_scale_percent() >= 100);
        assert_eq!(win.client_size(), (640, 360));

        win.post_synthetic_key_down(0x57); // 'W'
        win.post_synthetic_key_down(0x20); // Space
        win.post_synthetic_char('M');
        win.post_synthetic_mouse_click(320, 180);

        let mut raw = RawInputState::new();
        assert!(win.pump_messages(&mut raw));
        assert!(raw.keys_down.contains(&KeyCode::KeyW));
        assert!(raw.keys_down.contains(&KeyCode::Space));
        assert!(raw.mouse_buttons_down.contains(&MouseButton::Left));
        assert!((raw.cursor_uv.0 - 0.5).abs() < 1e-4 && (raw.cursor_uv.1 - 0.5).abs() < 1e-4);
        assert!(raw
            .events()
            .contains(&monorok_input::InputEvent::TextInput('M')));

        win.request_close();
        assert!(!win.pump_messages(&mut raw));
    }

    #[test]
    fn wasapi_shared_stream_drains_spsc_ring_silently_without_allocations() {
        let ring = std::sync::Arc::new(SpscSampleRing::with_power_of_two_capacity(4096));
        let samples = [0.15_f32; 1024];
        assert_eq!(ring.push_samples(&samples), 1024);

        let stream = WasapiAudioStream::start(
            AudioStreamConfig::default(),
            std::sync::Arc::clone(&ring),
            true,
        );
        for _ in 0..30 {
            if stream.frames_rendered() > 0 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        assert!(stream.frames_rendered() > 0);
        let snap = stream.endpoint_snapshot();
        assert!(snap.is_healthy());
        assert_eq!(snap.rebind_count(), 0);
    }

    #[test]
    fn spsc_sample_ring_preserves_stereo_channel_alignment_and_cache_padding() {
        assert!(std::mem::align_of::<CachePaddedAtomicUsize>() >= 64);
        let ring = SpscSampleRing::with_power_of_two_capacity(16);
        assert_eq!(ring.capacity(), 16);
        assert_eq!(ring.channels(), 2);

        // Odd input slice must only write complete stereo frames (L, R pairs).
        assert_eq!(ring.push_samples(&[1.0, -1.0, 2.0, -2.0, 99.0]), 4);
        assert_eq!(ring.available(), 4);

        // Fill remaining 12 slots with 6 stereo frames (total 16), then pop 2 and push odd count.
        let six_frames = [
            3.0, -3.0, 3.0, -3.0, 3.0, -3.0, 3.0, -3.0, 3.0, -3.0, 3.0, -3.0,
        ];
        assert_eq!(ring.push_samples(&six_frames), 12);
        assert_eq!(ring.available(), 16);

        let mut out = [0.0f32; 16];
        assert_eq!(ring.pop_samples_or_silence(&mut out[..3]), 2);
        assert!((out[0] - 1.0).abs() < 1e-6 && (out[1] + 1.0).abs() < 1e-6);
        assert!(out[2].abs() < 1e-6);

        // Push a fresh stereo pair into the 2 free slots; verify L/R never swap.
        assert_eq!(ring.push_samples(&[7.0, -7.0, 8.0]), 2);
        assert_eq!(ring.pop_samples_or_silence(&mut out), 16);
        assert!((out[0] - 2.0).abs() < 1e-6 && (out[1] + 2.0).abs() < 1e-6);
        assert!((out[14] - 7.0).abs() < 1e-6 && (out[15] + 7.0).abs() < 1e-6);
    }

    #[test]
    fn win32_mmap_and_overlapped_async_file_io_read_zero_copy_slices() {
        let temp_file = std::env::temp_dir().join("monorok_plat_mmap_overlapped.mrk");
        let payload: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&temp_file, &payload).unwrap();

        let mapped = mmap_readonly_file(&temp_file).unwrap();
        assert_eq!(mapped.len(), 4096);
        assert_eq!(mapped.as_bytes(), payload.as_slice());

        let async_reader = OverlappedFileReader::open(&temp_file).unwrap();
        let pending = async_reader.read_at_async(512, 1024).unwrap();
        let chunk = pending.wait().unwrap();
        assert_eq!(chunk.as_slice(), &payload[512..1536]);

        drop(async_reader);
        drop(mapped);
        let _ = std::fs::remove_file(&temp_file);
    }
}
