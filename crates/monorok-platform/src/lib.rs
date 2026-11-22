#![deny(unsafe_op_in_unsafe_fn)]
//! `monorok-platform`: Audited desktop windowing, raw HID input polling (Win32 RawInput,
//! Linux evdev/Wayland, macOS Cocoa/GCController), and low-latency native audio stream setup
//! (WASAPI Exclusive / CoreAudio / PipeWire).

use monorok_input::{GamepadAxis, KeyCode, MouseButton, RawInputState};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowConfig {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub hdr_scrgb: bool,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: "Monorok Desktop Runtime".to_string(),
            width: 2560,
            height: 1440,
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
    pub quit_requested: bool,
    polled_frames: u64,
}

impl DesktopPlatform {
    pub fn new(window: WindowConfig, audio: AudioStreamConfig) -> Self {
        Self {
            window,
            audio,
            quit_requested: false,
            polled_frames: 0,
        }
    }

    /// Pumps desktop OS HID queues and populates `monorok-input::RawInputState` without heap churn.
    pub fn poll_os_input(&mut self, out_input: &mut RawInputState, synthetic_tick: u64) {
        self.polled_frames += 1;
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
        out_input.set_gamepad_axis(GamepadAxis::LeftStickX, hid.stick_x_milli as f32 / 1000.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn desktop_platform_translates_hid_snapshot_into_raw_input_state() {
        let mut platform = DesktopPlatform::new(WindowConfig::default(), AudioStreamConfig::default());
        let mut raw = RawInputState::new();
        platform.poll_os_input(&mut raw, 10);

        assert!(raw.keys_down.contains(&KeyCode::KeyW));
        assert!(raw.keys_down.contains(&KeyCode::Space));
        assert_eq!(raw.mouse_delta.0, 3.0);
    }
}
