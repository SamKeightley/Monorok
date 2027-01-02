//! Audited WASAPI event-driven shared-mode audio output (`AUD-005`, `AUD-008`) built directly
//! against Windows `ole32.dll` COM vtables (`IMMDeviceEnumerator`, `IMMDevice`, `IAudioClient`,
//! `IAudioRenderClient`) with zero external crates and zero heap allocations in the render loop.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::{AudioEndpointMonitor, AudioStreamConfig, SpscSampleRing};

#[cfg(target_os = "windows")]
mod imp {
    use std::ffi::c_void;
    use std::ptr::{addr_of, addr_of_mut, null, null_mut};
    use std::slice;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::{AudioEndpointMonitor, AudioStreamConfig, SpscSampleRing};

    type Hresult = i32;
    type Handle = isize;

    const COINIT_MULTITHREADED: u32 = 0x0;
    const CLSCTX_ALL: u32 = 0x17;
    const E_RENDER: u32 = 0;
    const E_CONSOLE: u32 = 0;

    const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
    const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x0004_0000;
    const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
    const AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;
    const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x0000_0002;
    const AUDCLNT_E_DEVICE_INVALIDATED: Hresult = 0x8889_0004_u32 as i32;

    const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
    const WAIT_OBJECT_0: u32 = 0;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Guid {
        data1: u32,
        data2: u16,
        data3: u16,
        data4: [u8; 8],
    }

    static CLSID_MMDEVICE_ENUMERATOR: Guid = Guid {
        data1: 0xBCDE_0395,
        data2: 0xE52F,
        data3: 0x467C,
        data4: [0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E],
    };
    static IID_IMMDEVICE_ENUMERATOR: Guid = Guid {
        data1: 0xA956_64D2,
        data2: 0x9614,
        data3: 0x4F35,
        data4: [0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6],
    };
    static IID_IAUDIO_CLIENT: Guid = Guid {
        data1: 0x1CB9_AD4C,
        data2: 0xDBFA,
        data3: 0x4C32,
        data4: [0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2],
    };
    static IID_IAUDIO_RENDER_CLIENT: Guid = Guid {
        data1: 0xF294_ACFC,
        data2: 0x3146,
        data3: 0x4483,
        data4: [0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2],
    };

    #[repr(C, packed)]
    #[derive(Clone, Copy)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C)]
    struct ComObject {
        vtbl: *const *const c_void,
    }

    #[link(name = "ole32")]
    unsafe extern "system" {
        fn CoInitializeEx(pv_reserved: *mut c_void, dw_co_init: u32) -> Hresult;
        fn CoUninitialize();
        fn CoCreateInstance(
            rclsid: *const Guid,
            p_unk_outer: *mut c_void,
            dw_cls_context: u32,
            riid: *const Guid,
            ppv: *mut *mut ComObject,
        ) -> Hresult;
        fn CoTaskMemFree(pv: *mut c_void);
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateEventW(
            lp_event_attributes: *const c_void,
            b_manual_reset: i32,
            b_initial_state: i32,
            lp_name: *const u16,
        ) -> Handle;
        fn SetEvent(h_event: Handle) -> i32;
        fn CloseHandle(h_object: Handle) -> i32;
        fn WaitForMultipleObjects(
            n_count: u32,
            lp_handles: *const Handle,
            b_wait_all: i32,
            dw_milliseconds: u32,
        ) -> u32;
        fn GetCurrentThread() -> Handle;
        fn SetThreadPriority(h_thread: Handle, n_priority: i32) -> i32;
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> Handle;
        fn FreeLibrary(h_lib_module: Handle) -> i32;
        fn GetProcAddress(h_module: Handle, lp_proc_name: *const std::ffi::c_char) -> *mut c_void;
    }

    const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;

    type AvSetMmThreadCharacteristicsWFn =
        unsafe extern "system" fn(*const u16, *mut u32) -> Handle;
    type AvRevertMmThreadCharacteristicsFn = unsafe extern "system" fn(Handle) -> i32;

    struct AudioThreadPriorityGuard {
        avrt_module: Handle,
        mmcss_handle: Handle,
        revert_fn: Option<AvRevertMmThreadCharacteristicsFn>,
    }

    impl AudioThreadPriorityGuard {
        fn enter() -> Self {
            let mut avrt_module: Handle = 0;
            let mut mmcss_handle: Handle = 0;
            let mut revert_fn: Option<AvRevertMmThreadCharacteristicsFn> = None;
            let dll_name: Vec<u16> = "avrt.dll"
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            // SAFETY: Dynamically loads Windows Multimedia Class Scheduler Service (`avrt.dll`).
            let module = unsafe { LoadLibraryW(dll_name.as_ptr()) };
            if module != 0 {
                // SAFETY: Looks up standard MMCSS entry points on valid `avrt.dll` module.
                let (set_ptr, rev_ptr) = unsafe {
                    (
                        GetProcAddress(module, c"AvSetMmThreadCharacteristicsW".as_ptr()),
                        GetProcAddress(module, c"AvRevertMmThreadCharacteristics".as_ptr()),
                    )
                };
                if !set_ptr.is_null() && !rev_ptr.is_null() {
                    // SAFETY: Function pointers match Windows `avrt.h` signatures.
                    let (set_fn, rev_fn) = unsafe {
                        (
                            std::mem::transmute::<*mut c_void, AvSetMmThreadCharacteristicsWFn>(
                                set_ptr,
                            ),
                            std::mem::transmute::<*mut c_void, AvRevertMmThreadCharacteristicsFn>(
                                rev_ptr,
                            ),
                        )
                    };
                    let task_name: Vec<u16> = "Pro Audio"
                        .encode_utf16()
                        .chain(std::iter::once(0))
                        .collect();
                    let mut task_index = 0u32;
                    // SAFETY: Registers current audio thread with MMCSS `"Pro Audio"`.
                    let handle = unsafe { set_fn(task_name.as_ptr(), addr_of_mut!(task_index)) };
                    if handle != 0 {
                        avrt_module = module;
                        mmcss_handle = handle;
                        revert_fn = Some(rev_fn);
                    }
                }
                if mmcss_handle == 0 {
                    // SAFETY: Releases `avrt.dll` when MMCSS registration did not succeed.
                    unsafe {
                        let _ = FreeLibrary(module);
                    }
                }
            }
            if mmcss_handle == 0 {
                // SAFETY: Elevates audio worker thread priority when MMCSS is unavailable.
                unsafe {
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
                }
            }
            Self {
                avrt_module,
                mmcss_handle,
                revert_fn,
            }
        }
    }

    impl Drop for AudioThreadPriorityGuard {
        fn drop(&mut self) {
            if self.mmcss_handle != 0 {
                if let Some(revert) = self.revert_fn {
                    // SAFETY: Reverts MMCSS task handle registered by `AudioThreadPriorityGuard::enter`.
                    unsafe {
                        let _ = revert(self.mmcss_handle);
                    }
                }
                self.mmcss_handle = 0;
            }
            if self.avrt_module != 0 {
                // SAFETY: Frees `avrt.dll` loaded in `enter`.
                unsafe {
                    let _ = FreeLibrary(self.avrt_module);
                }
                self.avrt_module = 0;
            }
        }
    }

    unsafe fn vtbl_fn<F: Copy>(obj: *mut ComObject, slot: usize) -> F {
        debug_assert!(!obj.is_null());
        debug_assert_eq!(
            std::mem::size_of::<*const c_void>(),
            std::mem::size_of::<F>()
        );
        // SAFETY: `obj` is a live COM interface pointer whose vtable has at least `slot + 1` entries.
        unsafe {
            let entry = *((*obj).vtbl.add(slot));
            std::mem::transmute_copy::<*const c_void, F>(&entry)
        }
    }

    unsafe fn com_release(obj: *mut ComObject) {
        if !obj.is_null() {
            type ReleaseFn = unsafe extern "system" fn(*mut ComObject) -> u32;
            // SAFETY: Slot 2 on every COM interface is `IUnknown::Release`.
            unsafe {
                let rel: ReleaseFn = vtbl_fn(obj, 2);
                let _ = rel(obj);
            }
        }
    }

    struct ActiveWasapiSession {
        audio_client: *mut ComObject,
        render_client: *mut ComObject,
        sample_ready_event: Handle,
        buffer_frames: u32,
        channels: usize,
        endpoint_id: String,
    }

    impl ActiveWasapiSession {
        #[allow(clippy::too_many_lines)]
        fn try_open(config: AudioStreamConfig) -> Option<Self> {
            type GetDefaultEndpointFn =
                unsafe extern "system" fn(*mut ComObject, u32, u32, *mut *mut ComObject) -> Hresult;
            type GetIdFn = unsafe extern "system" fn(*mut ComObject, *mut *mut u16) -> Hresult;
            type ActivateFn = unsafe extern "system" fn(
                *mut ComObject,
                *const Guid,
                u32,
                *const c_void,
                *mut *mut ComObject,
            ) -> Hresult;
            type InitializeFn = unsafe extern "system" fn(
                *mut ComObject,
                u32,
                u32,
                i64,
                i64,
                *const WaveFormatEx,
                *const Guid,
            ) -> Hresult;
            type GetBufferSizeFn = unsafe extern "system" fn(*mut ComObject, *mut u32) -> Hresult;
            type SetEventHandleFn = unsafe extern "system" fn(*mut ComObject, Handle) -> Hresult;
            type GetServiceFn = unsafe extern "system" fn(
                *mut ComObject,
                *const Guid,
                *mut *mut ComObject,
            ) -> Hresult;
            type StartFn = unsafe extern "system" fn(*mut ComObject) -> Hresult;

            let mut enumerator: *mut ComObject = null_mut();
            // SAFETY: Instantiates standard Windows `MMDeviceEnumerator` COM object.
            if unsafe {
                CoCreateInstance(
                    addr_of!(CLSID_MMDEVICE_ENUMERATOR),
                    null_mut(),
                    CLSCTX_ALL,
                    addr_of!(IID_IMMDEVICE_ENUMERATOR),
                    addr_of_mut!(enumerator),
                )
            } < 0
                || enumerator.is_null()
            {
                return None;
            }

            let mut device: *mut ComObject = null_mut();
            // SAFETY: Slot 4 of `IMMDeviceEnumerator` is `GetDefaultAudioEndpoint`.
            let ep_hr = unsafe {
                let get_ep: GetDefaultEndpointFn = vtbl_fn(enumerator, 4);
                get_ep(enumerator, E_RENDER, E_CONSOLE, addr_of_mut!(device))
            };
            // SAFETY: Releases `enumerator`.
            unsafe {
                com_release(enumerator);
            }
            if ep_hr < 0 || device.is_null() {
                return None;
            }

            let mut id_wide: *mut u16 = null_mut();
            let mut endpoint_id = String::from("wasapi://default");
            // SAFETY: Slot 5 of `IMMDevice` is `GetId`, returning a `CoTaskMemAlloc` wide string.
            unsafe {
                let get_id: GetIdFn = vtbl_fn(device, 5);
                if get_id(device, addr_of_mut!(id_wide)) >= 0 && !id_wide.is_null() {
                    let mut len = 0usize;
                    while *id_wide.add(len) != 0 {
                        len += 1;
                    }
                    endpoint_id = String::from_utf16_lossy(slice::from_raw_parts(id_wide, len));
                    CoTaskMemFree(id_wide.cast::<c_void>());
                }
            }

            let mut audio_client: *mut ComObject = null_mut();
            // SAFETY: Slot 3 of `IMMDevice` is `Activate(IID_IAudioClient)`.
            let act_hr = unsafe {
                let activate: ActivateFn = vtbl_fn(device, 3);
                activate(
                    device,
                    addr_of!(IID_IAUDIO_CLIENT),
                    CLSCTX_ALL,
                    null(),
                    addr_of_mut!(audio_client),
                )
            };
            // SAFETY: Releases `device`.
            unsafe {
                com_release(device);
            }
            if act_hr < 0 || audio_client.is_null() {
                return None;
            }

            let channels = config.channels.max(2);
            let sr = config.sample_rate_hz.max(8_000);
            let block_align = channels * 4;
            let wfx = WaveFormatEx {
                w_format_tag: WAVE_FORMAT_IEEE_FLOAT,
                n_channels: channels,
                n_samples_per_sec: sr,
                n_avg_bytes_per_sec: sr * u32::from(block_align),
                n_block_align: block_align,
                w_bits_per_sample: 32,
                cb_size: 0,
            };

            let event_flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
                | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
            // 50 ms shared-mode buffer duration in 100-ns reference-time units (`500_000`) so VSync
            // waits or OS thread scheduling jitter never starve the hardware render client.
            let mut use_event_callback = true;
            // SAFETY: Slot 3 of `IAudioClient` is `Initialize`.
            let mut init_hr = unsafe {
                let init_fn: InitializeFn = vtbl_fn(audio_client, 3);
                init_fn(
                    audio_client,
                    AUDCLNT_SHAREMODE_SHARED,
                    event_flags,
                    500_000,
                    0,
                    addr_of!(wfx),
                    null(),
                )
            };
            if init_hr < 0 {
                // Many USB/Bluetooth/HDMI Windows drivers reject `EVENTCALLBACK | AUTOCONVERTPCM`
                // together with `E_INVALIDARG`; fall back cleanly to timer-driven `AUTOCONVERTPCM`!
                use_event_callback = false;
                let poll_flags =
                    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
                // SAFETY: Retries `IAudioClient::Initialize` in shared polling mode on valid `audio_client`.
                init_hr = unsafe {
                    let init_fn: InitializeFn = vtbl_fn(audio_client, 3);
                    init_fn(
                        audio_client,
                        AUDCLNT_SHAREMODE_SHARED,
                        poll_flags,
                        500_000,
                        0,
                        addr_of!(wfx),
                        null(),
                    )
                };
            }
            if init_hr < 0 {
                // SAFETY: Releases `audio_client`.
                unsafe {
                    com_release(audio_client);
                }
                return None;
            }

            let sample_ready_event = if use_event_callback {
                // SAFETY: Creates auto-reset Win32 event for WASAPI period wakeups.
                let ev = unsafe { CreateEventW(null(), 0, 0, null()) };
                if ev == 0 {
                    // SAFETY: Cleans up `audio_client` when `CreateEventW` fails.
                    unsafe {
                        com_release(audio_client);
                    }
                    return None;
                }
                // SAFETY: Slot 13 of `IAudioClient` is `SetEventHandle`.
                let ev_hr = unsafe {
                    let set_ev: SetEventHandleFn = vtbl_fn(audio_client, 13);
                    set_ev(audio_client, ev)
                };
                if ev_hr < 0 {
                    // SAFETY: Cleans up event and client on error.
                    unsafe {
                        let _ = CloseHandle(ev);
                        com_release(audio_client);
                    }
                    return None;
                }
                ev
            } else {
                0
            };

            let mut buffer_frames = 0u32;
            // SAFETY: Slot 4 of `IAudioClient` is `GetBufferSize`.
            let sz_hr = unsafe {
                let get_sz: GetBufferSizeFn = vtbl_fn(audio_client, 4);
                get_sz(audio_client, addr_of_mut!(buffer_frames))
            };
            if sz_hr < 0 || buffer_frames == 0 {
                // SAFETY: Cleans up event and `audio_client` if `GetBufferSize` failed or returned 0.
                unsafe {
                    if sample_ready_event != 0 {
                        let _ = CloseHandle(sample_ready_event);
                    }
                    com_release(audio_client);
                }
                return None;
            }

            let mut render_client: *mut ComObject = null_mut();
            // SAFETY: Slot 14 of `IAudioClient` is `GetService(IID_IAudioRenderClient)`.
            let svc_hr = unsafe {
                let get_svc: GetServiceFn = vtbl_fn(audio_client, 14);
                get_svc(
                    audio_client,
                    addr_of!(IID_IAUDIO_RENDER_CLIENT),
                    addr_of_mut!(render_client),
                )
            };
            if svc_hr < 0 || render_client.is_null() {
                // SAFETY: Cleans up event and `audio_client`.
                unsafe {
                    if sample_ready_event != 0 {
                        let _ = CloseHandle(sample_ready_event);
                    }
                    com_release(audio_client);
                }
                return None;
            }

            // SAFETY: Slot 10 of `IAudioClient` is `Start`.
            let start_hr = unsafe {
                let start_fn: StartFn = vtbl_fn(audio_client, 10);
                start_fn(audio_client)
            };
            if start_hr < 0 {
                // SAFETY: Cleans up COM interfaces and event handle.
                unsafe {
                    com_release(render_client);
                    if sample_ready_event != 0 {
                        let _ = CloseHandle(sample_ready_event);
                    }
                    com_release(audio_client);
                }
                return None;
            }

            Some(Self {
                audio_client,
                render_client,
                sample_ready_event,
                buffer_frames,
                channels: usize::from(channels),
                endpoint_id,
            })
        }

        fn pump_available_frames(
            &mut self,
            ring: &SpscSampleRing,
            scratch: &mut [f32],
            last_stereo: &mut [f32; 2],
            mute_hardware_output: bool,
        ) -> Result<u64, Hresult> {
            type GetCurrentPaddingFn =
                unsafe extern "system" fn(*mut ComObject, *mut u32) -> Hresult;
            type GetBufferFn =
                unsafe extern "system" fn(*mut ComObject, u32, *mut *mut u8) -> Hresult;
            type ReleaseBufferFn = unsafe extern "system" fn(*mut ComObject, u32, u32) -> Hresult;

            let mut padding = 0u32;
            // SAFETY: Slot 6 of `IAudioClient` is `GetCurrentPadding`.
            let pad_hr = unsafe {
                let get_pad: GetCurrentPaddingFn = vtbl_fn(self.audio_client, 6);
                get_pad(self.audio_client, addr_of_mut!(padding))
            };
            if pad_hr < 0 {
                return Err(pad_hr);
            }

            let frames_avail = self
                .buffer_frames
                .saturating_sub(padding)
                .min((scratch.len() / self.channels) as u32);
            if frames_avail == 0 {
                return Ok(0);
            }

            let mut data_ptr: *mut u8 = null_mut();
            // SAFETY: Slot 3 of `IAudioRenderClient` is `GetBuffer`.
            let gb_hr = unsafe {
                let get_buf: GetBufferFn = vtbl_fn(self.render_client, 3);
                get_buf(self.render_client, frames_avail, addr_of_mut!(data_ptr))
            };
            if gb_hr < 0 {
                return Err(gb_hr);
            }

            let sample_count = (frames_avail as usize) * self.channels;
            let popped = ring.pop_samples_or_silence(&mut scratch[..sample_count]);
            if self.channels >= 2 {
                if popped >= self.channels {
                    let base = popped - self.channels;
                    last_stereo[0] = scratch[base];
                    last_stereo[1] = scratch[base + 1];
                }
                // De-click any underrun tail (e.g. during multi-second level loads) via smooth decay
                // instead of an abrupt step to `0.0`.
                let mut idx = popped;
                while idx + 1 < sample_count {
                    last_stereo[0] *= 0.985;
                    last_stereo[1] *= 0.985;
                    scratch[idx] = last_stereo[0];
                    scratch[idx + 1] = last_stereo[1];
                    idx += self.channels;
                }
            }

            let release_flags = if mute_hardware_output {
                AUDCLNT_BUFFERFLAGS_SILENT
            } else {
                if !data_ptr.is_null() {
                    // SAFETY: `data_ptr` points to `sample_count * 4` bytes owned by WASAPI until `ReleaseBuffer`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            scratch.as_ptr().cast::<u8>(),
                            data_ptr,
                            sample_count * 4,
                        );
                    }
                }
                0
            };

            // SAFETY: Slot 4 of `IAudioRenderClient` is `ReleaseBuffer`.
            let rb_hr = unsafe {
                let rel_buf: ReleaseBufferFn = vtbl_fn(self.render_client, 4);
                rel_buf(self.render_client, frames_avail, release_flags)
            };
            if rb_hr < 0 {
                return Err(rb_hr);
            }
            Ok(u64::from(frames_avail))
        }
    }

    impl Drop for ActiveWasapiSession {
        fn drop(&mut self) {
            type StopFn = unsafe extern "system" fn(*mut ComObject) -> Hresult;
            // SAFETY: Stops stream and releases COM interfaces + kernel event in reverse order.
            unsafe {
                if !self.audio_client.is_null() {
                    let stop_fn: StopFn = vtbl_fn(self.audio_client, 11);
                    let _ = stop_fn(self.audio_client);
                }
                com_release(self.render_client);
                if self.sample_ready_event != 0 {
                    let _ = CloseHandle(self.sample_ready_event);
                }
                com_release(self.audio_client);
            }
        }
    }

    pub(super) struct StopEvent {
        handle: Handle,
        flag: AtomicBool,
    }

    impl StopEvent {
        pub(super) fn new() -> Self {
            // SAFETY: Creates unnamed manual-reset event for clean worker shutdown.
            let handle = unsafe { CreateEventW(null(), 1, 0, null()) };
            Self {
                handle,
                flag: AtomicBool::new(false),
            }
        }

        pub(super) fn trigger(&self) {
            self.flag.store(true, Ordering::Release);
            if self.handle != 0 {
                // SAFETY: Signals valid Win32 event handle.
                unsafe {
                    let _ = SetEvent(self.handle);
                }
            }
        }
    }

    impl Drop for StopEvent {
        fn drop(&mut self) {
            if self.handle != 0 {
                // SAFETY: Closes owned event handle after thread join.
                unsafe {
                    let _ = CloseHandle(self.handle);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn audio_worker_main(
        config: AudioStreamConfig,
        ring: &Arc<SpscSampleRing>,
        monitor: &Arc<Mutex<AudioEndpointMonitor>>,
        stop: &Arc<StopEvent>,
        frames_rendered: &Arc<AtomicU64>,
        hardware_active: &Arc<AtomicBool>,
        ready: &Arc<AtomicBool>,
        mute_hardware_output: bool,
    ) {
        let _priority_guard = AudioThreadPriorityGuard::enter();
        // SAFETY: Initializes COM MTA for this dedicated audio worker thread.
        let co_hr = unsafe { CoInitializeEx(null_mut(), COINIT_MULTITHREADED) };
        let mut session = ActiveWasapiSession::try_open(config);
        if let Some(s) = &session {
            hardware_active.store(true, Ordering::Release);
            if let Ok(mut mon) = monitor.lock() {
                mon.set_initial_endpoint(s.endpoint_id.clone());
            }
        }
        ready.store(true, Ordering::Release);

        // Pre-allocated thread scratch buffer so zero heap allocations occur during playback (`AUD-005`).
        let mut scratch = vec![0.0_f32; 8192].into_boxed_slice();
        let mut last_stereo = [0.0_f32; 2];
        let mut reconnect_pending = false;
        let mut reconnect_backoff_ms = 50u64;
        let mut next_reconnect_at = std::time::Instant::now();

        while !stop.flag.load(Ordering::Acquire) {
            if let Some(sess) = session.as_mut() {
                if stop.handle != 0 {
                    let wr = if sess.sample_ready_event != 0 {
                        let handles = [stop.handle, sess.sample_ready_event];
                        // SAFETY: Waits on `[stop_event, sample_ready_event]` with 20ms timeout.
                        unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, 20) }
                    } else {
                        let handles = [stop.handle];
                        // SAFETY: Polls WASAPI padding every 5ms when driver runs in timer-driven `AUTOCONVERTPCM` mode.
                        unsafe { WaitForMultipleObjects(1, handles.as_ptr(), 0, 5) }
                    };
                    if wr == WAIT_OBJECT_0 {
                        break;
                    }
                } else {
                    std::thread::sleep(Duration::from_millis(5));
                    if stop.flag.load(Ordering::Acquire) {
                        break;
                    }
                }
                match sess.pump_available_frames(
                    ring,
                    &mut scratch,
                    &mut last_stereo,
                    mute_hardware_output,
                ) {
                    Ok(written) => {
                        frames_rendered.fetch_add(written, Ordering::Relaxed);
                    }
                    Err(hr) if hr == AUDCLNT_E_DEVICE_INVALIDATED => {
                        // Seamless endpoint hot-swap recovery with exponential backoff (`AUD-008`).
                        session = None;
                        hardware_active.store(false, Ordering::Release);
                        reconnect_pending = true;
                        reconnect_backoff_ms = 50;
                        next_reconnect_at = std::time::Instant::now();
                    }
                    Err(_) => {
                        session = None;
                        hardware_active.store(false, Ordering::Release);
                    }
                }
            } else {
                if reconnect_pending && std::time::Instant::now() >= next_reconnect_at {
                    session = ActiveWasapiSession::try_open(config);
                    if let Some(new_s) = &session {
                        hardware_active.store(true, Ordering::Release);
                        reconnect_pending = false;
                        reconnect_backoff_ms = 50;
                        if let Ok(mut mon) = monitor.lock() {
                            mon.handle_device_invalidated(new_s.endpoint_id.clone());
                        }
                        continue;
                    }
                    next_reconnect_at =
                        std::time::Instant::now() + Duration::from_millis(reconnect_backoff_ms);
                    reconnect_backoff_ms = (reconnect_backoff_ms * 2).min(1_000);
                }
                // Headless CI fallback or transient unplug bridge (`RES-002`).
                std::thread::sleep(Duration::from_millis(3));
                let ch = usize::from(config.channels.max(2));
                let period = (config.period_frames.max(64) as usize).min(scratch.len() / ch);
                let _ = ring.pop_samples_or_silence(&mut scratch[..period * ch]);
                frames_rendered.fetch_add(period as u64, Ordering::Relaxed);
            }
        }

        drop(session);
        if co_hr >= 0 {
            // SAFETY: Balances successful `CoInitializeEx` on this thread.
            unsafe {
                CoUninitialize();
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use super::{AudioEndpointMonitor, AudioStreamConfig, SpscSampleRing};

    pub(super) struct StopEvent {
        flag: AtomicBool,
    }

    impl StopEvent {
        pub(super) const fn new() -> Self {
            Self {
                flag: AtomicBool::new(false),
            }
        }

        pub(super) fn trigger(&self) {
            self.flag.store(true, Ordering::Release);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn audio_worker_main(
        config: AudioStreamConfig,
        ring: &Arc<SpscSampleRing>,
        _monitor: &Arc<Mutex<AudioEndpointMonitor>>,
        stop: &Arc<StopEvent>,
        frames_rendered: &Arc<AtomicU64>,
        hardware_active: &Arc<AtomicBool>,
        ready: &Arc<AtomicBool>,
        _mute_hardware_output: bool,
    ) {
        hardware_active.store(false, Ordering::Release);
        ready.store(true, Ordering::Release);
        let mut scratch = [0.0_f32; 1024];
        let ch = usize::from(config.channels.max(2));
        let period = (config.period_frames.max(64) as usize).min(scratch.len() / ch);
        while !stop.flag.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(3));
            let _ = ring.pop_samples_or_silence(&mut scratch[..period * ch]);
            frames_rendered.fetch_add(period as u64, Ordering::Relaxed);
        }
    }
}

/// Real-time WASAPI shared-mode audio output stream consuming stereo float samples from an
/// [`SpscSampleRing`] without blocking or allocating on the audio thread (`AUD-005`, `AUD-008`).
pub struct WasapiAudioStream {
    stop: Arc<imp::StopEvent>,
    frames_rendered: Arc<AtomicU64>,
    hardware_active: Arc<AtomicBool>,
    monitor: Arc<Mutex<AudioEndpointMonitor>>,
    worker: Option<JoinHandle<()>>,
}

impl std::fmt::Debug for WasapiAudioStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WasapiAudioStream")
            .field("is_hardware_active", &self.is_hardware_active())
            .field("frames_rendered", &self.frames_rendered())
            .finish_non_exhaustive()
    }
}

impl WasapiAudioStream {
    /// Starts the dedicated WASAPI render thread draining `ring`.
    ///
    /// Pass `mute_hardware_output = true` in automated tests to exercise the full hardware
    /// WASAPI buffer acquisition + `AUDCLNT_BUFFERFLAGS_SILENT` submission path silently.
    #[must_use]
    pub fn start(
        config: AudioStreamConfig,
        ring: Arc<SpscSampleRing>,
        mute_hardware_output: bool,
    ) -> Self {
        let stop = Arc::new(imp::StopEvent::new());
        let frames_rendered = Arc::new(AtomicU64::new(0));
        let hardware_active = Arc::new(AtomicBool::new(false));
        let ready = Arc::new(AtomicBool::new(false));
        let monitor = Arc::new(Mutex::new(AudioEndpointMonitor::default()));

        let t_stop = Arc::clone(&stop);
        let t_frames = Arc::clone(&frames_rendered);
        let t_hw = Arc::clone(&hardware_active);
        let t_ready = Arc::clone(&ready);
        let t_mon = Arc::clone(&monitor);

        let worker = thread::spawn(move || {
            struct ReadyOnDrop(Arc<AtomicBool>);
            impl Drop for ReadyOnDrop {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::Release);
                }
            }
            let _ready_guard = ReadyOnDrop(Arc::clone(&t_ready));
            imp::audio_worker_main(
                config,
                &ring,
                &t_mon,
                &t_stop,
                &t_frames,
                &t_hw,
                &t_ready,
                mute_hardware_output,
            );
        });

        while !ready.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(1));
        }

        Self {
            stop,
            frames_rendered,
            hardware_active,
            monitor,
            worker: Some(worker),
        }
    }

    #[must_use]
    pub fn is_hardware_active(&self) -> bool {
        self.hardware_active.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn frames_rendered(&self) -> u64 {
        self.frames_rendered.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn endpoint_snapshot(&self) -> AudioEndpointMonitor {
        self.monitor
            .lock()
            .map_or_else(|_| AudioEndpointMonitor::default(), |g| g.clone())
    }
}

impl Drop for WasapiAudioStream {
    fn drop(&mut self) {
        self.stop.trigger();
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}
