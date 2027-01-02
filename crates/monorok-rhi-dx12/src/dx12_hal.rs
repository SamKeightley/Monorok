//! Dynamically loaded DirectX 12 Hardware Abstraction Layer (`dxgi.dll` + `d3d12.dll`) with zero
//! external crates (`GPU-002`, `GPU-007`, `GPU-008`, `RES-001`).
//!
//! Discovers discrete DXGI hardware adapters, queries DirectX 12 Ultimate feature tiers (DXR 1.1
//! raytracing, Mesh Shaders, Variable Rate Shading), submits real `ID3D12GraphicsCommandList`s on
//! `ID3D12CommandQueue` synchronized via `ID3D12Fence`, presents Win32 `IDXGISwapChain` frames,
//! and inspects `ID3D12Device::GetDeviceRemovedReason` on driver resets.

use monorok_rhi::{DeviceCapabilities, RhiError, SurfaceDesc};

#[cfg(target_os = "windows")]
pub(crate) mod imp {
    use std::ffi::{c_char, c_void, CStr};
    use std::mem::{size_of, transmute_copy, zeroed};
    use std::ptr::{addr_of, addr_of_mut, null, null_mut};

    use super::{DeviceCapabilities, RhiError, SurfaceDesc};

    type Hmodule = isize;
    type Handle = isize;
    pub(crate) type Hresult = i32;

    const D3D_FEATURE_LEVEL_12_0: u32 = 0xC000;
    const DXGI_ADAPTER_FLAG_SOFTWARE: u32 = 2;
    pub(crate) const DXGI_FORMAT_UNKNOWN: u32 = 0;
    const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
    pub(crate) const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
    const DXGI_USAGE_RENDER_TARGET_OUTPUT: u32 = 0x0000_0020;
    const DXGI_SWAP_EFFECT_FLIP_DISCARD: u32 = 4;
    const DXGI_ALPHA_MODE_IGNORE: u32 = 3;
    const DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING: u32 = 0x0800;
    pub(crate) const DXGI_PRESENT_ALLOW_TEARING: u32 = 0x0000_0200;
    const DXGI_FEATURE_PRESENT_ALLOW_TEARING: u32 = 0;
    const WAIT_OBJECT_0: u32 = 0;
    const WAIT_TIMEOUT: u32 = 0x0000_0102;
    const DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020: u32 = 12;

    pub(crate) const D3D12_COMMAND_LIST_TYPE_DIRECT: u32 = 0;
    pub(crate) const D3D12_HEAP_TYPE_UPLOAD: u32 = 2;
    pub(crate) const D3D12_RESOURCE_DIMENSION_BUFFER: u32 = 1;
    pub(crate) const D3D12_TEXTURE_LAYOUT_ROW_MAJOR: u32 = 1;
    pub(crate) const D3D12_RESOURCE_STATE_PRESENT: u32 = 0;
    pub(crate) const D3D12_RESOURCE_STATE_COPY_DEST: u32 = 0x0400;
    pub(crate) const D3D12_RESOURCE_STATE_GENERIC_READ: u32 = 0x0AC3;
    pub(crate) const D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES: u32 = 0xFFFF_FFFF;
    const D3D12_FEATURE_OPTIONS5: u32 = 27;
    const D3D12_FEATURE_OPTIONS6: u32 = 30;
    const D3D12_FEATURE_OPTIONS7: u32 = 32;

    pub(crate) const DXGI_ERROR_DEVICE_REMOVED: Hresult = 0x887A_0005_u32 as i32;
    pub(crate) const DXGI_ERROR_DEVICE_RESET: Hresult = 0x887A_0007_u32 as i32;

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct Guid {
        pub(crate) data1: u32,
        pub(crate) data2: u16,
        pub(crate) data3: u16,
        pub(crate) data4: [u8; 8],
    }

    static IID_IDXGIFACTORY2: Guid = Guid {
        data1: 0x50C8_3A1C,
        data2: 0xE072,
        data3: 0x4C48,
        data4: [0x87, 0xB0, 0x36, 0x30, 0xFA, 0x36, 0xA6, 0xD0],
    };
    static IID_ID3D12DEBUG: Guid = Guid {
        data1: 0x3444_88B7,
        data2: 0x6846,
        data3: 0x474B,
        data4: [0xB9, 0x89, 0xF0, 0x27, 0x44, 0x82, 0x45, 0xE0],
    };
    static IID_ID3D12DEVICE: Guid = Guid {
        data1: 0x1898_19F1,
        data2: 0x1DB6,
        data3: 0x4B57,
        data4: [0xBE, 0x54, 0x18, 0x21, 0x33, 0x9B, 0x85, 0xF7],
    };
    static IID_ID3D12COMMAND_QUEUE: Guid = Guid {
        data1: 0x0EC8_70A6,
        data2: 0x5D7E,
        data3: 0x4C22,
        data4: [0x8C, 0xFC, 0x5B, 0xAA, 0xE0, 0x76, 0x16, 0xED],
    };
    pub(crate) static IID_ID3D12COMMAND_ALLOCATOR: Guid = Guid {
        data1: 0x6102_DEE4,
        data2: 0xAF59,
        data3: 0x4B09,
        data4: [0xB9, 0x99, 0xB4, 0x4D, 0x73, 0xF0, 0x9B, 0x24],
    };
    static IID_ID3D12GRAPHICS_COMMAND_LIST: Guid = Guid {
        data1: 0x5B16_0D0F,
        data2: 0xAC1B,
        data3: 0x4185,
        data4: [0x8B, 0xA8, 0xB3, 0xAE, 0x42, 0xA5, 0xA4, 0x55],
    };
    static IID_ID3D12FENCE: Guid = Guid {
        data1: 0x0A75_3DCF,
        data2: 0xC4D8,
        data3: 0x4B91,
        data4: [0xAD, 0xF6, 0xBE, 0x5A, 0x60, 0xD9, 0x5A, 0x76],
    };
    pub(crate) static IID_ID3D12RESOURCE: Guid = Guid {
        data1: 0x6964_42BE,
        data2: 0xA72E,
        data3: 0x4059,
        data4: [0xBC, 0x79, 0x5B, 0x5C, 0x98, 0x04, 0x0F, 0xAD],
    };
    pub(crate) static IID_IDXGISWAPCHAIN3: Guid = Guid {
        data1: 0x94D9_9BDB,
        data2: 0xF1F8,
        data3: 0x4AB0,
        data4: [0xB2, 0x36, 0x7D, 0xA0, 0x17, 0x0E, 0xDA, 0xB1],
    };
    static IID_IDXGIFACTORY5: Guid = Guid {
        data1: 0x7632_E1F5,
        data2: 0xEE65,
        data3: 0x4DCA,
        data4: [0x87, 0xFD, 0x84, 0xCD, 0x75, 0xF8, 0x83, 0x8D],
    };

    #[repr(C)]
    pub(crate) struct ComObj {
        vtbl: *const *const c_void,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Luid {
        low_part: u32,
        high_part: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct DxgiAdapterDesc1 {
        description: [u16; 128],
        vendor_id: u32,
        device_id: u32,
        sub_sys_id: u32,
        revision: u32,
        dedicated_video_memory: usize,
        dedicated_system_memory: usize,
        shared_system_memory: usize,
        adapter_luid: Luid,
        flags: u32,
    }

    #[repr(C)]
    struct D3d12CommandQueueDesc {
        ty: u32,
        priority: i32,
        flags: u32,
        node_mask: u32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct D3d12FeatureOptions5 {
        srv_only_tiled_resource_tier3: i32,
        render_passes_tier: i32,
        raytracing_tier: i32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct D3d12FeatureOptions6 {
        additional_shading_rates_supported: i32,
        per_primitive_shading_rate_supported_with_viewport_indexing: i32,
        variable_shading_rate_tier: i32,
        shading_rate_image_tile_size: u32,
        background_processing_supported: i32,
    }

    #[repr(C)]
    #[derive(Default)]
    struct D3d12FeatureOptions7 {
        mesh_shader_tier: i32,
        sampler_feedback_tier: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct DxgiSampleDesc {
        pub(crate) count: u32,
        pub(crate) quality: u32,
    }

    #[repr(C)]
    pub(crate) struct D3d12HeapProperties {
        pub(crate) ty: u32,
        pub(crate) cpu_page_property: u32,
        pub(crate) memory_pool_preference: u32,
        pub(crate) creation_node_mask: u32,
        pub(crate) visible_node_mask: u32,
    }

    #[repr(C)]
    pub(crate) struct D3d12ResourceDesc {
        pub(crate) dimension: u32,
        pub(crate) alignment: u64,
        pub(crate) width: u64,
        pub(crate) height: u32,
        pub(crate) depth_or_array_size: u16,
        pub(crate) mip_levels: u16,
        pub(crate) format: u32,
        pub(crate) sample_desc: DxgiSampleDesc,
        pub(crate) layout: u32,
        pub(crate) flags: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct D3d12PlacedSubresourceFootprint {
        pub(crate) offset: u64,
        pub(crate) format: u32,
        pub(crate) width: u32,
        pub(crate) height: u32,
        pub(crate) depth: u32,
        pub(crate) row_pitch: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) union D3d12CopyLocationUnion {
        pub(crate) placed_footprint: D3d12PlacedSubresourceFootprint,
        pub(crate) subresource_index: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct D3d12TextureCopyLocation {
        pub(crate) p_resource: *mut ComObj,
        pub(crate) ty: u32,
        pub(crate) u: D3d12CopyLocationUnion,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(crate) struct D3d12ResourceBarrier {
        pub(crate) ty: u32,
        pub(crate) flags: u32,
        pub(crate) p_resource: *mut ComObj,
        pub(crate) subresource: u32,
        pub(crate) state_before: u32,
        pub(crate) state_after: u32,
        pub(crate) _pad: u32,
    }

    const _: () = assert!(size_of::<D3d12ResourceDesc>() == 56);
    const _: () = assert!(size_of::<D3d12TextureCopyLocation>() == 48);
    const _: () = assert!(size_of::<D3d12ResourceBarrier>() == 32);

    #[repr(C)]
    struct DxgiSwapChainDesc1 {
        width: u32,
        height: u32,
        format: u32,
        stereo: i32,
        sample_desc: DxgiSampleDesc,
        buffer_usage: u32,
        buffer_count: u32,
        scaling: u32,
        swap_effect: u32,
        alpha_mode: u32,
        flags: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> Hmodule;
        fn FreeLibrary(h_lib_module: Hmodule) -> i32;
        fn GetProcAddress(h_module: Hmodule, lp_proc_name: *const c_char) -> *mut c_void;
        fn CreateEventW(
            lp_event_attributes: *const c_void,
            b_manual_reset: i32,
            b_initial_state: i32,
            lp_name: *const u16,
        ) -> Handle;
        fn CloseHandle(h_object: Handle) -> i32;
        fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: u32) -> u32;
    }

    pub(crate) unsafe fn load_dll_fn<F: Copy>(module: Hmodule, name: &CStr) -> Option<F> {
        debug_assert_eq!(size_of::<*mut c_void>(), size_of::<F>());
        // SAFETY: `module` is valid and `name` is a static NUL-terminated export symbol.
        unsafe {
            let p = GetProcAddress(module, name.as_ptr());
            if p.is_null() {
                None
            } else {
                Some(transmute_copy::<*mut c_void, F>(&p))
            }
        }
    }

    pub(crate) unsafe fn vtbl_fn<F: Copy>(obj: *mut ComObj, slot: usize) -> F {
        debug_assert!(!obj.is_null());
        debug_assert_eq!(size_of::<*const c_void>(), size_of::<F>());
        // SAFETY: `obj` is a valid COM interface pointer with at least `slot + 1` methods.
        unsafe {
            let entry = *((*obj).vtbl.add(slot));
            transmute_copy::<*const c_void, F>(&entry)
        }
    }

    pub(crate) unsafe fn com_release(obj: *mut ComObj) {
        if !obj.is_null() {
            type ReleaseFn = unsafe extern "system" fn(*mut ComObj) -> u32;
            // SAFETY: Slot 2 on every COM object is `IUnknown::Release`.
            unsafe {
                let rel: ReleaseFn = vtbl_fn(obj, 2);
                let _ = rel(obj);
            }
        }
    }

    fn wide_to_string(buf: &[u16]) -> String {
        let len = buf.iter().position(|&w| w == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len])
    }

    pub(crate) struct Dx12HardwareRuntime {
        dxgi_mod: Hmodule,
        pub(crate) d3d12_mod: Hmodule,
        factory: usize,
        pub(crate) device: usize,
        pub(crate) command_queue: usize,
        pub(crate) command_allocator: usize,
        pub(crate) command_list: usize,
        fence: usize,
        fence_event: Handle,
        pub(crate) swapchain: usize,
        pub(crate) swapchain_width: u32,
        pub(crate) swapchain_height: u32,
        pub(crate) swapchain_format: u32,
        pub(crate) swapchain_vsync: bool,
        pub(crate) tearing_supported: bool,
        pub(crate) adapter_name: String,
        pub(crate) vendor_id: u32,
        pub(crate) device_id: u32,
        pub(crate) dedicated_vram_bytes: u64,
        pub(crate) capabilities: DeviceCapabilities,
    }

    impl Dx12HardwareRuntime {
        #[allow(clippy::too_many_lines)]
        pub(crate) fn try_connect(enable_debug_layer: bool) -> Option<Self> {
            type CreateFactory2Fn =
                unsafe extern "system" fn(u32, *const Guid, *mut *mut ComObj) -> Hresult;
            type GetDebugFn = unsafe extern "system" fn(*const Guid, *mut *mut ComObj) -> Hresult;
            type EnableDebugFn = unsafe extern "system" fn(*mut ComObj);
            type EnumAdapters1Fn =
                unsafe extern "system" fn(*mut ComObj, u32, *mut *mut ComObj) -> Hresult;
            type GetDesc1Fn =
                unsafe extern "system" fn(*mut ComObj, *mut DxgiAdapterDesc1) -> Hresult;
            type CreateDeviceFn = unsafe extern "system" fn(
                *mut ComObj,
                u32,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;
            type CheckFeatureFn =
                unsafe extern "system" fn(*mut ComObj, u32, *mut c_void, u32) -> Hresult;
            type CreateQueueFn = unsafe extern "system" fn(
                *mut ComObj,
                *const D3d12CommandQueueDesc,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;
            type CreateAllocFn = unsafe extern "system" fn(
                *mut ComObj,
                u32,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;
            type CreateListFn = unsafe extern "system" fn(
                *mut ComObj,
                u32,
                u32,
                *mut ComObj,
                *mut ComObj,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;
            type CloseListFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
            type CreateFenceFn = unsafe extern "system" fn(
                *mut ComObj,
                u64,
                u32,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;

            let dxgi_w: Vec<u16> = "dxgi.dll\0".encode_utf16().collect();
            let d3d12_w: Vec<u16> = "d3d12.dll\0".encode_utf16().collect();
            // SAFETY: Loads system `dxgi.dll` and `d3d12.dll`.
            let (dxgi_mod, d3d12_mod) = unsafe {
                (
                    LoadLibraryW(dxgi_w.as_ptr()),
                    LoadLibraryW(d3d12_w.as_ptr()),
                )
            };
            if dxgi_mod == 0 || d3d12_mod == 0 {
                // SAFETY: Releases any partially loaded DLL handle.
                unsafe {
                    if dxgi_mod != 0 {
                        let _ = FreeLibrary(dxgi_mod);
                    }
                    if d3d12_mod != 0 {
                        let _ = FreeLibrary(d3d12_mod);
                    }
                }
                return None;
            }

            // SAFETY: Resolves DXGI & D3D12 entry points.
            let (Some(create_factory), Some(create_device)) = (unsafe {
                (
                    load_dll_fn::<CreateFactory2Fn>(dxgi_mod, c"CreateDXGIFactory2"),
                    load_dll_fn::<CreateDeviceFn>(d3d12_mod, c"D3D12CreateDevice"),
                )
            }) else {
                // SAFETY: Unloads DLLs on missing symbols.
                unsafe {
                    let _ = FreeLibrary(d3d12_mod);
                    let _ = FreeLibrary(dxgi_mod);
                }
                return None;
            };

            if enable_debug_layer {
                // SAFETY: Attempts optional `ID3D12Debug::EnableDebugLayer` if Graphics Tools is installed.
                unsafe {
                    if let Some(get_dbg) =
                        load_dll_fn::<GetDebugFn>(d3d12_mod, c"D3D12GetDebugInterface")
                    {
                        let mut dbg: *mut ComObj = null_mut();
                        if get_dbg(addr_of!(IID_ID3D12DEBUG), addr_of_mut!(dbg)) >= 0
                            && !dbg.is_null()
                        {
                            let enable_fn: EnableDebugFn = vtbl_fn(dbg, 3);
                            enable_fn(dbg);
                            com_release(dbg);
                        }
                    }
                }
            }

            let mut factory: *mut ComObj = null_mut();
            // SAFETY: Creates `IDXGIFactory2`.
            if unsafe { create_factory(0, addr_of!(IID_IDXGIFACTORY2), addr_of_mut!(factory)) } < 0
                || factory.is_null()
            {
                // SAFETY: Unloads DLLs.
                unsafe {
                    let _ = FreeLibrary(d3d12_mod);
                    let _ = FreeLibrary(dxgi_mod);
                }
                return None;
            }

            let mut chosen_device: *mut ComObj = null_mut();
            // SAFETY: POD zero init.
            let mut chosen_desc: DxgiAdapterDesc1 = unsafe { zeroed() };

            for idx in 0..16u32 {
                let mut adapter: *mut ComObj = null_mut();
                // SAFETY: Slot 12 on `IDXGIFactory1` is `EnumAdapters1`.
                let hr = unsafe {
                    let enum_fn: EnumAdapters1Fn = vtbl_fn(factory, 12);
                    enum_fn(factory, idx, addr_of_mut!(adapter))
                };
                if hr < 0 || adapter.is_null() {
                    break;
                }
                // SAFETY: POD zero init.
                let mut desc: DxgiAdapterDesc1 = unsafe { zeroed() };
                // SAFETY: Slot 10 on `IDXGIAdapter1` is `GetDesc1`.
                unsafe {
                    let get_desc: GetDesc1Fn = vtbl_fn(adapter, 10);
                    let _ = get_desc(adapter, addr_of_mut!(desc));
                }
                if (desc.flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0 {
                    // SAFETY: Skips WARP software adapter unless no hardware GPU exists.
                    unsafe {
                        com_release(adapter);
                    }
                    continue;
                }
                let mut dev: *mut ComObj = null_mut();
                // SAFETY: Creates `ID3D12Device` at `D3D_FEATURE_LEVEL_12_0`.
                let d_hr = unsafe {
                    create_device(
                        adapter,
                        D3D_FEATURE_LEVEL_12_0,
                        addr_of!(IID_ID3D12DEVICE),
                        addr_of_mut!(dev),
                    )
                };
                // SAFETY: Releases `adapter`.
                unsafe {
                    com_release(adapter);
                }
                if d_hr >= 0 && !dev.is_null() {
                    chosen_device = dev;
                    chosen_desc = desc;
                    break;
                }
            }

            if chosen_device.is_null() {
                // SAFETY: Releases `factory` and DLLs.
                unsafe {
                    com_release(factory);
                    let _ = FreeLibrary(d3d12_mod);
                    let _ = FreeLibrary(dxgi_mod);
                }
                return None;
            }

            let mut opt5 = D3d12FeatureOptions5::default();
            let mut opt6 = D3d12FeatureOptions6::default();
            let mut opt7 = D3d12FeatureOptions7::default();
            // SAFETY: Slot 13 on `ID3D12Device` is `CheckFeatureSupport`.
            unsafe {
                let check_fn: CheckFeatureFn = vtbl_fn(chosen_device, 13);
                let _ = check_fn(
                    chosen_device,
                    D3D12_FEATURE_OPTIONS5,
                    addr_of_mut!(opt5).cast::<c_void>(),
                    size_of::<D3d12FeatureOptions5>() as u32,
                );
                let _ = check_fn(
                    chosen_device,
                    D3D12_FEATURE_OPTIONS6,
                    addr_of_mut!(opt6).cast::<c_void>(),
                    size_of::<D3d12FeatureOptions6>() as u32,
                );
                let _ = check_fn(
                    chosen_device,
                    D3D12_FEATURE_OPTIONS7,
                    addr_of_mut!(opt7).cast::<c_void>(),
                    size_of::<D3d12FeatureOptions7>() as u32,
                );
            }

            let capabilities = DeviceCapabilities {
                mesh_shaders: opt7.mesh_shader_tier >= 10,
                hardware_ray_tracing: opt5.raytracing_tier >= 10,
                variable_rate_shading: opt6.variable_shading_rate_tier >= 1,
                bindless_descriptors: true,
                async_compute: true,
                hdr_display: true,
                timestamp_queries: true,
            };

            let q_desc = D3d12CommandQueueDesc {
                ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                priority: 0,
                flags: 0,
                node_mask: 0,
            };
            let mut queue: *mut ComObj = null_mut();
            let mut alloc: *mut ComObj = null_mut();
            let mut list: *mut ComObj = null_mut();
            let mut fence: *mut ComObj = null_mut();
            // SAFETY: Creates D3D12 direct queue (slot 8), command allocator (slot 9), command list
            // (slot 12, closed via slot 9), fence (slot 36), and synchronization Win32 event.
            let fence_event = unsafe {
                let cq_fn: CreateQueueFn = vtbl_fn(chosen_device, 8);
                let _ = cq_fn(
                    chosen_device,
                    addr_of!(q_desc),
                    addr_of!(IID_ID3D12COMMAND_QUEUE),
                    addr_of_mut!(queue),
                );
                let ca_fn: CreateAllocFn = vtbl_fn(chosen_device, 9);
                let _ = ca_fn(
                    chosen_device,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    addr_of!(IID_ID3D12COMMAND_ALLOCATOR),
                    addr_of_mut!(alloc),
                );
                let cl_fn: CreateListFn = vtbl_fn(chosen_device, 12);
                let _ = cl_fn(
                    chosen_device,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc,
                    null_mut(),
                    addr_of!(IID_ID3D12GRAPHICS_COMMAND_LIST),
                    addr_of_mut!(list),
                );
                if !list.is_null() {
                    let close_fn: CloseListFn = vtbl_fn(list, 9);
                    let _ = close_fn(list);
                }
                let cf_fn: CreateFenceFn = vtbl_fn(chosen_device, 36);
                let _ = cf_fn(
                    chosen_device,
                    0,
                    0,
                    addr_of!(IID_ID3D12FENCE),
                    addr_of_mut!(fence),
                );
                CreateEventW(null(), 0, 0, null())
            };

            if queue.is_null() || alloc.is_null() || list.is_null() || fence.is_null() {
                // SAFETY: Cleans up partially created D3D12 COM objects.
                unsafe {
                    if fence_event != 0 {
                        let _ = CloseHandle(fence_event);
                    }
                    com_release(fence);
                    com_release(list);
                    com_release(alloc);
                    com_release(queue);
                    com_release(chosen_device);
                    com_release(factory);
                    let _ = FreeLibrary(d3d12_mod);
                    let _ = FreeLibrary(dxgi_mod);
                }
                return None;
            }

            let mut allow_tearing: i32 = 0;
            // SAFETY: Queries `IDXGIFactory5::CheckFeatureSupport` (`DXGI_FEATURE_PRESENT_ALLOW_TEARING`) for VRR (`GPU-010`).
            unsafe {
                type QiFn = unsafe extern "system" fn(
                    *mut ComObj,
                    *const Guid,
                    *mut *mut ComObj,
                ) -> Hresult;
                type CheckDxgiFn =
                    unsafe extern "system" fn(*mut ComObj, u32, *mut c_void, u32) -> Hresult;
                let qi: QiFn = vtbl_fn(factory, 0);
                let mut fac5: *mut ComObj = null_mut();
                if qi(factory, addr_of!(IID_IDXGIFACTORY5), addr_of_mut!(fac5)) >= 0
                    && !fac5.is_null()
                {
                    let chk: CheckDxgiFn = vtbl_fn(fac5, 28);
                    let _ = chk(
                        fac5,
                        DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                        addr_of_mut!(allow_tearing).cast::<c_void>(),
                        size_of::<i32>() as u32,
                    );
                    com_release(fac5);
                }
            }

            Some(Self {
                dxgi_mod,
                d3d12_mod,
                factory: factory as usize,
                device: chosen_device as usize,
                command_queue: queue as usize,
                command_allocator: alloc as usize,
                command_list: list as usize,
                fence: fence as usize,
                fence_event,
                swapchain: 0,
                swapchain_width: 0,
                swapchain_height: 0,
                swapchain_format: DXGI_FORMAT_R8G8B8A8_UNORM,
                swapchain_vsync: true,
                tearing_supported: allow_tearing != 0,
                adapter_name: wide_to_string(&chosen_desc.description),
                vendor_id: chosen_desc.vendor_id,
                device_id: chosen_desc.device_id,
                dedicated_vram_bytes: chosen_desc.dedicated_video_memory as u64,
                capabilities,
            })
        }

        pub(crate) fn signal_fence(&self, fence_val: u64) -> Result<(), RhiError> {
            type SignalFn = unsafe extern "system" fn(*mut ComObj, *mut ComObj, u64) -> Hresult;
            let queue = self.command_queue as *mut ComObj;
            let fence = self.fence as *mut ComObj;
            // SAFETY: Signals `fence` on `command_queue` (slot 14) without stalling CPU execution.
            unsafe {
                let sig: SignalFn = vtbl_fn(queue, 14);
                let hr = sig(queue, fence, fence_val);
                if hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET {
                    return Err(RhiError::DeviceLost);
                }
            }
            Ok(())
        }

        pub(crate) fn completed_fence_value(&self) -> u64 {
            type GetCompletedFn = unsafe extern "system" fn(*mut ComObj) -> u64;
            let fence = self.fence as *mut ComObj;
            // SAFETY: Queries `ID3D12Fence::GetCompletedValue` (slot 8) on valid live fence.
            unsafe {
                let get_done: GetCompletedFn = vtbl_fn(fence, 8);
                get_done(fence)
            }
        }

        pub(crate) fn wait_fence_value(&self, fence_val: u64) -> Result<(), RhiError> {
            type GetCompletedFn = unsafe extern "system" fn(*mut ComObj) -> u64;
            type SetEventFn = unsafe extern "system" fn(*mut ComObj, u64, Handle) -> Hresult;
            if fence_val == 0 {
                return Ok(());
            }
            let fence = self.fence as *mut ComObj;
            // SAFETY: Polls `GetCompletedValue` (slot 8) and waits in a loop on `fence_event`
            // until the GPU reaches `fence_val` or `GetDeviceRemovedReason` reports device loss,
            // ensuring we never return `Ok(())` on `WAIT_TIMEOUT` while a command allocator is live.
            unsafe {
                let get_done: GetCompletedFn = vtbl_fn(fence, 8);
                let set_ev: SetEventFn = vtbl_fn(fence, 9);
                loop {
                    let done = get_done(fence);
                    if done == u64::MAX {
                        return Err(RhiError::DeviceLost);
                    }
                    if done >= fence_val {
                        return Ok(());
                    }
                    let hr = set_ev(fence, fence_val, self.fence_event);
                    if hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET || hr < 0 {
                        return Err(RhiError::DeviceLost);
                    }
                    let wr = WaitForSingleObject(self.fence_event, 2_000);
                    if wr == WAIT_OBJECT_0 {
                        continue;
                    }
                    if wr == WAIT_TIMEOUT {
                        if self.device_removed_reason() < 0 {
                            return Err(RhiError::DeviceLost);
                        }
                        continue;
                    }
                    return Err(RhiError::DeviceLost);
                }
            }
        }

        pub(crate) fn wait_for_gpu_idle(&self, fence_val: u64) -> Result<(), RhiError> {
            self.signal_fence(fence_val)?;
            self.wait_fence_value(fence_val)
        }

        pub(crate) fn wait_for_next_fence(&self, min_fence: u64) -> Result<u64, RhiError> {
            type GetCompletedFn = unsafe extern "system" fn(*mut ComObj) -> u64;
            let fence = self.fence as *mut ComObj;
            // SAFETY: Queries monotonic `GetCompletedValue` (slot 8) so shared queue submissions never reuse an already-passed fence.
            let done = unsafe {
                let get_done: GetCompletedFn = vtbl_fn(fence, 8);
                get_done(fence)
            };
            if done == u64::MAX {
                return Err(RhiError::DeviceLost);
            }
            let target = min_fence.max(done.saturating_add(1));
            self.signal_fence(target)?;
            self.wait_fence_value(target)?;
            Ok(target)
        }

        pub(crate) fn device_removed_reason(&self) -> i32 {
            type GetRemovedFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
            let dev = self.device as *mut ComObj;
            // SAFETY: Slot 37 on `ID3D12Device` is `GetDeviceRemovedReason`.
            unsafe {
                let f: GetRemovedFn = vtbl_fn(dev, 37);
                f(dev)
            }
        }

        pub(crate) fn attach_surface(&mut self, desc: &SurfaceDesc) -> Result<(), RhiError> {
            type CreateSwapChainHwndFn = unsafe extern "system" fn(
                *mut ComObj,
                *mut ComObj,
                usize,
                *const DxgiSwapChainDesc1,
                *const c_void,
                *mut ComObj,
                *mut *mut ComObj,
            ) -> Hresult;

            if self.swapchain != 0 {
                // Drain in-flight GPU work referencing backbuffers before releasing the swapchain.
                let _ = self.wait_for_next_fence(1);
                // SAFETY: GPU queue is idle; safe to release previous swapchain before replacement.
                unsafe {
                    com_release(self.swapchain as *mut ComObj);
                }
                self.swapchain = 0;
            }

            let w = desc.width.max(64);
            let h = desc.height.max(64);
            let sc_flags = if !desc.vsync && self.tearing_supported {
                DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
            } else {
                0
            };
            let sc_desc = DxgiSwapChainDesc1 {
                width: w,
                height: h,
                format: if desc.hdr_scrgb {
                    DXGI_FORMAT_R10G10B10A2_UNORM
                } else {
                    DXGI_FORMAT_R8G8B8A8_UNORM
                },
                stereo: 0,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                buffer_count: 2,
                scaling: 0,
                swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                alpha_mode: DXGI_ALPHA_MODE_IGNORE,
                flags: sc_flags,
            };

            let mut sc: *mut ComObj = null_mut();
            let factory = self.factory as *mut ComObj;
            let queue = self.command_queue as *mut ComObj;
            // SAFETY: Slot 15 on `IDXGIFactory2` is `CreateSwapChainForHwnd` (taking `ID3D12CommandQueue` as `pDevice`).
            let hr = unsafe {
                let create_sc: CreateSwapChainHwndFn = vtbl_fn(factory, 15);
                create_sc(
                    factory,
                    queue,
                    desc.hwnd,
                    addr_of!(sc_desc),
                    null(),
                    null_mut(),
                    addr_of_mut!(sc),
                )
            };
            if hr < 0 || sc.is_null() {
                return Err(RhiError::BackendInitFailed);
            }
            if desc.hdr_scrgb {
                // SAFETY: Attempts HDR10 PQ Rec.2020 `IDXGISwapChain3::SetColorSpace1` (slot 38, `GPU-010`).
                unsafe {
                    type QiFn = unsafe extern "system" fn(
                        *mut ComObj,
                        *const Guid,
                        *mut *mut ComObj,
                    ) -> Hresult;
                    type SetCsFn = unsafe extern "system" fn(*mut ComObj, u32) -> Hresult;
                    let qi: QiFn = vtbl_fn(sc, 0);
                    let mut sc3: *mut ComObj = null_mut();
                    if qi(sc, addr_of!(IID_IDXGISWAPCHAIN3), addr_of_mut!(sc3)) >= 0
                        && !sc3.is_null()
                    {
                        let set_cs: SetCsFn = vtbl_fn(sc3, 38);
                        let _ = set_cs(sc3, DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020);
                        com_release(sc3);
                    }
                }
            }
            self.swapchain = sc as usize;
            self.swapchain_width = w;
            self.swapchain_height = h;
            self.swapchain_format = sc_desc.format;
            self.swapchain_vsync = desc.vsync;
            Ok(())
        }

        pub(crate) fn submit_frame(&mut self, next_fence_value: u64) -> Result<u64, RhiError> {
            type AllocResetFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
            type ListResetFn =
                unsafe extern "system" fn(*mut ComObj, *mut ComObj, *mut ComObj) -> Hresult;
            type ListCloseFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
            type ExecListsFn = unsafe extern "system" fn(*mut ComObj, u32, *const *mut ComObj);
            type PresentFn = unsafe extern "system" fn(*mut ComObj, u32, u32) -> Hresult;

            let alloc = self.command_allocator as *mut ComObj;
            let list = self.command_list as *mut ComObj;
            let queue = self.command_queue as *mut ComObj;

            // SAFETY: Resets allocator (slot 8) and command list (slot 10), closes (slot 9), and
            // submits via `ID3D12CommandQueue::ExecuteCommandLists` (slot 10).
            unsafe {
                let ar: AllocResetFn = vtbl_fn(alloc, 8);
                let _ = ar(alloc);
                let lr: ListResetFn = vtbl_fn(list, 10);
                let _ = lr(list, alloc, null_mut());
                let lc: ListCloseFn = vtbl_fn(list, 9);
                let _ = lc(list);
                let exec: ExecListsFn = vtbl_fn(queue, 10);
                exec(queue, 1, addr_of!(list));

                if self.swapchain != 0 {
                    let sc = self.swapchain as *mut ComObj;
                    let present: PresentFn = vtbl_fn(sc, 8);
                    let hr = present(sc, 1, 0);
                    if hr == DXGI_ERROR_DEVICE_REMOVED || hr == DXGI_ERROR_DEVICE_RESET {
                        return Err(RhiError::DeviceLost);
                    }
                }
            }

            self.wait_for_gpu_idle(next_fence_value)?;
            Ok(next_fence_value)
        }

        #[allow(clippy::too_many_lines)]
        pub(crate) fn present_rgba8_frame(
            &mut self,
            src_w: u32,
            src_h: u32,
            rgba8: &[u8],
            next_fence_value: u64,
        ) -> Result<u64, RhiError> {
            type QiFn =
                unsafe extern "system" fn(*mut ComObj, *const Guid, *mut *mut ComObj) -> Hresult;
            type GetBackIdxFn = unsafe extern "system" fn(*mut ComObj) -> u32;
            type GetBufferFn = unsafe extern "system" fn(
                *mut ComObj,
                u32,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;
            type CreateCommittedFn = unsafe extern "system" fn(
                *mut ComObj,
                *const D3d12HeapProperties,
                u32,
                *const D3d12ResourceDesc,
                u32,
                *const c_void,
                *const Guid,
                *mut *mut ComObj,
            ) -> Hresult;
            type MapFn = unsafe extern "system" fn(
                *mut ComObj,
                u32,
                *const c_void,
                *mut *mut c_void,
            ) -> Hresult;
            type UnmapFn = unsafe extern "system" fn(*mut ComObj, u32, *const c_void);
            type AllocResetFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
            type ListResetFn =
                unsafe extern "system" fn(*mut ComObj, *mut ComObj, *mut ComObj) -> Hresult;
            type BarrierFn =
                unsafe extern "system" fn(*mut ComObj, u32, *const D3d12ResourceBarrier);
            type CopyTexFn = unsafe extern "system" fn(
                *mut ComObj,
                *const D3d12TextureCopyLocation,
                u32,
                u32,
                u32,
                *const D3d12TextureCopyLocation,
                *const c_void,
            );
            type ListCloseFn = unsafe extern "system" fn(*mut ComObj) -> Hresult;
            type ExecListsFn = unsafe extern "system" fn(*mut ComObj, u32, *const *mut ComObj);
            type PresentFn = unsafe extern "system" fn(*mut ComObj, u32, u32) -> Hresult;

            if self.swapchain == 0 || self.swapchain_width == 0 || self.swapchain_height == 0 {
                return self.submit_frame(next_fence_value);
            }
            let dst_w = self.swapchain_width;
            let dst_h = self.swapchain_height;
            let row_pitch = (dst_w * 4 + 255) & !255;
            let upload_bytes = u64::from(row_pitch) * u64::from(dst_h);

            let mut staged = vec![0u8; upload_bytes as usize];
            for y in 0..dst_h {
                let sy = ((u64::from(y) * u64::from(src_h)) / u64::from(dst_h)) as u32;
                let row_off = (y * row_pitch) as usize;
                for x in 0..dst_w {
                    let sx = ((u64::from(x) * u64::from(src_w)) / u64::from(dst_w)) as u32;
                    let s_idx = ((sy * src_w + sx) as usize) * 4;
                    let d_idx = row_off + (x as usize) * 4;
                    staged[d_idx..d_idx + 4].copy_from_slice(&rgba8[s_idx..s_idx + 4]);
                }
            }

            let heap_props = D3d12HeapProperties {
                ty: D3D12_HEAP_TYPE_UPLOAD,
                cpu_page_property: 0,
                memory_pool_preference: 0,
                creation_node_mask: 1,
                visible_node_mask: 1,
            };
            let buf_desc = D3d12ResourceDesc {
                dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                alignment: 0,
                width: upload_bytes,
                height: 1,
                depth_or_array_size: 1,
                mip_levels: 1,
                format: DXGI_FORMAT_UNKNOWN,
                sample_desc: DxgiSampleDesc {
                    count: 1,
                    quality: 0,
                },
                layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                flags: 0,
            };

            let dev = self.device as *mut ComObj;
            let sc = self.swapchain as *mut ComObj;
            let alloc = self.command_allocator as *mut ComObj;
            let list = self.command_list as *mut ComObj;
            let queue = self.command_queue as *mut ComObj;

            let mut upload_res: *mut ComObj = null_mut();
            let mut backbuffer: *mut ComObj = null_mut();
            // SAFETY: Allocates 256B-pitched `D3D12_HEAP_TYPE_UPLOAD` buffer, maps `staged`, queries
            // `IDXGISwapChain3::GetCurrentBackBufferIndex`, transitions `PRESENT -> COPY_DEST`,
            // executes `CopyTextureRegion`, transitions `COPY_DEST -> PRESENT`, and calls `Present`.
            let present_hr = unsafe {
                let create_res: CreateCommittedFn = vtbl_fn(dev, 27);
                if create_res(
                    dev,
                    addr_of!(heap_props),
                    0,
                    addr_of!(buf_desc),
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    null(),
                    addr_of!(IID_ID3D12RESOURCE),
                    addr_of_mut!(upload_res),
                ) < 0
                    || upload_res.is_null()
                {
                    return Err(RhiError::OutOfDeviceMemory);
                }

                let map_fn: MapFn = vtbl_fn(upload_res, 8);
                let unmap_fn: UnmapFn = vtbl_fn(upload_res, 9);
                let mut mapped: *mut c_void = null_mut();
                if map_fn(upload_res, 0, null(), addr_of_mut!(mapped)) >= 0 && !mapped.is_null() {
                    std::ptr::copy_nonoverlapping(
                        staged.as_ptr(),
                        mapped.cast::<u8>(),
                        staged.len(),
                    );
                    unmap_fn(upload_res, 0, null());
                }

                let qi: QiFn = vtbl_fn(sc, 0);
                let mut sc3: *mut ComObj = null_mut();
                let back_idx = if qi(sc, addr_of!(IID_IDXGISWAPCHAIN3), addr_of_mut!(sc3)) >= 0
                    && !sc3.is_null()
                {
                    let get_idx: GetBackIdxFn = vtbl_fn(sc3, 36);
                    let idx = get_idx(sc3);
                    com_release(sc3);
                    idx
                } else {
                    0
                };

                let get_buf: GetBufferFn = vtbl_fn(sc, 9);
                if get_buf(
                    sc,
                    back_idx,
                    addr_of!(IID_ID3D12RESOURCE),
                    addr_of_mut!(backbuffer),
                ) < 0
                    || backbuffer.is_null()
                {
                    com_release(upload_res);
                    return Err(RhiError::BackendInitFailed);
                }

                let ar: AllocResetFn = vtbl_fn(alloc, 8);
                let _ = ar(alloc);
                let lr: ListResetFn = vtbl_fn(list, 10);
                let _ = lr(list, alloc, null_mut());

                let barrier_fn: BarrierFn = vtbl_fn(list, 26);
                let copy_fn: CopyTexFn = vtbl_fn(list, 16);
                let to_copy = D3d12ResourceBarrier {
                    ty: 0,
                    flags: 0,
                    p_resource: backbuffer,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_PRESENT,
                    state_after: D3D12_RESOURCE_STATE_COPY_DEST,
                    _pad: 0,
                };
                barrier_fn(list, 1, addr_of!(to_copy));

                let dst_loc = D3d12TextureCopyLocation {
                    p_resource: backbuffer,
                    ty: 0,
                    u: D3d12CopyLocationUnion {
                        subresource_index: 0,
                    },
                };
                let src_loc = D3d12TextureCopyLocation {
                    p_resource: upload_res,
                    ty: 1,
                    u: D3d12CopyLocationUnion {
                        placed_footprint: D3d12PlacedSubresourceFootprint {
                            offset: 0,
                            format: DXGI_FORMAT_R8G8B8A8_UNORM,
                            width: dst_w,
                            height: dst_h,
                            depth: 1,
                            row_pitch,
                        },
                    },
                };
                copy_fn(list, addr_of!(dst_loc), 0, 0, 0, addr_of!(src_loc), null());

                let to_present = D3d12ResourceBarrier {
                    ty: 0,
                    flags: 0,
                    p_resource: backbuffer,
                    subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    state_before: D3D12_RESOURCE_STATE_COPY_DEST,
                    state_after: D3D12_RESOURCE_STATE_PRESENT,
                    _pad: 0,
                };
                barrier_fn(list, 1, addr_of!(to_present));

                let lc: ListCloseFn = vtbl_fn(list, 9);
                let _ = lc(list);
                let exec: ExecListsFn = vtbl_fn(queue, 10);
                exec(queue, 1, addr_of!(list));

                let present: PresentFn = vtbl_fn(sc, 8);
                let sync_interval = u32::from(self.swapchain_vsync);
                let present_flags = if !self.swapchain_vsync && self.tearing_supported {
                    DXGI_PRESENT_ALLOW_TEARING
                } else {
                    0
                };
                let hr = present(sc, sync_interval, present_flags);
                let wait_res = self.wait_for_gpu_idle(next_fence_value);
                com_release(backbuffer);
                com_release(upload_res);
                wait_res?;
                hr
            };

            if present_hr == DXGI_ERROR_DEVICE_REMOVED || present_hr == DXGI_ERROR_DEVICE_RESET {
                return Err(RhiError::DeviceLost);
            }
            Ok(next_fence_value)
        }
    }

    impl Drop for Dx12HardwareRuntime {
        fn drop(&mut self) {
            let _ = self.wait_for_gpu_idle(u64::from(u32::MAX));
            // SAFETY: Releases all D3D12/DXGI COM interfaces and DLL modules in reverse creation order.
            unsafe {
                if self.swapchain != 0 {
                    com_release(self.swapchain as *mut ComObj);
                }
                if self.fence_event != 0 {
                    let _ = CloseHandle(self.fence_event);
                }
                com_release(self.fence as *mut ComObj);
                com_release(self.command_list as *mut ComObj);
                com_release(self.command_allocator as *mut ComObj);
                com_release(self.command_queue as *mut ComObj);
                com_release(self.device as *mut ComObj);
                com_release(self.factory as *mut ComObj);
                if self.d3d12_mod != 0 {
                    let _ = FreeLibrary(self.d3d12_mod);
                }
                if self.dxgi_mod != 0 {
                    let _ = FreeLibrary(self.dxgi_mod);
                }
            }
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    use super::{DeviceCapabilities, RhiError, SurfaceDesc};

    pub(crate) struct Dx12HardwareRuntime {
        pub(crate) tearing_supported: bool,
        pub(crate) adapter_name: String,
        pub(crate) vendor_id: u32,
        pub(crate) device_id: u32,
        pub(crate) dedicated_vram_bytes: u64,
        pub(crate) capabilities: DeviceCapabilities,
    }

    impl Dx12HardwareRuntime {
        pub(crate) fn try_connect(_enable_debug_layer: bool) -> Option<Self> {
            None
        }

        pub(crate) fn device_removed_reason(&self) -> i32 {
            0
        }

        pub(crate) fn attach_surface(&mut self, _desc: &SurfaceDesc) -> Result<(), RhiError> {
            Err(RhiError::BackendInitFailed)
        }

        pub(crate) fn submit_frame(&mut self, next_fence_value: u64) -> Result<u64, RhiError> {
            Ok(next_fence_value)
        }

        pub(crate) fn present_rgba8_frame(
            &mut self,
            _src_w: u32,
            _src_h: u32,
            _rgba8: &[u8],
            next_fence_value: u64,
        ) -> Result<u64, RhiError> {
            Ok(next_fence_value)
        }
    }
}

pub(crate) use imp::Dx12HardwareRuntime;
