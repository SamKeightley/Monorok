//! Persistent DirectX 12 `DEFAULT`-heap `DXGI_FORMAT_BC7_UNORM` `Texture2DArray` ring
//! (`Dx12Bc7MaterialArray`, `AST-003`, `GPU-002`).

use std::ptr::{addr_of, addr_of_mut, null, null_mut};
use std::sync::{Arc, Mutex};

use monorok_rhi::RhiError;

use crate::dx12_hal::imp::{
    com_release, vtbl_fn, ComObj, D3d12CopyLocationUnion, D3d12HeapProperties,
    D3d12PlacedSubresourceFootprint, D3d12ResourceDesc, D3d12TextureCopyLocation,
    Dx12HardwareRuntime, DxgiSampleDesc, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_COPY_DEST,
    D3D12_RESOURCE_STATE_GENERIC_READ, IID_ID3D12RESOURCE,
};

use super::types::{
    make_transition_barrier, AllocResetFn, BarrierFn, CopyTexFn, CreateCommittedFn, ExecListsFn,
    ListCloseFn, ListResetFn, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DIMENSION_TEXTURE2D,
    D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    D3D12_TEXTURE_LAYOUT_UNKNOWN, DXGI_FORMAT_BC7_UNORM,
};

/// Persistent DirectX 12 `DEFAULT`-heap `DXGI_FORMAT_BC7_UNORM` `Texture2DArray` ring (`AST-003`, `GPU-002`).
pub struct Dx12Bc7MaterialArray {
    hw: Arc<Mutex<Dx12HardwareRuntime>>,
    tex_res: usize,
    tex_in_srv_state: bool,
    base_width: u32,
    base_height: u32,
    mip_levels: u32,
    max_layers: u32,
    uploaded_layers: u32,
    fence_seq: u64,
}

impl std::fmt::Debug for Dx12Bc7MaterialArray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dx12Bc7MaterialArray")
            .field("base_width", &self.base_width)
            .field("base_height", &self.base_height)
            .field("mip_levels", &self.mip_levels)
            .field("max_layers", &self.max_layers)
            .field("uploaded_layers", &self.uploaded_layers)
            .finish_non_exhaustive()
    }
}

impl Dx12Bc7MaterialArray {
    pub(crate) fn create(
        hw: Arc<Mutex<Dx12HardwareRuntime>>,
        base_width: u32,
        base_height: u32,
        mip_levels: u32,
        max_layers: u32,
        base_fence: u64,
    ) -> Result<Self, RhiError> {
        if base_width < 4 || base_height < 4 || mip_levels == 0 || max_layers == 0 {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let w4 = base_width.div_ceil(4) * 4;
        let h4 = base_height.div_ceil(4) * 4;
        let guard = hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let heap_props = D3d12HeapProperties {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            cpu_page_property: 0,
            memory_pool_preference: 0,
            creation_node_mask: 1,
            visible_node_mask: 1,
        };
        let tex_desc = D3d12ResourceDesc {
            dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            alignment: 0,
            width: u64::from(w4),
            height: h4,
            depth_or_array_size: max_layers.min(2048) as u16,
            mip_levels: mip_levels.min(14) as u16,
            format: DXGI_FORMAT_BC7_UNORM,
            sample_desc: DxgiSampleDesc {
                count: 1,
                quality: 0,
            },
            layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            flags: 0,
        };
        let dev = guard.device as *mut ComObj;
        let mut tex_res: *mut ComObj = null_mut();
        // SAFETY: Allocates persistent `DEFAULT`-heap `DXGI_FORMAT_BC7_UNORM` `Texture2DArray` in VRAM.
        unsafe {
            let create_res: CreateCommittedFn = vtbl_fn(dev, 27);
            if create_res(
                dev,
                addr_of!(heap_props),
                0,
                addr_of!(tex_desc),
                D3D12_RESOURCE_STATE_COMMON,
                null(),
                addr_of!(IID_ID3D12RESOURCE),
                addr_of_mut!(tex_res),
            ) < 0
                || tex_res.is_null()
            {
                return Err(RhiError::OutOfDeviceMemory);
            }
        }
        drop(guard);
        Ok(Self {
            hw,
            tex_res: tex_res as usize,
            tex_in_srv_state: false,
            base_width: w4,
            base_height: h4,
            mip_levels,
            max_layers,
            uploaded_layers: 0,
            fence_seq: base_fence + 50,
        })
    }

    #[must_use]
    pub const fn uploaded_layers(&self) -> u32 {
        self.uploaded_layers
    }

    #[must_use]
    pub const fn max_layers(&self) -> u32 {
        self.max_layers
    }

    /// Streams a `BC7_UNORM` mip chain into `layer_index` of this persistent `DEFAULT`-VRAM `Texture2DArray`.
    ///
    /// # Errors
    /// Returns [`RhiError`] if `layer_index` or mip block slices are invalid.
    #[allow(clippy::too_many_lines)]
    pub fn upload_layer_mips(
        &mut self,
        layer_index: u32,
        mips: &[(u32, u32, Vec<u8>)],
    ) -> Result<(), RhiError> {
        if layer_index >= self.max_layers || mips.len() as u32 != self.mip_levels {
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let mut stage_bytes = Vec::new();
        let mut footprints = Vec::with_capacity(mips.len());
        for (mip_idx, (mw, mh, bc7_blocks)) in mips.iter().enumerate() {
            let bw = (*mw).max(4).div_ceil(4);
            let bh = (*mh).max(4).div_ceil(4);
            let src_row_bytes = (bw * 16) as usize;
            if bc7_blocks.len() < src_row_bytes * (bh as usize) {
                return Err(RhiError::InvalidDescriptorSlot);
            }
            let aligned_off = (stage_bytes.len() + 511) & !511;
            stage_bytes.resize(aligned_off, 0);
            let row_pitch = ((bw * 16 + 255) & !255) as usize;
            for row in 0..(bh as usize) {
                let s0 = row * src_row_bytes;
                stage_bytes.extend_from_slice(&bc7_blocks[s0..s0 + src_row_bytes]);
                if row_pitch > src_row_bytes {
                    stage_bytes.resize(stage_bytes.len() + (row_pitch - src_row_bytes), 0);
                }
            }
            let subres = (mip_idx as u32) + layer_index * self.mip_levels;
            footprints.push((
                subres,
                D3d12PlacedSubresourceFootprint {
                    offset: aligned_off as u64,
                    format: DXGI_FORMAT_BC7_UNORM,
                    width: bw * 4,
                    height: bh * 4,
                    depth: 1,
                    row_pitch: row_pitch as u32,
                },
            ));
        }

        let guard = self.hw.lock().map_err(|_| RhiError::BackendInitFailed)?;
        let (stage_res, _) = guard.create_dxr_buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            stage_bytes.len().max(256) as u64,
            0,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            Some(&stage_bytes),
        )?;
        let alloc = guard.command_allocator as *mut ComObj;
        let list = guard.command_list as *mut ComObj;
        let queue = guard.command_queue as *mut ComObj;
        let tex = self.tex_res as *mut ComObj;
        let prev_state = if self.tex_in_srv_state {
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        } else {
            D3D12_RESOURCE_STATE_COMMON
        };

        // SAFETY: Copies 512B-aligned, 256B-pitched `BC7_UNORM` mip blocks into `tex_res` subresources.
        unsafe {
            let ar: AllocResetFn = vtbl_fn(alloc, 8);
            let _ = ar(alloc);
            let lr: ListResetFn = vtbl_fn(list, 10);
            let _ = lr(list, alloc, null_mut());
            let barrier_fn: BarrierFn = vtbl_fn(list, 26);
            let copy_tex: CopyTexFn = vtbl_fn(list, 16);

            let to_copy = make_transition_barrier(tex, prev_state, D3D12_RESOURCE_STATE_COPY_DEST);
            barrier_fn(list, 1, addr_of!(to_copy));

            for &(subres, fp) in &footprints {
                let dst_loc = D3d12TextureCopyLocation {
                    p_resource: tex,
                    ty: 0,
                    u: D3d12CopyLocationUnion {
                        subresource_index: subres,
                    },
                };
                let src_loc = D3d12TextureCopyLocation {
                    p_resource: stage_res,
                    ty: 1,
                    u: D3d12CopyLocationUnion {
                        placed_footprint: fp,
                    },
                };
                copy_tex(list, addr_of!(dst_loc), 0, 0, 0, addr_of!(src_loc), null());
            }

            let to_srv = make_transition_barrier(
                tex,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            barrier_fn(list, 1, addr_of!(to_srv));

            let lc: ListCloseFn = vtbl_fn(list, 9);
            let _ = lc(list);
            let exec: ExecListsFn = vtbl_fn(queue, 10);
            exec(queue, 1, addr_of!(list));
            self.fence_seq += 1;
            let _ = guard.wait_for_gpu_idle(self.fence_seq);
            com_release(stage_res);
        }
        self.tex_in_srv_state = true;
        self.uploaded_layers = self.uploaded_layers.max(layer_index + 1);
        Ok(())
    }
}

impl Drop for Dx12Bc7MaterialArray {
    fn drop(&mut self) {
        if let Ok(guard) = self.hw.lock() {
            self.fence_seq += 1;
            let _ = guard.wait_for_gpu_idle(self.fence_seq);
        }
        // SAFETY: Queue is idle; releases `DEFAULT`-heap `BC7_UNORM` `ID3D12Resource`.
        unsafe {
            com_release(self.tex_res as *mut ComObj);
        }
    }
}
