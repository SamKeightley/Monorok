use std::ffi::c_void;
use std::ptr::{addr_of, addr_of_mut, null, null_mut};

use monorok_rhi::{RhiError, SurfaceDesc};

#[allow(clippy::wildcard_imports)]
use super::types::*;
use super::{SwapchainState, VulkanHardwareRuntime};

impl VulkanHardwareRuntime {
    pub(super) fn destroy_swapchain_state(&mut self) {
        if let Some(sc) = self.swapchain.take() {
            // SAFETY: Waits for GPU idle before tearing down swapchain synchronization & surface.
            unsafe {
                let _ = (self.dev_fns.device_wait_idle)(self.device);
                for sem in sc.render_done_semaphores {
                    (self.dev_fns.destroy_semaphore)(self.device, sem, null());
                }
                if sc.acquire_fence != 0 {
                    (self.dev_fns.destroy_fence)(self.device, sc.acquire_fence, null());
                }
                if sc.present_stage_mapped != 0 {
                    (self.dev_fns.unmap_memory)(self.device, sc.present_stage_mem);
                }
                if sc.present_stage_buf != 0 {
                    (self.dev_fns.destroy_buffer)(self.device, sc.present_stage_buf, null());
                }
                if sc.present_stage_mem != 0 {
                    (self.dev_fns.free_memory)(self.device, sc.present_stage_mem, null());
                }
                if let Some(destroy_sc) = self.dev_fns.destroy_swapchain_khr {
                    destroy_sc(self.device, sc.swapchain, null());
                }
                if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                    destroy_surf(self.instance, sc.surface, null());
                }
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn attach_surface(&mut self, desc: &SurfaceDesc) -> Result<(), RhiError> {
        self.destroy_swapchain_state();
        if desc.hwnd <= 1 || (cfg!(target_os = "linux") && desc.hinstance == 0) {
            return Err(RhiError::BackendInitFailed);
        }
        let (
            Some(get_support),
            Some(get_caps),
            Some(get_formats),
            Some(create_sc),
            Some(get_images),
        ) = (
            self.inst_fns.get_surface_support_khr,
            self.inst_fns.get_surface_capabilities_khr,
            self.inst_fns.get_surface_formats_khr,
            self.dev_fns.create_swapchain_khr,
            self.dev_fns.get_swapchain_images_khr,
        )
        else {
            return Err(RhiError::BackendInitFailed);
        };

        let mut surface: VkSurfaceKHR = 0;
        #[cfg(target_os = "windows")]
        {
            let Some(create_surf) = self.inst_fns.create_win32_surface_khr else {
                return Err(RhiError::BackendInitFailed);
            };
            let surf_ci = VkWin32SurfaceCreateInfoKHR {
                s_type: STYPE_WIN32_SURFACE_CREATE_INFO_KHR,
                p_next: null(),
                flags: 0,
                hinstance: desc.hinstance,
                hwnd: desc.hwnd,
            };
            // SAFETY: `desc.hwnd` and `desc.hinstance` identify a live Win32 window.
            if unsafe {
                create_surf(
                    self.instance,
                    addr_of!(surf_ci),
                    null(),
                    addr_of_mut!(surface),
                )
            } != VK_SUCCESS
                || surface == 0
            {
                return Err(RhiError::BackendInitFailed);
            }
        }
        #[cfg(target_os = "linux")]
        {
            let Some(create_surf) = self.inst_fns.create_xlib_surface_khr else {
                return Err(RhiError::BackendInitFailed);
            };
            let surf_ci = VkXlibSurfaceCreateInfoKHR {
                s_type: STYPE_XLIB_SURFACE_CREATE_INFO_KHR,
                p_next: null(),
                flags: 0,
                dpy: desc.hinstance,
                window: desc.hwnd,
            };
            // SAFETY: `desc.hinstance` (`Display*`) and `desc.hwnd` (`Window`) identify a live X11 window.
            if unsafe {
                create_surf(
                    self.instance,
                    addr_of!(surf_ci),
                    null(),
                    addr_of_mut!(surface),
                )
            } != VK_SUCCESS
                || surface == 0
            {
                return Err(RhiError::BackendInitFailed);
            }
        }

        let mut supported = 0u32;
        // SAFETY: Satisfies VUID-VkSwapchainCreateInfoKHR-surface-01270 by querying queue support.
        let _ = unsafe {
            get_support(
                self.physical_device,
                self.queue_family_index,
                surface,
                addr_of_mut!(supported),
            )
        };
        if supported == 0 {
            if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                // SAFETY: Destroys unsupported `surface`.
                unsafe {
                    destroy_surf(self.instance, surface, null());
                }
            }
            return Err(RhiError::BackendInitFailed);
        }

        let mut caps = VkSurfaceCapabilitiesKHR::default();
        // SAFETY: Queries surface capabilities.
        if unsafe { get_caps(self.physical_device, surface, addr_of_mut!(caps)) } != VK_SUCCESS {
            if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                // SAFETY: Cleans up `surface` on capability query error.
                unsafe {
                    destroy_surf(self.instance, surface, null());
                }
            }
            return Err(RhiError::BackendInitFailed);
        }

        let mut fmt_count = 0u32;
        // SAFETY: Queries supported surface format count.
        let _ = unsafe {
            get_formats(
                self.physical_device,
                surface,
                addr_of_mut!(fmt_count),
                null_mut(),
            )
        };
        let mut formats = vec![VkSurfaceFormatKHR::default(); fmt_count.max(1) as usize];
        if fmt_count > 0 {
            // SAFETY: Populates `formats`.
            let _ = unsafe {
                get_formats(
                    self.physical_device,
                    surface,
                    addr_of_mut!(fmt_count),
                    formats.as_mut_ptr(),
                )
            };
        }
        let chosen_fmt = formats[..fmt_count.max(1) as usize]
            .iter()
            .copied()
            .find(|f| f.format == 44 || f.format == VK_FORMAT_R8G8B8A8_UNORM)
            .unwrap_or(formats[0]);

        let extent = if caps.current_extent.width == u32::MAX {
            VkExtent2D {
                width: desc
                    .width
                    .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: desc
                    .height
                    .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        } else {
            caps.current_extent
        };
        // Guard minimized `0×0` swapchain extent (`VUID-VkSwapchainCreateInfoKHR-imageExtent-01689`).
        if extent.width == 0 || extent.height == 0 {
            if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                // SAFETY: Releases `surface` cleanly while window is minimized (`0×0`).
                unsafe {
                    destroy_surf(self.instance, surface, null());
                }
            }
            return Err(RhiError::InvalidDescriptorSlot);
        }
        let mut has_mailbox = false;
        let mut has_immediate = false;
        if let Some(get_modes) = self.inst_fns.get_surface_present_modes_khr {
            let mut mode_count = 0u32;
            // SAFETY: Queries supported swapchain presentation modes for `surface`.
            let _ = unsafe {
                get_modes(
                    self.physical_device,
                    surface,
                    addr_of_mut!(mode_count),
                    null_mut(),
                )
            };
            if mode_count > 0 {
                let mut modes = vec![VK_PRESENT_MODE_FIFO_KHR; mode_count as usize];
                // SAFETY: `modes` holds `mode_count` elements.
                let _ = unsafe {
                    get_modes(
                        self.physical_device,
                        surface,
                        addr_of_mut!(mode_count),
                        modes.as_mut_ptr(),
                    )
                };
                let valid = &modes[..mode_count as usize];
                has_mailbox = valid.contains(&VK_PRESENT_MODE_MAILBOX_KHR);
                has_immediate = valid.contains(&VK_PRESENT_MODE_IMMEDIATE_KHR);
            }
        }

        let chosen_present_mode = if desc.vsync {
            VK_PRESENT_MODE_FIFO_KHR
        } else if has_mailbox {
            VK_PRESENT_MODE_MAILBOX_KHR
        } else if has_immediate {
            VK_PRESENT_MODE_IMMEDIATE_KHR
        } else {
            VK_PRESENT_MODE_FIFO_KHR
        };
        let wanted_images = if chosen_present_mode == VK_PRESENT_MODE_MAILBOX_KHR {
            3
        } else {
            2
        };
        let mut min_images = caps.min_image_count.max(wanted_images);
        if caps.max_image_count > 0 && min_images > caps.max_image_count {
            min_images = caps.max_image_count;
        }

        let sc_ci = VkSwapchainCreateInfoKHR {
            s_type: STYPE_SWAPCHAIN_CREATE_INFO_KHR,
            p_next: null(),
            flags: 0,
            surface,
            min_image_count: min_images,
            image_format: chosen_fmt.format,
            image_color_space: chosen_fmt.color_space,
            image_extent: extent,
            image_array_layers: 1,
            image_usage: VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
            image_sharing_mode: 0,
            queue_family_index_count: 0,
            p_queue_family_indices: null(),
            pre_transform: caps.current_transform,
            composite_alpha: VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            present_mode: chosen_present_mode,
            clipped: 1,
            old_swapchain: 0,
        };

        let mut swapchain: VkSwapchainKHR = 0;
        // SAFETY: Creates `VkSwapchainKHR` for `surface`.
        if unsafe {
            create_sc(
                self.device,
                addr_of!(sc_ci),
                null(),
                addr_of_mut!(swapchain),
            )
        } != VK_SUCCESS
            || swapchain == 0
        {
            if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                // SAFETY: Cleans up `surface`.
                unsafe {
                    destroy_surf(self.instance, surface, null());
                }
            }
            return Err(RhiError::BackendInitFailed);
        }

        let mut img_count = 0u32;
        // SAFETY: Queries swapchain image count.
        let img_cnt_res =
            unsafe { get_images(self.device, swapchain, addr_of_mut!(img_count), null_mut()) };
        if img_cnt_res != VK_SUCCESS || img_count == 0 {
            if let Some(destroy_sc) = self.dev_fns.destroy_swapchain_khr {
                // SAFETY: Destroys swapchain on image query error.
                unsafe {
                    destroy_sc(self.device, swapchain, null());
                }
            }
            if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                // SAFETY: Destroys surface on image query error.
                unsafe {
                    destroy_surf(self.instance, surface, null());
                }
            }
            return Err(RhiError::BackendInitFailed);
        }
        let mut images = vec![0u64; img_count as usize];
        // SAFETY: Retrieves swapchain image handles.
        if unsafe {
            get_images(
                self.device,
                swapchain,
                addr_of_mut!(img_count),
                images.as_mut_ptr(),
            )
        } != VK_SUCCESS
        {
            if let Some(destroy_sc) = self.dev_fns.destroy_swapchain_khr {
                // SAFETY: Destroys swapchain on error.
                unsafe {
                    destroy_sc(self.device, swapchain, null());
                }
            }
            if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                // SAFETY: Destroys surface on error.
                unsafe {
                    destroy_surf(self.instance, surface, null());
                }
            }
            return Err(RhiError::BackendInitFailed);
        }

        let fence_ci = VkFenceCreateInfo {
            s_type: STYPE_FENCE_CREATE_INFO,
            p_next: null(),
            flags: 0,
        };
        let mut acquire_fence: VkFence = 0;
        // SAFETY: Creates fence used for `vkAcquireNextImageKHR`.
        if unsafe {
            (self.dev_fns.create_fence)(
                self.device,
                addr_of!(fence_ci),
                null(),
                addr_of_mut!(acquire_fence),
            )
        } != VK_SUCCESS
        {
            if let Some(destroy_sc) = self.dev_fns.destroy_swapchain_khr {
                // SAFETY: Destroys swapchain on fence creation failure.
                unsafe {
                    destroy_sc(self.device, swapchain, null());
                }
            }
            if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                // SAFETY: Destroys surface on fence creation failure.
                unsafe {
                    destroy_surf(self.instance, surface, null());
                }
            }
            return Err(RhiError::BackendInitFailed);
        }

        let bin_sem_ci = VkSemaphoreCreateInfo {
            s_type: STYPE_SEMAPHORE_CREATE_INFO,
            p_next: null(),
            flags: 0,
        };
        // Allocate `images.len().max(3) + 2` present semaphores so submission-paced cycling
        // never reuses a semaphore still referenced by an in-flight present engine operation.
        let sem_count = images.len().max(3) + 2;
        let mut render_done_semaphores = Vec::with_capacity(sem_count);
        for _ in 0..sem_count {
            let mut s: VkSemaphore = 0;
            // SAFETY: Creates binary semaphore for `vkQueuePresentKHR`.
            if unsafe {
                (self.dev_fns.create_semaphore)(
                    self.device,
                    addr_of!(bin_sem_ci),
                    null(),
                    addr_of_mut!(s),
                )
            } != VK_SUCCESS
                || s == 0
            {
                // SAFETY: Cleans up partially created semaphores, fence, swapchain, and surface.
                unsafe {
                    for prev_s in render_done_semaphores {
                        (self.dev_fns.destroy_semaphore)(self.device, prev_s, null());
                    }
                    (self.dev_fns.destroy_fence)(self.device, acquire_fence, null());
                    if let Some(destroy_sc) = self.dev_fns.destroy_swapchain_khr {
                        destroy_sc(self.device, swapchain, null());
                    }
                    if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                        destroy_surf(self.instance, surface, null());
                    }
                }
                return Err(RhiError::BackendInitFailed);
            }
            render_done_semaphores.push(s);
        }

        let stage_cap = (u64::from(extent.width) * u64::from(extent.height) * 4).max(64);
        let Ok((present_stage_buf, present_stage_mem, present_stage_mapped, _)) = self
            .create_persistent_mapped_buffer(
                stage_cap,
                crate::vk_rt::VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                None,
            )
        else {
            // SAFETY: Cleans up swapchain resources when staging allocation fails.
            unsafe {
                for s in render_done_semaphores {
                    (self.dev_fns.destroy_semaphore)(self.device, s, null());
                }
                (self.dev_fns.destroy_fence)(self.device, acquire_fence, null());
                if let Some(destroy_sc) = self.dev_fns.destroy_swapchain_khr {
                    destroy_sc(self.device, swapchain, null());
                }
                if let Some(destroy_surf) = self.inst_fns.destroy_surface_khr {
                    destroy_surf(self.instance, surface, null());
                }
            }
            return Err(RhiError::OutOfDeviceMemory);
        };

        self.swapchain = Some(SwapchainState {
            surface,
            swapchain,
            images,
            image_format: chosen_fmt.format,
            extent,
            acquire_fence,
            render_done_semaphores,
            present_sem_cursor: std::sync::atomic::AtomicUsize::new(0),
            needs_recreate: std::sync::atomic::AtomicBool::new(false),
            present_stage_buf,
            present_stage_mem,
            present_stage_mapped,
            present_stage_cap: stage_cap as usize,
        });
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn submit_frame(&mut self, requested_timeline: u64) -> Result<u64, RhiError> {
        let next_timeline_value = requested_timeline.max(self.last_signaled_timeline + 1);
        self.last_signaled_timeline = next_timeline_value;
        // SAFETY: Resets command pool and begins primary one-time command buffer.
        unsafe {
            let _ = (self.dev_fns.reset_command_pool)(self.device, self.command_pool, 0);
            let begin_info = VkCommandBufferBeginInfo {
                s_type: STYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: null(),
            };
            let _ = (self.dev_fns.begin_command_buffer)(self.command_buffer, addr_of!(begin_info));
        }

        let mut acquired_image_idx: Option<u32> = None;
        let mut present_sem: VkSemaphore = 0;

        if let (Some(sc), Some(acquire_fn)) =
            (self.swapchain.as_ref(), self.dev_fns.acquire_next_image_khr)
        {
            let mut img_idx = 0u32;
            // SAFETY: Acquires next swapchain image signaling `sc.acquire_fence`.
            let acq_res = unsafe {
                acquire_fn(
                    self.device,
                    sc.swapchain,
                    1_000_000_000,
                    0,
                    sc.acquire_fence,
                    addr_of_mut!(img_idx),
                )
            };
            if acq_res == VK_SUCCESS || acq_res == VK_SUBOPTIMAL_KHR {
                if acq_res == VK_SUBOPTIMAL_KHR {
                    sc.mark_out_of_date();
                }
                // SAFETY: Waits for and resets `sc.acquire_fence`.
                unsafe {
                    let _ = (self.dev_fns.wait_for_fences)(
                        self.device,
                        1,
                        addr_of!(sc.acquire_fence),
                        1,
                        1_000_000_000,
                    );
                    let _ = (self.dev_fns.reset_fences)(self.device, 1, addr_of!(sc.acquire_fence));
                }
                let img = sc.images[img_idx as usize];
                present_sem = sc.next_present_semaphore();
                acquired_image_idx = Some(img_idx);

                let range = VkImageSubresourceRange {
                    aspect_mask: VK_IMAGE_ASPECT_COLOR_BIT,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                };
                let to_clear = VkImageMemoryBarrier {
                    s_type: STYPE_IMAGE_MEMORY_BARRIER,
                    p_next: null(),
                    src_access_mask: 0,
                    dst_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    old_layout: VK_IMAGE_LAYOUT_UNDEFINED,
                    new_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    src_queue_family_index: u32::MAX,
                    dst_queue_family_index: u32::MAX,
                    image: img,
                    subresource_range: range,
                };
                let pulse = ((next_timeline_value % 120) as f32 / 120.0 * std::f32::consts::TAU)
                    .sin()
                    .mul_add(0.03, 0.08);
                let clear = VkClearColorValue {
                    float32: [0.05, pulse, 0.14, 1.0],
                };
                let to_present = VkImageMemoryBarrier {
                    s_type: STYPE_IMAGE_MEMORY_BARRIER,
                    p_next: null(),
                    src_access_mask: VK_ACCESS_TRANSFER_WRITE_BIT,
                    dst_access_mask: 0,
                    old_layout: VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    new_layout: VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                    src_queue_family_index: u32::MAX,
                    dst_queue_family_index: u32::MAX,
                    image: img,
                    subresource_range: range,
                };
                // SAFETY: Records layout transition, clear color, and present transition.
                unsafe {
                    (self.dev_fns.cmd_pipeline_barrier)(
                        self.command_buffer,
                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        0,
                        0,
                        null(),
                        0,
                        null(),
                        1,
                        addr_of!(to_clear),
                    );
                    (self.dev_fns.cmd_clear_color_image)(
                        self.command_buffer,
                        img,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        addr_of!(clear),
                        1,
                        addr_of!(range),
                    );
                    (self.dev_fns.cmd_pipeline_barrier)(
                        self.command_buffer,
                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                        0,
                        0,
                        null(),
                        0,
                        null(),
                        1,
                        addr_of!(to_present),
                    );
                }
            } else if acq_res == VK_ERROR_DEVICE_LOST {
                return Err(RhiError::DeviceLost);
            } else if acq_res == VK_ERROR_OUT_OF_DATE_KHR {
                sc.mark_out_of_date();
            }
        }

        // SAFETY: Ends command buffer recording.
        unsafe {
            let _ = (self.dev_fns.end_command_buffer)(self.command_buffer);
        }

        let signal_sems = [self.timeline_semaphore, present_sem];
        let signal_vals = [next_timeline_value, 0u64];
        let sig_count = if acquired_image_idx.is_some() {
            2u32
        } else {
            1u32
        };

        let timeline_submit = VkTimelineSemaphoreSubmitInfo {
            s_type: STYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            p_next: null(),
            wait_semaphore_value_count: 0,
            p_wait_semaphore_values: null(),
            signal_semaphore_value_count: sig_count,
            p_signal_semaphore_values: signal_vals.as_ptr(),
        };
        let submit_info = VkSubmitInfo {
            s_type: STYPE_SUBMIT_INFO,
            p_next: addr_of!(timeline_submit).cast::<c_void>(),
            wait_semaphore_count: 0,
            p_wait_semaphores: null(),
            p_wait_dst_stage_mask: null(),
            command_buffer_count: 1,
            p_command_buffers: addr_of!(self.command_buffer),
            signal_semaphore_count: sig_count,
            p_signal_semaphores: signal_sems.as_ptr(),
        };

        // SAFETY: Submits command buffer signaling hardware timeline semaphore.
        let sub_res =
            unsafe { (self.dev_fns.queue_submit)(self.queue, 1, addr_of!(submit_info), 0) };
        if sub_res == VK_ERROR_DEVICE_LOST {
            return Err(RhiError::DeviceLost);
        }
        if sub_res != VK_SUCCESS {
            return Err(RhiError::BackendInitFailed);
        }

        if let (Some(img_idx), Some(sc), Some(present_fn)) = (
            acquired_image_idx,
            self.swapchain.as_ref(),
            self.dev_fns.queue_present_khr,
        ) {
            let present_info = VkPresentInfoKHR {
                s_type: STYPE_PRESENT_INFO_KHR,
                p_next: null(),
                wait_semaphore_count: 1,
                p_wait_semaphores: addr_of!(present_sem),
                swapchain_count: 1,
                p_swapchains: addr_of!(sc.swapchain),
                p_image_indices: addr_of!(img_idx),
                p_results: null_mut(),
            };
            // SAFETY: Presents swapchain image waiting on binary `present_sem`, then synchronizes queue.
            unsafe {
                let pres_res = present_fn(self.queue, addr_of!(present_info));
                if pres_res == VK_ERROR_DEVICE_LOST {
                    return Err(RhiError::DeviceLost);
                }
                if pres_res == VK_ERROR_OUT_OF_DATE_KHR || pres_res == VK_SUBOPTIMAL_KHR {
                    sc.mark_out_of_date();
                }
                let _ = (self.dev_fns.queue_wait_idle)(self.queue);
            }
        }

        let wait_info = VkSemaphoreWaitInfo {
            s_type: STYPE_SEMAPHORE_WAIT_INFO,
            p_next: null(),
            flags: 0,
            semaphore_count: 1,
            p_semaphores: addr_of!(self.timeline_semaphore),
            p_values: addr_of!(next_timeline_value),
        };
        // SAFETY: Confirms timeline semaphore reached `next_timeline_value` on hardware.
        let wait_res = unsafe {
            (self.dev_fns.wait_semaphores)(self.device, addr_of!(wait_info), 1_000_000_000)
        };
        if wait_res == VK_ERROR_DEVICE_LOST {
            return Err(RhiError::DeviceLost);
        }
        Ok(next_timeline_value)
    }
}
