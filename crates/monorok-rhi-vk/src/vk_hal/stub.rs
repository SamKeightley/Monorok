use super::{DeviceCapabilities, RhiError, SurfaceDesc};

#[allow(clippy::struct_excessive_bools)]
pub(crate) struct VulkanHardwareRuntime {
    pub(crate) adapter_name: String,
    pub(crate) vendor_id: u32,
    pub(crate) device_id: u32,
    pub(crate) driver_version: u32,
    pub(crate) timestamp_period_ns: f32,
    pub(crate) last_gpu_timestamp_ticks: u64,
    pub(crate) capabilities: DeviceCapabilities,
    pub(crate) validation_enabled: bool,
}

impl VulkanHardwareRuntime {
    pub(crate) fn try_connect(_enable_validation: bool) -> Option<Self> {
        None
    }

    pub(crate) fn attach_surface(&mut self, _desc: &SurfaceDesc) -> Result<(), RhiError> {
        Err(RhiError::BackendInitFailed)
    }

    pub(crate) fn submit_frame(&mut self, next_timeline_value: u64) -> Result<u64, RhiError> {
        Ok(next_timeline_value)
    }

    pub(crate) fn execute_spirv_cull_pass(
        &mut self,
        _spirv_bytes: &[u8],
        _entry_point: &str,
        _camera_bytes: &[u8],
        _meshlet_bounds_bytes: &[u8],
        _cluster_count: u32,
        _next_timeline_value: u64,
    ) -> Result<Vec<u32>, RhiError> {
        Err(RhiError::BackendInitFailed)
    }

    pub(crate) fn execute_hardware_ray_query_pass(
        &mut self,
        _spirv_bytes: &[u8],
        _entry_point: &str,
        _vertices_xyz: &[[f32; 3]],
        _indices: &[u32],
        _probe_bytes: &[u8],
        _probe_count: u32,
        _next_timeline_value: u64,
    ) -> Result<Vec<u32>, RhiError> {
        Err(RhiError::BackendInitFailed)
    }

    pub(crate) fn present_rgba8_frame(
        &mut self,
        _src_w: u32,
        _src_h: u32,
        _rgba8: &[u8],
        next_timeline_value: u64,
    ) -> Result<u64, RhiError> {
        Ok(next_timeline_value)
    }

    pub(crate) fn present_rgba8_letterboxed(
        &mut self,
        _src_w: u32,
        _src_h: u32,
        _rgba8: &[u8],
        _dst_rect: Option<[u32; 4]>,
        next_timeline_value: u64,
    ) -> Result<u64, RhiError> {
        Ok(next_timeline_value)
    }
}
