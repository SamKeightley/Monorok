//! Audited Win32 zero-copy memory-mapped files (`MemoryMappedFile`) and asynchronous
//! `FILE_FLAG_OVERLAPPED` reads (`OverlappedFileReader`) (`SPEC.md PLAT-006`, `JOB-003`).

use std::path::Path;

#[cfg(target_os = "windows")]
mod imp {
    use std::cell::UnsafeCell;
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::pin::Pin;
    use std::ptr::{addr_of_mut, null, null_mut};
    use std::slice;
    use std::sync::Arc;

    type Handle = isize;
    type Bool = i32;

    const INVALID_HANDLE_VALUE: Handle = -1;
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const FILE_FLAG_OVERLAPPED: u32 = 0x4000_0000;
    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;
    const ERROR_IO_PENDING: u32 = 997;
    const WAIT_OBJECT_0: u32 = 0;

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: Handle,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: Handle,
        ) -> Handle;
        fn GetFileSizeEx(h_file: Handle, lp_file_size: *mut i64) -> Bool;
        fn CreateFileMappingW(
            h_file: Handle,
            lp_file_mapping_attributes: *const c_void,
            fl_protect: u32,
            dw_maximum_size_high: u32,
            dw_maximum_size_low: u32,
            lp_name: *const u16,
        ) -> Handle;
        fn MapViewOfFile(
            h_file_mapping_object: Handle,
            dw_desired_access: u32,
            dw_file_offset_high: u32,
            dw_file_offset_low: u32,
            dw_number_of_bytes_to_map: usize,
        ) -> *const c_void;
        fn UnmapViewOfFile(lp_base_address: *const c_void) -> Bool;
        fn ReadFile(
            h_file: Handle,
            lp_buffer: *mut c_void,
            n_number_of_bytes_to_read: u32,
            lp_number_of_bytes_read: *mut u32,
            lp_overlapped: *mut Overlapped,
        ) -> Bool;
        fn GetOverlappedResult(
            h_file: Handle,
            lp_overlapped: *mut Overlapped,
            lp_number_of_bytes_transferred: *mut u32,
            b_wait: Bool,
        ) -> Bool;
        fn CancelIoEx(h_file: Handle, lp_overlapped: *mut Overlapped) -> Bool;
        fn CreateEventW(
            lp_event_attributes: *const c_void,
            b_manual_reset: Bool,
            b_initial_state: Bool,
            lp_name: *const u16,
        ) -> Handle;
        fn WaitForSingleObject(h_handle: Handle, dw_milliseconds: u32) -> u32;
        fn GetLastError() -> u32;
        fn CloseHandle(h_object: Handle) -> Bool;
    }

    fn to_wide_nul(path: &Path) -> Vec<u16> {
        let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
        wide.push(0);
        wide
    }

    pub struct MemoryMappedFile {
        file_handle: Handle,
        mapping_handle: Handle,
        view_ptr: *const u8,
        len: usize,
    }

    // SAFETY: Read-only OS virtual memory mapping (`PAGE_READONLY` / `FILE_MAP_READ`) is immutable
    // and safe to share across threads for the lifetime of `MemoryMappedFile`.
    unsafe impl Send for MemoryMappedFile {}
    // SAFETY: Concurrent read-only slice borrows of an immutable `MapViewOfFile` view cannot race.
    unsafe impl Sync for MemoryMappedFile {}

    impl std::fmt::Debug for MemoryMappedFile {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MemoryMappedFile")
                .field("len", &self.len)
                .finish_non_exhaustive()
        }
    }

    impl MemoryMappedFile {
        /// Maps `path` into read-only virtual address space with zero heap copies (`PLAT-006`).
        ///
        /// # Errors
        /// Returns an actionable error string if the file cannot be opened or mapped.
        pub fn open(path: &Path) -> Result<Self, String> {
            let wide = to_wide_nul(path);
            // SAFETY: `wide` is NUL-terminated UTF-16.
            let file_handle = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ,
                    null(),
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL,
                    0,
                )
            };
            if file_handle == INVALID_HANDLE_VALUE || file_handle == 0 {
                return Err(format!("CreateFileW failed for '{}'", path.display()));
            }

            let mut file_size = 0i64;
            // SAFETY: Queries 64-bit byte length of `file_handle`.
            if unsafe { GetFileSizeEx(file_handle, addr_of_mut!(file_size)) } == 0 || file_size < 0
            {
                // SAFETY: Closes `file_handle` on error.
                unsafe {
                    let _ = CloseHandle(file_handle);
                }
                return Err(format!("GetFileSizeEx failed for '{}'", path.display()));
            }
            let Ok(len) = usize::try_from(file_size) else {
                // SAFETY: Closes `file_handle` when file exceeds addressable virtual memory.
                unsafe {
                    let _ = CloseHandle(file_handle);
                }
                return Err(format!(
                    "file '{}' size ({file_size} bytes) exceeds usize::MAX",
                    path.display()
                ));
            };
            if len == 0 {
                return Ok(Self {
                    file_handle,
                    mapping_handle: 0,
                    view_ptr: null(),
                    len: 0,
                });
            }

            // SAFETY: Creates read-only file mapping object spanning the entire file.
            let mapping_handle =
                unsafe { CreateFileMappingW(file_handle, null(), PAGE_READONLY, 0, 0, null()) };
            if mapping_handle == 0 {
                // SAFETY: Closes `file_handle` when mapping fails.
                unsafe {
                    let _ = CloseHandle(file_handle);
                }
                return Err(format!(
                    "CreateFileMappingW failed for '{}'",
                    path.display()
                ));
            }

            // SAFETY: Maps read-only view of `mapping_handle` into process virtual memory.
            let view = unsafe { MapViewOfFile(mapping_handle, FILE_MAP_READ, 0, 0, len) };
            if view.is_null() {
                // SAFETY: Cleans up `mapping_handle` and `file_handle`.
                unsafe {
                    let _ = CloseHandle(mapping_handle);
                    let _ = CloseHandle(file_handle);
                }
                return Err(format!("MapViewOfFile failed for '{}'", path.display()));
            }

            Ok(Self {
                file_handle,
                mapping_handle,
                view_ptr: view.cast::<u8>(),
                len,
            })
        }

        #[must_use]
        pub const fn len(&self) -> usize {
            self.len
        }

        #[must_use]
        pub const fn is_empty(&self) -> bool {
            self.len == 0
        }

        #[must_use]
        pub fn as_bytes(&self) -> &[u8] {
            if self.len == 0 || self.view_ptr.is_null() {
                return &[];
            }
            // SAFETY: `view_ptr` points to `len` read-only mapped bytes valid until `Drop`.
            unsafe { slice::from_raw_parts(self.view_ptr, self.len) }
        }
    }

    impl Drop for MemoryMappedFile {
        fn drop(&mut self) {
            // SAFETY: Unmaps view and closes kernel handles in reverse creation order.
            unsafe {
                if !self.view_ptr.is_null() {
                    let _ = UnmapViewOfFile(self.view_ptr.cast::<c_void>());
                }
                if self.mapping_handle != 0 {
                    let _ = CloseHandle(self.mapping_handle);
                }
                if self.file_handle != 0 && self.file_handle != INVALID_HANDLE_VALUE {
                    let _ = CloseHandle(self.file_handle);
                }
            }
        }
    }

    #[derive(Debug)]
    struct OwnedFileHandle(Handle);

    impl Drop for OwnedFileHandle {
        fn drop(&mut self) {
            if self.0 != 0 && self.0 != INVALID_HANDLE_VALUE {
                // SAFETY: Final `Arc<OwnedFileHandle>` owner; every `PendingAsyncRead` waits for
                // overlapped I/O completion before dropping its clone, so closing is safe.
                unsafe {
                    let _ = CloseHandle(self.0);
                }
            }
        }
    }

    pub struct PendingAsyncRead {
        overlapped: Pin<Box<UnsafeCell<Overlapped>>>,
        event: Handle,
        requested_len: usize,
        buffer: Box<[u8]>,
        file_handle: Arc<OwnedFileHandle>,
        immediate_bytes: Option<u32>,
    }

    impl std::fmt::Debug for PendingAsyncRead {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("PendingAsyncRead")
                .field("requested_len", &self.requested_len)
                .finish_non_exhaustive()
        }
    }

    impl PendingAsyncRead {
        #[must_use]
        pub fn is_ready(&self) -> bool {
            if self.immediate_bytes.is_some() {
                return true;
            }
            // SAFETY: Zero-timeout poll on manual-reset `self.event`; never creates a Rust
            // reference to the in-flight `OVERLAPPED` struct.
            unsafe { WaitForSingleObject(self.event, 0) == WAIT_OBJECT_0 }
        }

        /// Waits for the overlapped read to complete and returns the transferred bytes (`PLAT-006`).
        ///
        /// # Errors
        /// Returns an actionable error string if `GetOverlappedResult` fails.
        pub fn wait(mut self) -> Result<Vec<u8>, String> {
            let transferred = if let Some(done) = self.immediate_bytes {
                done
            } else {
                let mut bytes = 0u32;
                let ov_ptr = self.overlapped.as_ref().get_ref().get();
                // SAFETY: `self.file_handle` keeps the Win32 file handle alive and
                // `self.overlapped` (`Pin<Box<UnsafeCell<_>>>`) and `self.buffer` remained
                // heap-pinned throughout IO with raw-pointer-only access (no aliasing `&mut`).
                let ok = unsafe {
                    GetOverlappedResult(self.file_handle.0, ov_ptr, addr_of_mut!(bytes), 1)
                };
                self.immediate_bytes = Some(bytes);
                if ok == 0 {
                    // SAFETY: Reads thread-local Win32 error immediately after failure.
                    let err = unsafe { GetLastError() };
                    return Err(format!(
                        "GetOverlappedResult failed during async file read (Win32 error {err})"
                    ));
                }
                bytes
            };
            let mut vec = std::mem::take(&mut self.buffer).into_vec();
            vec.truncate(transferred as usize);
            Ok(vec)
        }
    }

    impl Drop for PendingAsyncRead {
        fn drop(&mut self) {
            if self.immediate_bytes.is_none() && self.event != 0 {
                let ov_ptr = self.overlapped.as_ref().get_ref().get();
                let mut ignored = 0u32;
                // SAFETY: Requests cancellation of the pending overlapped I/O via `CancelIoEx`,
                // then blocks in `GetOverlappedResult(..., TRUE)` while `self.file_handle` keeps
                // the Win32 handle alive, guaranteeing the kernel has finished touching
                // `self.buffer` and `self.overlapped` before deallocation.
                unsafe {
                    let _ = CancelIoEx(self.file_handle.0, ov_ptr);
                    let _ =
                        GetOverlappedResult(self.file_handle.0, ov_ptr, addr_of_mut!(ignored), 1);
                }
                self.immediate_bytes = Some(ignored);
            }
            if self.event != 0 {
                // SAFETY: Closes manual-reset event handle once after overlapped I/O finishes.
                unsafe {
                    let _ = CloseHandle(self.event);
                }
                self.event = 0;
            }
        }
    }

    pub struct OverlappedFileReader {
        file_handle: Arc<OwnedFileHandle>,
    }

    // SAFETY: Win32 overlapped file handle supports thread-safe explicit-offset reads.
    unsafe impl Send for OverlappedFileReader {}
    // SAFETY: Explicit `OVERLAPPED` byte offsets avoid shared file-pointer races.
    unsafe impl Sync for OverlappedFileReader {}

    impl std::fmt::Debug for OverlappedFileReader {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("OverlappedFileReader")
                .field("file_handle", &self.file_handle.0)
                .finish()
        }
    }

    impl OverlappedFileReader {
        /// Opens `path` with `FILE_FLAG_OVERLAPPED` for non-blocking background streaming (`PLAT-006`).
        ///
        /// # Errors
        /// Returns an error string if `CreateFileW` fails.
        pub fn open(path: &Path) -> Result<Self, String> {
            let wide = to_wide_nul(path);
            // SAFETY: Opens read-only overlapped Win32 file handle.
            let handle = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ,
                    null(),
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED,
                    0,
                )
            };
            if handle == INVALID_HANDLE_VALUE || handle == 0 {
                return Err(format!(
                    "CreateFileW(FILE_FLAG_OVERLAPPED) failed for '{}'",
                    path.display()
                ));
            }
            Ok(Self {
                file_handle: Arc::new(OwnedFileHandle(handle)),
            })
        }

        /// Submits an asynchronous read of `byte_len` bytes starting at `offset` (`PLAT-006`).
        ///
        /// # Errors
        /// Returns an error string if the OS rejects the overlapped read request.
        pub fn read_at_async(
            &self,
            offset: u64,
            byte_len: usize,
        ) -> Result<PendingAsyncRead, String> {
            let to_read = u32::try_from(byte_len).map_err(|_| {
                format!("Overlapped read length {byte_len} exceeds Win32 u32::MAX limit")
            })?;
            // SAFETY: Creates manual-reset unsignaled event for `OVERLAPPED`.
            let event = unsafe { CreateEventW(null(), 1, 0, null()) };
            if event == 0 {
                return Err("CreateEventW failed for OverlappedFileReader".to_string());
            }
            let overlapped = Box::pin(UnsafeCell::new(Overlapped {
                internal: 0,
                internal_high: 0,
                offset: offset as u32,
                offset_high: (offset >> 32) as u32,
                h_event: event,
            }));
            let ov_ptr = overlapped.as_ref().get_ref().get();
            let mut buffer = vec![0u8; byte_len].into_boxed_slice();
            let mut sync_read = 0u32;

            // SAFETY: `buffer` and `overlapped` (`Pin<Box<UnsafeCell<_>>>`) have stable heap
            // addresses and `ov_ptr` is accessed strictly as a raw pointer without creating
            // conflicting `&mut` references while I/O is in flight.
            let ok = unsafe {
                ReadFile(
                    self.file_handle.0,
                    buffer.as_mut_ptr().cast::<c_void>(),
                    to_read,
                    null_mut(),
                    ov_ptr,
                )
            };
            if ok != 0 {
                // SAFETY: Completed synchronously; retrieve exact transferred byte count.
                let gor_ok = unsafe {
                    GetOverlappedResult(self.file_handle.0, ov_ptr, addr_of_mut!(sync_read), 1)
                };
                if gor_ok == 0 {
                    // SAFETY: Captures Win32 error and closes `event` on failure.
                    let err = unsafe {
                        let e = GetLastError();
                        let _ = CloseHandle(event);
                        e
                    };
                    return Err(format!(
                        "GetOverlappedResult failed after synchronous ReadFile (Win32 error {err})"
                    ));
                }
                return Ok(PendingAsyncRead {
                    overlapped,
                    event,
                    requested_len: byte_len,
                    buffer,
                    file_handle: Arc::clone(&self.file_handle),
                    immediate_bytes: Some(sync_read),
                });
            }

            // SAFETY: Inspects thread-local Win32 error code immediately after `ReadFile`.
            let err = unsafe { GetLastError() };
            if err != ERROR_IO_PENDING {
                // SAFETY: Closes `event` before returning error; IO did not start.
                unsafe {
                    let _ = CloseHandle(event);
                }
                return Err(format!("Overlapped ReadFile failed with Win32 error {err}"));
            }

            Ok(PendingAsyncRead {
                overlapped,
                event,
                requested_len: byte_len,
                buffer,
                file_handle: Arc::clone(&self.file_handle),
                immediate_bytes: None,
            })
        }
    }
}

#[cfg(not(target_os = "windows"))]
mod imp {
    use std::io::{Read, Seek, SeekFrom};
    use std::path::{Path, PathBuf};

    #[derive(Debug)]
    pub struct MemoryMappedFile {
        bytes: Vec<u8>,
    }

    impl MemoryMappedFile {
        pub fn open(path: &Path) -> Result<Self, String> {
            std::fs::read(path)
                .map(|bytes| Self { bytes })
                .map_err(|e| format!("failed to read '{}': {e}", path.display()))
        }

        #[must_use]
        pub fn len(&self) -> usize {
            self.bytes.len()
        }

        #[must_use]
        pub fn is_empty(&self) -> bool {
            self.bytes.is_empty()
        }

        #[must_use]
        pub fn as_bytes(&self) -> &[u8] {
            &self.bytes
        }
    }

    #[derive(Debug)]
    pub struct PendingAsyncRead {
        data: Vec<u8>,
    }

    impl PendingAsyncRead {
        #[must_use]
        pub const fn is_ready(&self) -> bool {
            true
        }

        pub fn wait(self) -> Result<Vec<u8>, String> {
            Ok(self.data)
        }
    }

    #[derive(Debug)]
    pub struct OverlappedFileReader {
        path: PathBuf,
    }

    impl OverlappedFileReader {
        pub fn open(path: &Path) -> Result<Self, String> {
            if !path.is_file() {
                return Err(format!("file '{}' does not exist", path.display()));
            }
            Ok(Self {
                path: path.to_path_buf(),
            })
        }

        pub fn read_at_async(
            &self,
            offset: u64,
            byte_len: usize,
        ) -> Result<PendingAsyncRead, String> {
            let mut f = std::fs::File::open(&self.path).map_err(|e| e.to_string())?;
            f.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
            let mut buf = vec![0u8; byte_len];
            let n = f.read(&mut buf).map_err(|e| e.to_string())?;
            buf.truncate(n);
            Ok(PendingAsyncRead { data: buf })
        }
    }
}

pub use imp::{MemoryMappedFile, OverlappedFileReader, PendingAsyncRead};

/// Convenience helper opening a `.mrk` or `.mrkpak` file directly via OS `mmap` (`PLAT-006`).
///
/// # Errors
/// Returns an actionable error string if mapping fails.
pub fn mmap_readonly_file(path: &Path) -> Result<MemoryMappedFile, String> {
    MemoryMappedFile::open(path)
}

#[cfg(test)]
mod tests {
    use super::OverlappedFileReader;

    #[test]
    fn overlapped_read_survives_reader_drop() {
        let pid = std::process::id();
        let tmp_path = std::env::temp_dir().join(format!("monorok_overlapped_drop_{pid}.bin"));
        let payload: Vec<u8> = (0..65_536u32).map(|i| (i * 31) as u8).collect();
        std::fs::write(&tmp_path, &payload).expect("write temp file");

        let reader = OverlappedFileReader::open(&tmp_path).expect("open overlapped reader");
        let offset = 1024usize;
        let len = 16_384usize;
        let pending = reader
            .read_at_async(offset as u64, len)
            .expect("start read");
        drop(reader);

        let bytes = pending.wait().expect("wait for overlapped read");
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(bytes.as_slice(), &payload[offset..offset + len]);
    }
}
