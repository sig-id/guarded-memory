use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr;

use super::Access;
use super::native::{Arena, GuardedRegion, PageSpan, page_size};

type Bool = i32;
type Dword = u32;

const MEM_COMMIT: Dword = 0x0000_1000;
const MEM_RESERVE: Dword = 0x0000_2000;
const MEM_DECOMMIT: Dword = 0x0000_4000;
const MEM_RELEASE: Dword = 0x0000_8000;

const PAGE_NOACCESS: Dword = 0x01;
const PAGE_READONLY: Dword = 0x02;
const PAGE_READWRITE: Dword = 0x04;

const PROCESS_DEP_ENABLE: Dword = 0x0000_0001;
const SEM_NOGPFAULTERRORBOX: Dword = 0x0002;

#[repr(C)]
struct SystemInfo {
    processor_architecture_reserved: Dword,
    page_size: Dword,
    minimum_application_address: *mut c_void,
    maximum_application_address: *mut c_void,
    active_processor_mask: usize,
    number_of_processors: Dword,
    processor_type: Dword,
    allocation_granularity: Dword,
    processor_level: u16,
    processor_revision: u16,
}

#[allow(unsafe_code)]
#[link(name = "kernel32")]
unsafe extern "system" {
    #[cfg(test)]
    #[link_name = "GetCurrentProcess"]
    fn get_current_process() -> *mut c_void;
    #[cfg(test)]
    #[link_name = "SetProcessWorkingSetSize"]
    fn set_process_working_set_size(process: *mut c_void, minimum: usize, maximum: usize) -> Bool;
    #[link_name = "GetSystemInfo"]
    fn get_system_info(system_info: *mut SystemInfo);
    #[link_name = "SetErrorMode"]
    fn set_error_mode(mode: Dword) -> Dword;
    #[link_name = "SetProcessDEPPolicy"]
    fn set_process_dep_policy(flags: Dword) -> Bool;
    #[link_name = "VirtualAlloc"]
    fn virtual_alloc(address: *mut c_void, size: usize, allocation_type: Dword, protect: Dword) -> *mut c_void;
    #[link_name = "VirtualFree"]
    fn virtual_free(address: *mut c_void, size: usize, free_type: Dword) -> Bool;
    #[link_name = "VirtualLock"]
    fn virtual_lock(address: *mut c_void, size: usize) -> Bool;
    #[link_name = "VirtualProtect"]
    fn virtual_protect(address: *mut c_void, size: usize, new_protect: Dword, old_protect: *mut Dword) -> Bool;
    #[link_name = "VirtualUnlock"]
    fn virtual_unlock(address: *mut c_void, size: usize) -> Bool;
}

/// VirtualLock's budget comes from the process minimum working set. The pool
/// property can hold 120 pages plus cached chunks and the canary key at once.
#[cfg(test)]
#[allow(unsafe_code)]
pub(crate) fn prepare_pool_test_working_set() {
    const MIB: usize = 1024 * 1024;
    // SAFETY: the pseudo-handle is valid for this test process and needs no close.
    let ok = unsafe { set_process_working_set_size(get_current_process(), 2 * MIB, 32 * MIB) };
    assert_ne!(
        ok,
        0,
        "setting pool test working set failed: {}",
        std::io::Error::last_os_error()
    );
}

/// Backing name of a region.
#[cfg(any(test, feature = "tracing"))]
pub(super) const ANONYMOUS_BACKING: &str = "VirtualAlloc";

/// OS page size, as the system reports it.
pub(super) fn query_page_size() -> usize {
    #[allow(unsafe_code)]
    let info = unsafe {
        let mut info = MaybeUninit::<SystemInfo>::zeroed();
        get_system_info(info.as_mut_ptr());
        info.assume_init()
    };

    if info.page_size == 0 {
        std::process::abort();
    }
    info.page_size as usize
}

/// Map the payload span with `access`; `false` when the kernel refuses.
#[allow(unsafe_code)]
pub(super) fn set_access(span: &PageSpan, access: Access) -> bool {
    let protection = match access {
        Access::None => PAGE_NOACCESS,
        Access::Read => PAGE_READONLY,
        Access::ReadWrite => PAGE_READWRITE,
    };
    // SAFETY: `span` addresses a live reservation of `payload_span_len` bytes.
    unsafe {
        let mut old_protect = 0;
        virtual_protect(
            span.key_page.cast(),
            span.payload_span_len,
            protection,
            &mut old_protect,
        ) != 0
    }
}

/// Release the whole reservation at `base`. The payload pages between the
/// guards are unlocked first; an unlock of a page that is not locked or not
/// committed is refused and ignored, as the release frees the pages anyway.
#[allow(unsafe_code)]
pub(super) fn unmap(base: *mut u8, len: usize) -> std::io::Result<()> {
    // SAFETY: `base` is the start of a live reservation of `len` bytes; the
    // unlock addresses its payload pages, which lie strictly inside it.
    unsafe {
        let guards = 2 * page_size();
        if len > guards {
            let _ = virtual_unlock(base.add(page_size()).cast(), len - guards);
        }
        if virtual_free(base.cast(), 0, MEM_RELEASE) == 0 {
            return Err(std::io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Allocate a guarded region. The middle span holds secret material; the outer
/// two pages remain inaccessible guard pages.
#[allow(unsafe_code)]
pub(crate) fn alloc_guarded_region(payload_len: usize, _mode: crate::AllocationMode) -> std::io::Result<GuardedRegion> {
    allocate_with_lock(payload_len, |page, len| {
        // SAFETY: allocate_with_lock has committed the entire writable span.
        unsafe { virtual_lock(page.cast(), len) != 0 }
    })
}

#[allow(unsafe_code)]
fn allocate_with_lock(payload_len: usize, lock: impl FnOnce(*mut u8, usize) -> bool) -> std::io::Result<GuardedRegion> {
    let ps = page_size();
    let (payload_span_len, total) =
        super::guarded_region_layout(payload_len, ps).ok_or(std::io::ErrorKind::InvalidInput)?;

    let base = unsafe { virtual_alloc(ptr::null_mut(), total, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS) };
    if base.is_null() {
        return Err(std::io::Error::last_os_error());
    }

    let base = base.cast::<u8>();
    let key_page = unsafe { base.add(ps) };

    let mut old_protect = 0;
    let writable = unsafe { virtual_protect(key_page.cast(), payload_span_len, PAGE_READWRITE, &mut old_protect) };
    if writable == 0 {
        let error = std::io::Error::last_os_error();
        let _ = unmap(base, total);
        return Err(error);
    }

    if !lock(key_page, payload_span_len) {
        let error = std::io::Error::last_os_error();
        let _ = unmap(base, total);
        return Err(error);
    }

    Ok(GuardedRegion::anonymous(PageSpan {
        key_page,
        payload_span_len,
    }))
}

#[test]
fn lock_refusal_returns_no_mapping() {
    let mut called = false;
    let region = allocate_with_lock(32, |_, len| {
        called = true;
        assert_eq!(len, page_size());
        false
    });
    assert!(called && region.is_err());
    assert!(alloc_guarded_region(32, crate::AllocationMode::Fallible).is_ok());
}

/// Apply Windows process-global hardening available without weakening startup.
///
/// Windows has no required process-global controls in this backend: DEP is
/// applied best-effort (fixed process policy may already be stronger), and
/// fork/dump semantics do not map onto the Linux guarantees. Hardening of
/// secret memory itself is per-region (`VirtualLock` plus guard pages).
#[allow(unsafe_code)]
pub(crate) fn harden_process() -> Result<crate::ProcessHardening, crate::ProcessHardeningError> {
    let dep = unsafe { set_process_dep_policy(PROCESS_DEP_ENABLE) };
    if dep == 0 {
        #[cfg(any(test, feature = "tracing"))]
        tracing::debug!("SetProcessDEPPolicy failed or DEP was already fixed by process policy");
    }

    unsafe {
        let _ = set_error_mode(SEM_NOGPFAULTERRORBOX);
    }

    #[cfg(any(test, feature = "tracing"))]
    tracing::warn!(
        "Windows backend provides guarded locked memory but has no memfd_secret or per-page dump exclusion equivalent; fork inheritance is not applicable on Windows"
    );
    #[cfg(any(test, feature = "tracing"))]
    tracing::info!(dep_policy_ok = dep != 0, "process hardening applied");
    Ok(crate::ProcessHardening {
        ptracer_exception_cleared: false,
    })
}

/// Reserve address space for `pages` pool pages between two guard pages.
///
/// One reserved, never-committed guard page sits at each end. The pages
/// between them start reserved; [`Arena::commit`] commits and locks one,
/// [`Arena::release`] decommits it.
#[allow(unsafe_code)]
pub(crate) fn reserve_arena(pages: usize) -> Option<Arena> {
    let ps = page_size();
    let total_len = pages.checked_mul(ps)?.checked_add(ps.checked_mul(2)?)?;
    let base = unsafe { virtual_alloc(ptr::null_mut(), total_len, MEM_RESERVE, PAGE_NOACCESS) };
    if base.is_null() {
        return None;
    }
    let base = base.cast::<u8>();
    // SAFETY: `base` starts a live reservation of exactly this arena's length.
    Some(unsafe { Arena::from_base(base, pages) })
}

impl Arena {
    /// Commit the contiguous range read-write and lock it. The range is zero-filled.
    ///
    /// Returns `None` when the commit or the lock is refused; the page is
    /// decommitted again in that case.
    #[allow(unsafe_code)]
    pub(crate) fn commit(&self, page: usize, pages: usize) -> Option<ptr::NonNull<u8>> {
        let ptr = self.page_ptr(page, pages);
        let len = pages * page_size();
        unsafe {
            if virtual_alloc(ptr.cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null() {
                return None;
            }
            if virtual_lock(ptr.cast(), len) == 0 {
                if virtual_free(ptr.cast(), len, MEM_DECOMMIT) == 0 {
                    std::process::abort();
                }
                return None;
            }
        }
        ptr::NonNull::new(ptr)
    }

    /// Unlock and decommit the contiguous range. The pool wipes it before release.
    #[allow(unsafe_code)]
    pub(crate) fn release(&self, page: usize, pages: usize, _ptr: ptr::NonNull<u8>) {
        let ptr = self.page_ptr(page, pages);
        let len = pages * page_size();
        unsafe {
            let _ = virtual_unlock(ptr.cast(), len);
            if virtual_free(ptr.cast(), len, MEM_DECOMMIT) == 0 {
                std::process::abort();
            }
        }
    }
}
