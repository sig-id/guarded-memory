//! Platform backends.
//!
//! Miri cannot execute native page syscalls; it runs the heap model in
//! [`miri`] instead. The native backends ([`linux`], [`macos`], [`windows`])
//! each provide the syscall surface listed under [`native`] and share the
//! region and arena scaffolding defined there, so that `GuardedRegion`,
//! `Arena`, the protection wrappers and `page_size` exist once for all of
//! them.

#[cfg(miri)]
mod miri;
#[cfg(miri)]
pub(super) use miri::{
    Arena, GuardedRegion, PageSpan, alloc_guarded_region, harden_process, lock_all_memory, page_size, protect_page,
    reserve_arena, unprotect_page_read, unprotect_page_write,
};

#[cfg(all(target_os = "linux", not(miri)))]
mod linux;
#[cfg(all(target_os = "linux", not(miri)))]
pub(super) use linux::{alloc_guarded_region, harden_process, lock_all_memory, reserve_arena};

#[cfg(all(target_os = "macos", not(miri)))]
mod macos;
#[cfg(all(target_os = "macos", not(miri), any(test, feature = "tracing")))]
pub(super) use macos::report_core_dump_exclusion;
#[cfg(all(target_os = "macos", not(miri)))]
pub(super) use macos::{alloc_guarded_region, harden_process, lock_all_memory, reserve_arena};

#[cfg(all(windows, not(miri)))]
mod windows;
#[cfg(all(test, windows, not(miri)))]
pub(crate) use windows::prepare_pool_test_working_set;
#[cfg(all(windows, not(miri)))]
pub(super) use windows::{alloc_guarded_region, harden_process, reserve_arena};

#[cfg(not(miri))]
pub(crate) use native::{
    Arena, GuardedRegion, PageSpan, page_size, protect_page, unprotect_page_read, unprotect_page_write,
};

/// Windows has no `mlockall` equivalent; process-wide locking is reported as
/// unsupported so callers fail closed instead of assuming pages are locked.
#[cfg(all(windows, not(miri)))]
pub(super) fn lock_all_memory() -> Result<(), crate::MemoryLockError> {
    Err(crate::MemoryLockError::new(
        "process-wide memory locking is not supported on this platform",
    ))
}

/// Page access a payload span is mapped with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Access {
    None,
    Read,
    ReadWrite,
}

/// Page-rounded payload span and total mapping length (guard page, span,
/// guard page) for a payload of `payload_len` bytes. Rust bounds allocations by isize::MAX.
pub(super) fn guarded_region_layout(payload_len: usize, page_size: usize) -> Option<(usize, usize)> {
    let payload_span_len = payload_len.max(1).div_ceil(page_size).checked_mul(page_size)?;
    let total_len = page_size.checked_mul(2)?.checked_add(payload_span_len)?;
    (total_len <= isize::MAX as usize).then_some((payload_span_len, total_len))
}

#[cfg(test)]
mod properties;

#[cfg(kani)]
mod kani_proofs {
    use super::guarded_region_layout;

    /// Every payload length and every power-of-two page size from 4 KiB to
    /// 1 GiB: the layout never panics, the span is the smallest whole number
    /// of pages holding the payload, and the guard pages fit around it.
    #[kani::proof]
    fn memguard_region_layout_total() {
        let payload_len: usize = kani::any();
        let page_shift: u32 = kani::any_where(|shift: &u32| (12..=30).contains(shift));
        let page_size = 1usize << page_shift;
        match guarded_region_layout(payload_len, page_size) {
            Some((span, total)) => {
                assert!(total <= isize::MAX as usize);
                assert!(span >= payload_len.max(1));
                assert_eq!(span % page_size, 0);
                assert!(span - payload_len.max(1) < page_size);
                assert_eq!(total, span + 2 * page_size);
            }
            None => assert!(payload_len as u128 + 3 * page_size as u128 > isize::MAX as u128),
        }
    }
}

#[cfg(not(any(miri, target_os = "linux", target_os = "macos", windows)))]
compile_error!(
    "guarded-memory currently supports Linux, macOS, and Windows. Other targets need a native \
     backend that can enforce guarded pages, page locking, access-state transitions, and \
     explicit process-hardening semantics."
);

/// Shared scaffolding over the per-platform syscall surface.
///
/// Each native backend provides:
///
/// * `page_size()`: the OS page size.
/// * `set_access(span, access)`: map a payload span with an [`Access`]; `false` when refused.
/// * `unmap(base, len)`: release a whole mapping, which also drops its page lock.
/// * `ANONYMOUS_BACKING`: the backing name of a region that is not secretmem.
///
/// and additionally `alloc_guarded_region`, `reserve_arena`, `commit` and
/// `release` for [`Arena`], `harden_process` and, where the platform has it,
/// `lock_all_memory`.
#[cfg(not(miri))]
mod native {
    #[cfg(target_os = "linux")]
    use super::linux as sys;
    #[cfg(target_os = "macos")]
    use super::macos as sys;
    #[cfg(windows)]
    use super::windows as sys;

    use std::sync::OnceLock;
    #[cfg(target_os = "linux")]
    use std::sync::atomic::Ordering::Relaxed;

    use super::Access;

    /// A page-aligned payload with exclusive protection over its entire length.
    /// Its enclosing mapping or arena slot owns the backing allocation.
    pub(crate) struct PageSpan {
        pub(super) key_page: *mut u8,
        pub(super) payload_span_len: usize,
    }

    // SAFETY: the owner serializes protection transitions and access to the bytes.
    #[allow(unsafe_code)]
    unsafe impl Send for PageSpan {}
    #[allow(unsafe_code)]
    unsafe impl Sync for PageSpan {}

    impl PageSpan {
        pub(crate) fn payload_ptr(&self) -> *mut u8 {
            self.key_page
        }

        pub(crate) fn canary_seed(&self) -> usize {
            self.key_page.addr()
        }
    }

    /// OS page size, cached at first use.
    pub(crate) fn page_size() -> usize {
        static PAGE_SIZE: OnceLock<usize> = OnceLock::new();

        *PAGE_SIZE.get_or_init(sys::query_page_size)
    }

    /// Emit a best-effort diagnostic without letting a panicking tracing
    /// subscriber unwind past the caller's mandatory allocation or cleanup work.
    #[cfg(any(test, feature = "tracing"))]
    pub(crate) fn safe_debug(event: impl FnOnce()) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(event));
    }

    /// Change a payload span's access. Aborts the process when the kernel
    /// refuses: the caller would otherwise expose key material with the wrong
    /// protection, or find it inaccessible.
    fn set_access(span: &PageSpan, access: Access) {
        if !sys::set_access(span, access) {
            std::process::abort();
        }
    }

    /// Set the payload span to no access.
    pub(crate) fn protect_page(span: &PageSpan) {
        set_access(span, Access::None);
    }

    /// Temporarily grant read access to the payload span.
    pub(crate) fn unprotect_page_read(span: &PageSpan) {
        set_access(span, Access::Read);
    }

    /// Temporarily grant read+write access to the payload span (for zeroize).
    pub(crate) fn unprotect_page_write(span: &PageSpan) {
        set_access(span, Access::ReadWrite);
    }

    /// Bookkeeping for an allocated guarded memory region: a payload span
    /// between two inaccessible guard pages, owned by the enclosing value.
    pub(crate) struct GuardedRegion {
        span: PageSpan,
        /// Whether the key page is backed by `memfd_secret`.
        #[cfg(target_os = "linux")]
        pub(super) secret: bool,
    }

    // SAFETY: GuardedRegion only carries stable addresses for one mapping that is exclusively owned by its enclosing
    // GuardedKey. Sharing or moving this metadata across threads does not dereference the pointers by itself, and
    // GuardedKey serializes every protection-state transition before any bytes are exposed.
    #[allow(unsafe_code)]
    unsafe impl Send for GuardedRegion {}
    #[allow(unsafe_code)]
    unsafe impl Sync for GuardedRegion {}

    impl std::ops::Deref for GuardedRegion {
        type Target = PageSpan;

        fn deref(&self) -> &Self::Target {
            &self.span
        }
    }

    impl GuardedRegion {
        /// Take ownership of an anonymous mapping (`mmap` or `VirtualAlloc`).
        pub(crate) fn anonymous(span: PageSpan) -> Self {
            Self {
                span,
                #[cfg(target_os = "linux")]
                secret: false,
            }
        }

        /// Take ownership of a `memfd_secret` mapping.
        #[cfg(target_os = "linux")]
        pub(crate) fn secretmem(span: PageSpan) -> Self {
            Self { span, secret: true }
        }

        /// Start of the whole mapping: the leading guard page.
        fn base(&self) -> *mut u8 {
            self.span.key_page.wrapping_sub(page_size())
        }

        /// Whole mapped length: both guard pages and the payload span.
        fn total_len(&self) -> usize {
            self.span.payload_span_len + 2 * page_size()
        }

        /// Human-readable backing used only for structured logs.
        #[cfg(any(test, feature = "tracing"))]
        pub(crate) fn backing_name(&self) -> &'static str {
            #[cfg(target_os = "linux")]
            if self.secret {
                return "memfd_secret";
            }
            sys::ANONYMOUS_BACKING
        }
    }

    /// RAII teardown: an owned region is always unmapped, even when construction
    /// or destruction unwinds (for example, through a panicking tracing
    /// subscriber). Unmapping returns the pages to the kernel, which scrubs them
    /// before reuse, and drops the page lock with the mapping, so there is no
    /// separate unlock.
    ///
    /// The mandatory unmap runs to completion first; a failure diagnostic is
    /// emitted only afterwards, so a panicking tracing subscriber cannot skip the
    /// unmap and leak a region that may still hold secret material.
    impl Drop for GuardedRegion {
        fn drop(&mut self) {
            match sys::unmap(self.base(), self.total_len()) {
                Err(_error) => {
                    #[cfg(any(test, feature = "tracing"))]
                    safe_debug(|| tracing::debug!("unmapping a guarded region failed during cleanup: {_error}"));
                }
                Ok(()) =>
                {
                    #[cfg(target_os = "linux")]
                    if self.secret {
                        crate::budget::SECRETMEM_BYTES.fetch_sub(self.span.payload_span_len, Relaxed);
                    }
                }
            }
        }
    }

    /// Address range reserved once for the transient pool.
    ///
    /// One inaccessible guard page sits at each end. The pages between them
    /// start inaccessible; the backend's [`Arena::commit`] makes a range
    /// usable and locked and [`Arena::release`] returns it. Which class a page
    /// serves is recorded outside the arena, in the pool.
    pub(crate) struct Arena {
        /// Start of the mapping (the leading guard page).
        base: *mut u8,
        /// First usable page.
        first_page: *mut u8,
        pages: usize,
    }

    // SAFETY: the arena carries addresses of one mapping it exclusively owns. The
    // pool serializes every commit and release behind its arena lock.
    #[allow(unsafe_code)]
    unsafe impl Send for Arena {}

    impl Arena {
        /// The reservation of `pages` usable pages whose mapping starts at `base`.
        ///
        /// # Safety
        ///
        /// `base` must be the start of a live mapping of `(pages + 2) * page_size()`
        /// bytes that nothing else uses.
        #[allow(unsafe_code)]
        pub(crate) unsafe fn from_base(base: *mut u8, pages: usize) -> Self {
            Self {
                base,
                // SAFETY: the caller guarantees `page_size()` bytes at `base`.
                first_page: unsafe { base.add(page_size()) },
                pages,
            }
        }

        pub(crate) fn pages(&self) -> usize {
            self.pages
        }

        /// Whole reserved length: the usable pages and both guards.
        fn total_len(&self) -> usize {
            (self.pages + 2) * page_size()
        }

        /// Address of the first byte of a run of `pages` pages starting at `page`.
        pub(super) fn page_ptr(&self, page: usize, pages: usize) -> *mut u8 {
            if pages == 0 || pages > self.pages.saturating_sub(page) {
                std::process::abort();
            }
            // SAFETY: `page < pages`, so the address lies inside the reservation.
            #[allow(unsafe_code)]
            unsafe {
                self.first_page.add(page * page_size())
            }
        }

        pub(crate) fn commit_span(&self, first: usize, pages: usize) -> Option<PageSpan> {
            let ptr = self.commit(first, pages)?;
            Some(PageSpan {
                key_page: ptr.as_ptr(),
                payload_span_len: pages * page_size(),
            })
        }

        pub(crate) fn release_span(&self, first: usize, pages: usize, span: PageSpan) {
            let ptr = std::ptr::NonNull::new(span.key_page).unwrap_or_else(|| std::process::abort());
            self.release(first, pages, ptr);
        }
    }

    impl Drop for Arena {
        fn drop(&mut self) {
            // SAFETY: the mapping is owned by this arena and no page of it is in use.
            #[allow(unsafe_code)]
            let _ = sys::unmap(self.base, self.total_len());
        }
    }
}
