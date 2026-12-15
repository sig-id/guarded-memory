//! Miri-only backend: models the guarded region with exact-size heap
//! allocations so Miri checks the canary layout and the protection lifecycle.
//!
//! `PROT_NONE` is modeled by freeing the payload (bytes move to a shadow
//! copy) and re-allocating it on unprotect, so any access to a protected
//! region is a use-after-free that Miri reports. Writes during read-only
//! exposure are detected by comparing against a snapshot on the next
//! transition.
//!
//! The transient pool's arena is modeled with one exact-size heap allocation
//! per slab page or contiguous whole-page slot, so an access past an allocation
//! or to a released allocation is
//! an out-of-bounds access or a use-after-free that Miri reports.
//!
//! Not covered: `mmap`, `mlock`, `mprotect`, `madvise`, `memfd_secret`,
//! `VirtualAlloc` and the process-hardening calls, which Miri cannot execute.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::sync::Mutex;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

use super::Access;
use zeroize::Zeroize;

/// Matches the smallest production page size so alignment-sensitive code sees
/// the same base alignment as a real mapping.
const MODEL_PAGE_ALIGN: usize = 4096;

/// Bytes wiped as one slice on drop. `zeroize::Zeroizing<Vec<u8>>` wipes a
/// `Vec<u8>` element by element, with a compiler fence per byte, which Miri
/// evaluates at seconds per 8 KiB; the slice form is one volatile fill.
struct Wiped(Vec<u8>);

impl std::ops::Deref for Wiped {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for Wiped {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl Zeroize for Wiped {
    fn zeroize(&mut self) {
        self.0.as_mut_slice().zeroize();
    }
}

impl Drop for Wiped {
    fn drop(&mut self) {
        self.0.as_mut_slice().zeroize();
    }
}

struct ModelState {
    access: Access,
    /// Payload bytes while the region is protected (payload freed).
    shadow: Wiped,
    /// Payload bytes captured when read-only exposure began.
    read_snapshot: Option<Wiped>,
}

/// A modeled payload span: the unit of protection on the native backends.
///
/// Each allocation is exactly `payload_len` bytes, so the allocation boundary
/// acts as a byte-precise guard page.
pub(crate) struct PageSpan {
    layout: Layout,
    /// Live payload allocation, or null while protected.
    payload: AtomicPtr<u8>,
    /// Stable canary position: the payload address changes on every
    /// protection cycle, so the model numbers its regions instead.
    canary_seed: usize,
    state: Mutex<ModelState>,
}

// SAFETY: the payload pointer is only exchanged under `state`, and the same
// ownership contract as the native backends applies.
#[allow(unsafe_code)]
unsafe impl Send for PageSpan {}
#[allow(unsafe_code)]
unsafe impl Sync for PageSpan {}

impl PageSpan {
    /// Pointer to the live payload; null while the region is protected.
    pub(crate) fn payload_ptr(&self) -> *mut u8 {
        self.payload.load(Ordering::Acquire)
    }

    /// Position of the payload's leading canary; see [`crate::canary`].
    pub(crate) fn canary_seed(&self) -> usize {
        self.canary_seed
    }

    /// Current modeled protection, for Miri lifecycle tests.
    #[cfg(test)]
    pub(crate) fn access(&self) -> Access {
        self.lock().access
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ModelState> {
        crate::lock_or_abort(&self.state)
    }

    fn live_bytes(&self) -> &[u8] {
        // SAFETY: callers hold the state lock while the region is exposed, so
        // `payload` is a live allocation of `layout.size()` bytes.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts(self.payload_ptr(), self.layout.size())
        }
    }

    fn transition(&self, target: Access) {
        let mut state = self.lock();
        if state.access == target {
            return;
        }
        if state.access == Access::Read {
            let snapshot = state.read_snapshot.take();
            if snapshot.as_deref() != Some(self.live_bytes()) {
                std::process::abort();
            }
        }
        match target {
            Access::None => {
                let live = self.payload.swap(std::ptr::null_mut(), Ordering::AcqRel);
                // SAFETY: `live` is the current allocation of `layout`; it is
                // copied out and freed exactly once, here.
                #[allow(unsafe_code)]
                unsafe {
                    state
                        .shadow
                        .copy_from_slice(std::slice::from_raw_parts(live, self.layout.size()));
                    dealloc(live, self.layout);
                }
            }
            Access::Read | Access::ReadWrite => {
                if state.access == Access::None {
                    let fresh = allocate(self.layout);
                    // SAFETY: `fresh` is a new allocation of `layout.size()` bytes.
                    #[allow(unsafe_code)]
                    unsafe {
                        std::ptr::copy_nonoverlapping(state.shadow.as_ptr(), fresh, self.layout.size());
                    }
                    state.shadow.zeroize();
                    self.payload.store(fresh, Ordering::Release);
                }
                if target == Access::Read {
                    state.read_snapshot = Some(Wiped(self.live_bytes().to_vec()));
                }
            }
        }
        state.access = target;
    }
}

impl Drop for PageSpan {
    fn drop(&mut self) {
        let live = *self.payload.get_mut();
        if !live.is_null() {
            // SAFETY: a non-null `payload` is the live allocation of `layout`.
            #[allow(unsafe_code)]
            unsafe {
                dealloc(live, self.layout);
            }
        }
    }
}

pub(crate) fn page_size() -> usize {
    MODEL_PAGE_ALIGN
}

fn allocate(layout: Layout) -> *mut u8 {
    // SAFETY: `layout` has a non-zero size.
    #[allow(unsafe_code)]
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    ptr
}

/// An owned modeled region: one payload span of its own, as on the native
/// backends.
pub(crate) struct GuardedRegion {
    span: PageSpan,
}

impl std::ops::Deref for GuardedRegion {
    type Target = PageSpan;

    fn deref(&self) -> &Self::Target {
        &self.span
    }
}

impl GuardedRegion {
    #[cfg(any(test, feature = "tracing"))]
    pub(crate) fn backing_name(&self) -> &'static str {
        "miri-model"
    }
}

pub(crate) fn alloc_guarded_region(payload_len: usize, _mode: crate::AllocationMode) -> std::io::Result<GuardedRegion> {
    Ok(GuardedRegion {
        span: new_span(payload_len).ok_or(std::io::ErrorKind::InvalidInput)?,
    })
}

/// A fresh, exposed span of exactly `payload_len` bytes.
fn new_span(payload_len: usize) -> Option<PageSpan> {
    static NEXT_SEED: AtomicUsize = AtomicUsize::new(MODEL_PAGE_ALIGN);
    let layout = Layout::from_size_align(payload_len.max(1), MODEL_PAGE_ALIGN).ok()?;
    Some(PageSpan {
        layout,
        payload: AtomicPtr::new(allocate(layout)),
        canary_seed: NEXT_SEED.fetch_add(layout.size().next_multiple_of(MODEL_PAGE_ALIGN), Ordering::Relaxed),
        state: Mutex::new(ModelState {
            access: Access::ReadWrite,
            shadow: Wiped(vec![0; layout.size()]),
            read_snapshot: None,
        }),
    })
}

pub(crate) fn protect_page(span: &PageSpan) {
    span.transition(Access::None);
}

pub(crate) fn unprotect_page_read(span: &PageSpan) {
    span.transition(Access::Read);
}

pub(crate) fn unprotect_page_write(span: &PageSpan) {
    span.transition(Access::ReadWrite);
}

/// Modeled pool arena: a page count, with each committed page its own allocation.
pub(crate) struct Arena {
    pages: usize,
}

pub(crate) fn reserve_arena(pages: usize) -> Option<Arena> {
    Some(Arena { pages })
}

impl Arena {
    pub(crate) fn pages(&self) -> usize {
        self.pages
    }

    pub(crate) fn commit(&self, page: usize, pages: usize) -> Option<std::ptr::NonNull<u8>> {
        if page >= self.pages || pages != 1 {
            std::process::abort();
        }
        std::ptr::NonNull::new(allocate(Self::page_layout()))
    }

    pub(crate) fn release(&self, _page: usize, pages: usize, ptr: std::ptr::NonNull<u8>) {
        assert_eq!(pages, 1);
        // SAFETY: `ptr` came from `commit` and the pool releases a page once.
        #[allow(unsafe_code)]
        unsafe {
            dealloc(ptr.as_ptr(), Self::page_layout());
        }
    }

    /// The model allocates each span afresh: no slot is reused, and a released
    /// one is freed.
    pub(crate) fn commit_span(&self, first: usize, pages: usize) -> Option<PageSpan> {
        assert!(pages > 0 && pages <= self.pages.saturating_sub(first));
        new_span(pages * page_size())
    }

    pub(crate) fn release_span(&self, _first: usize, _pages: usize, span: PageSpan) {
        drop(span);
    }

    fn page_layout() -> Layout {
        Layout::from_size_align(MODEL_PAGE_ALIGN, MODEL_PAGE_ALIGN).unwrap_or_else(|_| std::process::abort())
    }
}

/// Process-wide locking cannot be modeled; fail closed like Windows does.
pub(crate) fn lock_all_memory() -> Result<(), crate::MemoryLockError> {
    Err(crate::MemoryLockError::new(
        "process-wide memory locking is not available under Miri",
    ))
}

/// Process hardening cannot be modeled; fail closed so no caller assumes it.
pub(crate) fn harden_process() -> Result<crate::ProcessHardening, crate::ProcessHardeningError> {
    Err(crate::ProcessHardeningError::new(
        crate::ProcessProtection::CoreDumpLimit,
        std::io::Error::from(std::io::ErrorKind::Unsupported),
    ))
}
