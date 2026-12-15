//! OS-level memory hardening for secret bytes, key material, and strings.
//!
//! For fixed-layout records, [`Guarded`] provides in-place access through
//! scoped borrows. [`GuardedBytes`] and [`GuardedKey`] implement [`ConstantTimeEq`]
//! and provide conditional selection into existing guarded storage.
//!
//! # Getting started
//!
//! Use [`GuardedKey::allocate`] or [`GuardedBytes::allocate`] to handle
//! [`AllocationError`] explicitly. Required constructors such as `zeroed`,
//! `new` and `from_slice` abort if allocation fails.
//!
//! ```
//! use guarded_memory::GuardedKey;
//! let mut key = GuardedKey::<32>::allocate()?;
//! key.with_key_bytes_mut(|bytes| getrandom::fill(bytes))?;
//! key.zeroize();
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Architecture
//!
//! [`GuardedBytes`] stores arbitrary secret bytes inside a dedicated memory
//! region with multiple layers of protection. [`GuardedKey`] is a const-generic
//! fixed-length key wrapper over that primitive, defaulting to 32 bytes for
//! existing symmetric-key callers while allowing post-quantum key sizes such as
//! ML-KEM secret keys. [`SecretString`] gives configuration and token strings
//! the same scoped guarded-memory treatment without depending on external
//! secrecy wrappers.
//!
//! | Layer | Mechanism | Protects against |
//! |-------|-----------|-----------------|
//! | Allocation | Native guarded virtual memory (`memfd_secret(2)`/`mmap(2)` on Linux, `mmap(2)` on macOS, `VirtualAlloc` on Windows) | secret material isolated in its own page span |
//! | Swap prevention | Native page locking (`mlock(2)` or `VirtualLock`) | secret material reaching persistent storage via swap |
//! | Core dump exclusion | Per-region `madvise(MADV_DONTDUMP)` on Linux; process-wide `RLIMIT_CORE = 0` on macOS, applied by the first guarded allocation or by `harden_process()`; no control on Windows | secrets leaking into crash dumps where the OS exposes controls |
//! | Fork exclusion | `madvise(MADV_DONTFORK)` on Linux, `minherit(VM_INHERIT_NONE)` on macOS | key pages surviving into forked children |
//! | Guard pages | Inaccessible pages flanking the secret page span | buffer overflow/underflow detection |
//! | Access control | Native page protection at rest, scoped read access | limits readable window to actual crypto/config operations |
//! | Corruption detection | Canaries before and after secret bytes, derived from a per-process key and their position | memory corruption detection |
//! | Zeroization | `zeroize` before native unmap/free | residual secret material after free |
//!
//! On Linux kernels without `memfd_secret(2)`, falls back to anonymous
//! `mmap(2)` with the same guard-page and `mprotect(2)` scheme; core dumps
//! stay possible for the rest of the process until [`harden_process`] lowers
//! `RLIMIT_CORE`. macOS uses the same anonymous `mmap(2)` scheme with
//! `minherit(VM_INHERIT_NONE)` replacing Linux's fork exclusion; it has no
//! `memfd_secret(2)` or per-region dump exclusion, so the first guarded
//! allocation sets `RLIMIT_CORE = 0` for the whole process, once and
//! irreversibly. The `tracing` feature reports this once. Windows uses
//! `VirtualAlloc`/`VirtualProtect`/`VirtualLock`; it provides guarded locked
//! memory but does not claim Linux's fork, `/proc`, dump or `memfd_secret`
//! invariants.
//!
//! # Transient values
//!
//! The `*_transient` constructors ([`GuardedBytes::try_zeroed_transient`],
//! [`GuardedKey::try_zeroed_transient`],
//! [`SecretString::try_from_borrowed_transient`]) are for secrets that live
//! for one request or operation: passwords, bearer tokens, minted entropy.
//! Values of at most 2032 bytes take a slot in one arena reserved at first
//! use, instead of each owning a mapping. Pages inside the arena are locked
//! when a size class needs them. The pool retains up to four empty pages per
//! size class and four idle payload pages across whole-page slots. Allocation
//! pressure releases idle pages before a retry.
//! From the table above they keep swap prevention, dump and fork exclusion,
//! canaries and zeroization. Guard pages flank the arena, not the value, and
//! the access-control layer does not apply: a slab slot stays readable and
//! writable while it lives. Larger values take one page-rounded slot with its
//! own two guard pages and scoped page protections. A dedicated mapping
//! serves requests for which no contiguous arena slot is available.
//!
//! # Resident keys
//!
//! A read of a dedicated value changes its page protection twice. A key read
//! on nearly every request is never at rest in practice, so it can opt out
//! with `into_resident` ([`GuardedKey::into_resident`],
//! [`GuardedBytes::into_resident`], [`SecretString::into_resident`]). A
//! resident value keeps its original storage. Residency changes the read
//! policy and never moves a pooled value to a dedicated mapping.
//!
//! | Storage | Between ordinary accesses | After `into_resident()` |
//! | --- | --- | --- |
//! | Dedicated, including fallback | Inaccessible | Read-only |
//! | Small shared slot | Read/write | Read/write |
//! | Whole-page arena slot | Inaccessible | Read-only |
//!
//! The `resident_read_latency` integration test measures scoped reads of one
//! 32-byte key (50,000 reads per thread). In an optimized Linux x86-64 build
//! on an Intel Core Ultra 7 265K, median per-reader latency was:
//!
//! | Concurrent readers | Mutex | Atomic counter |
//! |---:|---:|---:|
//! | 1 | 209 ns | 212 ns |
//! | 4 | 542 ns | 243 ns |
//! | 16 | 2,942 ns | 1,110 ns |
//!
//! The figures are the median of three trials, each averaging the per-thread
//! latency. Resident reads still check both canaries at entry and exit.
//!
//! # Fork and exec inheritance
//!
//! On Linux, callers must exclude fork-without-exec across the whole process
//! while any thread constructs a guarded region. The interval starts before
//! `memfd_secret` creates the descriptor and ends once it is closed **and**
//! `MADV_DONTFORK` has succeeded on the shared payload mapping. A child
//! that inherited the mapping before that advice retains it even after the
//! parent closes the descriptor and applies the advice. The region receives
//! its first secret bytes only after both protections are in place.
//!
//! A trusted immediate exec discards inherited mappings and atomically closes
//! the `O_CLOEXEC` descriptor. Run no application callbacks in the pre-exec
//! child. Callers that need fork-only workers should start them before any
//! provisioning or put guarded allocations in a separate service process.
//! [`harden_process`] configures dump and tracing protections independently
//! of this process-creation contract.
//!
//! # Miri coverage
//!
//! Under Miri the unit tests use a `cfg(miri)` heap backend
//! sized to the canary-framed payload. Protecting a region frees its payload,
//! so any access while protected is a use-after-free that Miri reports.
//! The native syscalls (`mmap`, `mlock`, `mprotect`, `madvise`,
//! `memfd_secret`, `VirtualAlloc`, process hardening) are not executed under
//! Miri and stay covered only by the native tests and the fuzz targets.
//!
//! # Contract tests
//!
//! The documented contracts carry property tests in `properties` modules
//! beside the code: every constructor round-trips arbitrary bytes and text
//! and wipes the source it took over, equality is text equality across
//! placements, the bounded guarded readers follow the doubling rule of their
//! region against a model shared with their fuzz target
//! (`guarded_read_model`), the pool's free list, whole-page slots and slot
//! reuse track models of their rules, the canary hash equals the `siphasher`
//! reference, and the region layout holds for every page size a host may
//! report. The `memguard_lifecycle`, `memguard_guarded_read` and
//! `memguard_secret_string` fuzz targets (`fuzz/`) run the same lifecycles,
//! the reader model and the secret-string contracts over arbitrary input.

#![cfg_attr(test, allow(clippy::expect_used, clippy::unwrap_used))]

use std::convert::Infallible;
use std::fmt;
#[cfg(any(test, feature = "tracing"))]
use std::num::NonZeroU64;
use std::ops::Deref;
use std::ops::DerefMut;
use std::process::abort;
use std::str::FromStr;
#[cfg(any(test, feature = "tracing"))]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicU32, Ordering};

#[cfg(any(test, feature = "serde"))]
use serde::Deserialize;
use zeroize::Zeroize;

mod budget;
mod compare;
mod typed;
#[cfg(any(test, feature = "metrics"))]
pub use budget::record_locked_memory_metrics;
pub use budget::{AllocationError, can_retain_guarded_key, guarded_cache_admission_limit};
pub use subtle::{Choice, ConstantTimeEq};
pub use typed::Guarded;

/// Upper bound on locked bytes inside the transient arena, including idle pages.
/// Dedicated fallback mappings must be budgeted separately.
pub fn transient_arena_locked_bytes() -> usize {
    pool::ARENA_PAGES * platform::page_size()
}
mod canary;
mod platform;
mod pool;

/// The bounded guarded readers' contract, shared by the property tests and the
/// `memguard_guarded_read` fuzz harness. Never part of a release build.
#[cfg(any(test, feature = "fuzzing"))]
#[doc(hidden)]
pub mod guarded_read_model;

#[cfg(test)]
mod properties;

#[cfg(all(target_os = "linux", not(miri), any(test, feature = "fuzzing")))]
#[doc(hidden)]
pub mod fuzzing {
    use std::cell::Cell;

    thread_local! {
        static FORCE_MMAP_FALLBACK: Cell<bool> = const { Cell::new(false) };
    }

    /// Execute `f` with Linux `memfd_secret` disabled for this thread, forcing
    /// the guarded allocator through its anonymous `mmap` fallback.
    pub fn with_mmap_fallback<R>(f: impl FnOnce() -> R) -> R {
        struct ResetFallback(bool);

        impl Drop for ResetFallback {
            fn drop(&mut self) {
                FORCE_MMAP_FALLBACK.with(|forced| forced.set(self.0));
            }
        }

        let previous = FORCE_MMAP_FALLBACK.with(|forced| forced.replace(true));
        let _reset = ResetFallback(previous);
        f()
    }

    pub(crate) fn force_mmap_fallback() -> bool {
        FORCE_MMAP_FALLBACK.with(Cell::get)
    }
}

/// Default cryptographic key size in bytes.
pub const DEFAULT_KEY_LEN: usize = 32;

const REDACTED: &str = "[REDACTED]";

use budget::Region as GuardedRegion;
use canary::CANARY_LEN;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AllocationMode {
    Required,
    Fallible,
}

/// Where a guarded value lives.
#[derive(Clone, Copy)]
enum Placement {
    /// A mapping of its own, inaccessible at rest.
    Dedicated(AllocationMode),
    /// A slot in the locked slab arena when the value fits one, otherwise a
    /// fallibly allocated dedicated region.
    Transient,
}

/// Backing memory of one guarded value.
enum Storage {
    Dedicated(GuardedRegion),
    /// Readable and writable for its whole life; see [`pool`].
    Pooled(pool::Slot),
    /// Contiguous arena pages with exclusive protection and guard pages.
    PageSlot(pool::PageSlot),
}

impl Storage {
    /// Storage for a secret of `len` bytes, canaries included.
    fn allocate(len: usize, placement: Placement) -> Result<Self, AllocationError> {
        let framed = canary::framed_len(len).ok_or(AllocationError::InvalidLayout)?;
        platform::guarded_region_layout(framed, platform::page_size()).ok_or(AllocationError::InvalidLayout)?;
        // Reject invalid sizes before charging the process-wide key on first use.
        canary::ensure_key(match placement {
            Placement::Dedicated(mode) => mode,
            Placement::Transient => AllocationMode::Fallible,
        })?;
        let dedicated = |mode, kind| {
            pool::with_reclaim(|| GuardedRegion::allocate(framed, mode, kind))
                .map(Self::Dedicated)
                .inspect_err(|_| budget::failed(kind))
        };
        match placement {
            Placement::Transient => {
                let pooled = pool::with_reclaim(|| {
                    if len <= pool::MAX_SLAB_LEN {
                        pool::allocate(len).map(Self::Pooled)
                    } else {
                        pool::allocate_page_slot(len).map(Self::PageSlot)
                    }
                    .ok_or(())
                });
                pooled.or_else(|()| {
                    budget::failed(budget::ChargeKind::Pool);
                    #[cfg(any(test, feature = "metrics"))]
                    metrics::counter!("guarded_memory_transient_fallbacks_total").increment(1);
                    dedicated(AllocationMode::Fallible, budget::ChargeKind::Fallback)
                })
            }
            Placement::Dedicated(mode) => dedicated(mode, budget::ChargeKind::Dedicated),
        }
    }

    /// Pointer to the first secret byte. Dereference it only while the
    /// storage is exposed: a protected dedicated region is inaccessible.
    fn secret_ptr(&self) -> *mut u8 {
        match self {
            Self::Dedicated(region) => region.payload_ptr().wrapping_add(CANARY_LEN),
            Self::Pooled(slot) => slot.secret_ptr(),
            Self::PageSlot(slot) => slot.payload_ptr().wrapping_add(CANARY_LEN),
        }
    }

    /// Expected canaries and the frame capacity for a secret of `len` bytes.
    fn frame(&self, len: usize) -> (canary::Canary, canary::Canary, usize) {
        let (seed, capacity) = match self {
            Self::Dedicated(region) => (region.canary_seed(), len),
            Self::Pooled(slot) => (slot.canary_seed(), slot.capacity()),
            Self::PageSlot(slot) => (slot.canary_seed(), len),
        };
        let (before, after) = canary::pair(seed, capacity);
        (before, after, capacity)
    }

    /// Write the canaries of a freshly allocated, writable frame. A pool slot
    /// already has them: its chunk wrote them when the page came into use.
    fn seal(&self, len: usize) {
        if self.protected_span().is_some() {
            let (before, after, capacity) = self.frame(len);
            // SAFETY: a new region is writable and holds the whole frame.
            #[allow(unsafe_code)]
            unsafe {
                canary::write(self.secret_ptr(), capacity, &before, &after);
            }
        }
    }

    /// Whether the canaries (and a slot's zero padding) around a secret of
    /// `len` bytes are intact.
    ///
    /// # Safety
    ///
    /// The storage must be exposed for reading and hold a secret of `len` bytes.
    #[allow(unsafe_code)]
    unsafe fn intact(&self, len: usize) -> bool {
        let (before, after, capacity) = self.frame(len);
        // SAFETY: the caller guarantees the frame is readable.
        unsafe { canary::intact(self.secret_ptr(), len, capacity, &before, &after) }
    }

    /// Wipe the secret before teardown diagnostics. Return a whole-page slot
    /// immediately after wiping its span. The slab slot's destructor wipes
    /// its full capacity and keeps its shared canaries.
    ///
    /// # Safety
    ///
    /// The storage must be exposed for writing and hold a secret of `len` bytes.
    #[allow(unsafe_code)]
    unsafe fn wipe(&mut self, len: usize) {
        // SAFETY: the caller guarantees the frame is writable.
        unsafe {
            match self {
                Self::Dedicated(region) => {
                    let framed = canary::framed_len(len).unwrap_or_else(|| abort());
                    std::slice::from_raw_parts_mut(region.payload_ptr(), framed).zeroize();
                }
                Self::Pooled(_) => {}
                Self::PageSlot(slot) => slot.release_writable(),
            }
        }
    }

    fn protected_span(&self) -> Option<&platform::PageSpan> {
        match self {
            Self::Dedicated(region) => Some(region),
            Self::PageSlot(slot) => Some(slot),
            Self::Pooled(_) => None,
        }
    }

    fn protect(&self) {
        if let Some(region) = self.protected_span() {
            platform::protect_page(region);
        }
    }

    fn unprotect_read(&self) {
        if let Some(region) = self.protected_span() {
            platform::unprotect_page_read(region);
        }
    }

    fn unprotect_write(&self) {
        if let Some(region) = self.protected_span() {
            platform::unprotect_page_write(region);
        }
    }

    /// Current modeled protection, for Miri lifecycle tests.
    #[cfg(all(miri, test))]
    fn access(&self) -> platform::Access {
        match self {
            Self::Dedicated(region) => region.access(),
            Self::PageSlot(slot) => slot.access(),
            Self::Pooled(_) => platform::Access::ReadWrite,
        }
    }
}

/// Which required process-global protection could not be established.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessProtection {
    /// `setrlimit(RLIMIT_CORE, 0)` – core dumps must be impossible.
    CoreDumpLimit,
    /// `prctl(PR_SET_DUMPABLE, 0)` on Linux / `ptrace(PT_DENY_ATTACH)` on
    /// macOS – process inspection and debugger attachment must be denied.
    Dumpability,
}

/// A required process-global protection could not be established.
///
/// Dedicated service entry points must treat this as fatal **before any
/// secret material is loaded**: continuing would silently run a key-holding
/// process with core dumps or debugger attachment still permitted.
#[derive(Debug)]
pub struct ProcessHardeningError {
    /// The required protection that failed.
    pub protection: ProcessProtection,
    /// Underlying OS error.
    pub source: std::io::Error,
}

#[cfg(any(test, unix, miri))]
impl ProcessHardeningError {
    fn new(protection: ProcessProtection, source: std::io::Error) -> Self {
        Self { protection, source }
    }
}

impl fmt::Display for ProcessHardeningError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.protection {
            ProcessProtection::CoreDumpLimit => write!(
                f,
                "disabling core dumps (setrlimit RLIMIT_CORE=0) failed: {}",
                self.source
            ),
            ProcessProtection::Dumpability => write!(f, "clearing process dumpability failed: {}", self.source),
        }
    }
}

impl std::error::Error for ProcessHardeningError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// Optional platform controls that were applied alongside the required ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcessHardening {
    /// True if Linux accepted the request to clear any Yama ptracer exception.
    /// This does not indicate which system-wide ptrace policy is in effect.
    /// Other platforms report false.
    pub ptracer_exception_cleared: bool,
}

/// Apply process-global hardening available on the current platform.
/// Call once early in `main`, before loading key material.
///
/// Fail-closed: required protections (core-dump elimination, dumpability /
/// attach denial) returning an error must stop the service before secrets
/// are loaded. Genuinely optional controls (e.g. Yama `PR_SET_PTRACER` on
/// kernels that lack it) never fail; their presence is reported through the
/// returned [`ProcessHardening`] outcome.
///
/// Diagnostics (success/failure of each hardening step) are emitted via
/// `tracing` macros. Initialize a tracing subscriber **before** calling this
/// function if hardening diagnostics are desired; otherwise the events are
/// silently discarded.
///
/// Linux excludes each guarded region from dumps itself and lowers
/// `RLIMIT_CORE` only here, clears dumpability, and requests removal of any
/// Yama ptracer exception. Changes to effective or filesystem user/group IDs
/// can reset dumpability. Apply hardening after credential changes and before
/// handling secrets.
/// macOS has no per-region exclusion, so its first guarded allocation has
/// already set `RLIMIT_CORE = 0` process-wide (irreversibly, with one info
/// event); calling this first makes that an explicit startup decision, and it
/// also denies debugger attachment (`ptrace(PT_DENY_ATTACH)`); signed
/// Hardened Runtime builds carry the stronger attach protection. Windows sets
/// no core limit: it has no equivalent control, and applies DEP and error-mode
/// hardening instead. Other supported platforms apply their native process
/// controls and log any hardening gap that cannot be closed by the OS.
pub fn harden_process() -> Result<ProcessHardening, ProcessHardeningError> {
    platform::harden_process()
}

/// Process-wide memory locking could not be established.
#[derive(Debug)]
pub struct MemoryLockError {
    /// Underlying OS error (or an unsupported-platform report).
    pub source: Box<dyn std::error::Error + Send + Sync>,
}

impl MemoryLockError {
    fn new(source: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> Self {
        Self { source: source.into() }
    }
}

impl fmt::Display for MemoryLockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "locking all process memory failed: {}", self.source)
    }
}

impl std::error::Error for MemoryLockError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.source.as_ref())
    }
}

/// Lock all current and future process memory into RAM (`mlockall`).
///
/// This is the process-wide no-swap policy for dedicated secret-holding
/// services: it covers ordinary heap/stack crypto buffers that per-region
/// guarded allocations do not reach (for example library-internal working
/// buffers and IPC plaintext). Call once at daemon startup, before loading
/// key material, and **fail closed** on error: raising `LimitMEMLOCK` or
/// granting `CAP_IPC_LOCK` alone locks nothing until this (or an equivalent
/// `mlock`) is actually invoked.
///
/// Future allocations are locked too (`MCL_FUTURE`); size the service's
/// memory budget (Argon2 working sets, caches) for a locked footprint.
///
/// Unsupported on platforms without `mlockall` (Windows); those deployments
/// must rely on per-region locking plus swap-disabled hosts.
pub fn lock_all_memory() -> Result<(), MemoryLockError> {
    platform::lock_all_memory()
}

/// Monotonic counter for correlating guarded allocation/deallocation in
/// structured logs. Does not expose secret material, addresses, or canary values.
#[cfg(any(test, feature = "tracing"))]
static GUARDED_BYTES_COUNTER: AtomicU64 = AtomicU64::new(1);

/// The read counter is unavailable during a page transition or a zeroization.
const READ_TRANSITION: u32 = u32::MAX;

/// Lock a mutex whose bookkeeping could no longer be trusted once poisoned:
/// every guard in this crate aborts the process instead of propagating a panic.
pub(crate) fn lock_or_abort<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|_| abort())
}

/// Arbitrary secret bytes in hardened native memory.
///
/// Dedicated regions are inaccessible at rest by default. Read access is explicit and
/// scoped through [`GuardedBytes::read`] or [`GuardedBytes::with_bytes`].
pub struct GuardedBytes {
    region: Storage,
    /// Public length. Readers hide the unused tail, including the EOF byte.
    len: usize,
    /// Original payload length used for frame checks and teardown.
    allocation_len: usize,
    /// Outstanding read guards, plus one permanent read while resident.
    active_reads: AtomicU32,
    /// Kept readable between reads; see [`Self::into_resident`].
    resident: bool,
    #[cfg(any(test, feature = "tracing"))]
    instance_id: Option<NonZeroU64>,
}

impl fmt::Debug for GuardedBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GuardedBytes([REDACTED])")
    }
}

impl GuardedBytes {
    /// Locked payload bytes for this byte length, including canaries and page rounding.
    pub fn locked_bytes_for_len(len: usize) -> Option<usize> {
        let (locked, _) = platform::guarded_region_layout(canary::framed_len(len)?, platform::page_size())?;
        Some(locked)
    }

    /// Copy secret bytes into a hardened region and zeroize the caller-owned
    /// source slice in place before returning.
    ///
    /// The source is zeroized through an RAII guard, so the wipe also happens
    /// if construction unwinds (for example, because a tracing subscriber
    /// panicked during the allocation diagnostics).
    ///
    /// Aborts if allocation fails.
    pub fn new(bytes: &mut [u8]) -> Self {
        /// Borrowed counterpart of `zeroize::Zeroizing`, which owns its value:
        /// `zeroize` has no `Zeroize` impl for `&mut [u8]`, so a borrowed wipe
        /// needs its own guard.
        struct WipeOnDrop<'a>(&'a mut [u8]);

        impl Drop for WipeOnDrop<'_> {
            fn drop(&mut self) {
                self.0.zeroize();
            }
        }

        // The guard always wipes the caller's source: on the success path
        // after the guarded copy exists, and during any unwind out of
        // `from_slice`.
        let wipe = WipeOnDrop(bytes);
        Self::from_slice(wipe.0)
    }

    /// Move an owned byte vector into a hardened region and zeroize the source
    /// allocation before returning.
    ///
    /// The owned allocation is wrapped in [`zeroize::Zeroizing`], so the wipe
    /// also happens if construction unwinds.
    ///
    /// Aborts if allocation fails.
    pub fn from_vec(bytes: Vec<u8>) -> Self {
        let bytes = zeroize::Zeroizing::new(bytes);
        Self::from_slice(&bytes)
    }

    /// Read a trusted file or a length-limited reader directly into guarded memory.
    /// Allocation failures carry an [`AllocationError`] in [`std::io::Error::get_ref`].
    /// The returned length equals [`Self::len`]. Only input bytes are exposed,
    /// including after UTF-8 conversion or transfer to an owned read guard.
    /// Each region reserves one extra hidden byte to check for EOF. Size the initial
    /// capacity for the typical input and budget for both regions while it grows.
    pub fn read_from(reader: impl std::io::Read, initial_capacity: usize) -> std::io::Result<(Self, usize)> {
        Self::read_growing(reader, initial_capacity, None)
    }

    /// Read a reader into guarded memory, refusing more than `max_len` bytes.
    ///
    /// Like [`Self::read_from`], but the input cannot drive the allocation: the
    /// region never exceeds `max_len + 1` guarded bytes, and once more than
    /// `max_len` bytes have arrived the call fails with
    /// [`std::io::ErrorKind::InvalidData`] without reading further. The returned
    /// length equals [`Self::len`]. Unused capacity stays private.
    ///
    /// ```
    /// use guarded_memory::{GuardedBytes, SecretString};
    /// let (input, used) = GuardedBytes::read_from_limited(&b"abc"[..], 128, 4096)?;
    /// assert_eq!(used, 3);
    /// let text = SecretString::try_from_utf8(input)?;
    /// text.with_secret(|s| assert_eq!(s, "abc"));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub fn read_from_limited(
        reader: impl std::io::Read, initial_capacity: usize, max_len: usize,
    ) -> std::io::Result<(Self, usize)> {
        Self::read_growing(reader, initial_capacity, Some(max_len))
    }

    /// `limit` caps the region at `limit + 1` bytes and refuses a longer input;
    /// without one the region doubles for as long as the input supplies bytes.
    fn read_growing(
        mut reader: impl std::io::Read, initial_capacity: usize, limit: Option<usize>,
    ) -> std::io::Result<(Self, usize)> {
        use std::io;

        let overflow = || io::Error::other(AllocationError::InvalidLayout);
        let allocate =
            |capacity: usize| Self::allocate(capacity.checked_add(1).ok_or_else(overflow)?).map_err(io::Error::other);
        let cap = limit.unwrap_or(usize::MAX);
        let mut capacity = initial_capacity.max(1).min(cap);
        let mut contents = allocate(capacity)?;
        let mut len = 0;
        loop {
            match contents.with_bytes_mut(|bytes| {
                let tail = &mut bytes[len..];
                let read = reader.read(tail)?;
                if read > tail.len() {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "reader exceeded its buffer"));
                }
                if read == 0 {
                    // Read may have touched bytes beyond the reported count.
                    tail.zeroize();
                }
                Ok(read)
            }) {
                Ok(0) => {
                    contents.len = len;
                    return Ok((contents, len));
                }
                Ok(read) => len += read,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
            if len == contents.len() {
                // The region is `capacity + 1` bytes: full at the cap, the input is longer than `limit`.
                if len > cap {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "input exceeds the guarded read limit",
                    ));
                }
                capacity = capacity.checked_mul(2).ok_or_else(overflow)?.min(cap);
                let mut grown = allocate(capacity)?;
                grown.with_bytes_mut(|bytes| bytes[..len].copy_from_slice(&contents.read()));
                contents = grown;
            }
        }
    }

    /// Move an owned buffer into guarded memory and wipe it, including on allocation failure.
    pub fn try_from_vec(bytes: Vec<u8>) -> Option<Self> {
        Self::take_vec(bytes).ok()
    }

    /// Like [`Self::try_from_vec`], with the cause of allocation failure.
    /// Wipes the source even on failure.
    pub fn take_vec(bytes: Vec<u8>) -> Result<Self, AllocationError> {
        let bytes = zeroize::Zeroizing::new(bytes);
        Self::try_copy_from_slice(&bytes, Placement::Dedicated(AllocationMode::Fallible))
    }

    /// Allocate a fixed number of zeroed secret bytes for in-place writes.
    /// Returns `None` if the requested size or locked memory is unavailable.
    pub fn try_zeroed(len: usize) -> Option<Self> {
        Self::allocate(len).ok()
    }

    /// Allocate zeroed dedicated bytes, preserving the cause of allocation failure.
    pub fn allocate(len: usize) -> Result<Self, AllocationError> {
        Self::try_allocate(len, Placement::Dedicated(AllocationMode::Fallible), |bytes| {
            bytes.fill(0);
        })
    }

    /// Allocate zeroed bytes for a secret that lives for one request or operation.
    ///
    /// A value of at most 2032 bytes takes a slot in a shared locked arena, so
    /// allocation and access map no memory and change no page protection. The
    /// slot is locked, excluded from dumps and forked children, framed by
    /// canaries and wiped on drop, but unlike every other constructor it is
    /// **not** inaccessible at rest and has no guard pages of its own. Use it
    /// for request credentials and scratch buffers; keep keys and
    /// configuration secrets on the other constructors. Larger values occupy one
    /// contiguous slot of as many whole pages as the secret and its canaries
    /// require. That slot has its own guard pages and is inaccessible at rest.
    /// When the arena cannot supply a slot, allocation falls back to
    /// [`Self::try_zeroed`]'s dedicated mapping.
    ///
    /// Returns `None` when locked memory is unavailable, before any byte is written.
    pub fn try_zeroed_transient(len: usize) -> Option<Self> {
        Self::allocate_transient(len).ok()
    }

    /// Like [`Self::try_zeroed_transient`], reporting the final allocation error
    /// if both the arena and dedicated fallback fail.
    pub fn allocate_transient(len: usize) -> Result<Self, AllocationError> {
        Self::try_allocate(len, Placement::Transient, |bytes| bytes.fill(0))
    }

    /// Allocate a zero-filled buffer directly in guarded memory.
    ///
    /// Initialize it under [`Self::with_bytes_mut`] or [`Self::write`].
    ///
    /// Aborts if allocation fails.
    pub fn zeroed(len: usize) -> Self {
        Self::try_allocate(len, Placement::Dedicated(AllocationMode::Required), |bytes| {
            bytes.fill(0);
        })
        .unwrap_or_else(|_| abort())
    }

    /// Copy from an existing borrowed secret into guarded storage.
    ///
    /// The owner of the source remains responsible for wiping it.
    ///
    /// Aborts if allocation fails.
    pub fn from_slice(secret: &[u8]) -> Self {
        Self::try_copy_from_slice(secret, Placement::Dedicated(AllocationMode::Required)).unwrap_or_else(|_| abort())
    }

    fn try_copy_from_slice(secret: &[u8], placement: Placement) -> Result<Self, AllocationError> {
        Self::try_allocate(secret.len(), placement, |bytes| bytes.copy_from_slice(secret))
    }

    fn try_allocate(
        len: usize, placement: Placement, initialize: impl FnOnce(&mut [u8]),
    ) -> Result<Self, AllocationError> {
        let region = Storage::allocate(len, placement)?;
        region.seal(len);

        // SAFETY: every backend and every pool slot is zeroed, writable memory
        // owned by region, with at least len bytes after the leading canary.
        #[allow(unsafe_code)]
        initialize(unsafe { std::slice::from_raw_parts_mut(region.secret_ptr(), len) });

        region.protect();

        // Only a dedicated placement is logged: request-scoped transient values
        // are too many, including one that fell back to a dedicated mapping.
        #[cfg(any(test, feature = "tracing"))]
        let allocated = match (&region, placement) {
            (Storage::Dedicated(region), Placement::Dedicated(_)) => Some((
                region.backing_name(),
                NonZeroU64::new(GUARDED_BYTES_COUNTER.fetch_add(1, Ordering::Relaxed)),
            )),
            _ => None,
        };
        #[cfg(any(test, feature = "tracing"))]
        if let Some((backing, Some(instance_id))) = allocated {
            // Keep dedicated diagnostics isolated from allocation and teardown.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tracing::debug!(
                    guarded_instance = instance_id.get(),
                    backing,
                    secret_len = len,
                    "GuardedBytes allocated"
                );
            }));
        }
        #[cfg(any(test, feature = "tracing"))]
        let instance_id = allocated.and_then(|(_, instance_id)| instance_id);

        Ok(Self {
            region,
            len,
            allocation_len: len,
            active_reads: AtomicU32::new(0),
            resident: false,
            #[cfg(any(test, feature = "tracing"))]
            instance_id,
        })
    }

    /// Keep this value readable between reads, so reading it makes no syscalls.
    ///
    /// Dedicated and whole-page storage stay read-only between uses. This
    /// changes the read policy in place. A small pooled slot remains shared
    /// and writable even when [`Self::is_resident`] returns true.
    #[must_use]
    pub fn into_resident(mut self) -> Self {
        if !self.resident {
            // One read that is never finished keeps the page readable through
            // the same counter that serializes ordinary reads.
            self.start_read();
            if matches!(self.region, Storage::Dedicated(_)) {
                self.verify_read_frame();
            }
            self.resident = true;
        }
        self
    }

    /// Whether these bytes are [`Self::into_resident`]: kept readable between reads, so a read
    /// makes no page-protection syscalls.
    #[must_use]
    pub fn is_resident(&self) -> bool {
        self.resident
    }

    /// Read guards that are always outstanding.
    fn resting_reads(&self) -> u32 {
        u32::from(self.resident)
    }

    /// Return the storage to its state between accesses.
    fn settle(&self) {
        if self.resident {
            self.region.unprotect_read();
        } else {
            self.region.protect();
        }
    }

    /// Requested payload space before page rounding. For a reader this includes
    /// unused capacity and the extra EOF byte. Only [`Self::len`] bytes are exposed.
    pub fn allocation_len(&self) -> usize {
        self.allocation_len
    }

    /// Number of guarded secret bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when the guarded secret is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Scoped read guard: unlocks the secret page span and re-locks it when the
    /// last outstanding guard is dropped. A resident value or small transient slab slot is
    /// already readable, so its guard changes no page protection.
    #[inline]
    pub fn read(&self) -> GuardedBytesRead<'_> {
        self.start_read();
        GuardedBytesRead { bytes: self }
    }

    /// Consume the buffer into an owned read guard for a byte transport.
    /// Its contents remain readable and locked until the transport releases the owner.
    pub fn into_owned_read(self) -> OwnedGuardedBytesRead {
        self.start_read();
        OwnedGuardedBytesRead { bytes: self }
    }

    /// Update the count only after any in-progress page transition has published
    /// its new state. Acquire/Release orders both mapping changes and payload
    /// access before another thread can expose, protect or zeroize the page.
    fn update_reads(&self, next_count: impl Fn(u32) -> u32) -> u32 {
        loop {
            let count = self.active_reads.load(Ordering::Acquire);
            if count == READ_TRANSITION {
                std::thread::yield_now();
                continue;
            }
            let next = next_count(count);
            if self
                .active_reads
                .compare_exchange_weak(count, next, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return count;
            }
        }
    }

    fn complete_read_transition(&self, count: u32, change: impl FnOnce()) {
        struct AbortIfUnfinished;
        impl Drop for AbortIfUnfinished {
            fn drop(&mut self) {
                abort();
            }
        }

        let transition = AbortIfUnfinished;
        change();
        self.active_reads.store(count, Ordering::Release);
        std::mem::forget(transition);
    }

    fn verify_read_frame(&self) {
        // SAFETY: the caller holds an active read count on an exposed mapping.
        #[allow(unsafe_code)]
        let intact = unsafe { self.region.intact(self.allocation_len) };
        if !intact {
            abort();
        }
    }

    fn start_read(&self) {
        let protect_at_rest = !self.resident && self.region.protected_span().is_some();
        let previous = self.update_reads(|count| {
            if count == 0 && protect_at_rest {
                READ_TRANSITION
            } else if count == READ_TRANSITION - 1 {
                abort();
            } else {
                count + 1
            }
        });
        if previous == 0 && protect_at_rest {
            self.complete_read_transition(1, || self.region.unprotect_read());
        }

        // Dedicated at-rest storage is inaccessible between reads and read-only
        // while read guards exist. Its canaries are checked when each guard ends.
        if self.resident || !matches!(self.region, Storage::Dedicated(_)) {
            self.verify_read_frame();
        }
    }

    fn finish_read(&self) {
        self.verify_read_frame();

        let protect_at_rest = !self.resident && self.region.protected_span().is_some();
        let previous = self.update_reads(|count| {
            if count <= self.resting_reads() {
                abort();
            }
            if count == 1 && protect_at_rest {
                READ_TRANSITION
            } else {
                count - 1
            }
        });
        if previous == 1 && protect_at_rest {
            self.complete_read_transition(0, || self.region.protect());
        }
    }

    /// Scoped mutable access guard: unlocks the secret page span as read/write
    /// and re-locks it when the guard is dropped.
    #[inline]
    pub fn write(&mut self) -> GuardedBytesWrite<'_> {
        if *self.active_reads.get_mut() != self.resting_reads() {
            abort();
        }

        self.region.unprotect_write();

        #[allow(unsafe_code)]
        let ok = unsafe { self.region.intact(self.allocation_len) };
        if !ok {
            self.settle();
            abort();
        }

        GuardedBytesWrite { bytes: self }
    }

    /// Execute `f` with a temporary borrow of the guarded bytes.
    #[inline]
    pub fn with_bytes<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R {
        let read = self.read();
        f(read.as_bytes())
    }

    /// Execute `f` with a temporary mutable borrow of the guarded bytes.
    #[inline]
    pub fn with_bytes_mut<R>(&mut self, f: impl FnOnce(&mut [u8]) -> R) -> R {
        let mut write = self.write();
        f(write.as_bytes_mut())
    }

    /// Wipe the bytes in place. Finish all reads before borrowing the buffer mutably.
    ///
    /// ```compile_fail,E0502
    /// let mut bytes = guarded_memory::GuardedBytes::zeroed(8);
    /// let read = bytes.read();
    /// bytes.zeroize();
    /// drop(read);
    /// ```
    pub fn zeroize(&mut self) {
        self.emergency_zeroize();
    }

    /// Wipe through a shared reference during coordinated shutdown.
    ///
    /// # Aborts
    ///
    /// Any outstanding read guard, including on another thread, aborts the process.
    /// Prefer [`Self::zeroize`] for ordinary use.
    ///
    /// The canaries remain intact so subsequent reads return zeroed bytes instead
    /// of tripping corruption detection. This is useful before `process::exit`,
    /// which does not unwind the stack.
    pub fn emergency_zeroize(&self) {
        let resting = self.resting_reads();
        self.update_reads(|count| {
            if count != resting {
                abort();
            }
            READ_TRANSITION
        });
        self.complete_read_transition(resting, || {
            self.region.unprotect_write();

            #[allow(unsafe_code)]
            unsafe {
                std::slice::from_raw_parts_mut(self.region.secret_ptr(), self.allocation_len).zeroize();
            }

            self.settle();
        });

        #[cfg(any(test, feature = "tracing"))]
        if let Some(instance_id) = self.instance_id {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tracing::debug!(guarded_instance = instance_id.get(), "GuardedBytes emergency-zeroized");
            }));
        }
    }
}

impl Drop for GuardedBytes {
    fn drop(&mut self) {
        // Mandatory ownership/zeroization work runs before any diagnostics:
        // unprotect, verify canaries, wipe the payload, then let the RAII
        // storage field drop unmap the mapping or wipe and free the pool slot. A tracing subscriber
        // that panics can no longer skip any of this.
        self.region.unprotect_write();

        #[allow(unsafe_code)]
        let ok = unsafe { self.region.intact(self.allocation_len) };

        if !ok {
            abort();
        }

        #[allow(unsafe_code)]
        unsafe {
            self.region.wipe(self.allocation_len);
        }

        #[cfg(any(test, feature = "tracing"))]
        if let Some(instance_id) = self.instance_id {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                tracing::debug!(guarded_instance = instance_id.get(), "GuardedBytes deallocated");
            }));
        }
    }
}

/// RAII guard returned by [`GuardedBytes::read`].
///
/// While this guard is alive the secret page span is readable. On drop, the
/// last outstanding read guard restores the storage's resting access policy.
#[must_use = "dropping GuardedBytesRead immediately re-protects the guarded secret page"]
pub struct GuardedBytesRead<'a> {
    bytes: &'a GuardedBytes,
}

impl GuardedBytesRead<'_> {
    /// Access the guarded bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts(self.bytes.region.secret_ptr(), self.bytes.len)
        }
    }
}

impl Deref for GuardedBytesRead<'_> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_bytes()
    }
}

impl Drop for GuardedBytesRead<'_> {
    fn drop(&mut self) {
        self.bytes.finish_read();
    }
}

/// Exclusive owner of guarded bytes lent read-only to a transport.
pub struct OwnedGuardedBytesRead {
    bytes: GuardedBytes,
}

impl AsRef<[u8]> for OwnedGuardedBytesRead {
    fn as_ref(&self) -> &[u8] {
        // SAFETY: the owner holds an active read for its entire lifetime.
        // The buffer cannot move out or be mutated while the owner is alive.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts(self.bytes.region.secret_ptr(), self.bytes.len)
        }
    }
}

impl Drop for OwnedGuardedBytesRead {
    fn drop(&mut self) {
        self.bytes.finish_read();
    }
}

/// RAII guard returned by [`GuardedBytes::write`].
///
/// While this guard is alive the secret page span is writable. On drop, canaries
/// are checked and the span reverts to no access.
#[must_use = "dropping GuardedBytesWrite immediately re-protects the guarded secret page"]
pub struct GuardedBytesWrite<'a> {
    bytes: &'a mut GuardedBytes,
}

impl GuardedBytesWrite<'_> {
    /// Access the guarded bytes mutably.
    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts_mut(self.bytes.region.secret_ptr(), self.bytes.len)
        }
    }
}

impl Deref for GuardedBytesWrite<'_> {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts(self.bytes.region.secret_ptr(), self.bytes.len)
        }
    }
}

impl DerefMut for GuardedBytesWrite<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_bytes_mut()
    }
}

impl Drop for GuardedBytesWrite<'_> {
    fn drop(&mut self) {
        #[allow(unsafe_code)]
        let ok = unsafe { self.bytes.region.intact(self.bytes.allocation_len) };
        if !ok {
            abort();
        }
        self.bytes.settle();
    }
}

/// Fixed-length key material in hardened native memory.
///
/// The default length is 32 bytes, preserving the previous symmetric-key shape.
/// Use `GuardedKey<N>` for larger fixed-size key material such as post-quantum
/// private keys. For algorithm families with runtime-sized secrets, use
/// [`GuardedBytes`] directly. Give the constructor a length when the call
/// has no type context, or use a type annotation for the default.
///
/// ```
/// use guarded_memory::GuardedKey;
/// let key: GuardedKey = GuardedKey::allocate()?;
/// let longer = GuardedKey::<64>::allocate()?;
/// assert_eq!(key.read().len(), 32);
/// assert_eq!(longer.read().len(), 64);
/// # Ok::<(), guarded_memory::AllocationError>(())
/// ```
pub struct GuardedKey<const N: usize = DEFAULT_KEY_LEN> {
    bytes: GuardedBytes,
}

impl<const N: usize> fmt::Debug for GuardedKey<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("GuardedKey([REDACTED])")
    }
}

impl<const N: usize> GuardedKey<N> {
    /// Number of guarded key bytes.
    pub const LEN: usize = N;

    /// A key of no bytes is a compile-time error: every constructor evaluates
    /// this in an inline `const` block, so `GuardedKey<0>` does not type-check.
    const fn assert_non_zero() {
        assert!(N > 0, "GuardedKey<N> needs a non-zero key length");
    }

    /// Copy raw key bytes into a hardened region and zeroize the caller-owned
    /// source buffer in place before returning.
    ///
    /// Aborts if allocation fails.
    pub fn new(bytes: &mut [u8; N]) -> Self {
        const { Self::assert_non_zero() };
        Self {
            bytes: GuardedBytes::new(bytes.as_mut_slice()),
        }
    }

    /// Copy a borrowed key directly into guarded storage.
    ///
    /// The owner of the source remains responsible for wiping it.
    ///
    /// Aborts if allocation fails.
    pub fn from_slice(bytes: &[u8; N]) -> Self {
        const { Self::assert_non_zero() };
        Self {
            bytes: GuardedBytes::from_slice(bytes),
        }
    }

    /// Allocate a zero-filled key directly in guarded memory.
    ///
    /// Aborts if allocation fails.
    pub fn zeroed() -> Self {
        const { Self::assert_non_zero() };
        Self {
            bytes: GuardedBytes::zeroed(N),
        }
    }

    /// Allocate a fixed-size key, returning `None` when locked memory is unavailable.
    pub fn try_zeroed() -> Option<Self> {
        Self::allocate().ok()
    }

    /// Like [`Self::try_zeroed`], preserving the cause of allocation failure.
    pub fn allocate() -> Result<Self, AllocationError> {
        const { Self::assert_non_zero() };
        Ok(Self {
            bytes: GuardedBytes::allocate(N)?,
        })
    }

    /// Allocate a fixed-size secret that lives for one request or operation,
    /// such as minted entropy or an ephemeral shared secret.
    ///
    /// See [`GuardedBytes::try_zeroed_transient`] for the protections of each slot size. Long-lived keys belong on [`Self::try_zeroed`].
    pub fn try_zeroed_transient() -> Option<Self> {
        Self::allocate_transient().ok()
    }

    /// Like [`Self::try_zeroed_transient`], preserving the cause of allocation failure.
    pub fn allocate_transient() -> Result<Self, AllocationError> {
        const { Self::assert_non_zero() };
        Ok(Self {
            bytes: GuardedBytes::allocate_transient(N)?,
        })
    }

    /// Transfer ownership to a variable-length guarded buffer without copying the key.
    pub fn into_guarded_bytes(self) -> GuardedBytes {
        self.bytes
    }

    /// Keep this key readable between reads, so reading it makes no syscalls.
    ///
    /// Only for keys read on nearly every request; see
    /// [`GuardedBytes::into_resident`] for what this trades away.
    #[must_use]
    pub fn into_resident(self) -> Self {
        Self {
            bytes: self.bytes.into_resident(),
        }
    }

    /// Whether this key is [`Self::into_resident`]: kept readable between reads, so a read makes
    /// no page-protection syscalls.
    #[must_use]
    pub fn is_resident(&self) -> bool {
        self.bytes.is_resident()
    }

    /// Scoped read guard for the fixed-length key.
    #[inline]
    pub fn read(&self) -> GuardedKeyRead<'_, N> {
        GuardedKeyRead {
            read: self.bytes.read(),
        }
    }

    /// Scoped mutable access guard for the fixed-length key.
    #[inline]
    pub fn write(&mut self) -> GuardedKeyWrite<'_, N> {
        GuardedKeyWrite {
            write: self.bytes.write(),
        }
    }

    /// Wipe the key in place after all reads have finished.
    ///
    /// ```compile_fail,E0502
    /// let mut key = guarded_memory::GuardedKey::<32>::zeroed();
    /// let read = key.read();
    /// key.zeroize();
    /// drop(read);
    /// ```
    pub fn zeroize(&mut self) {
        self.bytes.zeroize();
    }

    /// Wipe a shared key during coordinated shutdown. Prefer [`Self::zeroize`].
    ///
    /// # Aborts
    ///
    /// Any outstanding read guard, including on another thread, aborts the process.
    pub fn emergency_zeroize(&self) {
        self.bytes.emergency_zeroize();
    }

    /// Execute `f` with a temporary borrow of the raw key material.
    #[inline]
    pub fn with_key_bytes<R>(&self, f: impl FnOnce(&[u8; N]) -> R) -> R {
        let read = self.read();
        f(read.as_bytes())
    }

    /// Execute `f` with a temporary mutable borrow of the raw key material.
    #[inline]
    pub fn with_key_bytes_mut<R>(&mut self, f: impl FnOnce(&mut [u8; N]) -> R) -> R {
        let mut write = self.write();
        f(write.as_bytes_mut())
    }
}

/// RAII guard returned by [`GuardedKey::read`].
#[must_use = "dropping GuardedKeyRead immediately re-protects the guarded key page"]
pub struct GuardedKeyRead<'a, const N: usize = DEFAULT_KEY_LEN> {
    read: GuardedBytesRead<'a>,
}

impl<const N: usize> GuardedKeyRead<'_, N> {
    /// Access the raw fixed-length key bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8; N] {
        self.read.as_bytes().try_into().unwrap_or_else(|_| abort())
    }
}

impl<const N: usize> Deref for GuardedKeyRead<'_, N> {
    type Target = [u8; N];

    fn deref(&self) -> &Self::Target {
        self.as_bytes()
    }
}

/// RAII guard returned by [`GuardedKey::write`].
#[must_use = "dropping GuardedKeyWrite immediately re-protects the guarded key page"]
pub struct GuardedKeyWrite<'a, const N: usize = DEFAULT_KEY_LEN> {
    write: GuardedBytesWrite<'a>,
}

impl<const N: usize> GuardedKeyWrite<'_, N> {
    /// Access the raw fixed-length key bytes mutably.
    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8; N] {
        self.write.as_bytes_mut().try_into().unwrap_or_else(|_| abort())
    }
}

impl<const N: usize> Deref for GuardedKeyWrite<'_, N> {
    type Target = [u8; N];

    fn deref(&self) -> &Self::Target {
        self.write.deref().try_into().unwrap_or_else(|_| abort())
    }
}

impl<const N: usize> DerefMut for GuardedKeyWrite<'_, N> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_bytes_mut()
    }
}

/// UTF-8 secret string in hardened native memory.
///
/// Access requires a scoped [`SecretStr`] guard. Both types redact `Debug`.
/// The guard's `Display` and `to_string()` expose the text. With the `serde`
/// feature this type implements `Deserialize` only. Use `#[serde(skip_serializing)]`
/// to omit a field, or an explicit plaintext adapter for a trusted protocol.
///
/// `new`, `From`, `FromStr`, `Default` and `Clone` allocate dedicated storage and
/// abort on allocation failure. Use [`Self::copy_from_str`] or [`Self::take_string`]
/// for recoverable allocation errors.
///
/// Equality scans to the longer UTF-8 byte length, using zeroes past the
/// shorter operand and including both lengths in the result. For a fixed
/// pair of lengths, the position of the first mismatch does not affect the
/// scan. Loop bounds and padding decisions can reveal operand lengths.
/// If the expected length is confidential, prepare a fixed-size verifier
/// before processing requests and compare verifiers in constant time.
pub struct SecretString {
    bytes: GuardedBytes,
}

impl SecretString {
    /// Locked payload bytes for this UTF-8 byte length, including canaries and page rounding.
    pub fn locked_bytes_for_len(len: usize) -> Option<usize> {
        GuardedBytes::locked_bytes_for_len(len)
    }

    /// Copy into guarded storage, returning `None` if the OS cannot allocate or lock it.
    /// On Linux, secret memory is preferred, with an explicitly mlocked fallback.
    pub fn try_from_borrowed(value: &str) -> Option<Self> {
        Self::copy_from_str(value).ok()
    }

    /// Like [`Self::try_from_borrowed`], preserving the cause of allocation failure.
    pub fn copy_from_str(value: &str) -> Result<Self, AllocationError> {
        Ok(Self {
            bytes: GuardedBytes::try_copy_from_slice(value.as_bytes(), Placement::Dedicated(AllocationMode::Fallible))?,
        })
    }

    /// Copy a request credential (password, bearer, client secret) into the
    /// shared locked arena, returning `None` if locked memory is unavailable.
    ///
    /// See [`GuardedBytes::try_zeroed_transient`] for the protections of each slot size. Configuration secrets belong on [`Self::try_from_borrowed`].
    pub fn try_from_borrowed_transient(value: &str) -> Option<Self> {
        Self::copy_from_str_transient(value).ok()
    }

    /// Like [`Self::try_from_borrowed_transient`], preserving the cause of allocation failure.
    pub fn copy_from_str_transient(value: &str) -> Result<Self, AllocationError> {
        Ok(Self {
            bytes: GuardedBytes::try_copy_from_slice(value.as_bytes(), Placement::Transient)?,
        })
    }

    /// Copy into fallible request-scoped storage, preserving the source on failure.
    pub fn try_clone_transient(&self) -> Option<Self> {
        self.with_secret(Self::try_from_borrowed_transient)
    }

    /// Concatenate UTF-8 fragments directly in locked memory.
    pub fn try_concat(parts: &[&str]) -> Option<Self> {
        Self::concat_with(parts, GuardedBytes::try_zeroed)
    }

    /// Concatenate fragments for one operation, such as writing a response or a file.
    pub fn try_concat_transient(parts: &[&str]) -> Option<Self> {
        Self::concat_with(parts, GuardedBytes::try_zeroed_transient)
    }

    fn concat_with(parts: &[&str], allocate: fn(usize) -> Option<GuardedBytes>) -> Option<Self> {
        let len = parts.iter().try_fold(0usize, |len, part| len.checked_add(part.len()))?;
        let mut bytes = allocate(len)?;
        bytes.with_bytes_mut(|mut dest| {
            for part in parts {
                let (head, tail) = dest.split_at_mut(part.len());
                head.copy_from_slice(part.as_bytes());
                dest = tail;
            }
        });
        Some(Self { bytes })
    }

    /// Move an owned string into guarded memory and wipe the source, including on failure.
    pub fn try_from_owned(value: String) -> Option<Self> {
        Self::take_string(value).ok()
    }

    /// Like [`Self::try_from_owned`], reporting allocation errors and wiping the source.
    pub fn take_string(value: String) -> Result<Self, AllocationError> {
        let value = zeroize::Zeroizing::new(value);
        Self::copy_from_str(&value)
    }

    /// Move an owned request credential into the shared locked arena and wipe
    /// the source, including on failure.
    ///
    /// See [`Self::try_from_borrowed_transient`] for when to use the arena.
    pub fn try_from_owned_transient(value: String) -> Option<Self> {
        Self::take_string_transient(value).ok()
    }

    /// Like [`Self::try_from_owned_transient`], reporting allocation errors and wiping the source.
    pub fn take_string_transient(value: String) -> Result<Self, AllocationError> {
        let value = zeroize::Zeroizing::new(value);
        Self::copy_from_str_transient(&value)
    }

    /// Move a string into guarded memory.
    ///
    /// Aborts if allocation fails.
    pub fn new(secret: impl Into<String>) -> Self {
        Self::from(secret.into())
    }

    /// Keep this string readable between reads, so reading it makes no syscalls.
    ///
    /// Only for secrets read on nearly every request; see
    /// [`GuardedBytes::into_resident`] for what this trades away.
    #[must_use]
    pub fn into_resident(self) -> Self {
        Self {
            bytes: self.bytes.into_resident(),
        }
    }

    /// Scoped access to the secret string.
    #[inline]
    pub fn expose_secret(&self) -> SecretStr<'_> {
        SecretStr {
            read: self.bytes.read(),
        }
    }

    /// Scoped mutable access to the secret string.
    #[inline]
    pub fn expose_secret_mut(&mut self) -> SecretStrMut<'_> {
        SecretStrMut {
            write: self.bytes.write(),
        }
    }

    /// Execute `f` with a temporary string borrow.
    #[inline]
    pub fn with_secret<R>(&self, f: impl FnOnce(&str) -> R) -> R {
        let secret = self.expose_secret();
        f(secret.as_str())
    }

    /// Reuse guarded bytes as a secret string after checking their UTF-8.
    pub fn try_from_utf8(bytes: GuardedBytes) -> Result<Self, std::str::Utf8Error> {
        bytes.with_bytes(|input| std::str::from_utf8(input).map(|_| ()))?;
        Ok(Self { bytes })
    }

    /// String length in bytes.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns `true` when the guarded string is empty.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

impl Zeroize for SecretString {
    fn zeroize(&mut self) {
        self.bytes.zeroize();
    }
}

/// Explicit Serde adapters for protocols that send the plaintext credential.
///
/// ```
/// use guarded_memory::SecretString;
/// #[derive(serde::Serialize, serde::Deserialize)]
/// struct Config {
///     #[serde(skip_serializing)]
///     token: SecretString,
/// }
/// #[derive(serde::Serialize, serde::Deserialize)]
/// struct Wire {
///     #[serde(serialize_with = "guarded_memory::plaintext::serialize")]
///     token: SecretString,
/// }
/// ```
#[cfg(any(test, feature = "serde"))]
pub mod plaintext {
    /// Plaintext wire adapter for credentials consumed by the receiving operation.
    pub mod transient {
        use super::super::{SecretString, SecretStringVisitor};
        pub use super::serialize;
        use serde::Deserialize;

        #[derive(Deserialize)]
        #[serde(transparent)]
        struct Transient(#[serde(deserialize_with = "deserialize")] SecretString);

        pub fn deserialize_option<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Option<SecretString>, D::Error> {
            Option::<Transient>::deserialize(de).map(|value| value.map(|secret| secret.0))
        }

        pub fn deserialize_list<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Vec<SecretString>, D::Error> {
            Vec::<Transient>::deserialize(de).map(|values| values.into_iter().map(|secret| secret.0).collect())
        }

        pub fn deserialize<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<SecretString, D::Error> {
            deserializer.deserialize_string(SecretStringVisitor(SecretString::try_from_borrowed_transient))
        }
    }

    use super::SecretString;
    use serde::Serializer;

    /// Send the full plaintext to the serializer. Use only at a trusted boundary.
    pub fn serialize<S: Serializer>(value: &SecretString, serializer: S) -> Result<S::Ok, S::Error> {
        value.with_secret(|text| serializer.serialize_str(text))
    }

    /// Send every list item to the serializer as plaintext.
    pub fn serialize_list<S: Serializer>(values: &[SecretString], serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        let mut seq = serializer.serialize_seq(Some(values.len()))?;
        for value in values {
            value.with_secret(|text| seq.serialize_element(text))?;
        }
        seq.end()
    }

    /// Send the plaintext to the serializer when a value is present.
    pub fn serialize_option<S: Serializer>(value: &Option<SecretString>, serializer: S) -> Result<S::Ok, S::Error> {
        match value {
            Some(value) => value.with_secret(|text| serializer.serialize_some(text)),
            None => serializer.serialize_none(),
        }
    }
}

impl Default for SecretString {
    fn default() -> Self {
        Self::from(String::new())
    }
}

/// Creates an independent dedicated allocation. Aborts if allocation fails.
/// Request handlers that need an owned copy should use [`SecretString::try_clone_transient`].
impl Clone for SecretString {
    fn clone(&self) -> Self {
        self.with_secret(|secret| Self::from(secret))
    }
}

impl fmt::Debug for SecretString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("SecretString").field(&REDACTED).finish()
    }
}

impl From<String> for SecretString {
    fn from(value: String) -> Self {
        Self {
            bytes: GuardedBytes::from_vec(value.into_bytes()),
        }
    }
}

impl From<&str> for SecretString {
    fn from(value: &str) -> Self {
        Self {
            bytes: GuardedBytes::from_slice(value.as_bytes()),
        }
    }
}

impl FromStr for SecretString {
    type Err = Infallible;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        Ok(Self::from(value))
    }
}

impl PartialEq for SecretString {
    fn eq(&self, other: &Self) -> bool {
        self.bytes.ct_eq(&other.bytes).into()
    }
}

impl Eq for SecretString {}

#[cfg(any(test, feature = "serde"))]
struct SecretStringVisitor(fn(&str) -> Option<SecretString>);

#[cfg(any(test, feature = "serde"))]
impl serde::de::Visitor<'_> for SecretStringVisitor {
    type Value = SecretString;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a UTF-8 secret string")
    }

    fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<SecretString, E> {
        (self.0)(value).ok_or_else(|| E::custom("guarded memory unavailable"))
    }

    fn visit_string<E: serde::de::Error>(self, value: String) -> Result<SecretString, E> {
        self.visit_str(&zeroize::Zeroizing::new(value))
    }
}

#[cfg(any(test, feature = "serde"))]
impl<'de> Deserialize<'de> for SecretString {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_string(SecretStringVisitor(Self::try_from_borrowed))
    }
}

/// Scoped read guard for [`SecretString`]. `Debug` redacts the text. `Display` prints it in full.
#[must_use = "dropping SecretStr immediately re-protects the guarded string page"]
pub struct SecretStr<'a> {
    read: GuardedBytesRead<'a>,
}

impl SecretStr<'_> {
    /// Access the secret string as `str`.
    ///
    /// UTF-8 validity is an invariant of [`SecretString`]: every constructor takes a `str`,
    /// a `String` or bytes it validates, and the mutable guard only hands out `&mut str`. So
    /// the bytes are not re-validated on every access.
    #[inline]
    pub fn as_str(&self) -> &str {
        // SAFETY: the bytes behind a `SecretString` are valid UTF-8 by construction (see above).
        #[allow(unsafe_code)]
        unsafe {
            std::str::from_utf8_unchecked(self.read.as_bytes())
        }
    }

    /// Access the secret string as UTF-8 bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.read.as_bytes()
    }
}

impl Deref for SecretStr<'_> {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        self.as_str()
    }
}

impl AsRef<str> for SecretStr<'_> {
    fn as_ref(&self) -> &str {
        self.as_str()
    }
}

impl fmt::Display for SecretStr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl fmt::Debug for SecretStr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("SecretStr").field(&REDACTED).finish()
    }
}

/// Scoped mutable read/write guard for [`SecretString`].
#[must_use = "dropping SecretStrMut immediately re-protects the guarded string page"]
pub struct SecretStrMut<'a> {
    write: GuardedBytesWrite<'a>,
}

impl SecretStrMut<'_> {
    /// Access the secret string mutably.
    #[inline]
    pub fn as_mut_str(&mut self) -> &mut str {
        std::str::from_utf8_mut(self.write.as_bytes_mut()).unwrap_or_else(|_| abort())
    }
}

impl Deref for SecretStrMut<'_> {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        std::str::from_utf8(self.write.deref()).unwrap_or_else(|_| abort())
    }
}

impl DerefMut for SecretStrMut<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut_str()
    }
}

impl fmt::Debug for SecretStrMut<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("SecretStrMut").field(&REDACTED).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run one test of this binary in an isolated child, with `mode` in `env`.
    #[cfg(target_os = "linux")]
    pub(super) fn run_child(test: &str, env: &str, mode: &str) -> std::process::Output {
        run_child_with(test, env, mode, std::process::Stdio::piped())
    }

    #[cfg(target_os = "linux")]
    fn run_child_with(test: &str, env: &str, mode: &str, stderr: std::process::Stdio) -> std::process::Output {
        std::process::Command::new(std::env::current_exe().expect("resolve test binary path"))
            .args(["--exact", test, "--nocapture"])
            .env(env, mode)
            .stderr(stderr)
            .output()
            .expect("spawn isolated child")
    }

    /// Require a successful child and hand back what it reported on stderr.
    #[cfg(target_os = "linux")]
    fn child_report(output: &std::process::Output) -> String {
        assert!(output.status.success(), "child failed: {output:?}");
        String::from_utf8_lossy(&output.stderr).into_owned()
    }

    #[cfg(target_os = "linux")]
    fn parse_smaps_range(line: &str) -> Option<(usize, usize)> {
        let (range, _) = line.split_once(' ')?;
        let (start, end) = range.split_once('-')?;
        Some((
            usize::from_str_radix(start, 16).ok()?,
            usize::from_str_radix(end, 16).ok()?,
        ))
    }

    /// Protection flags and `VmFlags` of the mapping that holds `address`.
    #[cfg(target_os = "linux")]
    fn mapping_of(address: usize) -> (String, String) {
        let smaps = std::fs::read_to_string("/proc/self/smaps").expect("read smaps");
        let mut in_mapping = false;
        let mut perms = None;
        for line in smaps.lines() {
            if let Some((start, end)) = parse_smaps_range(line) {
                in_mapping = start <= address && address < end;
                if in_mapping {
                    perms = Some(line.split_whitespace().nth(1).expect("protection flags").to_owned());
                }
            } else if in_mapping && line.starts_with("VmFlags:") {
                return (perms.expect("a header precedes VmFlags"), line.to_owned());
            }
        }
        panic!("no mapping holds {address:#x}")
    }

    /// Permit budgets (mailbox archives, egress admission, token issuance) are
    /// computed from this figure: a frame that ends exactly at the page edge is
    /// one page, one byte more is two, and no length overflows into a small answer.
    /// That it equals the real charge is checked in a fresh process, below.
    #[test]
    fn locked_bytes_for_len_rounds_the_canaries_into_whole_pages() {
        let page = platform::page_size();
        assert_eq!(SecretString::locked_bytes_for_len(0), Some(page));
        assert_eq!(SecretString::locked_bytes_for_len(page - 2 * CANARY_LEN), Some(page));
        assert_eq!(
            SecretString::locked_bytes_for_len(page - 2 * CANARY_LEN + 1),
            Some(2 * page)
        );
        assert_eq!(SecretString::locked_bytes_for_len(usize::MAX - 1), None);
        // The largest frame is the biggest whole-page span that still leaves
        // room for both guard pages within the Rust allocation size limit.
        let room = isize::MAX as usize - 2 * page;
        let largest_span = room - room % page;
        assert_eq!(
            SecretString::locked_bytes_for_len(largest_span - 2 * CANARY_LEN),
            Some(largest_span)
        );
        assert_eq!(
            SecretString::locked_bytes_for_len(largest_span - 2 * CANARY_LEN + 1),
            None
        );
    }

    #[test]
    fn secret_string_eq_rejects_zero_padded_operands_differing_by_256() {
        let base: String = "a".repeat(32);
        for delta in [256usize, 512] {
            let a = SecretString::from(base.as_str());
            let b = SecretString::from(format!("{base}{}", "\0".repeat(delta)).as_str());
            assert_ne!(a, b, "length delta {delta} must not compare equal");
            assert_ne!(b, a);
        }
    }

    fn key_roundtrip<const N: usize>() {
        let raw = [0xABu8; N];
        let mut source = raw;
        let key = GuardedKey::<N>::new(&mut source);
        assert_eq!(source, [0u8; N], "the caller's buffer is wiped");
        assert_eq!(key.read().as_bytes(), &raw);
    }

    /// Any fixed length, from one byte to a multi-page post-quantum key. On a
    /// 4 KiB system the 4081-byte key is the one whose trailing canary
    /// straddles the page edge.
    #[test]
    fn guarded_key_roundtrip() {
        key_roundtrip::<1>();
        key_roundtrip::<DEFAULT_KEY_LEN>();
        key_roundtrip::<2400>(); // ML-KEM-768 secret key
        key_roundtrip::<4081>();
        key_roundtrip::<4896>();
    }

    #[cfg_attr(miri, ignore = "native syscalls and subprocesses are outside the Miri model")]
    #[test]
    fn harden_process_succeeds_in_test_process() {
        // Best-effort in-process check: the deep assertions run in isolated
        // child processes (see `harden_process_child_entry`) so the parent
        // test runner never depends on hardened global state.
        harden_process().expect("required hardening must succeed in a normal process");
    }

    /// Confine this child with a seccomp filter that refuses one syscall, or
    /// one syscall with one value of its first argument, with `EPERM`: an
    /// external sandbox policy the hardening API must fail closed under.
    #[cfg(target_os = "linux")]
    fn refuse_with_eperm(syscall: libc::c_long, argument: Option<libc::c_int>) {
        use libc::{sock_filter, sock_fprog};
        // BPF opcodes; libc publishes no constants for them.
        const LOAD_WORD: u16 = 0x20; // BPF_LD | BPF_W | BPF_ABS
        const JUMP_IF_EQUAL: u16 = 0x15; // BPF_JMP | BPF_JEQ | BPF_K
        const RETURN: u16 = 0x06; // BPF_RET | BPF_K
        const SYSCALL_NUMBER: u32 = 0; // offsetof(seccomp_data, nr)
        const FIRST_ARGUMENT: u32 = 16; // offsetof(seccomp_data, args[0])
        let refused = sock_filter {
            code: RETURN,
            jt: 0,
            jf: 0,
            k: libc::SECCOMP_RET_ERRNO | libc::EPERM as u32,
        };
        let mut filter = vec![sock_filter {
            code: LOAD_WORD,
            jt: 0,
            jf: 0,
            k: SYSCALL_NUMBER,
        }];
        match argument {
            None => {
                filter.push(sock_filter {
                    code: JUMP_IF_EQUAL,
                    jt: 0,
                    jf: 1,
                    k: syscall as u32,
                });
                filter.push(refused);
            }
            Some(wanted) => {
                filter.push(sock_filter {
                    code: JUMP_IF_EQUAL,
                    jt: 0,
                    jf: 3,
                    k: syscall as u32,
                });
                filter.push(sock_filter {
                    code: LOAD_WORD,
                    jt: 0,
                    jf: 0,
                    k: FIRST_ARGUMENT,
                });
                filter.push(sock_filter {
                    code: JUMP_IF_EQUAL,
                    jt: 0,
                    jf: 1,
                    k: wanted as u32,
                });
                filter.push(refused);
            }
        }
        filter.push(sock_filter {
            code: RETURN,
            jt: 0,
            jf: 0,
            k: libc::SECCOMP_RET_ALLOW,
        });
        let program = sock_fprog {
            len: filter.len() as u16,
            filter: filter.as_mut_ptr(),
        };
        // SAFETY: the program outlives both calls, and `PR_SET_NO_NEW_PRIVS`
        // is what lets an unprivileged process install a filter.
        #[allow(unsafe_code)]
        unsafe {
            assert_eq!(libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), 0);
            assert_eq!(
                libc::prctl(libc::PR_SET_SECCOMP, libc::SECCOMP_MODE_FILTER, &program),
                0
            );
        }
    }

    /// Lower this child's `RLIMIT_MEMLOCK` to `pages` pages.
    #[cfg(target_os = "linux")]
    fn set_memlock_limit(pages: usize) {
        let bytes = (pages * platform::page_size()) as libc::rlim_t;
        let limit = libc::rlimit {
            rlim_cur: bytes,
            rlim_max: bytes,
        };
        // SAFETY: lower only this isolated child's locked-memory limit.
        #[allow(unsafe_code)]
        unsafe {
            assert_eq!(libc::setrlimit(libc::RLIMIT_MEMLOCK, &raw const limit), 0);
        }
    }

    /// Lock `pages` pages outside memguard, the way a C library or `mlockall`
    /// does: the process budget cannot see them, the kernel still counts them.
    #[cfg(all(target_os = "linux", not(miri)))]
    fn lock_foreign_pages(pages: usize) -> (*mut u8, usize) {
        let len = pages * platform::page_size();
        // SAFETY: the arguments describe a fresh anonymous mapping, and the
        // result is checked before use.
        #[allow(unsafe_code)]
        let (base, locked) = unsafe {
            let base = libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            assert_ne!(base, libc::MAP_FAILED);
            (base.cast::<u8>(), libc::mlock(base, len))
        };
        assert_eq!(locked, 0);
        (base, len)
    }

    /// Isolate one scenario in a fresh process: each mode changes a resource
    /// limit or the sandbox policy, or ends in the fatal path, so none may run
    /// in the parent test runner. The child reports its verdict on stderr.
    #[cfg(target_os = "linux")]
    const HARDEN_MODE: &str = "GUARDED_MEMORY_HARDEN_CHILD";

    #[cfg(target_os = "linux")]
    #[cfg_attr(miri, ignore = "native syscalls and subprocesses are outside the Miri model")]
    #[test]
    fn harden_process_child_entry() {
        let Ok(mode) = std::env::var(HARDEN_MODE) else {
            return; // parent's own run: nothing to do
        };

        match mode.as_str() {
            // Failure injection: deny prctl(PR_SET_DUMPABLE) through seccomp,
            // modeling an external sandbox policy, then require the public
            // hardening API to fail closed instead of continuing.
            "deny_dumpable" => {
                refuse_with_eperm(libc::SYS_prctl, Some(libc::PR_SET_DUMPABLE));
                let Err(error) = harden_process() else {
                    eprintln!("HARDEN-CHILD: dumpability denial was not reported");
                    std::process::exit(1);
                };
                if error.protection != ProcessProtection::Dumpability {
                    eprintln!("HARDEN-CHILD: wrong protection reported: {error:?}");
                    std::process::exit(1);
                }
                // The error chain carries the refusal itself, for the operator.
                let errno = std::error::Error::source(&error)
                    .and_then(|source| source.downcast_ref::<std::io::Error>())
                    .and_then(std::io::Error::raw_os_error);
                if errno != Some(libc::EPERM) {
                    eprintln!("HARDEN-CHILD: the error chain does not carry the refusing OS error: {errno:?}");
                    std::process::exit(1);
                }
                eprintln!("HARDEN-CHILD: dumpability denial failed closed: {error}");
                std::process::exit(0);
            }
            // The same policy refusing the core-dump limit: the first required
            // control fails closed too, before any secret is loaded.
            "deny_core_limit" => {
                refuse_with_eperm(libc::SYS_prlimit64, None);
                let Err(error) = harden_process() else {
                    eprintln!("HARDEN-CHILD: core-limit denial was not reported");
                    std::process::exit(1);
                };
                if error.protection != ProcessProtection::CoreDumpLimit {
                    eprintln!("HARDEN-CHILD: wrong protection reported: {error:?}");
                    std::process::exit(1);
                }
                eprintln!("HARDEN-CHILD: core-limit denial failed closed: {error}");
                std::process::exit(0);
            }
            // Successful path: verify the actual kernel state, not just the
            // return value.
            "no_memlock" | "no_memlock_clone" => {
                let source = (mode == "no_memlock_clone").then(|| SecretString::from("sample"));
                set_memlock_limit(0);
                let status = std::fs::read_to_string("/proc/self/status").unwrap();
                let caps = status.lines().find_map(|line| line.strip_prefix("CapEff:")).unwrap();
                let may_bypass = u64::from_str_radix(caps.trim(), 16).unwrap() & (1 << 14) != 0; // CAP_IPC_LOCK
                if !may_bypass {
                    if let Some(source) = source {
                        assert!(source.try_clone_transient().is_none());
                        assert_eq!(source.expose_secret().as_str(), "sample");
                    }
                    assert!(SecretString::try_from_borrowed("sample").is_none());
                    assert!(SecretString::try_from_borrowed_transient("sample").is_none());
                    assert!(SecretString::try_from_owned(String::from("sample")).is_none());
                    assert!(SecretString::try_from_owned_transient(String::from("sample")).is_none());
                    assert!(SecretString::try_concat(&["prefix", "sample"]).is_none());
                    assert!(matches!(
                        GuardedKey::<32>::allocate(),
                        Err(AllocationError::LockBudgetExceeded)
                    ));
                    assert!(matches!(
                        GuardedBytes::allocate(usize::MAX),
                        Err(AllocationError::InvalidLayout)
                    ));
                    assert!(matches!(
                        SecretString::copy_from_str_transient("sample"),
                        Err(AllocationError::LockBudgetExceeded)
                    ));
                    assert!(GuardedKey::<32>::try_zeroed().is_none());
                    assert!(GuardedKey::<32>::try_zeroed_transient().is_none());
                    assert!(GuardedKey::<4896>::try_zeroed_transient().is_none());
                    assert!(GuardedBytes::try_zeroed(64 * 1024).is_none());
                    assert!(GuardedBytes::try_zeroed_transient(32).is_none());
                    assert!(GuardedBytes::try_from_vec(vec![0x5a; 32]).is_none());
                    assert!(matches!(
                        GuardedBytes::read_from(std::io::empty(), 1),
                        Err(error) if error.kind() == std::io::ErrorKind::Other
                    ));
                    let input = serde::de::value::StrDeserializer::<serde::de::value::Error>::new("sample");
                    assert!(SecretString::deserialize(input).is_err());
                    let input = serde::de::value::StringDeserializer::<serde::de::value::Error>::new("sample".into());
                    assert!(plaintext::transient::deserialize(input).is_err());
                }
                eprintln!("HARDEN-CHILD: checked fallible lock admission (privileged={may_bypass})");
            }
            #[cfg(not(miri))]
            "request_headroom" => {
                let page = platform::page_size();
                // Installed first: the transient fallback counter is recorded as
                // it happens, into this thread's recorder.
                let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
                let handle = recorder.handle();
                let _recorder = metrics::set_default_local_recorder(&recorder);
                set_memlock_limit(8);
                // The process canary and these three dedicated keys fill the cache allowance.
                let _cached: Vec<_> = (0..3).map(|_| GuardedKey::<32>::try_zeroed().unwrap()).collect();
                assert!(can_retain_guarded_key());
                let candidate = GuardedKey::<32>::try_zeroed().unwrap();
                assert!(!can_retain_guarded_key());
                drop(candidate);
                // One slab plus a three-page guarded span fills this arena.
                pool::reserve_test_arena(4);
                let _slots: Vec<_> = (0..8)
                    .map(|_| GuardedBytes::try_zeroed_transient(32).unwrap())
                    .collect();
                let span = GuardedBytes::try_zeroed_transient(page - 32).unwrap();
                let fallback = GuardedBytes::try_zeroed_transient(page - 32).unwrap();
                assert!(matches!(span.region, Storage::PageSlot(_)));
                assert!(matches!(fallback.region, Storage::Dedicated(_)));
                drop(span); // retained by the arena and still charged
                let _request = GuardedBytes::try_zeroed(32).unwrap();
                let _reclaimed = GuardedBytes::try_zeroed(32).expect("reclaim the idle span");
                assert!(GuardedBytes::try_zeroed(32).is_none());
                drop(fallback);
                assert!(GuardedBytes::try_zeroed(32).is_some());
                eprintln!("HARDEN-CHILD: verified request headroom");

                // The metrics recorder exports these by placement; each
                // value is the scenario above: canary + three cached keys + the
                // two requests, one slab page and the refused request.
                record_locked_memory_metrics();
                let rendered = handle.render();
                for line in [
                    format!("guarded_memory_locked_limit_bytes {}", 8 * page),
                    format!("guarded_memory_locked_bytes{{placement=\"dedicated\"}} {}", 6 * page),
                    format!("guarded_memory_locked_bytes{{placement=\"pool\"}} {page}"),
                    "guarded_memory_locked_bytes{placement=\"fallback\"} 0".to_owned(),
                    "guarded_memory_allocation_failures_total{placement=\"dedicated\"} 1".to_owned(),
                    "guarded_memory_allocation_failures_total{placement=\"pool\"} 1".to_owned(),
                    "guarded_memory_allocation_failures_total{placement=\"fallback\"} 0".to_owned(),
                    "guarded_memory_transient_fallbacks_total 1".to_owned(),
                ] {
                    if !rendered.lines().any(|rendered| rendered == line) {
                        eprintln!("HARDEN-CHILD: missing {line:?} in:\n{rendered}");
                        std::process::exit(1);
                    }
                }
            }
            // A process that locks all future mappings must not have the
            // pool's address reservation charged to its locked-memory limit:
            // only pages in use may count.
            "arena_under_mlockall" => {
                if lock_all_memory().is_err() {
                    eprintln!("HARDEN-CHILD: arena reservation check skipped (mlockall unavailable)");
                    std::process::exit(0);
                }
                let locked_kb = || {
                    let status = std::fs::read_to_string("/proc/self/status").unwrap();
                    let line = status.lines().find_map(|line| line.strip_prefix("VmLck:")).unwrap();
                    line.trim().trim_end_matches("kB").trim().parse::<usize>().unwrap()
                };
                let before = locked_kb();
                let value = GuardedBytes::try_zeroed_transient(32).unwrap();
                assert!(matches!(value.region, Storage::Pooled(_)));
                let grown = locked_kb().saturating_sub(before);
                if grown >= 4096 {
                    eprintln!("HARDEN-CHILD: pool reservation charged {grown} kB of locked memory");
                    std::process::exit(1);
                }
                eprintln!("HARDEN-CHILD: arena reservation not charged ({grown} kB locked)");
                std::process::exit(0);
            }
            "check_success" | "deny_ptracer" => {
                if mode == "deny_ptracer" {
                    refuse_with_eperm(libc::SYS_prctl, Some(libc::PR_SET_PTRACER));
                }
                let recorder = EventRecorder::default();
                let outcome =
                    tracing::subscriber::with_default(recorder.clone(), harden_process).unwrap_or_else(|error| {
                        eprintln!("HARDEN-CHILD: hardening failed: {error}");
                        std::process::exit(1);
                    });
                #[allow(unsafe_code)]
                let dumpable = unsafe { libc::prctl(libc::PR_GET_DUMPABLE, 0, 0, 0, 0) };
                if dumpable != 0 {
                    eprintln!("HARDEN-CHILD: PR_GET_DUMPABLE={dumpable} after successful hardening");
                    std::process::exit(1);
                }
                let mut limit = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                #[allow(unsafe_code)]
                unsafe {
                    libc::getrlimit(libc::RLIMIT_CORE, &raw mut limit);
                }
                if limit.rlim_cur != 0 || limit.rlim_max != 0 {
                    eprintln!(
                        "HARDEN-CHILD: RLIMIT_CORE is {}/{} after hardening",
                        limit.rlim_cur, limit.rlim_max
                    );
                    std::process::exit(1);
                }
                // The optional request can be denied independently of sysctl visibility.
                let yama = outcome.ptracer_exception_cleared;
                if mode == "deny_ptracer" {
                    assert!(!yama);
                }
                // The one diagnostic reports the outcome it returned.
                let events = recorder.0.lock().unwrap();
                let reported: Vec<_> = events
                    .iter()
                    .filter(|(_, message, _)| message.contains("process hardening applied"))
                    .collect();
                if reported.len() != 1 || reported[0].0 != tracing::Level::INFO || reported[0].2 != Some(yama) {
                    eprintln!("HARDEN-CHILD: hardening diagnostic {events:?} does not report {outcome:?}");
                    std::process::exit(1);
                }
                eprintln!("HARDEN-CHILD: success path verified (dumpable=0, core limit=0)");
            }
            other => {
                eprintln!("HARDEN-CHILD: unknown mode {other}");
                std::process::exit(1);
            }
        }
    }

    /// `(level, message, ptracer_exception_cleared)` of one event.
    #[cfg(target_os = "linux")]
    type Event = (tracing::Level, String, Option<bool>);

    /// Records every event it receives.
    #[cfg(target_os = "linux")]
    #[derive(Clone, Default)]
    struct EventRecorder(std::sync::Arc<std::sync::Mutex<Vec<Event>>>);

    #[cfg(target_os = "linux")]
    impl tracing::Subscriber for EventRecorder {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _id: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _follows_from: &tracing::span::Id, _to: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            struct Fields {
                message: Option<String>,
                ptracer_exception_cleared: Option<bool>,
            }
            impl tracing::field::Visit for Fields {
                fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
                    if field.name() == "message" {
                        self.message = Some(format!("{value:?}"));
                    }
                }

                fn record_bool(&mut self, field: &tracing::field::Field, value: bool) {
                    if field.name() == "ptracer_exception_cleared" {
                        self.ptracer_exception_cleared = Some(value);
                    }
                }
            }
            let mut fields = Fields {
                message: None,
                ptracer_exception_cleared: None,
            };
            event.record(&mut fields);
            self.0.lock().unwrap().push((
                *event.metadata().level(),
                fields.message.unwrap_or_default(),
                fields.ptracer_exception_cleared,
            ));
        }

        fn enter(&self, _id: &tracing::span::Id) {}

        fn exit(&self, _id: &tracing::span::Id) {}
    }

    #[cfg(target_os = "linux")]
    #[cfg_attr(miri, ignore = "native resource limits and subprocesses")]
    #[test]
    fn request_headroom_accounts_for_shared_pool_pages_and_fallback() {
        let output = run_child("tests::harden_process_child_entry", HARDEN_MODE, "request_headroom");
        let stderr = child_report(&output);
        assert!(stderr.contains("verified request headroom"), "{stderr}");
    }

    #[cfg(target_os = "linux")]
    #[cfg_attr(miri, ignore = "native resource limits and subprocesses")]
    #[test]
    fn fallible_secret_string_handles_os_lock_denial() {
        for mode in ["no_memlock", "no_memlock_clone"] {
            let output = run_child("tests::harden_process_child_entry", HARDEN_MODE, mode);
            let stderr = child_report(&output);
            assert!(stderr.contains("checked fallible lock admission"), "{mode}: {stderr}");
        }
    }

    #[cfg(target_os = "linux")]
    #[cfg_attr(miri, ignore = "native syscalls and subprocesses are outside the Miri model")]
    #[test]
    fn pool_reservation_is_not_charged_to_a_process_that_locks_all_memory() {
        let output = run_child("tests::harden_process_child_entry", HARDEN_MODE, "arena_under_mlockall");
        let stderr = child_report(&output);
        assert!(stderr.contains("arena reservation"), "{stderr}");
    }

    /// Required-protection failure must fail closed: an external policy that
    /// denies `PR_SET_DUMPABLE` stops the service instead of being logged
    /// away while secrets load.
    #[cfg(target_os = "linux")]
    #[cfg_attr(miri, ignore = "native syscalls and subprocesses are outside the Miri model")]
    #[test]
    fn denied_dumpability_fails_closed_in_isolated_child() {
        let output = run_child("tests::harden_process_child_entry", HARDEN_MODE, "deny_dumpable");
        let stderr = child_report(&output);
        assert!(stderr.contains("failed closed"), "{stderr}");
        // What the operator reads names the control and the kernel's reason.
        assert!(stderr.contains("clearing process dumpability failed"), "{stderr}");
        assert!(stderr.contains("Operation not permitted"), "{stderr}");
    }

    /// The first required control fails closed the same way.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[cfg_attr(miri, ignore = "native syscalls and subprocesses are outside the Miri model")]
    #[test]
    fn denied_core_dump_limit_fails_closed_in_isolated_child() {
        let output = run_child("tests::harden_process_child_entry", HARDEN_MODE, "deny_core_limit");
        let stderr = child_report(&output);
        assert!(stderr.contains("failed closed"), "{stderr}");
        assert!(stderr.contains("disabling core dumps"), "{stderr}");
    }

    /// The successful path must actually clear dumpability and the core-dump
    /// limit in the hardened child.
    #[cfg(target_os = "linux")]
    #[cfg_attr(miri, ignore = "native syscalls and subprocesses are outside the Miri model")]
    #[test]
    fn successful_hardening_clears_dumpability_in_isolated_child() {
        for mode in ["check_success", "deny_ptracer"] {
            let output = run_child("tests::harden_process_child_entry", HARDEN_MODE, mode);
            let stderr = child_report(&output);
            assert!(stderr.contains("success path verified"), "{stderr}");
        }
    }

    /// The process-wide no-swap policy must actually lock pages, not merely
    /// return success. Runs in an isolated child (mlockall is process-global).
    ///
    /// With a sufficient memlock budget the child asserts that ordinary
    /// writable mappings carry the `lo` (locked) VmFlag afterwards. Under a
    /// constrained budget (common in test environments: 8 MiB hard limits) the
    /// call must fail closed with a resource/permission error while per-region
    /// guarded pages stay unswappable – proving the locking machinery
    /// itself, not just a ulimit.
    #[cfg(target_os = "linux")]
    #[cfg_attr(miri, ignore = "native syscalls and subprocesses are outside the Miri model")]
    #[test]
    fn lock_all_memory_locks_pages_in_isolated_child() {
        const CHILD_ENV: &str = "GUARDED_MEMORY_LOCK_CHILD";
        if std::env::var(CHILD_ENV).is_ok() {
            match lock_all_memory() {
                Ok(()) => {
                    let smaps = std::fs::read_to_string("/proc/self/smaps").expect("read smaps");
                    let mut current_rw = false;
                    let mut locked_rw_mappings = 0usize;
                    for line in smaps.lines() {
                        if line.starts_with("VmFlags:") {
                            if current_rw && line.split_whitespace().any(|flag| flag == "lo") {
                                locked_rw_mappings += 1;
                            }
                            current_rw = false;
                        } else if line.contains(" rw-p ") {
                            current_rw = true;
                        }
                    }
                    if locked_rw_mappings == 0 {
                        eprintln!("HARDEN-CHILD: no writable mapping carries the locked VmFlag");
                        std::process::exit(1);
                    }
                    eprintln!("HARDEN-CHILD: {locked_rw_mappings} writable mappings locked");
                }
                Err(error) => {
                    // Constrained memlock budget: the process-wide policy must
                    // fail closed rather than silently leave pages pageable,
                    // with the OS error on the chain the caller reads.
                    let raw = std::error::Error::source(&error)
                        .and_then(|source| source.downcast_ref::<std::io::Error>())
                        .and_then(std::io::Error::raw_os_error)
                        .unwrap_or(0);
                    if raw != libc::ENOMEM && raw != libc::EPERM {
                        eprintln!("HARDEN-CHILD: unexpected lock_all_memory error: {error}");
                        std::process::exit(1);
                    }
                    // Anonymous pages must carry `lo`; secretmem is inherently
                    // unswappable and newer kernels do not mark its VMA locked.
                    // Verify the actual backing, not just allocation metadata.
                    let mut source = [0x77u8; 32];
                    let guarded = GuardedKey::new(&mut source);
                    let address = guarded.read().as_bytes().as_ptr() as usize;
                    let smaps = std::fs::read_to_string("/proc/self/smaps").expect("read smaps");
                    let mut in_mapping = false;
                    let mut locked = false;
                    let mut secretmem = false;
                    for line in smaps.lines() {
                        if let Some((start, end)) = parse_smaps_range(line) {
                            in_mapping = start <= address && address < end;
                            secretmem = in_mapping && line.ends_with("/secretmem (deleted)");
                            continue;
                        }
                        if in_mapping && line.starts_with("VmFlags:") {
                            locked = line.split_whitespace().any(|flag| flag == "lo");
                            break;
                        }
                    }
                    if !locked && !secretmem {
                        eprintln!("HARDEN-CHILD: guarded key page is not locked under a constrained budget");
                        std::process::exit(1);
                    }
                    eprintln!(
                        "HARDEN-CHILD: process-wide lock unavailable (errno {raw}); guarded page locked; reported as: {error}"
                    );
                }
            }
            std::process::exit(0);
        }

        let output = run_child("tests::lock_all_memory_locks_pages_in_isolated_child", CHILD_ENV, "1");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success()
                && (stderr.contains("writable mappings locked") || stderr.contains("guarded page locked")),
            "child must verify actual page locking:\n{stderr}"
        );
        if stderr.contains("process-wide lock unavailable") {
            // The refusal is reported to the caller, with the kernel's reason.
            assert!(stderr.contains("locking all process memory failed"), "{stderr}");
        }
    }

    struct TestSubscriber(fn());

    const PANICKING_SUBSCRIBER: TestSubscriber = TestSubscriber(|| panic!("injected subscriber failure"));

    impl tracing::Subscriber for TestSubscriber {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _id: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _follows_from: &tracing::span::Id, _to: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            if event.metadata().target().starts_with("guarded_memory") {
                (self.0)();
            }
        }

        fn enter(&self, _id: &tracing::span::Id) {}

        fn exit(&self, _id: &tracing::span::Id) {}
    }

    /// Construction under a panicking subscriber must still complete, wipe the
    /// caller's source, and produce a usable guarded copy.
    #[test]
    fn panicking_subscriber_cannot_skip_source_wipe() {
        let mut source = [0xa5u8; 32];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tracing::subscriber::with_default(PANICKING_SUBSCRIBER, || {
                let guarded = GuardedBytes::new(&mut source);
                assert_eq!(guarded.read().as_bytes(), &[0xa5u8; 32]);
            });
        }));
        assert!(
            result.is_ok(),
            "a panicking subscriber must not unwind construction cleanup"
        );
        assert_eq!(source, [0u8; 32], "caller source must be zeroized");
    }

    #[test]
    fn panicking_subscriber_cannot_interrupt_emergency_zeroize() {
        let guarded = GuardedBytes::from_vec(vec![0xa5; 32]);
        tracing::subscriber::with_default(PANICKING_SUBSCRIBER, || guarded.emergency_zeroize());
        assert_eq!(guarded.read().as_bytes(), &[0; 32]);
    }

    /// Dropping under a panicking subscriber must still wipe and unmap the
    /// guarded region: the mapping must no longer exist afterwards.
    #[cfg(target_os = "linux")]
    #[cfg_attr(miri, ignore = "native syscalls and subprocesses are outside the Miri model")]
    #[test]
    fn panicking_subscriber_cannot_skip_drop_wipe_and_unmap() {
        // Another test could reuse the unmapped address before the check.
        const CHILD: &str = "GUARDED_MEMORY_VERIFY_UNMAP";
        if std::env::var_os(CHILD).is_none() {
            let output = run_child(
                "tests::panicking_subscriber_cannot_skip_drop_wipe_and_unmap",
                CHILD,
                "1",
            );
            assert!(child_report(&output).contains("unmap verified"));
            return;
        }
        let guarded = GuardedBytes::from_vec(vec![0xa5u8; 32]);
        let address = guarded.read().as_ptr() as usize;
        drop(guarded.read());
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            tracing::subscriber::with_default(PANICKING_SUBSCRIBER, || drop(guarded));
        }));
        assert!(
            result.is_ok(),
            "a panicking subscriber must not unwind secure destruction"
        );

        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        assert!(
            !maps
                .lines()
                .filter_map(parse_smaps_range)
                .any(|(start, end)| (start..end).contains(&address))
        );
        eprintln!("unmap verified");
    }

    /// A panic inside a user closure must not leave the page readable or the
    /// canaries broken: normal reads work afterwards.
    #[test]
    fn panic_in_user_closure_restores_protection() {
        let mut source = [0x5au8; 16];
        let mut guarded = GuardedBytes::new(&mut source);
        assert_eq!(source, [0u8; 16]);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            guarded.with_bytes_mut(|bytes| {
                let _ = bytes;
                panic!("user closure failure");
            });
        }));
        assert!(result.is_err(), "the user closure panic must propagate");
        assert_eq!(guarded.read().as_bytes(), &[0x5au8; 16]);
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn fatal_abort_is_independent_of_diagnostics() {
        use std::io::Write;
        use std::os::fd::AsRawFd;
        use std::os::unix::process::ExitStatusExt;
        use std::process::Stdio;

        const CHILD_MODE: &str = "GUARDED_MEMORY_ABORT_CHILD";
        if let Ok(mode) = std::env::var(CHILD_MODE) {
            // A stuck child exits with SIGALRM instead of hanging the runner.
            #[allow(unsafe_code)]
            unsafe {
                libc::alarm(5);
            }
            // Allocate before any subscriber is installed: allocation emits a
            // diagnostic event, and the point of this child is the fatal path
            // alone.
            let mut trigger = GuardedBytes::from_slice(b"trigger");
            let fail = |trigger: &mut GuardedBytes| {
                let write = trigger.write();
                // SAFETY: the write guard exposes the whole frame read/write, and the
                // leading canary is the `CANARY_LEN` bytes before the first secret byte.
                #[allow(unsafe_code)]
                unsafe {
                    *write.bytes.region.secret_ptr().sub(CANARY_LEN) ^= 0xff;
                }
                drop(write);
            };
            match mode.as_str() {
                "panic" => tracing::subscriber::with_default(PANICKING_SUBSCRIBER, || fail(&mut trigger)),
                "stall" => tracing::subscriber::with_default(
                    TestSubscriber(|| {
                        loop {
                            std::thread::park();
                        }
                    }),
                    || fail(&mut trigger),
                ),
                "stderr" => fail(&mut trigger),
                _ => panic!("unexpected child mode"),
            }
            return;
        }

        // Keep the reader open and idle so even a one-byte write to fd 2 blocks.
        let (_reader, mut writer) = std::io::pipe().unwrap();
        #[allow(unsafe_code)]
        let capacity = unsafe { libc::fcntl(writer.as_raw_fd(), libc::F_GETPIPE_SZ) };
        assert!(capacity > 0);
        writer.write_all(&vec![0; capacity as usize]).unwrap();

        for (mode, stderr) in [
            ("panic", Stdio::piped()),
            ("stall", Stdio::piped()),
            ("stderr", writer.into()),
        ] {
            let output = run_child_with(
                "tests::fatal_abort_is_independent_of_diagnostics",
                CHILD_MODE,
                mode,
                stderr,
            );
            assert_eq!(output.status.signal(), Some(libc::SIGABRT), "{mode}: {}", output.status);
            assert!(output.stderr.is_empty(), "{mode}: fatal path wrote to stderr");
        }
    }

    /// Corrupt the leading canary of a value at rest, the way a write from
    /// outside the process would: no guard is outstanding, so no guard's own
    /// integrity check has run yet.
    #[cfg(all(target_os = "linux", not(miri)))]
    fn corrupt_leading_canary_at_rest(value: &mut GuardedBytes) {
        value.region.unprotect_write();
        // SAFETY: the write exposure covers the whole frame, and the leading
        // canary is the `CANARY_LEN` bytes before the first secret byte.
        #[allow(unsafe_code)]
        unsafe {
            *value.region.secret_ptr().sub(CANARY_LEN) ^= 0xff;
        }
        value.settle();
    }

    /// Dirty the zero padding after a short transient secret, as a stray
    /// pointer into the pooled page would.
    #[cfg(all(target_os = "linux", not(miri)))]
    fn dirty_padding(value: &mut GuardedBytes, len: usize) {
        value.region.unprotect_write();
        // SAFETY: the frame holds `len` secret bytes, then padding up to the
        // slot capacity, which is at least one byte for a 20-byte secret.
        #[allow(unsafe_code)]
        unsafe {
            *value.region.secret_ptr().add(len) = 1;
        }
        value.settle();
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    const CORRUPTION_MODE: &str = "GUARDED_MEMORY_CORRUPTION_CHILD";

    /// Child entry for the integrity checks. Each mode damages a frame and
    /// then takes the access whose check must catch it; none returns.
    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn corruption_detection_child_entry() {
        let Ok(mode) = std::env::var(CORRUPTION_MODE) else {
            return; // parent's own run: nothing to do
        };
        // A stuck child exits with SIGALRM instead of hanging the runner.
        #[allow(unsafe_code)]
        unsafe {
            libc::alarm(5);
        }

        let escaped = |what: &str| -> ! {
            eprintln!("CORRUPTION-CHILD: {what} did not detect the damage");
            std::process::exit(1);
        };
        match mode.as_str() {
            // A write scope checks the frame before handing out the bytes.
            "write_entry" => {
                let mut value = GuardedBytes::from_slice(b"checked when a write scope opens");
                corrupt_leading_canary_at_rest(&mut value);
                value.with_bytes_mut(|bytes| {
                    let _ = bytes;
                });
                escaped("the write scope");
            }
            // A dedicated value is inaccessible at rest, so its frame is
            // checked when each read ends, not when it starts.
            "read_end" => {
                let mut value = GuardedBytes::from_slice(b"checked when the read ends");
                corrupt_leading_canary_at_rest(&mut value);
                let read = value.read();
                assert_eq!(read.as_bytes(), b"checked when the read ends");
                drop(read);
                escaped("the end of the read");
            }
            // A resident value is readable at rest, so it is checked when a
            // read starts: the damaged secret is never handed out.
            "resident_read_start" => {
                let mut value = GuardedBytes::from_slice(b"checked when the resident read starts").into_resident();
                corrupt_leading_canary_at_rest(&mut value);
                let _read = value.read();
                escaped("the start of a resident read");
            }
            // A pooled slot is readable for its whole life and is checked at
            // both ends of a read; its padding belongs to the frame too.
            "pooled_read_start" => {
                let mut value = GuardedBytes::try_zeroed_transient(20).unwrap();
                dirty_padding(&mut value, 20);
                let _read = value.read();
                escaped("the start of a pooled read");
            }
            "pooled_read_end" => {
                let value = GuardedBytes::try_zeroed_transient(20).unwrap();
                let read = value.read();
                // SAFETY: a pooled slot stays writable while it lives, and the
                // byte after a 20-byte secret is padding inside the frame.
                #[allow(unsafe_code)]
                unsafe {
                    *value.region.secret_ptr().add(20) = 1;
                }
                drop(read);
                escaped("the end of a pooled read");
            }
            // Teardown checks before it wipes.
            "drop" => {
                let mut value = GuardedBytes::from_slice(b"checked at teardown");
                corrupt_leading_canary_at_rest(&mut value);
                drop(value);
                escaped("teardown");
            }
            // Wiping under a live reader means the owner's reader accounting is
            // wrong; that is fatal rather than raced.
            "zeroize_under_read" => {
                let value = GuardedBytes::from_slice(b"never wipe under a reader");
                let _read = value.read();
                value.emergency_zeroize();
                escaped("zeroize under a read guard");
            }
            other => {
                eprintln!("CORRUPTION-CHILD: unknown mode {other}");
                std::process::exit(1);
            }
        }
    }

    /// Every access checks the frame and aborts on damage, at the point its
    /// documentation names for each storage, without writing a diagnostic.
    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn damage_is_detected_at_the_documented_point_of_each_access() {
        use std::os::unix::process::ExitStatusExt;
        for mode in [
            "write_entry",
            "read_end",
            "resident_read_start",
            "pooled_read_start",
            "pooled_read_end",
            "drop",
            "zeroize_under_read",
        ] {
            let output = run_child("tests::corruption_detection_child_entry", CORRUPTION_MODE, mode);
            assert_eq!(output.status.signal(), Some(libc::SIGABRT), "{mode}: {}", output.status);
            assert!(output.stderr.is_empty(), "{mode}: the fatal path wrote to stderr");
        }
    }

    /// A fresh Prometheus recorder for this thread, and its handle.
    #[cfg(all(target_os = "linux", not(miri)))]
    fn install_recorder() -> (
        metrics_exporter_prometheus::PrometheusRecorder,
        metrics_exporter_prometheus::PrometheusHandle,
    ) {
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        (recorder, handle)
    }

    /// Scrape, then read the value of the series whose line starts with `prefix`.
    #[cfg(all(target_os = "linux", not(miri)))]
    fn metric(handle: &metrics_exporter_prometheus::PrometheusHandle, prefix: &str) -> Option<f64> {
        record_locked_memory_metrics();
        handle
            .render()
            .lines()
            .find(|rendered| rendered.starts_with(&format!("{prefix} ")))
            .and_then(|rendered| rendered.rsplit(' ').next())
            .and_then(|value| value.parse().ok())
    }

    /// Isolate one lock-admission scenario per fresh process: each lowers a
    /// resource limit or locks memory behind the budget's back.
    #[cfg(all(target_os = "linux", not(miri)))]
    const ADMISSION_MODE: &str = "GUARDED_MEMORY_ADMISSION_CHILD";

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn lock_admission_child_entry() {
        let Ok(mode) = std::env::var(ADMISSION_MODE) else {
            return; // parent's own run: nothing to do
        };
        let escaped = |what: &str| -> ! {
            eprintln!("ADMISSION-CHILD: {what}");
            std::process::exit(1);
        };
        match mode.as_str() {
            "cold_start" => {
                set_memlock_limit(2);
                // A failed first charge must leave initialization retryable.
                let (foreign, len) = lock_foreign_pages(2);
                assert!(crate::fuzzing::with_mmap_fallback(|| GuardedBytes::try_zeroed(32)).is_none());
                // SAFETY: unmapping the still-owned foreign pages also drops their locks.
                #[allow(unsafe_code)]
                unsafe {
                    assert_eq!(libc::munmap(foreign.cast(), len), 0);
                }
                let barrier = std::sync::Barrier::new(16);
                std::thread::scope(|scope| {
                    let threads: Vec<_> = (0..16)
                        .map(|_| {
                            scope.spawn(|| {
                                barrier.wait();
                                crate::fuzzing::with_mmap_fallback(|| GuardedBytes::try_zeroed_transient(32))
                            })
                        })
                        .collect();
                    let values: Vec<_> = threads.into_iter().map(|t| t.join().unwrap().unwrap()).collect();
                    assert!(values.iter().all(|v| matches!(v.region, Storage::Pooled(_))));
                });
                eprintln!("cold start verified");
            }
            "reclaim" => {
                set_memlock_limit(2);
                crate::fuzzing::with_mmap_fallback(|| {
                    let mut first = GuardedBytes::try_zeroed_transient(32).unwrap();
                    first.with_bytes_mut(|bytes| bytes.fill(42));
                    assert!(GuardedBytes::try_zeroed(32).is_none());
                    assert_eq!(&*first.read(), &[42; 32]);
                    drop(first);
                    let second = GuardedBytes::try_zeroed_transient(64).unwrap();
                    assert!(matches!(second.region, Storage::Pooled(_)));
                    assert_eq!(&*second.read(), &[0; 64]);
                    drop(second);
                    drop(GuardedBytes::try_zeroed(32).expect("reclaim a slab for dedicated use"));
                    drop(GuardedBytes::try_zeroed_transient(32).unwrap());
                    drop(GuardedBytes::zeroed(32));
                });
                eprintln!("reclaim verified");
            }
            // Another component has locked memory directly (a C library, or the
            // daemon's own `mlockall`): memguard's budget cannot see it, so the
            // kernel can refuse a charge the budget admitted.
            "foreign_lock" => {
                set_memlock_limit(3);
                let (foreign, len) = lock_foreign_pages(2);
                let (recorder, handle) = install_recorder();
                let _recorder = metrics::set_default_local_recorder(&recorder);
                // The fallback takes the last lockable page for its canary key.
                let refused = crate::fuzzing::with_mmap_fallback(|| {
                    (
                        GuardedBytes::try_zeroed(32).is_none(),
                        GuardedBytes::try_zeroed_transient(32).is_none(),
                        GuardedKey::<4896>::try_zeroed().is_none(),
                        SecretString::try_from_borrowed("sample").is_none(),
                    )
                });
                if refused != (true, true, true, true) {
                    escaped("a kernel refusal did not reach every fallible constructor");
                }
                // Each refusal is counted under the placement that was refused;
                // the transient miss is counted before its dedicated attempt.
                let page = platform::page_size();
                for (series, expected) in [
                    ("guarded_memory_locked_bytes{placement=\"dedicated\"}", page as f64),
                    ("guarded_memory_locked_bytes{placement=\"pool\"}", 0.0),
                    ("guarded_memory_locked_bytes{placement=\"fallback\"}", 0.0),
                    ("guarded_memory_allocation_failures_total{placement=\"dedicated\"}", 3.0),
                    ("guarded_memory_allocation_failures_total{placement=\"pool\"}", 1.0),
                    ("guarded_memory_allocation_failures_total{placement=\"fallback\"}", 1.0),
                    ("guarded_memory_transient_fallbacks_total", 1.0),
                ] {
                    if metric(&handle, series) != Some(expected) {
                        escaped(&format!("{series} does not read {expected}"));
                    }
                }
                // Once the foreign lock is gone the same constructors recover,
                // and a transient value is back in the pool.
                // SAFETY: `foreign` still names the mapping this test locked.
                #[allow(unsafe_code)]
                unsafe {
                    assert_eq!(libc::munlock(foreign.cast(), len), 0);
                    assert_eq!(libc::munmap(foreign.cast(), len), 0);
                }
                let value = GuardedBytes::try_zeroed_transient(32).unwrap();
                if !matches!(value.region, Storage::Pooled(_)) {
                    escaped("a transient value did not return to the pool");
                }
                eprintln!("ADMISSION-CHILD: fallible constructors refuse what the kernel will not lock");
            }
            // The same refusal under a required allocation is fatal.
            "foreign_lock_required" => {
                set_memlock_limit(3);
                let (_foreign, _len) = lock_foreign_pages(2);
                crate::fuzzing::with_mmap_fallback(|| {
                    let _ = GuardedKey::<32>::zeroed();
                });
                escaped("a required allocation survived a refused lock");
            }
            // A pool page the kernel will not lock is returned inaccessible
            // and serves the next commit once it can be locked.
            "transient_page_refused" => {
                set_memlock_limit(4);
                let page = platform::page_size();
                let outcome = crate::fuzzing::with_mmap_fallback(|| {
                    let first = GuardedBytes::try_zeroed_transient(32).unwrap();
                    assert!(matches!(first.region, Storage::Pooled(_)));
                    let chunk_page = first.read().as_ptr().addr() & !(page - 1);
                    let (foreign, len) = lock_foreign_pages(2);
                    // The next size class needs a new page: the kernel refuses its lock.
                    if GuardedBytes::try_zeroed_transient(100).is_some() {
                        escaped("a pool page was committed past the locked-memory limit");
                    }
                    let (perms, flags) = mapping_of(chunk_page + page);
                    if !perms.starts_with("---") || flags.split_whitespace().any(|flag| flag == "lo") {
                        escaped("a refused pool page stayed usable");
                    }
                    // SAFETY: `foreign` still names the mapping this test locked.
                    #[allow(unsafe_code)]
                    unsafe {
                        assert_eq!(libc::munlock(foreign.cast(), len), 0);
                        assert_eq!(libc::munmap(foreign.cast(), len), 0);
                    }
                    let again = GuardedBytes::try_zeroed_transient(100).unwrap();
                    let slot_page = again.read().as_ptr().addr() & !(page - 1);
                    (again, slot_page, chunk_page)
                });
                let (again, slot_page, chunk_page) = outcome;
                if slot_page != chunk_page + page {
                    escaped("the refused page did not serve the next commit");
                }
                again.with_bytes(|bytes| {
                    if !bytes.iter().all(|&byte| byte == 0) {
                        escaped("a recommitted pool page is not zero-filled");
                    }
                });
                eprintln!("ADMISSION-CHILD: refused pool page returned inaccessible and reused");
            }
            // The figure permit budgets are computed from is the charge its
            // allocation adds, at the page boundary where it steps.
            "locked_bytes_report" => {
                let (recorder, handle) = install_recorder();
                let _recorder = metrics::set_default_local_recorder(&recorder);
                let line = "guarded_memory_locked_bytes{placement=\"dedicated\"}";
                let warm = GuardedBytes::try_zeroed(1).unwrap();
                let before = metric(&handle, line).unwrap_or(f64::NAN);
                let page = platform::page_size();
                for len in [
                    0,
                    1,
                    page - 2 * CANARY_LEN,
                    page - 2 * CANARY_LEN + 1,
                    page - 2 * CANARY_LEN + 2,
                    2 * page - 2 * CANARY_LEN,
                    2 * page - 2 * CANARY_LEN + 1,
                ] {
                    let Some(expected) = GuardedBytes::locked_bytes_for_len(len) else {
                        escaped("a reportable length");
                    };
                    let value = GuardedBytes::try_zeroed(len).unwrap();
                    let added = metric(&handle, line).unwrap_or(f64::NAN) - before;
                    if added != expected as f64 {
                        escaped("the charge differs from locked_bytes_for_len");
                    }
                    drop(value);
                    if metric(&handle, line) != Some(before) {
                        escaped("a released charge is still counted");
                    }
                }
                drop(warm);
                eprintln!("ADMISSION-CHILD: locked bytes reported equal the charge");
            }
            // The kernel can refuse the full reservation (here: no address
            // space left for it); the pool then reserves less and still serves.
            "arena_refused" => {
                let status = std::fs::read_to_string("/proc/self/status").unwrap();
                let vm_size_kb = status
                    .lines()
                    .find_map(|line| line.strip_prefix("VmSize:"))
                    .unwrap()
                    .trim()
                    .trim_end_matches("kB")
                    .trim()
                    .parse::<u64>()
                    .unwrap();
                // Room for everything except the 4096-page reservation.
                let limit = libc::rlimit {
                    rlim_cur: (vm_size_kb + 12 * 1024) * 1024,
                    rlim_max: (vm_size_kb + 12 * 1024) * 1024,
                };
                // SAFETY: constrain only this isolated child's address space.
                #[allow(unsafe_code)]
                unsafe {
                    assert_eq!(libc::setrlimit(libc::RLIMIT_AS, &raw const limit), 0);
                }
                let value = GuardedBytes::try_zeroed_transient(32).unwrap();
                let pages = pool::reserved_pages().unwrap_or(0);
                if !matches!(value.region, Storage::Pooled(_))
                    || !(pool::MIN_ARENA_PAGES..pool::ARENA_PAGES).contains(&pages)
                    || pages * platform::page_size() > transient_arena_locked_bytes()
                {
                    escaped("the reservation was not halved");
                }
                eprintln!("ADMISSION-CHILD: arena reservation halved to {pages} pages");
            }
            other => {
                eprintln!("ADMISSION-CHILD: unknown mode {other}");
                std::process::exit(1);
            }
        }
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn concurrent_first_use_only_needs_one_canary_page() {
        let output = run_child("tests::lock_admission_child_entry", ADMISSION_MODE, "cold_start");
        assert!(child_report(&output).contains("cold start verified"));
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn idle_slab_pages_yield_to_other_classes_and_dedicated_requests() {
        let output = run_child("tests::lock_admission_child_entry", ADMISSION_MODE, "reclaim");
        assert!(child_report(&output).contains("reclaim verified"));
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn a_kernel_lock_refusal_reaches_the_fallible_constructors_and_lifts() {
        let output = run_child("tests::lock_admission_child_entry", ADMISSION_MODE, "foreign_lock");
        let stderr = child_report(&output);
        assert!(stderr.contains("refuse what the kernel will not lock"), "{stderr}");
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn a_required_allocation_aborts_when_the_kernel_refuses_its_lock() {
        use std::os::unix::process::ExitStatusExt;
        let output = run_child(
            "tests::lock_admission_child_entry",
            ADMISSION_MODE,
            "foreign_lock_required",
        );
        assert_eq!(output.status.signal(), Some(libc::SIGABRT), "{}", output.status);
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn a_refused_pool_page_is_returned_inaccessible_and_serves_the_next_commit() {
        let output = run_child(
            "tests::lock_admission_child_entry",
            ADMISSION_MODE,
            "transient_page_refused",
        );
        let stderr = child_report(&output);
        assert!(stderr.contains("refused pool page returned inaccessible"), "{stderr}");
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn locked_bytes_for_len_is_the_charge_a_dedicated_allocation_adds() {
        let output = run_child(
            "tests::lock_admission_child_entry",
            ADMISSION_MODE,
            "locked_bytes_report",
        );
        let stderr = child_report(&output);
        assert!(stderr.contains("locked bytes reported equal the charge"), "{stderr}");
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn the_arena_reservation_halves_when_the_kernel_refuses_its_full_size() {
        let output = run_child("tests::lock_admission_child_entry", ADMISSION_MODE, "arena_refused");
        let stderr = child_report(&output);
        assert!(stderr.contains("arena reservation halved to"), "{stderr}");
    }

    #[test]
    fn secret_string_accepts_only_utf8_from_a_guarded_buffer() {
        let text = SecretString::try_from_utf8(GuardedBytes::from_slice("guarded 雪".as_bytes())).unwrap();
        assert_eq!(text.expose_secret().as_str(), "guarded 雪");
        assert!(SecretString::try_from_utf8(GuardedBytes::from_slice(&[0xff])).is_err());
    }

    #[test]
    fn guarded_bytes_can_transfer_an_owned_read_to_a_transport() {
        let guarded = GuardedBytes::from_slice(b"transport bytes");
        let owner = guarded.into_owned_read();
        assert_eq!(owner.as_ref(), b"transport bytes");
    }

    #[test]
    fn guarded_bytes_roundtrip_and_zeroizes_source() {
        let mut source = b"secret bytes".to_vec();
        let guarded = GuardedBytes::new(&mut source);
        assert_eq!(source, vec![0u8; 12]);
        assert_eq!(guarded.read().as_bytes(), b"secret bytes");

        let owned = GuardedBytes::from_vec(b"owned secret".to_vec());
        assert_eq!(owned.read().as_bytes(), b"owned secret");
        let fallible = GuardedBytes::try_from_vec(b"fallible secret".to_vec()).unwrap();
        assert_eq!(fallible.read().as_bytes(), b"fallible secret");
    }

    #[test]
    fn guarded_bytes_zeroed_supports_in_place_initialization() {
        assert!(GuardedBytes::try_zeroed(usize::MAX).is_none());
        let page = platform::page_size();
        // Lengths whose frame ends exactly at a page edge, one byte before it
        // and one byte past it, so both canaries land on each side of the edge.
        for len in [
            0,
            1,
            4097,
            page - 2 * CANARY_LEN - 1,
            page - 2 * CANARY_LEN,
            page - 2 * CANARY_LEN + 1,
        ] {
            let mut guarded = GuardedBytes::try_zeroed(len).expect("guarded allocation");
            assert_eq!(guarded.len(), len);
            guarded.with_bytes_mut(|bytes| {
                assert!(bytes.iter().all(|&byte| byte == 0));
                bytes.fill(42);
            });
            guarded.with_bytes(|bytes| assert!(bytes.iter().all(|&byte| byte == 42)));
        }
    }

    #[test]
    fn zeroed_buffers_support_in_place_initialization() {
        let mut bytes = GuardedBytes::zeroed(6);
        assert_eq!(bytes.read().as_bytes(), &[0; 6]);
        assert!(GuardedBytes::zeroed(0).is_empty());

        let mut key = GuardedKey::<6>::zeroed();
        assert_eq!(key.read().as_bytes(), &[0; 6]);
        key.with_key_bytes_mut(|key| key.copy_from_slice(b"secret"));
        bytes.with_bytes_mut(|bytes| key.with_key_bytes(|key| bytes.copy_from_slice(key)));
        assert_eq!(bytes.read().as_bytes(), b"secret");
    }

    /// The scoped guards hand the secret out through their `Deref` impls as
    /// well as their accessors.
    #[test]
    fn guard_derefs_expose_the_secret() {
        let mut bytes = GuardedBytes::zeroed(6);
        {
            let mut write = bytes.write();
            assert_eq!(&*write, &[0; 6]);
            write.copy_from_slice(&[1, 2, 3, 4, 5, 6]);
            assert_eq!(write.as_bytes_mut(), &[1, 2, 3, 4, 5, 6]);
        }
        assert_eq!(&*bytes.read(), &[1, 2, 3, 4, 5, 6]);

        let mut key = GuardedKey::<6>::zeroed();
        {
            let mut write = key.write();
            assert_eq!(&*write, &[0; 6]);
            assert_eq!(write.as_bytes_mut(), &[0; 6]);
            write.copy_from_slice(&[1, 2, 3, 4, 5, 6]);
            assert_eq!(&*write, &[1, 2, 3, 4, 5, 6]);
        }
        let read = key.read();
        assert_eq!(&*read, &[1, 2, 3, 4, 5, 6]);
        assert_eq!(read.len(), 6);
    }

    #[test]
    fn a_fallibly_allocated_key_transfers_its_region_without_a_copy() {
        let mut key = GuardedKey::<6>::try_zeroed().unwrap();
        assert_eq!(key.read().as_bytes(), &[0; 6]);
        key.with_key_bytes_mut(|bytes| bytes.copy_from_slice(b"secret"));
        let instance = key.bytes.instance_id;
        let bytes = key.into_guarded_bytes();
        assert_eq!(bytes.instance_id, instance);
        assert_eq!(bytes.read().as_bytes(), b"secret");
    }

    #[test]
    fn transient_values_support_every_access_path_in_the_pool() {
        let mut key = GuardedKey::<32>::try_zeroed_transient().unwrap();
        assert!(matches!(key.bytes.region, Storage::Pooled(_)));
        assert_eq!(key.read().as_bytes(), &[0; 32]);
        key.with_key_bytes_mut(|bytes| bytes.fill(0x42));

        let mut encoded = GuardedBytes::try_zeroed_transient(32).unwrap();
        key.with_key_bytes(|bytes| encoded.with_bytes_mut(|out| out.copy_from_slice(bytes)));
        let token = SecretString::try_from_utf8(encoded).unwrap();
        assert!(
            matches!(token.bytes.region, Storage::Pooled(_)),
            "conversion keeps the slot"
        );
        assert_eq!(token.expose_secret().as_str(), "B".repeat(32));

        let mut password = SecretString::try_from_borrowed_transient("correct horse").unwrap();
        let outer = password.expose_secret();
        let inner = password.expose_secret();
        assert_eq!((outer.as_str(), inner.as_str()), ("correct horse", "correct horse"));
        drop((outer, inner));
        let input = serde::de::value::BorrowedStrDeserializer::<serde::de::value::Error>::new("correct horse");
        let decoded = plaintext::transient::deserialize(input).unwrap();
        assert!(matches!(decoded.bytes.region, Storage::Pooled(_)));
        assert_eq!(decoded, password);
        let copy = password.try_clone_transient().unwrap();
        assert!(matches!(copy.bytes.region, Storage::Pooled(_)));
        assert_eq!(password, copy);
        password.zeroize();
        assert_eq!(password.expose_secret().as_bytes(), &[0; 13]);
        assert_eq!(copy.expose_secret().as_str(), "correct horse");
        assert!(SecretString::try_from_borrowed_transient("").unwrap().is_empty());
        let owned = SecretString::try_from_owned_transient(String::from("bearer")).unwrap();
        assert!(matches!(owned.bytes.region, Storage::Pooled(_)));
        assert_eq!(owned.expose_secret().as_str(), "bearer");
    }

    #[test]
    fn transient_and_dedicated_string_constructors_preserve_placement() {
        use serde::de::value::{Error, SeqDeserializer, StringDeserializer};

        let parts = &["prefix", "é"];
        let dedicated = SecretString::try_concat(parts).unwrap();
        let transient = SecretString::try_concat_transient(parts).unwrap();
        assert!(matches!(dedicated.bytes.region, Storage::Dedicated(_)));
        assert!(matches!(transient.bytes.region, Storage::Pooled(_)));
        assert!(transient.with_secret(|value| value == "prefixé"));
        assert_eq!(dedicated, transient);
        assert!(SecretString::try_concat(&[]).unwrap().is_empty());

        let input = || StringDeserializer::<Error>::new(String::from("prefixé"));
        let cached = SecretString::deserialize(input()).unwrap();
        let request = plaintext::transient::deserialize(input()).unwrap();
        assert!(matches!(cached.bytes.region, Storage::Dedicated(_)));
        assert!(matches!(request.bytes.region, Storage::Pooled(_)));
        assert_eq!(cached, request);

        let list = SeqDeserializer::<_, Error>::new(parts.iter().copied());
        let codes = plaintext::transient::deserialize_list(list).unwrap();
        assert_eq!(codes.len(), parts.len());
        for (code, part) in codes.iter().zip(parts) {
            assert!(matches!(code.bytes.region, Storage::Pooled(_)));
            assert!(code.with_secret(|text| text == *part));
        }
    }

    /// The plaintext adapters carry the credential in both directions, and a
    /// non-string input is refused before any guarded copy is made.
    #[test]
    fn plaintext_adapters_carry_the_credential_in_both_directions() {
        #[derive(serde::Serialize, serde::Deserialize)]
        struct Request {
            #[serde(with = "plaintext::transient")]
            password: SecretString,
            #[serde(
                serialize_with = "plaintext::serialize_option",
                deserialize_with = "plaintext::transient::deserialize_option"
            )]
            recovery: Option<SecretString>,
        }
        let request = Request {
            password: SecretString::from("correct horse"),
            recovery: Some(SecretString::from("backup code")),
        };
        let json = serde_json::to_string(&request).unwrap();
        assert_eq!(json, r#"{"password":"correct horse","recovery":"backup code"}"#);
        let back: Request = serde_json::from_str(&json).unwrap();
        assert_eq!(back.password, request.password);
        assert_eq!(back.recovery, request.recovery);
        assert!(matches!(back.password.bytes.region, Storage::Pooled(_)));
        assert!(matches!(
            back.recovery.as_ref().unwrap().bytes.region,
            Storage::Pooled(_)
        ));
        let absent: Request = serde_json::from_str(r#"{"password":"pw","recovery":null}"#).unwrap();
        assert!(absent.recovery.is_none());
        assert_eq!(
            serde_json::to_string(&Request {
                password: SecretString::from("pw"),
                recovery: None,
            })
            .unwrap(),
            r#"{"password":"pw","recovery":null}"#
        );

        #[derive(serde::Serialize)]
        struct List {
            #[serde(serialize_with = "plaintext::serialize_list")]
            items: Vec<SecretString>,
        }
        assert_eq!(
            serde_json::to_string(&List {
                items: vec![SecretString::from("a"), SecretString::from("b")],
            })
            .unwrap(),
            r#"{"items":["a","b"]}"#
        );

        for rejected in ["1", "true", "[]"] {
            let error = serde_json::from_str::<SecretString>(rejected).unwrap_err();
            assert_eq!(error.classify(), serde_json::error::Category::Data, "{rejected}");
            assert!(error.to_string().contains("a UTF-8 secret string"), "{error}");
            let error = serde_json::from_str::<Option<SecretString>>(rejected).unwrap_err();
            assert_eq!(error.classify(), serde_json::error::Category::Data, "{rejected}");
        }
    }

    #[test]
    fn a_dropped_transient_value_leaves_its_slot_zeroed_for_the_next_owner() {
        // Each round reuses the slot the previous value just released.
        for round in 0..64u8 {
            let mut value = GuardedBytes::try_zeroed_transient(300).unwrap();
            assert!(value.read().iter().all(|byte| *byte == 0), "round {round}");
            value.with_bytes_mut(|bytes| bytes.fill(round | 0x80));
        }
    }

    #[test]
    fn borrowed_key_and_bytes_copy_without_mutating_the_source() {
        let source = *b"secret";
        let key = GuardedKey::from_slice(&source);
        let bytes = GuardedBytes::from_slice(&source);
        assert_eq!(key.read().as_bytes(), &source);
        assert_eq!(bytes.read().as_bytes(), &source);
    }

    #[test]
    fn guarded_bytes_zeroize_preserves_canaries() {
        let mut source = b"clear me".to_vec();
        let mut guarded = GuardedBytes::new(&mut source);
        guarded.zeroize();
        assert_eq!(guarded.read().as_bytes(), vec![0u8; 8].as_slice());
    }

    #[test]
    fn guarded_bytes_mutable_access_updates_in_place() {
        let mut source = b"secret bytes".to_vec();
        let mut guarded = GuardedBytes::new(&mut source);
        guarded.with_bytes_mut(|bytes| bytes[..6].copy_from_slice(b"public"));
        assert_eq!(guarded.read().as_bytes(), b"public bytes");
    }

    #[test]
    fn secret_string_roundtrip_and_redaction() {
        let secret = SecretString::from("smtp-secret");
        assert_eq!(secret.expose_secret().as_str(), "smtp-secret");
        assert_eq!(secret.len(), 11);
        assert_eq!(secret.with_secret(str::len), 11);
        // The exposed views hand out the text; the owner's and the view's
        // `Debug` do not.
        let exposed = secret.expose_secret();
        assert_eq!(exposed.as_bytes(), b"smtp-secret");
        let text: &str = exposed.as_ref();
        assert_eq!(text, "smtp-secret");
        assert_eq!(exposed.to_string(), "smtp-secret");
        assert_eq!(exposed.len(), 11);
        let shown = format!("{exposed:?}");
        assert!(shown.contains(REDACTED) && !shown.contains("smtp-secret"), "{shown}");
        let shown = format!("{secret:?}");
        assert!(!shown.contains("smtp-secret"));
        assert!(shown.contains(REDACTED));

        // The owned constructors take a `String` as it is, and the fallible
        // one reports a refusal.
        let owned = SecretString::try_from_owned(String::from("owned")).unwrap();
        assert_eq!(owned.expose_secret().as_str(), "owned");
        assert_eq!(SecretString::new(String::from("new")).expose_secret().as_str(), "new");
        assert_eq!(SecretString::new("borrowed").expose_secret().as_str(), "borrowed");
    }

    #[test]
    fn secret_string_supports_mutable_access() {
        let mut secret = SecretString::from("secret");
        {
            let mut exposed = secret.expose_secret_mut();
            exposed.make_ascii_uppercase();
            assert_eq!(exposed.as_mut_str(), "SECRET");
            assert_eq!(exposed.len(), 6);
            let shown = format!("{exposed:?}");
            assert!(shown.contains(REDACTED) && !shown.contains("SECRET"), "{shown}");
        }
        assert_eq!(secret.expose_secret().as_str(), "SECRET");
    }

    /// A clone is an independent allocation, and equality holds only for equal text.
    #[test]
    fn secret_string_clone_and_eq() {
        let mut secret = SecretString::from("same");
        let cloned = secret.clone();
        assert_eq!(secret, cloned);
        secret.expose_secret_mut().make_ascii_uppercase();
        assert_ne!(secret, cloned, "a clone does not share the original's region");
        assert_eq!(cloned.expose_secret().as_str(), "same");
        assert_ne!(secret, SecretString::from("different"));
        assert_ne!(SecretString::from(""), secret);
        // A prefix relation with any length delta is a difference.
        assert_ne!(SecretString::from("same"), SecretString::from("same\0"));
        assert_ne!(SecretString::from("same\0"), SecretString::from("same"));
    }

    #[test]
    fn multiple_keys_independent() {
        let mut k1_bytes = [0x11u8; DEFAULT_KEY_LEN];
        let mut k2_bytes = [0x22u8; DEFAULT_KEY_LEN];
        let k1 = GuardedKey::new(&mut k1_bytes);
        let k2 = GuardedKey::new(&mut k2_bytes);
        assert_eq!(k1.read().as_bytes(), &[0x11u8; DEFAULT_KEY_LEN]);
        assert_eq!(k2.read().as_bytes(), &[0x22u8; DEFAULT_KEY_LEN]);
        drop(k1);
        assert_eq!(k2.read().as_bytes(), &[0x22u8; DEFAULT_KEY_LEN]);
    }

    #[test]
    fn nested_reads_do_not_segfault() {
        let mut bytes = [0xFFu8; DEFAULT_KEY_LEN];
        let key = GuardedKey::new(&mut bytes);
        let g1 = key.read();
        let g2 = key.read();
        assert_eq!(g1.as_bytes(), &[0xFFu8; DEFAULT_KEY_LEN]);
        assert_eq!(g2.as_bytes(), &[0xFFu8; DEFAULT_KEY_LEN]);
        drop(g1);
        assert_eq!(g2.as_bytes(), &[0xFFu8; DEFAULT_KEY_LEN]);
        drop(g2);
        assert_eq!(key.read().as_bytes(), &[0xFFu8; DEFAULT_KEY_LEN]);
    }

    /// Readers on several threads share one exposure; Miri checks the schedules,
    /// this checks the count transition under real parallelism.
    #[test]
    fn concurrent_readers_keep_one_dedicated_value_intact() {
        let guarded = GuardedBytes::from_vec(vec![0x3cu8; 48]);
        let rounds = if cfg!(miri) { 20 } else { 2_000 };
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..rounds {
                        let read = guarded.read();
                        std::thread::yield_now();
                        assert!(read.iter().all(|&byte| byte == 0x3c));
                        drop(read);
                        guarded.with_bytes(|bytes| assert_eq!(bytes.len(), 48));
                    }
                });
            }
        });
        assert_eq!(guarded.read().as_bytes(), &[0x3cu8; 48]);
    }

    /// The same transition under a whole-page slot, whose span the pool, not a
    /// mapping of its own, supplies: readers on several threads share one
    /// exposure and the value comes through intact.
    #[test]
    fn concurrent_readers_keep_one_page_slot_intact() {
        let page = platform::page_size();
        let mut guarded = GuardedBytes::try_zeroed_transient(2 * page + 17).expect("a whole-page slot");
        let rounds = if cfg!(miri) { 20 } else { 2_000 };
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..rounds {
                        let read = guarded.read();
                        std::thread::yield_now();
                        assert!(read.iter().all(|byte| *byte == 0));
                        drop(read);
                        guarded.with_bytes(|bytes| assert_eq!(bytes.len(), 2 * page + 17));
                    }
                });
            }
        });
        guarded.with_bytes_mut(|bytes| bytes.fill(0x51));
        assert_eq!(guarded.read().as_bytes(), vec![0x51; 2 * page + 17].as_slice());
    }

    /// Concurrent readers share one whole-page slot: the payload must stay
    /// live until the last guard drops, or the freed-on-protect model reports a
    /// use-after-free. Run with several schedules via `-Zmiri-many-seeds`.
    #[cfg(miri)]
    #[test]
    fn miri_concurrent_readers_share_one_page_slot() {
        use platform::Access;
        use std::sync::{Arc, Barrier};
        const THREADS: usize = 3;
        let page = platform::page_size();
        let mut guarded = Arc::new(GuardedBytes::try_zeroed_transient(2 * page + 17).expect("a whole-page slot"));
        assert!(matches!(guarded.region, Storage::PageSlot(_)));
        assert_eq!(guarded.region.access(), Access::None, "at rest");
        let barrier = Arc::new(Barrier::new(THREADS));
        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                let guarded = Arc::clone(&guarded);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    for _ in 0..3 {
                        let read = guarded.read();
                        std::thread::yield_now();
                        assert!(read.iter().all(|byte| *byte == 0));
                    }
                    guarded.with_bytes(|bytes| assert_eq!(bytes.len(), 2 * page + 17));
                })
            })
            .collect();
        for worker in workers {
            worker.join().expect("reader thread");
        }
        let guarded = Arc::get_mut(&mut guarded).expect("the readers are done");
        assert_eq!(guarded.region.access(), platform::Access::None);
        guarded.with_bytes_mut(|bytes| bytes.fill(0x7e));
        assert_eq!(guarded.region.access(), platform::Access::None);
        assert_eq!(guarded.read().as_bytes(), vec![0x7e; 2 * page + 17].as_slice());
    }

    #[cfg(miri)]
    #[test]
    fn miri_model_tracks_protection_across_guard_lifecycle() {
        use platform::Access;
        let mut guarded = GuardedBytes::from_vec(vec![0x3cu8; 48]);
        assert_eq!(guarded.region.access(), Access::None, "at rest");
        assert!(
            matches!(&guarded.region, Storage::Dedicated(region) if region.payload_ptr().is_null()),
            "protected payload is freed"
        );
        {
            let first = guarded.read();
            let second = guarded.read();
            assert_eq!(guarded.region.access(), Access::Read);
            drop(first);
            assert_eq!(guarded.region.access(), Access::Read, "outstanding guard keeps access");
            assert_eq!(second.as_bytes(), &[0x3cu8; 48]);
        }
        assert_eq!(guarded.region.access(), Access::None, "last read guard re-protects");
        guarded.with_bytes_mut(|bytes| bytes.fill(0x7e));
        assert_eq!(guarded.region.access(), Access::None, "write guard re-protects");
        guarded.zeroize();
        assert_eq!(guarded.region.access(), Access::None, "zeroize re-protects");
        assert_eq!(guarded.read().as_bytes(), &[0u8; 48]);
    }

    /// Concurrent readers share one exposure: the payload must stay live until
    /// the last guard drops, or the freed-on-protect model reports a
    /// use-after-free. Run with several schedules via `-Zmiri-many-seeds`.
    #[cfg(miri)]
    #[test]
    fn miri_concurrent_readers_keep_payload_live() {
        use std::sync::{Arc, Barrier};
        const THREADS: usize = 3;
        let guarded = Arc::new(GuardedBytes::from_vec(vec![0x5cu8; 40]));
        let barrier = Arc::new(Barrier::new(THREADS));
        let workers: Vec<_> = (0..THREADS)
            .map(|_| {
                let guarded = Arc::clone(&guarded);
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    for _ in 0..3 {
                        let read = guarded.read();
                        std::thread::yield_now();
                        assert!(read.iter().all(|byte| *byte == 0x5c));
                    }
                    guarded.with_bytes(|bytes| assert_eq!(bytes.len(), 40));
                })
            })
            .collect();
        for worker in workers {
            worker.join().expect("reader thread");
        }
        assert_eq!(guarded.region.access(), platform::Access::None);
        guarded.emergency_zeroize();
        assert_eq!(guarded.read().as_bytes(), &[0u8; 40]);
    }

    #[cfg(miri)]
    #[test]
    fn miri_model_covers_empty_and_unaligned_payloads() {
        for len in [0usize, 1, 15, 17, 4079, 4080, 4081] {
            let guarded = GuardedBytes::from_vec(vec![0xa1u8; len]);
            assert_eq!(guarded.read().as_bytes().len(), len);
            assert!(guarded.read().iter().all(|byte| *byte == 0xa1));
        }
    }

    #[test]
    fn a_resident_key_stays_readable_and_still_supports_writes_and_zeroize() {
        let mut key = GuardedKey::<32>::from_slice(&[0x11; 32]).into_resident();
        let first = key.read();
        let second = key.read();
        assert_eq!((first.as_bytes(), second.as_bytes()), (&[0x11; 32], &[0x11; 32]));
        drop((first, second));
        assert_eq!(
            key.bytes.active_reads.load(Ordering::Relaxed),
            1,
            "only the resident read remains"
        );

        key.with_key_bytes_mut(|bytes| bytes.fill(0x22));
        assert_eq!(key.read().as_bytes(), &[0x22; 32]);
        key.zeroize();
        assert_eq!(key.read().as_bytes(), &[0; 32]);

        // Residency is idempotent, and a pooled slot, already readable, is untouched by it.
        let key = key.into_resident();
        assert_eq!(key.bytes.active_reads.load(Ordering::Relaxed), 1);
        let text = SecretString::from("pepper").into_resident();
        assert_eq!(text.expose_secret().as_str(), "pepper");
        let pooled = GuardedBytes::try_zeroed_transient(16).unwrap().into_resident();
        assert!(matches!(pooled.region, Storage::Pooled(_)));
        assert_eq!(pooled.read().as_bytes(), &[0; 16]);
    }

    /// A resident key's page is mapped read-only between reads: reading makes
    /// no protection change, and the page never becomes writable at rest.
    #[cfg(target_os = "linux")]
    #[cfg_attr(miri, ignore = "reads /proc/self/smaps")]
    #[test]
    fn a_resident_key_page_is_read_only_between_reads() {
        let key = GuardedKey::<32>::from_slice(&[0x33; 32]);
        let address = key.read().as_bytes().as_ptr() as usize;
        assert!(
            mapping_of(address).0.starts_with("---"),
            "a default key is inaccessible at rest"
        );

        let mut key = key.into_resident();
        assert!(
            mapping_of(address).0.starts_with("r--"),
            "a resident key is read-only at rest"
        );
        drop(key.read());
        assert!(mapping_of(address).0.starts_with("r--"));
        key.with_key_bytes_mut(|bytes| bytes[0] = 0x44);
        assert!(
            mapping_of(address).0.starts_with("r--"),
            "a write returns the page to read-only"
        );
        key.zeroize();
        assert!(mapping_of(address).0.starts_with("r--"));
    }

    #[cfg(miri)]
    #[test]
    fn miri_model_keeps_a_resident_region_readable() {
        use platform::Access;
        let mut guarded = GuardedBytes::from_vec(vec![0x3cu8; 48]).into_resident();
        assert_eq!(guarded.region.access(), Access::Read);
        drop(guarded.read());
        assert_eq!(
            guarded.region.access(),
            Access::Read,
            "a finished read leaves it readable"
        );
        guarded.with_bytes_mut(|bytes| bytes.fill(0x7e));
        assert_eq!(guarded.region.access(), Access::Read, "a write returns it to read-only");
        guarded.zeroize();
        assert_eq!(guarded.region.access(), Access::Read);
        assert_eq!(guarded.read().as_bytes(), &[0u8; 48]);
    }

    #[test]
    fn a_dedicated_value_holds_exactly_two_canaries_around_its_secret() {
        let guarded = GuardedBytes::from_slice(&[0x5a; 24]);
        let _read = guarded.read();
        // The storage pointer covers the whole frame; a pointer taken from the
        // read guard's slice would cover the secret only.
        let secret = guarded.region.secret_ptr().cast_const();
        let (before, after, capacity) = guarded.region.frame(24);
        assert_eq!(capacity, 24);
        // SAFETY: the read guard keeps the whole frame readable.
        #[allow(unsafe_code)]
        unsafe {
            assert_eq!(std::slice::from_raw_parts(secret.sub(CANARY_LEN), CANARY_LEN), before);
            assert_eq!(std::slice::from_raw_parts(secret.add(24), CANARY_LEN), after);
        }
        assert_ne!(before, after, "each canary is bound to its own position");
    }

    #[test]
    fn a_short_transient_secret_is_followed_by_zero_padding_and_a_canary() {
        let mut guarded = GuardedBytes::try_zeroed_transient(20).unwrap();
        guarded.with_bytes_mut(|bytes| bytes.fill(0x6b));
        let _read = guarded.read();
        let (before, after, capacity) = guarded.region.frame(20);
        assert_eq!(capacity, 32);
        // SAFETY: a pool slot is readable for its capacity plus both canaries,
        // and the storage pointer covers that whole range.
        #[allow(unsafe_code)]
        let frame = unsafe {
            std::slice::from_raw_parts(
                guarded.region.secret_ptr().cast_const().sub(CANARY_LEN),
                capacity + 2 * CANARY_LEN,
            )
        };
        assert_eq!(&frame[..CANARY_LEN], before);
        assert_eq!(&frame[CANARY_LEN..CANARY_LEN + 20], &[0x6b; 20]);
        assert_eq!(&frame[CANARY_LEN + 20..CANARY_LEN + 32], &[0; 12]);
        assert_eq!(&frame[CANARY_LEN + 32..], after);
    }
}
