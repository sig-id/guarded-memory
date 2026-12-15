use std::io::{self, Write};
use std::sync::OnceLock;

use super::Access;
#[cfg(any(test, feature = "tracing"))]
use super::native::safe_debug;
use super::native::{Arena, GuardedRegion, PageSpan, page_size};

/// `minherit(2)` inheritance value: the child of a `fork(2)` gets no mapping.
const VM_INHERIT_NONE: libc::c_int = 2;

#[allow(unsafe_code)]
unsafe extern "C" {
    fn minherit(addr: *mut libc::c_void, len: libc::size_t, inherit: libc::c_int) -> libc::c_int;
}

/// Backing name of a region: macOS has no `memfd_secret`, so it is always `mmap`.
#[cfg(any(test, feature = "tracing"))]
pub(super) const ANONYMOUS_BACKING: &str = "mmap";

/// OS page size, as the kernel reports it.
pub(super) fn query_page_size() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a read-only process query.
    #[allow(unsafe_code)]
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if ps <= 0 {
        std::process::abort();
    }
    ps as usize
}

/// Map the payload span with `access`; `false` when the kernel refuses.
#[allow(unsafe_code)]
pub(super) fn set_access(span: &PageSpan, access: Access) -> bool {
    let protection = match access {
        Access::None => libc::PROT_NONE,
        Access::Read => libc::PROT_READ,
        Access::ReadWrite => libc::PROT_READ | libc::PROT_WRITE,
    };
    unsafe { libc::mprotect(span.key_page.cast(), span.payload_span_len, protection) == 0 }
}

/// Unmap the mapping at `base .. base + len`. Unmapping drops the page lock
/// with the mapping, so there is no separate `munlock`.
#[allow(unsafe_code)]
pub(super) fn unmap(base: *mut u8, len: usize) -> std::io::Result<()> {
    if unsafe { libc::munmap(base.cast(), len) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Exclude every guarded page from core dumps, at the first guarded allocation.
///
/// macOS has no per-region `MADV_DONTDUMP` equivalent, so `RLIMIT_CORE = 0`
/// is the only mechanism keeping key pages out of crash dumps. Allocation
/// makes it mandatory, as Linux makes `MADV_DONTDUMP` per region: a consumer
/// that never calls [`crate::harden_process`] still keeps guarded pages out
/// of dumps, which on Linux needs no process-wide limit. The price is a
/// process-global, irreversible change made on the consumer's behalf, so it
/// is reported once: a developer who loses crash dumps can find out why.
/// [`crate::harden_process`] applies the same limit explicitly, before any
/// guarded value exists, for consumers that want it as a startup decision.
static ENFORCED: OnceLock<()> = OnceLock::new();

fn enforce_core_dump_exclusion() {
    ENFORCED.get_or_init(|| {
        if let Err(error) = set_core_limit_to_zero() {
            // A required invariant of every guarded page: fail closed, with the
            // reason on stderr since tracing may not be installed.
            let _ = writeln!(
                io::stderr().lock(),
                "guarded-memory: excluding guarded memory from core dumps failed (setrlimit RLIMIT_CORE=0): {error}"
            );
            std::process::abort();
        }
    });
}

/// Run subscribers only after both core-limit and key initialization have
/// released their locks. The subscriber may allocate another guarded value.
#[cfg(any(test, feature = "tracing"))]
pub(crate) fn report_core_dump_exclusion() {
    static REPORTED: OnceLock<()> = OnceLock::new();
    if ENFORCED.get().is_some() && REPORTED.set(()).is_ok() {
        safe_debug(|| {
            tracing::info!(
                "guarded-memory: the first guarded allocation set RLIMIT_CORE=0 for the whole process; core dumps stay disabled for the life of the process"
            );
        });
    }
}

/// Set the soft and hard `RLIMIT_CORE` to 0: no core dump can be produced.
///
/// Irreversible: once the hard limit is 0, no code can re-enable core dumps.
/// Returns the error instead of aborting so [`harden_process`] can fail
/// closed with it.
#[allow(unsafe_code)]
fn set_core_limit_to_zero() -> io::Result<()> {
    let core_limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `setrlimit` only reads the pointed-to struct.
    if unsafe { libc::setrlimit(libc::RLIMIT_CORE, &raw const core_limit) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Allocate a guarded region. The middle span holds secret material; the outer
/// two pages are inaccessible guard pages.
///
/// macOS has no `memfd_secret(2)`; the region is always an anonymous `mmap`.
#[allow(unsafe_code)]
pub(crate) fn alloc_guarded_region(payload_len: usize, _mode: crate::AllocationMode) -> std::io::Result<GuardedRegion> {
    /// Unmapping also drops the page lock, so no `munlock` is needed first.
    fn cleanup_failed_region(base: *mut u8, total_len: usize) {
        let _ = unmap(base, total_len);
    }

    let ps = page_size();
    let (payload_span_len, total) =
        super::guarded_region_layout(payload_len, ps).ok_or(std::io::ErrorKind::InvalidInput)?;

    // The dump-exclusion invariant is per-region on Linux (MADV_DONTDUMP) but
    // can only be process-wide here, so allocation enforces it directly:
    // process-wide hardening can be skipped or fail independently.
    enforce_core_dump_exclusion();

    let base = unsafe {
        let span = libc::mmap(
            std::ptr::null_mut(),
            total,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        );
        if span == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }

        let key_page = span.cast::<u8>().add(ps);
        if libc::mprotect(key_page.cast(), payload_span_len, libc::PROT_READ | libc::PROT_WRITE) != 0 {
            let error = io::Error::last_os_error();
            libc::munmap(span, total);
            return Err(error);
        }

        span.cast::<u8>()
    };

    let key_page = unsafe { base.add(ps) };

    // Lock the key page into RAM so it never reaches swap.
    let ret = unsafe { libc::mlock(key_page.cast(), payload_span_len) };
    if ret != 0 {
        let error = io::Error::last_os_error();
        cleanup_failed_region(base, total);
        return Err(error);
    }

    // Prevent key material from being inherited by forked children. The child
    // simply has no mapping, covering both Linux MADV_DONTFORK and
    // MADV_WIPEONFORK semantics in one mandatory call.
    let ret = unsafe { minherit(key_page.cast(), payload_span_len, VM_INHERIT_NONE) };
    if ret != 0 {
        cleanup_failed_region(base, total);
        std::process::abort();
    }

    Ok(GuardedRegion::anonymous(PageSpan {
        key_page,
        payload_span_len,
    }))
}

/// Lock all current and future pages into RAM (`mlockall`).
#[allow(unsafe_code)]
pub(crate) fn lock_all_memory() -> Result<(), crate::MemoryLockError> {
    let ret = unsafe { libc::mlockall(libc::MCL_CURRENT | libc::MCL_FUTURE) };
    if ret != 0 {
        return Err(crate::MemoryLockError::new(std::io::Error::last_os_error()));
    }
    Ok(())
}

/// Disable core dumps and deny debugger attachment (macOS).
/// Call once early in `main`, BEFORE loading key material.
///
/// Process-global: after success, no debugger can attach for the process
/// lifetime. Use only in dedicated service processes.
///
/// Calls: `setrlimit(RLIMIT_CORE, 0)`, `ptrace(PT_DENY_ATTACH)`. The stronger
/// half of attach protection is build-time: a signed Hardened Runtime binary
/// without the get-task-allow entitlement has `task_for_pid` denied by AMFI.
/// The first guarded allocation applies the same core limit on its own (see
/// [`enforce_core_dump_exclusion`]); calling this first makes that limit an
/// explicit startup decision instead of a side effect of allocation.
///
/// Fail-closed: both controls are required guarantees. `PT_DENY_ATTACH`
/// failing is the documented signal that a tracer is already attached (the
/// kernel returns `EINVAL` in that case), which must stop a key-holding
/// service rather than continue under observation.
#[allow(unsafe_code)]
pub(crate) fn harden_process() -> Result<crate::ProcessHardening, crate::ProcessHardeningError> {
    set_core_limit_to_zero()
        .map_err(|source| crate::ProcessHardeningError::new(crate::ProcessProtection::CoreDumpLimit, source))?;

    // PT_DENY_ATTACH marks the process un-attachable for its lifetime. If a
    // tracer is already attached when this runs, the kernel returns EINVAL;
    // treating that as fatal is the fail-closed outcome wanted for a
    // key-holding service.
    let deny_attach = unsafe { libc::ptrace(libc::PT_DENY_ATTACH, 0, std::ptr::null_mut(), 0) };
    if deny_attach != 0 {
        return Err(crate::ProcessHardeningError::new(
            crate::ProcessProtection::Dumpability,
            std::io::Error::last_os_error(),
        ));
    }

    #[cfg(any(test, feature = "tracing"))]
    tracing::info!(core_limit_ok = true, deny_attach_ok = true, "process hardening applied");
    Ok(crate::ProcessHardening {
        ptracer_exception_cleared: false,
    })
}

/// Reserve address space for `pages` pool pages between two guard pages.
///
/// The pages between the guards start inaccessible. Fork exclusion is set
/// once on the whole range; dump exclusion is the process-wide core limit.
///
/// Returns `None` when the kernel refuses the reservation or the inheritance
/// change; no page is usable at that point, so nothing can have been written.
#[allow(unsafe_code)]
pub(crate) fn reserve_arena(pages: usize) -> Option<Arena> {
    let ps = page_size();
    let usable_len = pages.checked_mul(ps)?;
    let total_len = usable_len.checked_add(ps.checked_mul(2)?)?;
    enforce_core_dump_exclusion();
    // SAFETY: the arguments describe a fresh anonymous mapping.
    let base = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            total_len,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANON,
            -1,
            0,
        )
    };
    if base == libc::MAP_FAILED {
        return None;
    }
    let base = base.cast::<u8>();
    let first_page = unsafe { base.add(ps) };
    if unsafe { minherit(first_page.cast(), usable_len, VM_INHERIT_NONE) } != 0 {
        unsafe { libc::munmap(base.cast(), total_len) };
        return None;
    }
    // SAFETY: `base` starts a live reservation of exactly this arena's length.
    Some(unsafe { Arena::from_base(base, pages) })
}

impl Arena {
    /// Make a contiguous range readable, writable and locked. It is zero-filled:
    /// it is either untouched or was wiped by the pool before its release.
    ///
    /// Returns `None` when the kernel refuses the protection change or the
    /// lock; the page is inaccessible again in that case.
    #[allow(unsafe_code)]
    pub(crate) fn commit(&self, page: usize, pages: usize) -> Option<std::ptr::NonNull<u8>> {
        let ptr = self.page_ptr(page, pages);
        let len = pages * page_size();
        unsafe {
            if libc::mprotect(ptr.cast(), len, libc::PROT_READ | libc::PROT_WRITE) != 0
                || libc::mlock(ptr.cast(), len) != 0
            {
                // A range can cross VMA boundaries. Undo any partial changes
                // before its pages can be reused, including as guards.
                let _ = libc::munlock(ptr.cast(), len);
                if libc::mprotect(ptr.cast(), len, libc::PROT_NONE) != 0 {
                    std::process::abort();
                }
                return None;
            }
        }
        std::ptr::NonNull::new(ptr)
    }

    /// Unlock the range, let the kernel reclaim it and make it inaccessible.
    ///
    /// The pool wipes the page before calling this, so a failed step leaves no
    /// secret behind.
    #[allow(unsafe_code)]
    pub(crate) fn release(&self, page: usize, pages: usize, _ptr: std::ptr::NonNull<u8>) {
        let ptr = self.page_ptr(page, pages);
        let len = pages * page_size();
        unsafe {
            let _ = libc::munlock(ptr.cast(), len);
            let _ = libc::madvise(ptr.cast(), len, libc::MADV_FREE);
            if libc::mprotect(ptr.cast(), len, libc::PROT_NONE) != 0 {
                std::process::abort();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `mach/vm_region.h` flavor selecting `vm_region_basic_info_64`.
    const VM_REGION_BASIC_INFO_64: libc::c_int = 9;
    /// `sizeof(vm_region_basic_info_64) / sizeof(natural_t)` with pack(4).
    const VM_REGION_BASIC_INFO_COUNT_64: usize = 9;

    #[allow(unsafe_code)]
    unsafe extern "C" {
        fn mach_vm_region(
            target_task: libc::mach_port_t, address: *mut u64, size: *mut u64, flavor: libc::c_int,
            info: *mut libc::c_int, info_count: *mut u32, object_name: *mut libc::mach_port_t,
        ) -> libc::c_int;
    }

    #[test]
    fn rejects_near_max_payload_len() {
        // A payload length near usize::MAX must not silently wrap the
        // page-alignment multiplication to a small value – the function must
        // return an error before allocating an undersized region.
        assert!(
            alloc_guarded_region(usize::MAX - 32, crate::AllocationMode::Required).is_err(),
            "near-max payload must be rejected, not wrapped"
        );
    }

    /// Allocation still applies the limit even when the consumer never calls
    /// `harden_process`. The check is vacuous for every later allocation of the
    /// same process, which is why the notice is tested in a child instead.
    #[test]
    fn allocation_enforces_zero_core_limit() -> Result<(), &'static str> {
        let Ok(region) = alloc_guarded_region(32, crate::AllocationMode::Required) else {
            return Err("allocation must succeed");
        };
        let mut limit = libc::rlimit {
            rlim_cur: 1,
            rlim_max: 1,
        };
        #[allow(unsafe_code)]
        let ret = unsafe { libc::getrlimit(libc::RLIMIT_CORE, &raw mut limit) };
        drop(region);

        if ret != 0 {
            return Err("getrlimit(RLIMIT_CORE) must succeed");
        }
        assert_eq!(limit.rlim_cur, 0, "core soft limit must be zero after allocation");
        assert_eq!(limit.rlim_max, 0, "core hard limit must be zero after allocation");
        Ok(())
    }

    /// Records the message of every event it receives.
    #[derive(Clone, Default)]
    struct Recorder(std::sync::Arc<std::sync::Mutex<Vec<String>>>);

    impl Recorder {
        fn messages(&self) -> Vec<String> {
            self.0.lock().unwrap().clone()
        }
    }

    impl tracing::Subscriber for Recorder {
        fn enabled(&self, _metadata: &tracing::Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
            tracing::span::Id::from_u64(1)
        }

        fn record(&self, _id: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

        fn record_follows_from(&self, _id: &tracing::span::Id, _follows: &tracing::span::Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            if *event.metadata().level() != tracing::Level::INFO {
                return;
            }
            let _nested = crate::GuardedBytes::try_zeroed(1).unwrap();
            struct Message(Option<String>);
            impl tracing::field::Visit for Message {
                fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                    if field.name() == "message" {
                        self.0 = Some(format!("{value:?}"));
                    }
                }
            }
            let mut message = Message(None);
            event.record(&mut message);
            self.0.lock().unwrap().push(message.0.unwrap_or_default());
        }

        fn enter(&self, _id: &tracing::span::Id) {}

        fn exit(&self, _id: &tracing::span::Id) {}
    }

    /// The process-wide core limit is reported exactly once, when the first
    /// guarded allocation applies it: the change is irreversible and made on
    /// the consumer's behalf, so it must not happen silently. Runs in
    /// a re-executed child, where the limit is not in force yet.
    #[test]
    fn the_first_allocation_reports_the_process_wide_core_limit_once() {
        const CHILD: &str = "GUARDED_MEMORY_VERIFY_CORE_LIMIT_NOTICE";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "platform::macos::tests::the_first_allocation_reports_the_process_wide_core_limit_once",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()
                .unwrap();
            assert!(
                output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
                "{output:?}"
            );
            return;
        }

        // Bound a regression that deadlocks on a recursive first allocation.
        #[allow(unsafe_code)]
        unsafe {
            libc::alarm(10)
        };
        let recorder = Recorder::default();
        tracing::subscriber::with_default(recorder.clone(), || {
            drop(crate::GuardedBytes::zeroed(1));
            drop(crate::GuardedBytes::zeroed(1));
        });
        let messages = recorder.messages();
        assert_eq!(messages.len(), 1, "one notice per process: {messages:?}");
        assert!(messages[0].contains("RLIMIT_CORE"), "{}", messages[0]);
    }

    #[test]
    fn guarded_key_page_is_not_inherited_on_fork() -> Result<(), &'static str> {
        let Ok(region) = alloc_guarded_region(64, crate::AllocationMode::Required) else {
            return Err("allocation must succeed");
        };

        let mut address = region.payload_ptr() as u64;
        let mut size = 0u64;
        let mut info: [libc::c_int; VM_REGION_BASIC_INFO_COUNT_64] = [0; VM_REGION_BASIC_INFO_COUNT_64];
        let mut count = VM_REGION_BASIC_INFO_COUNT_64 as u32;
        let mut object_name: libc::mach_port_t = 0;
        #[allow(deprecated, reason = "use the existing libc binding for this test-only Mach query")]
        #[allow(unsafe_code)]
        let kr = unsafe {
            mach_vm_region(
                libc::mach_task_self(),
                &raw mut address,
                &raw mut size,
                VM_REGION_BASIC_INFO_64,
                info.as_mut_ptr(),
                &raw mut count,
                &raw mut object_name,
            )
        };
        let key_page = region.payload_ptr() as u64;
        drop(region);

        if kr != 0 {
            return Err("mach_vm_region must succeed for the guarded key page");
        }
        assert!(
            address <= key_page,
            "returned VM region must contain the key page, not one past it"
        );
        // inheritance is the third field of vm_region_basic_info_64.
        assert_eq!(info[2], VM_INHERIT_NONE, "guarded key page must carry VM_INHERIT_NONE");
        Ok(())
    }
}
