use std::io::{self, Write};
use std::sync::atomic::Ordering::Relaxed;

use super::Access;
#[cfg(any(test, feature = "tracing"))]
use super::native::safe_debug;
use super::native::{Arena, GuardedRegion, PageSpan, page_size};

/// Backing name of a region that is not `memfd_secret`.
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

/// Unmap the mapping at `base .. base + len`. Unmapping also drops the page
/// lock, so no `munlock` is needed first.
#[allow(unsafe_code)]
pub(super) fn unmap(base: *mut u8, len: usize) -> io::Result<()> {
    if unsafe { libc::munmap(base.cast(), len) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Attempt to create a `memfd_secret` file descriptor.
/// Returns the fd on success or -1 on failure (unsupported kernel, disabled
/// via boot param, or other error).
///
/// The descriptor is created with `O_CLOEXEC` so it is closed atomically at
/// every `execve`. Without the flag, the read/write descriptor survives into
/// helper processes spawned while the allocation window is open (creation to
/// `close(fd)` below), letting a child map the secret backing on its own –
/// `MADV_DONTFORK` on the parent mapping does not revoke the descriptor.
#[allow(unsafe_code)]
fn try_memfd_secret() -> libc::c_int {
    #[cfg(any(test, feature = "fuzzing"))]
    if crate::fuzzing::force_mmap_fallback() {
        return -1;
    }

    // `memfd_secret(2)` accepts only `0` or `O_CLOEXEC` – it does NOT share `memfd_create(2)`'s `MFD_*` flag namespace
    // (`MFD_CLOEXEC` is `0x1` and is rejected with `EINVAL`, silently forcing the weaker anonymous-mmap fallback).
    // `O_CLOEXEC` is applied by the kernel at descriptor creation, so there is no post-creation `fcntl(F_SETFD)` race.
    #[expect(clippy::disallowed_methods, reason = "memfd_secret has no libc wrapper")]
    unsafe {
        libc::syscall(libc::SYS_memfd_secret, libc::O_CLOEXEC) as libc::c_int
    }
}

/// A signal can interrupt a kernel write after it has populated some pages.
fn populate_secret_span(span: usize, mut fill: impl FnMut(usize, usize) -> io::Result<usize>) -> io::Result<()> {
    let mut offset = 0;
    while offset < span {
        // Stay below the kernel's single-read limit.
        let len = (span - offset).min(1024 * 1024);
        match fill(offset, len) {
            Ok(0) => return Err(io::ErrorKind::WriteZero.into()),
            Ok(written) => offset += written,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Allocate a guarded region. The middle span holds secret material; the outer
/// two pages are inaccessible guard pages.
///
/// Both allocation modes prefer `memfd_secret`. Fallible allocation can fall back to `mlock`.
#[allow(unsafe_code)]
pub(crate) fn alloc_guarded_region(payload_len: usize, mode: crate::AllocationMode) -> Option<GuardedRegion> {
    #[allow(unsafe_code)]
    fn alloc_secret_region(
        fd: libc::c_int, page_size: usize, payload_span_len: usize, total_len: usize,
    ) -> Option<*mut u8> {
        unsafe {
            if libc::ftruncate(fd, payload_span_len as libc::off_t) != 0 {
                let _ret = libc::close(fd);
                #[cfg(any(test, feature = "tracing"))]
                if _ret != 0 {
                    safe_debug(|| {
                        tracing::debug!(
                            "close({}) failed after ftruncate: {} (non-fatal, fd freed on Linux 5.x+)",
                            fd,
                            std::io::Error::last_os_error()
                        );
                    });
                }
                return None;
            }

            let span = libc::mmap(
                std::ptr::null_mut(),
                total_len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if span == libc::MAP_FAILED {
                let _ret = libc::close(fd);
                #[cfg(any(test, feature = "tracing"))]
                if _ret != 0 {
                    safe_debug(|| {
                        tracing::debug!(
                            "close({}) failed after mmap: {} (non-fatal, fd freed on Linux 5.x+)",
                            fd,
                            std::io::Error::last_os_error()
                        );
                    });
                }
                return None;
            }

            let key_page = span.cast::<u8>().add(page_size);
            let mapped = libc::mmap(
                key_page.cast(),
                payload_span_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_FIXED,
                fd,
                0,
            );
            // Closing the descriptor ends only descriptor inheritance. The shared mapping remains
            // inheritable until MADV_DONTFORK succeeds below.
            let _ret = libc::close(fd);
            #[cfg(any(test, feature = "tracing"))]
            if _ret != 0 {
                safe_debug(|| {
                    tracing::debug!(
                        "close({}) failed: {} (non-fatal, fd freed on Linux 5.x+)",
                        fd,
                        std::io::Error::last_os_error()
                    );
                });
            }

            if mapped == libc::MAP_FAILED || mapped != key_page.cast() {
                libc::munmap(span, total_len);
                return None;
            }

            Some(span.cast::<u8>())
        }
    }

    #[allow(unsafe_code)]
    fn alloc_mmap_region(page_size: usize, payload_span_len: usize, total_len: usize) -> Option<*mut u8> {
        unsafe {
            let span = libc::mmap(
                std::ptr::null_mut(),
                total_len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if span == libc::MAP_FAILED {
                return None;
            }

            let key_page = span.cast::<u8>().add(page_size);
            if libc::mprotect(key_page.cast(), payload_span_len, libc::PROT_READ | libc::PROT_WRITE) != 0 {
                libc::munmap(span, total_len);
                return None;
            }

            Some(span.cast::<u8>())
        }
    }

    /// Unmapping also drops the page lock, so no `munlock` is needed first.
    fn cleanup_failed_region(base: *mut u8, total_len: usize) {
        let _ = unmap(base, total_len);
    }

    let ps = page_size();
    let (payload_span_len, total) = super::guarded_region_layout(payload_len, ps)?;

    let exclude_from_fork = |base: *mut u8| {
        let key_page = unsafe { base.add(ps) };
        // Prevent key material from being inherited by forked children. A mapping
        // that is never copied leaves nothing for `MADV_WIPEONFORK` to wipe, so
        // that advice is not requested.
        let ret = unsafe { libc::madvise(key_page.cast(), payload_span_len, libc::MADV_DONTFORK) };
        if ret != 0 {
            cleanup_failed_region(base, total);
            std::process::abort();
        }
    };

    let secret_base = (|| {
        let fd = try_memfd_secret();
        if fd < 0 {
            return None;
        }
        let base = alloc_secret_region(fd, ps, payload_span_len, total)?;
        exclude_from_fork(base);
        let key_page = unsafe { base.add(ps) };
        // First-touch charges belong to the creating UID. A kernel copy reports
        // a failed fault as EFAULT or a short count, before Rust can take SIGBUS.
        // Use the syscall directly: a vDSO getrandom can write in user mode.
        let result = populate_secret_span(payload_span_len, |offset, len| {
            #[expect(clippy::disallowed_methods, reason = "first touch must be a kernel-mode write")]
            let written = unsafe { libc::syscall(libc::SYS_getrandom, key_page.add(offset), len, 0u32) };
            usize::try_from(written).map_err(|_| io::Error::last_os_error())
        });
        if let Err(error) = result {
            cleanup_failed_region(base, total);
            if mode == crate::AllocationMode::Fallible {
                return None;
            }
            let uid = unsafe { libc::getuid() };
            let limit = crate::budget::soft_limit().map_or_else(|| "infinity".into(), |n| n.to_string());
            let _ = writeln!(
                io::stderr().lock(),
                "guarded-memory: per-UID secret-memory ledger preflight failed for UID {uid} (soft RLIMIT_MEMLOCK={limit}): {error}"
            );
            std::process::abort();
        }
        // Preserve the zero-filled region contract for every caller.
        unsafe { key_page.write_bytes(0, payload_span_len) };
        crate::budget::SECRETMEM_BYTES.fetch_add(payload_span_len, Relaxed);
        Some(base)
    })();

    let (base, using_secret) = if let Some(base) = secret_base {
        (base, true)
    } else {
        let base = alloc_mmap_region(ps, payload_span_len, total)?;
        let key_page = unsafe { base.add(ps) };
        if unsafe { libc::mlock(key_page.cast(), payload_span_len) } != 0 {
            cleanup_failed_region(base, total);
            if mode == crate::AllocationMode::Fallible {
                return None;
            }
            std::process::abort();
        }
        // Secretmem is excluded from core dumps by the kernel. Anonymous
        // mappings require their own protection, independent of process hardening.
        if unsafe { libc::madvise(key_page.cast(), payload_span_len, libc::MADV_DONTDUMP) } != 0 {
            cleanup_failed_region(base, total);
            std::process::abort();
        }
        exclude_from_fork(base);
        (base, false)
    };
    let key_page = unsafe { base.add(ps) };

    let span = PageSpan {
        key_page,
        payload_span_len,
    };
    Some(if using_secret {
        GuardedRegion::secretmem(span)
    } else {
        GuardedRegion::anonymous(span)
    })
}

/// Lock all current and future pages into RAM (`mlockall`).
///
/// Fails closed: callers that require a no-swap policy must treat an error as
/// fatal rather than continuing with pageable secret material.
#[allow(unsafe_code)]
pub(crate) fn lock_all_memory() -> Result<(), crate::MemoryLockError> {
    let ret = unsafe { libc::mlockall(libc::MCL_CURRENT | libc::MCL_FUTURE) };
    if ret != 0 {
        return Err(crate::MemoryLockError::new(std::io::Error::last_os_error()));
    }
    Ok(())
}

/// Disable core dumps, block ptrace, restrict YAMA ptrace scope (Linux).
/// Call once early in `main`, BEFORE loading key material.
///
/// Process-global: after success, same-UID `/proc/<pid>` inspection and
/// debugger attach stop working for the process lifetime. Use only in
/// dedicated service processes.
///
/// Calls: `setrlimit(RLIMIT_CORE, 0)`, `prctl(PR_SET_DUMPABLE, 0)`,
/// `prctl(PR_SET_PTRACER, 0)` (Yama).
///
/// Fail-closed: disabling core dumps and clearing dumpability are required
/// guarantees for a key-holding service, so failures return an error instead
/// of a warning. The Yama `PR_SET_PTRACER` control is genuinely optional -
/// kernels without Yama report no such option - and its absence is only
/// reported through the returned outcome, never as an error.
#[allow(unsafe_code)]
pub(crate) fn harden_process() -> Result<crate::ProcessHardening, crate::ProcessHardeningError> {
    let core_limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    let core = unsafe { libc::setrlimit(libc::RLIMIT_CORE, &raw const core_limit) };
    if core != 0 {
        return Err(crate::ProcessHardeningError::new(
            crate::ProcessProtection::CoreDumpLimit,
            std::io::Error::last_os_error(),
        ));
    }

    // Process-global trade-off: clearing dumpable can block same-UID external
    // inspection through `/proc/<pid>` and debugger-style attachment. This is
    // a required guarantee; a host sandbox that denies it must stop the
    // service before secrets are loaded, not silently keep ptrace open.
    let dumpable = unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) };
    if dumpable != 0 {
        return Err(crate::ProcessHardeningError::new(
            crate::ProcessProtection::Dumpability,
            std::io::Error::last_os_error(),
        ));
    }

    // YAMA ptrace scope: set allowed ptracer to 0 (no process may attach).
    // This is a no-op on kernels without Yama, and harmless if the sysctl
    // `kernel.yama.ptrace_scope` is already >= 2.
    const PR_SET_PTRACER: libc::c_int = 0x5961_6d61; // "Yama" in ASCII
    #[allow(unsafe_code)]
    let yama = unsafe { libc::prctl(PR_SET_PTRACER, 0, 0, 0, 0) };

    let outcome = crate::ProcessHardening {
        ptrace_scope_restricted: yama == 0,
    };
    #[cfg(any(test, feature = "tracing"))]
    tracing::info!(
        core_limit_ok = true,
        dumpable_ok = true,
        yama_ok = outcome.ptrace_scope_restricted,
        "process hardening applied"
    );
    Ok(outcome)
}

/// Reserve address space for `pages` pool pages between two guard pages.
///
/// The pages between the guards start inaccessible and unbacked. Dump and
/// fork exclusion are set once on the whole range and survive every later
/// protection change.
///
/// Returns `None` when the kernel refuses the reservation or either advice;
/// no page is usable at that point, so nothing can have been written. A
/// process that locks all future mappings can be refused for exceeding its
/// locked-memory limit; the pool then retries with a smaller reservation.
#[allow(unsafe_code)]
pub(crate) fn reserve_arena(pages: usize) -> Option<Arena> {
    let ps = page_size();
    let usable_len = pages.checked_mul(ps)?;
    let total_len = usable_len.checked_add(ps.checked_mul(2)?)?;
    // SAFETY: the arguments describe a fresh anonymous reservation.
    let base = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            total_len,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    if base == libc::MAP_FAILED {
        return None;
    }
    let base = base.cast::<u8>();
    // SAFETY: the reservation holds at least one page before `base`.
    let first_page = unsafe { base.add(ps) };
    // Under `mlockall(MCL_FUTURE)` the kernel marks the whole reservation
    // locked and charges it to `RLIMIT_MEMLOCK` although no page is
    // backed. Drop that mark; `commit` locks each page as it comes into
    // use. On a mapping that is not locked this changes nothing.
    unsafe {
        let _ = libc::munlock(base.cast(), total_len);
        if libc::madvise(first_page.cast(), usable_len, libc::MADV_DONTDUMP) != 0
            || libc::madvise(first_page.cast(), usable_len, libc::MADV_DONTFORK) != 0
        {
            libc::munmap(base.cast(), total_len);
            return None;
        }
    }
    // SAFETY: `base` starts a live reservation of exactly this arena's length.
    Some(unsafe { Arena::from_base(base, pages) })
}

impl Arena {
    /// Make a contiguous range readable, writable and locked. It is zero-filled:
    /// it is either untouched or was dropped by [`Self::release`].
    ///
    /// Returns `None` when the kernel refuses the protection change or the
    /// lock; the page is inaccessible again in that case. The lock verdict is
    /// synchronous, before the caller writes any byte.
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

    /// Unlock the range, drop its backing memory and make it inaccessible.
    ///
    /// The pool wipes the page before calling this, so a failed step leaves no
    /// secret behind: at worst the page stays locked or resident until the
    /// next commit reuses it.
    #[allow(unsafe_code)]
    pub(crate) fn release(&self, page: usize, pages: usize, _ptr: std::ptr::NonNull<u8>) {
        let ptr = self.page_ptr(page, pages);
        let len = pages * page_size();
        let _failed = unsafe {
            let unlocked = libc::munlock(ptr.cast(), len);
            let dropped = libc::madvise(ptr.cast(), len, libc::MADV_DONTNEED);
            if libc::mprotect(ptr.cast(), len, libc::PROT_NONE) != 0 {
                std::process::abort();
            }
            unlocked != 0 || dropped != 0
        };
        #[cfg(any(test, feature = "tracing"))]
        if _failed {
            safe_debug(|| tracing::debug!("releasing a transient pool page did not fully complete"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::run_child;
    use std::fs;
    use std::os::unix::process::ExitStatusExt;

    fn parse_smaps_range(line: &str) -> Option<(usize, usize)> {
        let (range, _) = line.split_once(' ')?;
        let (start, end) = range.split_once('-')?;
        Some((
            usize::from_str_radix(start, 16).ok()?,
            usize::from_str_radix(end, 16).ok()?,
        ))
    }

    fn vm_flags_for_address(address: usize) -> Option<String> {
        let smaps = fs::read_to_string("/proc/self/smaps").ok()?;
        let mut in_mapping = false;

        for line in smaps.lines() {
            if let Some((start, end)) = parse_smaps_range(line) {
                in_mapping = start <= address && address < end;
                continue;
            }

            if in_mapping && line.starts_with("VmFlags:") {
                return Some(line.to_owned());
            }
        }

        None
    }

    #[test]
    fn secretmem_preflight_resumes_short_and_interrupted_writes() {
        let mut writes = [
            ((0, 4096), Ok(512)),
            ((512, 3584), Err(io::ErrorKind::Interrupted.into())),
            ((512, 3584), Ok(3584)),
        ]
        .into_iter();
        populate_secret_span(4096, |offset, len| {
            let (expected, result) = writes.next().unwrap();
            assert_eq!((offset, len), expected);
            result
        })
        .unwrap();
        assert_eq!(writes.len(), 0);
        assert_eq!(
            populate_secret_span(4096, |_, _| Ok(0)).unwrap_err().kind(),
            io::ErrorKind::WriteZero
        );
    }

    const SECRETMEM_MODE: &str = "GUARDED_MEMORY_VERIFY_SECRETMEM";

    /// One fresh process per secret-memory accounting scenario: the UID ledger
    /// is charged at first touch across every process, so the parent's own
    /// allocations must not be in it.
    #[test]
    fn secretmem_gauge_and_required_preflight() {
        let Ok(mode) = std::env::var(SECRETMEM_MODE) else {
            return; // parent's own run: the tests below drive the modes
        };

        let page = page_size();
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let check = |bytes| {
            crate::record_locked_memory_metrics();
            let expected = format!("guarded_memory_secretmem_bytes {bytes}");
            assert!(handle.render().lines().any(|line| line == expected), "{expected}");
        };
        // Bypass process admission for the holder so its charge is external to
        // the constructor, just like pages already held by a sibling slot.
        let holder = alloc_guarded_region(page, crate::AllocationMode::Required).unwrap();
        check(if holder.secret { page } else { 0 });
        let value = crate::GuardedKey::<32>::try_zeroed().unwrap();
        check(if holder.secret { 3 * page } else { 0 }); // holder, canary, key
        drop(value);
        check(if holder.secret { 2 * page } else { 0 });
        if !holder.secret
            || vm_flags_for_address(holder.payload_ptr().addr())
                .unwrap()
                .split_whitespace()
                .any(|flag| flag == "lo")
        {
            eprintln!("no first-touch secretmem accounting on this kernel");
            return;
        }
        // The process accountant admits the canary + two new pages; the UID
        // ledger also holds the extra page and cannot populate the full span.
        let limit = libc::rlimit {
            rlim_cur: (3 * page) as _,
            rlim_max: (3 * page) as _,
        };
        #[allow(unsafe_code)]
        unsafe {
            assert_eq!(libc::setrlimit(libc::RLIMIT_MEMLOCK, &raw const limit), 0);
        };
        // A fallible allocation that cannot populate its secret span tries
        // anonymous locked pages instead, and the gauge follows the mapping.
        if mode == "fallible" {
            let fallback = crate::GuardedBytes::try_zeroed(page).unwrap();
            let crate::Storage::Dedicated(region) = &fallback.region else {
                panic!("a dedicated allocation must yield dedicated storage");
            };
            assert!(!region.secret, "the refused secret span falls back to anonymous pages");
            check(2 * page);
            let flags = vm_flags_for_address(region.payload_ptr().addr()).unwrap();
            assert!(
                flags.split_whitespace().any(|flag| flag == "lo"),
                "the fallback page must be locked: {flags}"
            );
            drop(fallback);
            check(2 * page);
            eprintln!("SECRETMEM-CHILD: fallible allocation fell back to locked anonymous pages");
        } else {
            // A required allocation must not continue on pageable or unlocked
            // memory: it aborts, naming the ledger and the limit.
            let _value = crate::GuardedBytes::zeroed(page);
            panic!("required allocation exceeded the shared secret-memory limit");
        }
    }

    #[test]
    fn a_refused_secret_span_falls_back_or_aborts_with_the_ledger_named() {
        let fallible = run_child(
            "platform::linux::tests::secretmem_gauge_and_required_preflight",
            SECRETMEM_MODE,
            "fallible",
        );
        let stderr = String::from_utf8_lossy(&fallible.stderr);
        if fallible.status.success() && stderr.contains("no first-touch secretmem accounting") {
            return;
        }
        assert!(
            fallible.status.success() && stderr.contains("fell back to locked anonymous pages"),
            "fallible child:\n{stderr}"
        );

        let required = run_child(
            "platform::linux::tests::secretmem_gauge_and_required_preflight",
            SECRETMEM_MODE,
            "required",
        );
        let stderr = String::from_utf8_lossy(&required.stderr);
        assert_eq!(required.status.signal(), Some(libc::SIGABRT), "{required:?}");
        assert!(
            stderr.contains("per-UID secret-memory ledger") && stderr.contains("soft RLIMIT_MEMLOCK="),
            "{stderr}"
        );
    }

    #[test]
    fn rejects_near_max_payload_len() {
        // A payload length near usize::MAX must not silently wrap the
        // page-alignment multiplication to a small value – the function must
        // return None rather than allocate an undersized region.
        assert!(
            alloc_guarded_region(usize::MAX - 32, crate::AllocationMode::Required).is_none(),
            "near-max payload must be rejected, not wrapped"
        );
        // The same for a reservation: too many pages for their bytes to be
        // counted, and a count whose bytes fit but leave no room for the guards.
        let ps = page_size();
        assert!(reserve_arena(usize::MAX).is_none());
        assert!(reserve_arena(usize::MAX / ps).is_none());
    }

    /// Both backends keep the key page out of core dumps: the secretmem VMA carries the kernel's own
    /// `VM_DONTDUMP` and the anonymous-mmap fallback receives `MADV_DONTDUMP`.
    #[test]
    fn guarded_region_is_excluded_from_core_dumps() -> Result<(), &'static str> {
        let allocate = || alloc_guarded_region(64, crate::AllocationMode::Fallible);
        let preferred = allocate().ok_or("preferred allocation must succeed")?;
        let fallback = crate::fuzzing::with_mmap_fallback(allocate).ok_or("fallback allocation must succeed")?;
        assert!(!fallback.secret);
        for region in [preferred, fallback] {
            let flags = vm_flags_for_address(region.payload_ptr() as usize);
            drop(region);

            let flags = flags.ok_or("guarded key page must be present in /proc/self/smaps")?;
            assert!(
                flags.split_whitespace().any(|flag| flag == "dd"),
                "guarded key page is missing the VM_DONTDUMP VmFlag: {flags}"
            );
        }
        Ok(())
    }
    #[test]
    #[allow(unsafe_code)]
    fn completed_guarded_mapping_is_absent_in_fork_child() {
        let region = alloc_guarded_region(64, crate::AllocationMode::Required).expect("allocate synthetic payload");
        let page = region.payload_ptr();
        let len = page_size();
        let mut residency = 0;
        // SAFETY: the region owns this writable page throughout the check. mincore
        // inspects mapping presence without reading the payload. The child uses only
        // Linux syscall wrappers and exits without running Rust destructors.
        unsafe {
            page.write_bytes(0x5a, 64);
            assert_eq!(libc::mincore(page.cast(), len, &raw mut residency), 0);
            #[expect(
                clippy::disallowed_methods,
                reason = "native test of a completed synthetic allocation"
            )]
            let pid = libc::fork();
            assert!(pid >= 0, "fork failed");
            if pid == 0 {
                let ret = libc::mincore(page.cast(), len, &raw mut residency);
                libc::_exit(i32::from(ret != -1 || *libc::__errno_location() != libc::ENOMEM));
            }
            let mut status = 0;
            loop {
                if libc::waitpid(pid, &raw mut status, 0) == pid {
                    break;
                }
                assert_eq!(*libc::__errno_location(), libc::EINTR, "waitpid failed");
            }
            assert!(libc::WIFEXITED(status));
            assert_eq!(libc::WEXITSTATUS(status), 0, "child must see an unmapped payload page");
        }
    }

    /// Regression for the memfd_secret descriptor inheritance defect: an
    /// `exec`ed helper must not retain the secret backing descriptor, so it
    /// cannot map the secret pages independently of the parent's guarded
    /// mapping. `O_CLOEXEC` must be applied atomically at `memfd_secret`
    /// creation; a later `fcntl(F_SETFD)` would leave an inheritable window.
    #[test]
    fn memfd_secret_descriptor_is_not_inherited_across_exec() -> Result<(), &'static str> {
        // Un-mask the regression first: when this kernel supports
        // `memfd_secret` at all (a zero-flag probe succeeds), the production
        // call must succeed too – a wrong flag namespace fails with `EINVAL`
        // and would otherwise silently force the weaker anonymous-mmap
        // fallback while this test reports success.
        #[allow(unsafe_code)]
        #[expect(clippy::disallowed_methods, reason = "probe memfd_secret support")]
        let probe = unsafe { libc::syscall(libc::SYS_memfd_secret, 0u32) as libc::c_int };
        if probe < 0 {
            // No memfd_secret on this kernel; the anonymous-mmap fallback has
            // no secret backing descriptor, so nothing can be inherited.
            return Ok(());
        }
        #[allow(unsafe_code)]
        unsafe {
            libc::close(probe);
        }

        // The descriptor created by the production allocation path, held open
        // exactly for the creation-to-close window that a concurrent fork/exec
        // could interleave with.
        let fd = try_memfd_secret();
        assert!(
            fd >= 0,
            "kernel supports memfd_secret but the production call failed (wrong flags?)"
        );

        // Direct flag check: the kernel must apply CLOEXEC at creation time.
        #[allow(unsafe_code)]
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        assert_eq!(
            flags & libc::FD_CLOEXEC,
            libc::FD_CLOEXEC,
            "memfd_secret descriptor is not CLOEXEC-marked (flags={flags})"
        );

        // Behavioral check while the descriptor is open: fork+exec a helper
        // and list its descriptors. Descriptors without FD_CLOEXEC survive
        // the exec; CLOEXEC-marked ones do not. The listing is piped, and Rust
        // marks the pipe descriptors themselves CLOEXEC.
        let output = std::process::Command::new("ls")
            .arg("-l")
            .arg("/proc/self/fd")
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .output()
            .expect("failed to spawn ls in execed child");
        let listing = String::from_utf8_lossy(&output.stdout);
        #[allow(unsafe_code)]
        unsafe {
            libc::close(fd);
        }

        assert!(
            output.status.success(),
            "ls /proc/self/fd must succeed in the execed child"
        );
        assert!(
            !listing.contains("secretmem"),
            "execed child inherited the memfd_secret backing descriptor:\n{listing}"
        );
        Ok(())
    }

    #[test]
    fn page_slot_protects_every_payload_page_and_both_guards_through_reuse() {
        use crate::GuardedBytes;

        // Exact-address reuse needs an arena whose idle reserve starts empty.
        if std::env::var_os("GUARDED_MEMORY_VERIFY_PAGE_SLOT").is_none() {
            let output = run_child(
                "platform::linux::tests::page_slot_protects_every_payload_page_and_both_guards_through_reuse",
                "GUARDED_MEMORY_VERIFY_PAGE_SLOT",
                "1",
            );
            assert!(output.status.success(), "{output:?}");
            return;
        }

        let ps = page_size();
        crate::pool::reserve_test_arena(5);
        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let _recorder = metrics::set_default_local_recorder(&recorder);
        let mut value = GuardedBytes::try_zeroed_transient(2 * ps + 17).unwrap();
        assert!(!handle.render().contains("guarded_memory_transient_fallbacks_total"));
        assert!(matches!(value.region, crate::Storage::PageSlot(_)));
        let base = value.read().as_bytes().as_ptr().addr() - crate::CANARY_LEN;
        let check = |readable: bool, writable: bool| {
            for i in 0..3 {
                let flags = vm_flags_for_address(base + i * ps).unwrap();
                let has = |wanted| flags.split_whitespace().any(|flag| flag == wanted);
                assert!(has("lo") && has("dd") && has("dc"));
                assert_eq!((has("rd"), has("wr")), (readable, writable));
            }
            for guard in [base - ps, base + 3 * ps] {
                let flags = vm_flags_for_address(guard).unwrap();
                assert!(!flags.split_whitespace().any(|flag| matches!(flag, "rd" | "wr" | "lo")));
            }
        };
        check(false, false);
        let mut fallback = GuardedBytes::try_zeroed_transient(2 * ps + 17).unwrap();
        assert!(matches!(fallback.region, crate::Storage::Dedicated(_)));
        assert!(
            handle
                .render()
                .lines()
                .any(|line| line == "guarded_memory_transient_fallbacks_total 1")
        );
        fallback.with_bytes_mut(|bytes| bytes.fill(0x77));
        value.with_bytes_mut(|bytes| {
            check(true, true);
            bytes.fill(0xa5);
        });
        value.with_bytes(|_| check(true, false));
        drop(value);
        fallback.with_bytes(|bytes| assert!(bytes.iter().all(|&b| b == 0x77)));
        check(false, false);

        // Reuse the three-page slot at a longer length. Read the underlying
        // slot before the public constructor has a chance to zero its input.
        let reused = crate::pool::allocate_page_slot(3 * ps - 2 * crate::CANARY_LEN).unwrap();
        assert_eq!(reused.payload_ptr().addr(), base);
        // SAFETY: this unsealed slot exclusively owns three writable pages.
        #[allow(unsafe_code)]
        let bytes = unsafe { std::slice::from_raw_parts(reused.payload_ptr(), 3 * ps) };
        assert!(bytes.iter().all(|&b| b == 0));
    }

    #[test]
    #[allow(unsafe_code)]
    fn arena_pages_are_locked_excluded_and_inaccessible_once_released() {
        let arena = reserve_arena(4).expect("reserve a small arena");
        assert_eq!(arena.pages(), 4);
        let page = arena.commit(2, 1).expect("commit one page");
        let address = page.as_ptr().addr();
        // SAFETY: the page was just committed read-write and is owned by this test.
        unsafe {
            assert!(
                std::slice::from_raw_parts(page.as_ptr(), page_size())
                    .iter()
                    .all(|byte| *byte == 0)
            );
            page.as_ptr().write_bytes(0x5a, page_size());
        }
        let flags = vm_flags_for_address(address).expect("committed page is mapped");
        for wanted in ["rd", "wr", "lo", "dd", "dc"] {
            assert!(
                flags.split_whitespace().any(|flag| flag == wanted),
                "committed pool page is missing VmFlag {wanted}: {flags}"
            );
        }
        // The neighbours were never committed and stay inaccessible.
        let neighbour = vm_flags_for_address(address - page_size()).expect("reserved page is mapped");
        assert!(
            !neighbour.split_whitespace().any(|flag| flag == "rd" || flag == "lo"),
            "{neighbour}"
        );

        arena.release(2, 1, page);
        let flags = vm_flags_for_address(address).expect("released page stays reserved");
        assert!(
            !flags.split_whitespace().any(|flag| flag == "rd" || flag == "lo"),
            "{flags}"
        );
        assert!(flags.split_whitespace().any(|flag| flag == "dd"), "{flags}");

        // A recommitted page comes back zero-filled.
        let again = arena.commit(2, 1).expect("recommit");
        assert_eq!(again.as_ptr().addr(), address);
        // SAFETY: as above.
        unsafe {
            assert!(
                std::slice::from_raw_parts(again.as_ptr(), page_size())
                    .iter()
                    .all(|byte| *byte == 0)
            );
        }
        arena.release(2, 1, again);
    }
}
