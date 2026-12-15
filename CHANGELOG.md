# Changelog

## 2.0.0 (2026-12-15)

### Breaking changes

- **Wiping** — `GuardedBytes::zeroize` and `GuardedKey::zeroize` require
  `&mut self`. Finish reads first and bind the owner with `let mut`. For
  coordinated shutdown through a shared reference, `emergency_zeroize`
  retains the previous behavior and aborts if any read guard is active.
- **Input length** — `read_from` and `read_from_limited` still return
  `(buffer, used)`. The buffer now exposes exactly `used` bytes, including
  through comparisons, UTF-8 conversion and owned reads. Use `allocation_len()`
  for the old reserved size including the EOF byte. Applications writing into
  spare capacity need a separate buffer of the desired size.
- **Rust API** — Replace `ProcessHardening::ptrace_scope_restricted` with
  `ProcessHardening::ptracer_exception_cleared` in field accesses, struct
  literals and destructuring patterns.
- **Linux tracing** — Update log queries, dashboards and alerts that use
  `yama_ok` to read `ptracer_exception_cleared` instead.

Both fields report whether Linux accepted the request to clear a Yama
ptracer exception. A value of `true` does not establish which system-wide
ptrace policy is active. The Rust field is always `false` on macOS and Windows.

### Added

- Handle layout, lock budget and OS failures with `AllocationError` via
  `allocate`, `allocate_transient`, `take_vec`, `take_string` and `copy_from_str`
  where applicable. Existing `Option` constructors remain available.
- Derive `Debug` on structs containing `GuardedBytes` or `GuardedKey`. Both
  owners print a fixed redacted value.
- Run native tests on Linux, macOS and Windows. Linux checks process-wide
  locking separately and verifies page permissions after unwinding.
- Document private reporting in [SECURITY.md](SECURITY.md).

### Fixes

- Serialize canary initialization and reclaim idle pool pages under memory pressure.
- Bound native layouts by `isize::MAX` and run macOS tracing outside initialization locks.
- Isolate parallel allocator tests and make the source-wipe tests portable to Windows.

## 1.0.0

Initial standalone release of guarded memory for Linux, macOS and Windows.

- Protect keys, bytes, fixed-layout records and UTF-8 strings in locked memory.
- Bound input size, wipe owned source buffers and compare guarded secrets in place.
- Choose dedicated pages, resident reads or a transient pool.
- Enable Serde adapters, tracing and metrics independently.
