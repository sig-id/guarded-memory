# Changelog

## Unreleased

### Breaking changes

- **Rust API** — Replace `ProcessHardening::ptrace_scope_restricted` with
  `ProcessHardening::ptracer_exception_cleared` in field accesses, struct
  literals and destructuring patterns.
- **Linux tracing** — Update log queries, dashboards and alerts that use
  `yama_ok` to read `ptracer_exception_cleared` instead.

Both fields report whether Linux accepted the request to clear a Yama
ptracer exception. A value of `true` does not establish which system-wide
ptrace policy is active. The Rust field is always `false` on macOS and Windows.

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
