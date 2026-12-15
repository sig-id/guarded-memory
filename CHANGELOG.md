# Changelog

## Unreleased

- Serialize canary initialization and reclaim idle pool pages under memory pressure.
- Bound native layouts by `isize::MAX` and run macOS tracing outside initialization locks.
- Rename `ProcessHardening::ptrace_scope_restricted` to `ptracer_exception_cleared`
  to describe the successful Linux operation. The trace field replaces `yama_ok`.
- Isolate parallel allocator tests and make the source-wipe tests portable to Windows.

## 1.0.0

Initial standalone release of guarded memory for Linux, macOS and Windows.

- Protect keys, bytes, fixed-layout records and UTF-8 strings in locked memory.
- Bound input size, wipe owned source buffers and compare guarded secrets in place.
- Choose dedicated pages, resident reads or a transient pool.
- Enable Serde adapters, tracing and metrics independently.
