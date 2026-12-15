# Changelog

## 1.0.0

Initial standalone release of guarded memory for Linux, macOS and Windows.

- Protect keys, bytes, fixed-layout records and UTF-8 strings in locked memory.
- Bound input size, wipe owned source buffers and compare guarded secrets in place.
- Choose dedicated pages, resident reads or a transient pool.
- Enable Serde adapters, tracing and metrics independently.
