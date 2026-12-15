# guarded-memory

Store keys, byte buffers, fixed-layout records and UTF-8 secrets in locked
memory. Dedicated allocations have guard pages on both sides and deny access
between uses. Moving a Rust handle leaves the underlying memory in place.

## Quick start

The library requires Rust 1.85 or later and the standard library. To run the
examples from a checkout before publication, see [Development](#development).

```toml
[dependencies]
guarded-memory = "1.0"
getrandom = "0.4"
```

```rust
use guarded_memory::{ConstantTimeEq, GuardedKey};

fn main() -> Result<(), getrandom::Error> {
    let mut key = GuardedKey::<32>::zeroed();
    key.with_key_bytes_mut(|bytes| getrandom::fill(bytes))?;
    // Compare a supplied key without taking a plaintext copy.
    let matches = |candidate: &GuardedKey<32>| bool::from(key.ct_eq(candidate));
    assert!(matches(&key));
    Ok(())
}
```

The `zeroed` constructors abort on allocation failure. Use `try_zeroed`
and handle `None` for recoverable
resource exhaustion. Check the host's locked-memory limit (`ulimit -l` on
Linux) before sizing workloads. Each dedicated allocation locks at least
one page, plus one shared page for the canary key per process.

## Choose storage

| Need | Start with | Access |
| --- | --- | --- |
| Fixed-size key | `GuardedKey::<32>::try_zeroed()` | `with_key_bytes_mut`, `with_key_bytes` |
| Binary secret | `GuardedBytes::try_zeroed(len)` | `with_bytes_mut`, `with_bytes` |
| Owned plaintext to transfer and wipe | `GuardedBytes::try_from_vec`, `SecretString::try_from_owned` | `with_bytes`, `with_secret` |
| Bounded input | `GuardedBytes::read_from_limited` | Use only the returned prefix length |
| Composite record | `Guarded::<SessionKeys>::try_zeroed()` | `with_mut`, `with` |
| Short-lived credential | `SecretString::try_from_borrowed_transient` | `with_secret` |

`GuardedKey::new` and `GuardedBytes::new` wipe their mutable source.
Borrowed constructors such as `from_slice` leave source wiping to the caller.
Prefer filling guarded storage directly. For typed records, derive
`FromBytes`, `IntoBytes`, `KnownLayout`, `Immutable` and `Unaligned` with
`zerocopy = { version = "0.8.66", features = ["derive"] }`. Use nonempty
records of inline bytes with no destructor. See [session keys](examples/session_keys.rs)
and [bounded input](examples/bounded_input.rs).

For frequent reads, `into_resident()` keeps a dedicated mapping read-only
between uses. Small transient values (up to 2032 bytes) share locked pages
that remain readable and writable. Guard pages surround the arena. Larger
transient values have their own guard pages and scoped access. Budget for
dedicated fallback when the arena fills. The pool caches up to four empty
pages per size class and four idle payload pages across larger slots. A
failed allocation releases idle pool pages and retries once, including for
dedicated requests.

Import `ConstantTimeEq` for `ct_eq` on keys and buffers. Feed the resulting
`Choice` directly to `out.ct_select(&a, &b, choice)`. Zero selects `a` and
one selects `b`. For buffers, a length mismatch returns `None` without
changing the destination. Key lengths are checked at compile time.

## Threat model and limits

The allocator limits swapping, accidental disclosure between uses and
residual plaintext on release. Keyed canaries detect writes that disturb
the frame. Guard pages catch accesses that reach them. Protection applies
to the mapping across the process, including every thread while a scope is
open. Close scopes before awaiting unrelated work. Never fork a worker
while guarded mappings are being constructed on Linux. Start workers before
provisioning secrets or use immediate trusted exec without child callbacks.

| Protection | Linux | macOS | Windows |
| --- | --- | --- | --- |
| Locked mappings | `memfd_secret` where available, otherwise locked anonymous pages | `mmap` and `mlock` | `VirtualAlloc` and `VirtualLock` |
| Dump exclusion | Per region | First allocation permanently disables core dumps process-wide | No dump exclusion |
| Fork exclusion | `MADV_DONTFORK` | `VM_INHERIT_NONE` | Inapplicable |
| Process hardening via `harden_process()` | Core limit and dumpability, best-effort removal of Yama ptracer exceptions | Core limit and deny attach | Best-effort DEP |

On Linux, apply process hardening after changing credentials. Changes to
effective or filesystem IDs may reset dumpability. The returned
`ptracer_exception_cleared` field reports whether the kernel accepted the
request to clear a Yama exception. System policy determines the tracing restrictions.

Other native targets fail to compile. Protection failures and corrupted
canaries can abort the process. Destructors cannot run after an abort.
Callers remain responsible for copies in registers, stack spills, buffered
I/O, serialization and downstream libraries. Lengths and allocation
patterns are public. Comparison and selection avoid secret-dependent
branches in the byte loop. Timing still depends on public lengths, storage,
the compiler and hardware. This crate cannot defend against a compromised
kernel or arbitrary code execution inside the process.

## Features

The three default features are independent. `serde` enables deserialization
and explicit plaintext adapters, `metrics` exports locked-memory and
failure counters, and `tracing` emits operational diagnostics. Disable all
three with `default-features = false`. Locking, admission, page protection
and wiping always apply. The `fuzzing` feature is reserved for test harnesses.

The metrics names start with `guarded_memory_`. Call
`record_locked_memory_metrics()` at scrape time with a metrics recorder
installed. The Serde adapters in `plaintext` intentionally expose secret
text to a serializer. Only enable them at trusted boundaries.

## Development

With Nix flakes, enter `nix develop` for Rust 1.100, rustfmt, Clippy and
cargo-nextest. If you use direnv, review `.envrc` and run `direnv allow`
once to load that shell automatically. Test and benchmark dependencies
use the development toolchain. To check the library on the minimum
supported Rust version, run `nix develop .#msrv -c cargo check --locked --lib --all-features`.

For Miri, use the separate pinned nightly shell with matching Rust sources.

```sh
nix develop .#miri -c cargo miri test --locked --lib miri_model_tracks_protection_across_guard_lifecycle
```

Remove the test name to run all library tests under Miri. Miri uses a heap
model for page protection. Run the native tests too to exercise OS calls.

Run the following commands from the repository root with the committed lockfile.

```sh
cargo run --locked --example session_keys
cargo run --locked --example bounded_input
cargo check --locked --no-default-features --all-targets
cargo doc --locked --no-deps --all-features
```

The [release checklist](https://github.com/sig-id/guarded-memory/blob/main/RELEASING.md)
covers archived tests, the feature matrix and the crates.io dry run.
The `fuzz/` workspace contains lifecycle, bounded input and secret string
harnesses. Run one with `cargo +nightly fuzz run memguard_lifecycle`.

The [Criterion benchmark](benches/guarded.rs) measures allocation and drop
around the slab cutoff, scoped reads across storage modes and resident
comparisons with equal inputs and early or late differences. Operators can
run `cargo bench --locked --bench guarded -- --save-baseline local`
on an idle host. Record the revision, CPU, OS and kernel, Rust version,
page size, locked-memory limit and feature flags with results. Compare
runs on the same host. These benchmarks measure latency and cannot prove
constant-time execution.

## License

Licensed under either [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE)
at your option.
