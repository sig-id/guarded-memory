# guarded-memory

Store keys, byte buffers, fixed-layout records and UTF-8 secrets in locked
memory. Dedicated allocations have guard pages on both sides and deny access
between uses. Moving a Rust handle leaves the underlying memory in place.

## Quick start

The library requires Rust 1.85 or later and the standard library. To run the
examples from a checkout, see [Development](#development). This example
uses the current main branch for the unreleased allocation API.

```toml
[dependencies]
guarded-memory = { git = "https://github.com/sig-id/guarded-memory.git", branch = "main" }
getrandom = "0.4"
```

```rust
use guarded_memory::{ConstantTimeEq, GuardedKey};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut key = GuardedKey::<32>::allocate()
        .map_err(|error| format!("cannot allocate key: {error}"))?;
    key.with_key_bytes_mut(|bytes| getrandom::fill(bytes))?;
    // Compare a supplied key without taking a plaintext copy.
    let matches = |candidate: &GuardedKey<32>| bool::from(key.ct_eq(candidate));
    assert!(matches(&key));
    Ok(())
}
```

Use `GuardedKey::<32>` when the call has no type context. A type annotation
also selects the 32-byte default, as in `let key: GuardedKey = GuardedKey::allocate()?;`.

`AllocationError` distinguishes an invalid layout, a locked-memory budget
refusal and an OS error. On Linux, check `ulimit -l` if a small allocation
fails. Each dedicated allocation locks at least one page, plus one shared
page for the canary key per process. Growing a reader briefly needs both
the old and new allocations.

## Choose storage

| Need | Start with | On allocation failure | Access |
| --- | --- | --- | --- |
| Fixed-size key | `GuardedKey::<32>::allocate()` | `Err(AllocationError)` | `with_key_bytes_mut`, `with_key_bytes` |
| Binary secret | `GuardedBytes::allocate(len)` | `Err(AllocationError)` | `with_bytes_mut`, `with_bytes` |
| Owned plaintext to transfer and wipe | `GuardedBytes::take_vec`, `SecretString::take_string` | `Err(AllocationError)`, source wiped | `with_bytes`, `with_secret` |
| Bounded input | `GuardedBytes::read_from_limited` | `io::Error` wrapping `AllocationError` | Only the input bytes are visible |
| Composite record | `Guarded::<SessionKeys>::allocate()` | `Err(AllocationError)` | `with_mut`, `with` |
| Short-lived credential | `SecretString::copy_from_str_transient` | `Err(AllocationError)` | `with_secret` |

The `try_zeroed`, `try_from_vec` and `try_from_owned` convenience methods
return `None` on allocation failure. The latter two also wipe the owned source.
Required constructors (`zeroed`, `new`, `from_slice`, `from_vec`) **abort**
on allocation failure. So do `SecretString`'s `Default`, `From`, `FromStr`
and `Clone` implementations.

`GuardedKey::new` and `GuardedBytes::new` wipe their mutable source on return.
Borrowed constructors such as `from_slice` leave source wiping to the caller.
Finish all reads before calling `zeroize(&mut self)`. For coordinated shutdown
only, `emergency_zeroize(&self)` aborts if any reader is active.

Prefer filling guarded storage directly. For typed records, derive
`FromBytes`, `IntoBytes`, `KnownLayout`, `Immutable` and `Unaligned` with
`zerocopy = { version = "0.8.66", features = ["derive"] }`. Use nonempty
records of inline bytes with no destructor. See [session keys](examples/session_keys.rs)
and [bounded input](examples/bounded_input.rs).

`into_resident()` keeps the original storage. `is_resident()` reports the
read policy. It cannot tell you whether a value has a dedicated mapping.

| Storage | Between accesses | After `into_resident()` |
| --- | --- | --- |
| Dedicated mapping, including fallback | Inaccessible | Read-only |
| Shared transient slot (up to 2032 bytes) | Read/write | Read/write |
| Whole-page transient slot | Inaccessible | Read-only |

Guard pages surround the shared arena. Larger slots have their own guard pages.
Budget for dedicated fallback when the arena fills. The pool caches up to
four empty pages per size class and four idle payload pages across larger slots. A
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

Report security concerns privately using the
[security policy](https://github.com/sig-id/guarded-memory/blob/main/SECURITY.md).

## Features

The three default features are independent. `serde` enables deserialization
and explicit plaintext adapters, `metrics` exports locked-memory and
failure counters, and `tracing` emits operational diagnostics. Disable all
three with `default-features = false`. Locking, admission, page protection
and wiping always apply. The `fuzzing` feature is reserved for test harnesses.

The metrics names start with `guarded_memory_`. Call
`record_locked_memory_metrics()` at scrape time with a metrics recorder
installed.

### Serde and formatting

`SecretString` implements `Deserialize` with the `serde` feature. It has no
blanket `Serialize` implementation. In a struct deriving both traits,
choose a field policy explicitly.

- Use `#[serde(skip_serializing)]` to omit a field from output. The field
  remains required on input unless you configure a default.
- Use `#[serde(serialize_with = "guarded_memory::plaintext::serialize")]`
  only for protocols that require the full plaintext.

`Debug` redacts the owning types and the exposed string guard. Formatting
`secret.expose_secret()` with `{}` or calling its `to_string()` reveals the text.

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
cargo nextest archive --locked --lib --tests --archive-file target/tests.tar.zst
cargo nextest run --archive-file target/tests.tar.zst
cargo test --locked --doc
sh scripts/check-readme.sh
cargo run --locked --example session_keys
cargo run --locked --example bounded_input
cargo check --locked --no-default-features --all-targets
cargo doc --locked --no-deps --all-features
```

The [release checklist](https://github.com/sig-id/guarded-memory/blob/main/RELEASING.md)
covers archived tests, the feature matrix and the crates.io dry run.
On Linux the normal suite skips one test that requires process-wide
locking. The native workflow runs it separately with a higher lock limit.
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
