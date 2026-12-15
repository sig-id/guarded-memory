# Preparing a release

Use a clean checkout of the commit intended for publication. Check that
`Cargo.toml`, the lockfile and the changelog agree. Run native checks on
Linux, macOS and Windows. The example commands below use a POSIX shell
and require cargo-nextest. The Linux tests exercise real page locks,
process limits and fork behavior in isolated child processes.

```sh
set -eu
nix develop .#msrv -c cargo check --locked --lib --no-default-features
nix develop .#msrv -c cargo check --locked --lib
nix develop .#msrv -c cargo check --locked --lib --all-features
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --locked --all-features --no-deps
cargo test --locked --doc
cargo test --locked --doc --no-default-features
sh scripts/check-readme.sh
cargo run --locked --example session_keys
cargo run --locked --example bounded_input
for features in metrics tracing serde metrics,tracing metrics,serde tracing,serde
do
  cargo check --locked --no-default-features --features "$features"
done
cargo nextest archive --locked --lib --test guarded_api --test guarded_read --test source_wipe --archive-file target/full.tar.zst
cargo nextest run --archive-file target/full.tar.zst -E 'package(guarded-memory)'
cargo nextest archive --locked --no-default-features --test guarded_api --test guarded_read --test source_wipe --archive-file target/minimal.tar.zst
cargo nextest run --archive-file target/minimal.tar.zst -E 'package(guarded-memory)'
cargo check --manifest-path fuzz/Cargo.toml --locked --bins
cargo package --locked --list
cargo publish --locked --dry-run
```

The README smoke test runs the quick start in its own crate against this
checkout, with only the dependencies shown to consumers. Update the Git
dependency in the README to the release version before publishing.

The unit tests exercise every integration through development dependencies.
The second archive links integration tests against the minimal library.
Check that the package contains both licenses, source, tests, benchmarks
and examples. Review the generated manifest for local paths. Confirm the
package builds outside this checkout before publishing.

After approval, the release operator publishes from the same clean commit
with `cargo publish --locked`. Verify the version on crates.io and docs.rs
before tagging the commit. Keep registry credentials out of this repository.
