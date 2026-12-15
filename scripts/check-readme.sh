#!/bin/sh
# Run the first TOML and Rust blocks as a standalone consumer of this checkout.
set -eu
cd "$(dirname "$0")/.."
consumer=target/readme-consumer
mkdir -p "$consumer/src"

extract_block() {
    awk -v language="$1" '
        $0 == "```" language { inside = 1; next }
        inside && $0 == "```" { exit }
        inside { print }
    ' README.md
}

{
    printf '%s\n' '[package]' 'name = "readme-consumer"' 'version = "0.0.0"' 'edition = "2024"' '[workspace]'
    extract_block toml | sed 's|^guarded-memory = .*|guarded-memory = { path = "../.." }|'
} > "$consumer/Cargo.toml"
extract_block rust > "$consumer/src/main.rs"
cargo run --manifest-path "$consumer/Cargo.toml"
