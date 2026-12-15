//! Read a bounded UTF-8 credential without staging a plaintext Vec.
use guarded_memory::{GuardedBytes, SecretString};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Synthetic input. A buffered reader may keep its own unguarded copy.
    let input = b"demonstration";
    let (buffer, _) = GuardedBytes::read_from_limited(input.as_slice(), 128, 4096)?;
    if buffer.is_empty() {
        return Err("empty credential".into());
    }

    // Reuse the allocation. The string contains only the bytes read.
    let credential = SecretString::try_from_utf8(buffer)?;
    credential.with_secret(|text| assert_eq!(text.as_bytes(), input));
    Ok(())
}
