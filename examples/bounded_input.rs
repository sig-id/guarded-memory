//! Read a bounded credential without staging a plaintext Vec.
use guarded_memory::GuardedBytes;

fn main() -> std::io::Result<()> {
    // Synthetic input. A buffered reader may keep its own unguarded copy.
    let input = b"demonstration";
    let (buffer, used) = GuardedBytes::read_from_limited(input.as_slice(), 128, 4096)?;
    buffer.with_bytes(|bytes| {
        // Only bytes[..used] belong to the input. The rest is reserved capacity.
        if bytes[..used].is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "empty credential",
            ));
        }
        Ok(())
    })
}
