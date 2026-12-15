//! Generate two independent keys inside one protected allocation.
use guarded_memory::Guarded;
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

#[repr(C)]
#[derive(FromBytes, IntoBytes, Immutable, KnownLayout, Unaligned)]
struct SessionKeys {
    inbound: [u8; 32],
    outbound: [u8; 32],
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut keys = Guarded::<SessionKeys>::allocate()?;
    keys.with_mut(|record| getrandom::fill(record.as_mut_bytes()))?;
    keys.with(|record| {
        // Pass each borrowed field to its consumer here.
        assert_eq!(record.inbound.len(), record.outbound.len());
    });
    Ok(())
}
