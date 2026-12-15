//! Fixed-layout secrets with the same lifecycle as dedicated byte buffers.

use std::marker::PhantomData;

use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

use crate::{AllocationError, GuardedBytes};

/// A fixed-size record stored entirely inside a dedicated guarded allocation.
///
/// Derive the five zerocopy traits on a `#[repr(C)]` record of byte arrays.
/// These bounds allow every bit pattern (including zero), rule out padding
/// and interior mutability, and require alignment one. Constructors also
/// reject empty records and destructors at compile time. The allocation is
/// wiped as bytes, so no user code runs on the payload during teardown.
///
/// Fill fields in place with [`Self::with_mut`]. A closure can still copy data
/// out. Keep its result free of plaintext and avoid deriving `Copy` or `Debug`
/// on the record.
///
/// ```
/// use guarded_memory::Guarded;
/// let mut pair = Guarded::<[[u8; 32]; 2]>::try_zeroed().unwrap();
/// pair.with_mut(|keys| keys[0].fill(7));
/// pair.with(|keys| assert_eq!(keys[0][0], 7));
/// ```
///
/// ```compile_fail
/// use guarded_memory::Guarded;
/// let _ = Guarded::<String>::try_zeroed();
/// ```
pub struct Guarded<T> {
    bytes: GuardedBytes,
    record: PhantomData<T>,
}

impl<T: FromBytes + IntoBytes + Immutable + KnownLayout + Unaligned> Guarded<T> {
    const fn check_layout() {
        assert!(size_of::<T>() > 0, "a guarded record cannot be empty");
        assert!(!std::mem::needs_drop::<T>(), "a guarded record cannot require drop");
    }

    /// Allocate a zeroed record, returning `None` if locked storage is unavailable.
    pub fn try_zeroed() -> Option<Self> {
        Self::allocate().ok()
    }

    /// Allocate a zeroed record, preserving the cause of allocation failure.
    pub fn allocate() -> Result<Self, AllocationError> {
        const { Self::check_layout() };
        Ok(Self {
            bytes: GuardedBytes::allocate(size_of::<T>())?,
            record: PhantomData,
        })
    }

    /// Allocate a required zeroed record. Aborts if allocation fails.
    pub fn zeroed() -> Self {
        const { Self::check_layout() };
        Self {
            bytes: GuardedBytes::zeroed(size_of::<T>()),
            record: PhantomData,
        }
    }

    /// Borrow the record while its pages are readable.
    pub fn with<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        self.bytes.with_bytes(|bytes| {
            // Exact size and byte alignment are guaranteed at construction.
            f(T::ref_from_bytes(bytes).unwrap_or_else(|_| std::process::abort()))
        })
    }

    /// Borrow the record exclusively while its pages are writable.
    pub fn with_mut<R>(&mut self, f: impl FnOnce(&mut T) -> R) -> R {
        self.bytes
            .with_bytes_mut(|bytes| f(T::mut_from_bytes(bytes).unwrap_or_else(|_| std::process::abort())))
    }
}

impl<T> std::fmt::Debug for Guarded<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Guarded([REDACTED])")
    }
}
