//! Process-wide admission for physically locked pages. A charge outlives the
//! OS mapping, including when a pool keeps an empty page for reuse.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use crate::{AllocationMode, platform};

/// Why a fallible guarded allocation could not be satisfied.
#[derive(Debug)]
#[non_exhaustive]
pub enum AllocationError {
    /// The payload, framing or page rounding would exceed the platform size limit.
    InvalidLayout,
    /// The process cannot admit the requested locked pages within its budget.
    LockBudgetExceeded,
    /// The OS refused the mapping or page lock. The original error is preserved.
    Os(std::io::Error),
}

impl std::fmt::Display for AllocationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidLayout => f.write_str("guarded allocation exceeds the platform size limit"),
            Self::LockBudgetExceeded => f.write_str("guarded allocation exceeds the locked-memory limit"),
            Self::Os(error) => write!(f, "guarded memory allocation failed: {error}"),
        }
    }
}

impl std::error::Error for AllocationError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Os(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum ChargeKind {
    Dedicated,
    Pool,
    Fallback,
}

#[cfg(any(test, feature = "metrics"))]
impl ChargeKind {
    fn name(self) -> &'static str {
        match self {
            Self::Dedicated => "dedicated",
            Self::Pool => "pool",
            Self::Fallback => "fallback",
        }
    }
}

struct Budget {
    used: AtomicUsize,
    placements: [AtomicUsize; 3],
    failures: [AtomicU64; 3],
}

impl Budget {
    const fn new() -> Self {
        Self {
            used: AtomicUsize::new(0),
            placements: [const { AtomicUsize::new(0) }; 3],
            failures: [const { AtomicU64::new(0) }; 3],
        }
    }

    fn acquire(&self, bytes: usize, placement: ChargeKind, limit: Option<usize>) -> Option<Charge<'_>> {
        #[allow(deprecated, reason = "Rust 1.85 uses the original name for AtomicUsize::try_update")]
        self.used
            .fetch_update(Relaxed, Relaxed, |used| {
                used.checked_add(bytes)
                    .filter(|sum| *sum <= limit.unwrap_or(usize::MAX))
            })
            .ok()?;
        self.placements[placement as usize].fetch_add(bytes, Relaxed);
        Some(Charge {
            budget: self,
            bytes,
            placement,
        })
    }

    fn can_retain(&self, limit: Option<usize>) -> bool {
        limit.is_none_or(|limit| self.used.load(Relaxed) <= guarded_cache_admission_limit(limit))
    }
}

#[cfg(all(unix, not(miri)))]
#[allow(unsafe_code)]
pub(crate) fn soft_limit() -> Option<usize> {
    let mut limit = std::mem::MaybeUninit::uninit();
    // SAFETY: getrlimit initializes the output struct on success.
    if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, limit.as_mut_ptr()) } != 0 {
        return Some(0);
    }
    // SAFETY: getrlimit succeeded.
    let soft = unsafe { limit.assume_init() }.rlim_cur;
    (soft != libc::RLIM_INFINITY).then(|| usize::try_from(soft).unwrap_or(usize::MAX))
}

#[cfg(any(windows, miri))]
pub(crate) fn soft_limit() -> Option<usize> {
    None
}

// Charged only after a native secretmem mapping has been populated.
#[cfg(any(test, feature = "metrics", all(target_os = "linux", not(miri))))]
pub(crate) static SECRETMEM_BYTES: AtomicUsize = AtomicUsize::new(0);

static PROCESS: Budget = Budget::new();

/// Maximum total guarded charge at which the process admits a retained cache key.
pub const fn guarded_cache_admission_limit(soft_limit: usize) -> usize {
    soft_limit / 2
}

/// May a cache retain an already allocated key? Every candidate's full
/// charge is already in the total, including concurrent loads and evicted
/// keys still in use. Reserve half the finite process limit for new work.
pub fn can_retain_guarded_key() -> bool {
    PROCESS.can_retain(soft_limit())
}

pub(crate) struct Charge<'a> {
    budget: &'a Budget,
    bytes: usize,
    placement: ChargeKind,
}

impl Drop for Charge<'_> {
    fn drop(&mut self) {
        self.budget.placements[self.placement as usize].fetch_sub(self.bytes, Relaxed);
        self.budget.used.fetch_sub(self.bytes, Relaxed);
    }
}

pub(crate) fn charge(bytes: usize, placement: ChargeKind) -> Option<Charge<'static>> {
    PROCESS.acquire(bytes, placement, soft_limit())
}

pub(crate) fn failed(placement: ChargeKind) {
    PROCESS.failures[placement as usize].fetch_add(1, Relaxed);
}

/// Keep the charge until the native region's destructor has unlocked it.
pub(crate) struct Region {
    mapping: platform::GuardedRegion,
    _charge: Charge<'static>,
}

impl std::ops::Deref for Region {
    type Target = platform::GuardedRegion;
    fn deref(&self) -> &Self::Target {
        &self.mapping
    }
}

impl Region {
    pub(crate) fn allocate(
        payload: usize, mode: AllocationMode, placement: ChargeKind,
    ) -> Result<Self, AllocationError> {
        let (span, _) =
            platform::guarded_region_layout(payload, platform::page_size()).ok_or(AllocationError::InvalidLayout)?;
        let reservation = charge(span, placement).ok_or(AllocationError::LockBudgetExceeded)?;
        Ok(Self {
            mapping: platform::alloc_guarded_region(payload, mode).map_err(AllocationError::Os)?,
            _charge: reservation,
        })
    }
}

/// Publish a snapshot when scraping, including pages allocated before the
/// recorder was installed. Infinity represents the absence of a finite limit.
#[cfg(any(test, feature = "metrics"))]
pub fn record_locked_memory_metrics() {
    metrics::gauge!("guarded_memory_secretmem_bytes").set(SECRETMEM_BYTES.load(Relaxed) as f64);
    metrics::gauge!("guarded_memory_locked_limit_bytes").set(soft_limit().map_or(f64::INFINITY, |v| v as f64));
    for placement in [ChargeKind::Dedicated, ChargeKind::Pool, ChargeKind::Fallback] {
        let label = placement.name();
        metrics::gauge!("guarded_memory_locked_bytes", "placement" => label)
            .set(PROCESS.placements[placement as usize].load(Relaxed) as f64);
        metrics::counter!("guarded_memory_allocation_failures_total", "placement" => label)
            .absolute(PROCESS.failures[placement as usize].load(Relaxed));
    }
}

#[cfg(test)]
mod properties;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_headroom_survives_cache_pressure_and_failed_reservations() {
        let budget = Budget::new();
        let limit = Some(4 * 4096);
        let cached = budget.acquire(2 * 4096, ChargeKind::Dedicated, limit).unwrap();
        assert!(budget.can_retain(limit));
        // A charge that would overflow the total is refused, with or without a limit.
        assert!(budget.acquire(usize::MAX, ChargeKind::Dedicated, limit).is_none());
        assert!(budget.acquire(usize::MAX, ChargeKind::Dedicated, None).is_none());
        assert_eq!(
            budget.used.load(Relaxed),
            2 * 4096,
            "a refused charge leaves nothing behind"
        );
        let candidate = budget.acquire(4096, ChargeKind::Dedicated, limit).unwrap();
        assert!(!budget.can_retain(limit));
        let request = budget.acquire(4096, ChargeKind::Pool, limit).unwrap();
        assert!(budget.acquire(4096, ChargeKind::Fallback, limit).is_none());
        drop(candidate);
        assert!(budget.acquire(4096, ChargeKind::Fallback, limit).is_some());
        drop((request, cached));
        assert_eq!(budget.used.load(Relaxed), 0);
        assert!(budget.placements.iter().all(|used| used.load(Relaxed) == 0));
    }
}
