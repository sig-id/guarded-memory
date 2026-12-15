//! Locked slab arena for transient secrets.
//!
//! A dedicated guarded region costs one mapping, one or more locked pages and several
//! syscalls per value, plus two `mprotect` calls per access scope. That suits
//! long-lived keys. Request credentials live for one request and arrive by the
//! thousand, so the transient constructors place them here instead.
//!
//! # Arena
//!
//! The pool reserves one address range at first use: [`ARENA_PAGES`] pages
//! (fewer if the OS refuses that much) with one inaccessible guard page at
//! each end, excluded from dumps and from
//! forked children. Every page starts inaccessible and unbacked. A page is
//! made usable and locked when a size class needs a chunk, and is unlocked,
//! dropped and made inaccessible again when its chunk empties beyond the
//! retained reserve. All slab classes draw pages from the same range, so they
//! share its two guard pages; which class a page serves is recorded here,
//! outside the arena.
//!
//! Values larger than a slab slot take one contiguous run in the same arena:
//! N locked payload pages between two inaccessible guard pages. Scoped
//! protections cover the whole payload. At most four idle payload pages in
//! total stay locked for exact-page-count reuse; other spans return to the
//! free list, where adjacent runs coalesce.
//!
//! When no suitable run is available, or the OS refuses to lock it,
//! allocation reports failure and the caller falls back to a dedicated region.
//!
//! # Chunk layout
//!
//! A chunk is one page cut into equal slots of one size class, with a canary
//! before the first slot, between every two neighbours and after the last:
//!
//! ```text
//! | canary | slot 0 | canary | slot 1 | canary | ... | slot n-1 | canary | unused |
//! ```
//!
//! A slot holds the secret followed by zero padding up to the class capacity.
//! The canaries are written when the page is brought into use and stay put
//! while slots come and go.
//!
//! # What a slab slot keeps and gives up
//!
//! It keeps page locking, dump and fork exclusion, canaries on both sides and
//! zeroization. It gives up `PROT_NONE` at rest and guard pages of its own:
//! the nearest inaccessible page is the next unused arena page or the arena's
//! own guard.
//!
//! A chunk is exactly one page, so a set of live transient values locks at
//! most as many pages as the same values would in dedicated regions, plus
//! [`RETAINED_EMPTY_CHUNKS`] pages per slab class and [`RETAINED_SPAN_PAGES`] across spans. Admission budgets computed
//! with `GuardedBytes::locked_bytes_for_len` stay upper bounds.
//!
//! Slot and page bookkeeping lives outside the arena, so corrupting a slot
//! cannot redirect the allocator.

use std::ops::Range;
use std::ptr::NonNull;
use std::sync::{Mutex, MutexGuard};

use zeroize::Zeroize;

use crate::canary::{self, CANARY_LEN};
use crate::{budget, lock_or_abort, platform};

/// Secret capacity of a slot in each size class.
///
/// A slot occupies its capacity plus one canary, so on a 4 KiB page the
/// classes hold 102, 56, 30, 15, 7, 4 and 2 slots.
pub(crate) const SLOT_CAPACITIES: [usize; 7] = [32, 64, 128, 256, 512, 1008, 2032];

/// Largest secret in a sub-page slab slot.
pub(crate) const MAX_SLAB_LEN: usize = SLOT_CAPACITIES[SLOT_CAPACITIES.len() - 1];

/// Pages reserved for the arena, fixed for the life of the process. Address
/// space only: a page costs memory and locked-memory budget while in use.
pub(crate) const ARENA_PAGES: usize = 4096;

/// Smallest reservation worth having. The reservation is halved down to this
/// when the OS refuses the full size, which a process that locks all future
/// mappings can do while the reservation is briefly charged to its limit.
pub(crate) const MIN_ARENA_PAGES: usize = 64;

/// Empty chunks kept per size class so a workload hovering at a chunk boundary
/// does not lock and unlock a page on every request.
const RETAINED_EMPTY_CHUNKS: usize = 4;

/// Bytes from one slot's first secret byte to the next slot's.
fn stride(class: usize) -> usize {
    SLOT_CAPACITIES[class] + CANARY_LEN
}

/// Slots in one chunk: every slot is followed by a canary and the chunk starts with one.
fn slots_per_chunk(class: usize) -> usize {
    (platform::page_size() - CANARY_LEN) / stride(class)
}

/// The reserved range and which of its pages are unused.
struct Arena {
    mapping: platform::Arena,
    /// Sorted, coalesced runs. A guarded slot takes its two guard pages out of
    /// the same free list as its payload, so neither guard can become a slab.
    free: Vec<Range<usize>>,
    idle_spans: Vec<SpanAllocation>,
}

/// Total locked payload pages retained across all variable-size slots.
const RETAINED_SPAN_PAGES: usize = 4;

impl Arena {
    fn new(mapping: platform::Arena) -> Self {
        let free = std::iter::once(0..mapping.pages()).collect();
        Self {
            mapping,
            free,
            idle_spans: Vec::new(),
        }
    }

    fn take_run(&mut self, pages: usize) -> Option<Range<usize>> {
        let i = self.free.iter().position(|run| run.len() >= pages)?;
        let free = &mut self.free[i];
        let taken = free.start..free.start + pages;
        free.start = taken.end;
        if free.start == free.end {
            self.free.remove(i);
        }
        Some(taken)
    }

    fn return_run(&mut self, mut run: Range<usize>) {
        let i = self.free.partition_point(|free| free.end < run.start);
        while let Some(free) = self.free.get(i) {
            if free.start > run.end {
                break;
            }
            if free.end != run.start && free.start != run.end {
                std::process::abort();
            }
            run.start = run.start.min(free.start);
            run.end = run.end.max(free.end);
            self.free.remove(i);
        }
        self.free.insert(i, run);
    }

    fn release_span(&mut self, slot: SpanAllocation) {
        self.mapping
            .release_span(slot.run.start + 1, slot.payload_pages(), slot.span);
        self.return_run(slot.run);
    }

    /// Reclaim retained spans before falling back under address or lock pressure.
    fn commit_run<T>(
        &mut self, pages: usize, commit: impl Fn(&platform::Arena, usize) -> Option<T>,
    ) -> Option<(Range<usize>, T)> {
        loop {
            if let Some(run) = self.take_run(pages) {
                if let Some(value) = commit(&self.mapping, run.start) {
                    return Some((run, value));
                }
                self.return_run(run);
            }
            let idle = self.idle_spans.pop()?;
            self.release_span(idle);
        }
    }

    fn allocate_span(&mut self, pages: usize) -> Option<SpanAllocation> {
        if let Some(i) = self.idle_spans.iter().position(|slot| slot.payload_pages() == pages) {
            let slot = self.idle_spans.swap_remove(i);
            platform::unprotect_page_write(&slot.span);
            return Some(slot);
        }
        let total = pages.checked_add(2)?;
        let (run, (span, charge)) = self.commit_run(total, |mapping, first| {
            let charge = budget::charge(pages.checked_mul(platform::page_size())?, budget::ChargeKind::Pool)?;
            Some((mapping.commit_span(first + 1, pages)?, charge))
        })?;
        Some(SpanAllocation {
            run,
            span,
            _charge: charge,
        })
    }

    fn recycle_span(&mut self, slot: SpanAllocation) {
        let retained: usize = self.idle_spans.iter().map(SpanAllocation::payload_pages).sum();
        if slot.payload_pages() <= RETAINED_SPAN_PAGES - retained {
            platform::protect_page(&slot.span);
            self.idle_spans.push(slot);
        } else {
            self.release_span(slot);
        }
    }
}

struct SpanAllocation {
    run: Range<usize>,
    span: platform::PageSpan,
    _charge: budget::Charge<'static>,
}

impl SpanAllocation {
    fn payload_pages(&self) -> usize {
        self.run.len() - 2
    }
}

/// One protected arena slot, exclusively owning N payload pages and two guards.
pub(crate) struct PageSlot(Option<SpanAllocation>);

impl std::ops::Deref for PageSlot {
    type Target = platform::PageSpan;

    fn deref(&self) -> &Self::Target {
        &self.0.as_ref().unwrap_or_else(|| std::process::abort()).span
    }
}

impl PageSlot {
    /// Wipe and release the complete slot before it can serve another owner.
    ///
    /// # Safety
    /// The owner must have made the entire payload writable.
    #[allow(unsafe_code)]
    pub(crate) unsafe fn release_writable(&mut self) {
        let slot = self.0.take().unwrap_or_else(|| std::process::abort());
        let len = slot.payload_pages() * platform::page_size();
        // SAFETY: this slot exclusively owns the full writable payload.
        unsafe { std::slice::from_raw_parts_mut(slot.span.payload_ptr(), len) }.zeroize();
        let mut state = lock_arena();
        let ArenaState::Reserved(arena) = &mut *state else {
            std::process::abort()
        };
        arena.recycle_span(slot);
    }
}

impl Drop for PageSlot {
    fn drop(&mut self) {
        // GuardedBytes normally returns the slot immediately after verifying it.
        // Also clean up if initialization unwinds before the owner is built.
        if self.0.is_some() {
            platform::unprotect_page_write(self);
            // SAFETY: the full span is now writable and exclusively owned.
            #[allow(unsafe_code)]
            unsafe {
                self.release_writable();
            }
        }
    }
}

pub(crate) fn allocate_page_slot(len: usize) -> Option<PageSlot> {
    let pages = canary::framed_len(len)?.div_ceil(platform::page_size());
    let slot = lock_arena().get(platform::reserve_arena)?.allocate_span(pages)?;
    Some(PageSlot(Some(slot)))
}

enum ArenaState {
    Unreserved,
    Reserved(Arena),
    /// The OS refused the reservation; every transient value falls back.
    Unavailable,
}

static ARENA: Mutex<ArenaState> = Mutex::new(ArenaState::Unreserved);

/// Restrict the reservation in an isolated child so the public fallback path
/// can be exercised without depending on the host's locked-memory budget.
#[cfg(all(test, target_os = "linux", not(miri)))]
pub(crate) fn reserve_test_arena(pages: usize) {
    let mut state = lock_arena();
    assert!(matches!(*state, ArenaState::Unreserved));
    *state = ArenaState::Reserved(Arena::new(platform::reserve_arena(pages).expect("test arena")));
}

/// Usable pages of the reservation, for a test that checks what the kernel admitted.
#[cfg(all(test, target_os = "linux", not(miri)))]
pub(crate) fn reserved_pages() -> Option<usize> {
    match &*lock_arena() {
        ArenaState::Reserved(arena) => Some(arena.mapping.pages()),
        _ => None,
    }
}

fn lock_arena() -> MutexGuard<'static, ArenaState> {
    // No code path panics while holding the arena lock; a poisoned lock means
    // the bookkeeping can no longer be trusted.
    lock_or_abort(&ARENA)
}

impl ArenaState {
    /// The reserved arena, reserving it on first use. `reserve` is asked for
    /// each halving size from [`ARENA_PAGES`] down to [`MIN_ARENA_PAGES`]; once
    /// every size is refused the pool stays unavailable for the life of the
    /// process, and no later request asks again.
    fn get(&mut self, reserve: impl FnMut(usize) -> Option<platform::Arena>) -> Option<&mut Arena> {
        if matches!(self, Self::Unreserved) {
            let sizes = std::iter::successors(Some(ARENA_PAGES), |pages| {
                (*pages > MIN_ARENA_PAGES).then_some(pages / 2)
            });
            *self = match sizes.into_iter().find_map(reserve) {
                Some(mapping) => Self::Reserved(Arena::new(mapping)),
                None => Self::Unavailable,
            };
        }
        match self {
            Self::Reserved(arena) => Some(arena),
            _ => None,
        }
    }
}

/// Bring one zero-filled slab page into use.
fn commit_page() -> Option<(usize, NonNull<u8>, budget::Charge<'static>)> {
    let (run, (base, charge)) = lock_arena()
        .get(platform::reserve_arena)?
        .commit_run(1, |mapping, page| {
            let charge = budget::charge(platform::page_size(), budget::ChargeKind::Pool)?;
            Some((mapping.commit(page, 1)?, charge))
        })?;
    Some((run.start, base, charge))
}

/// Return a wiped slab page to the arena.
fn release_page(page: usize, base: NonNull<u8>) {
    let mut state = lock_arena();
    let ArenaState::Reserved(arena) = &mut *state else {
        std::process::abort();
    };
    arena.mapping.release(page, 1, base);
    arena.return_run(page..page + 1);
}

struct Chunk {
    _charge: crate::budget::Charge<'static>,
    /// First byte of the page.
    base: NonNull<u8>,
    /// Arena page backing this chunk.
    page: usize,
    /// Bit `i` set means slot `i` is free.
    free: Box<[u64]>,
    free_slots: usize,
    /// This chunk's position in `Class::available`; meaningful while it has a free slot.
    available_at: usize,
}

// SAFETY: a chunk is the exclusive owner of its page. The pointer is only
// dereferenced by the slot that owns the bytes or under the chunk's class lock.
#[allow(unsafe_code)]
unsafe impl Send for Chunk {}

impl Chunk {
    /// Address of the canary in front of slot `index` (`index == slots` is the last canary).
    fn canary_ptr(&self, class: usize, index: usize) -> *mut u8 {
        // SAFETY: `index <= slots_per_chunk(class)`, so the canary lies inside the page.
        #[allow(unsafe_code)]
        unsafe {
            self.base.as_ptr().add(index * stride(class))
        }
    }

    /// Write every canary of a freshly committed, zero-filled page.
    fn write_canaries(&self, class: usize) {
        for index in 0..=slots_per_chunk(class) {
            let at = self.canary_ptr(class, index);
            let value = canary::at(at.addr());
            // SAFETY: the canary lies inside the writable page this chunk owns.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(value.as_ptr(), at, CANARY_LEN);
            }
        }
    }

    /// Whether an empty chunk is exactly canaries and zeroes. Anything else is
    /// a write through a stale or stray pointer.
    fn is_pristine(&self, class: usize) -> bool {
        let slots = slots_per_chunk(class);
        // SAFETY: the chunk owns its whole readable page and no slot is live.
        #[allow(unsafe_code)]
        let page = unsafe { std::slice::from_raw_parts(self.base.as_ptr(), platform::page_size()) };
        let mut stray = 0u8;
        let mut canaries_ok = true;
        for (index, frame) in page.chunks(stride(class)).enumerate() {
            let body = if index <= slots {
                let (found, body) = frame.split_at(CANARY_LEN.min(frame.len()));
                canaries_ok &= found == canary::at(self.canary_ptr(class, index).addr());
                body
            } else {
                frame
            };
            stray |= body.iter().fold(0u8, |seen, byte| seen | byte);
        }
        canaries_ok && stray == 0
    }
}

struct Class {
    /// Stable chunk ids: an id stays valid until its chunk is released.
    chunks: Vec<Option<Chunk>>,
    /// Released chunk ids available for reuse.
    vacant_ids: Vec<usize>,
    /// Ids of chunks with at least one free slot.
    available: Vec<usize>,
    /// Number of chunks with every slot free.
    empty: usize,
}

impl Class {
    /// Detach an empty chunk from both indices before returning its page.
    fn remove_empty(&mut self, id: usize) -> Chunk {
        let chunk = self.chunks[id].take().unwrap_or_else(|| std::process::abort());
        let at = chunk.available_at;
        self.available.swap_remove(at);
        if let Some(&moved) = self.available.get(at) {
            self.chunks[moved]
                .as_mut()
                .unwrap_or_else(|| std::process::abort())
                .available_at = at;
        }
        self.vacant_ids.push(id);
        chunk
    }
}

/// Retry once after returning idle pages to the OS. Called only after the
/// unsuccessful attempt has dropped all class and arena locks. Never take a
/// class lock under the arena lock or hold two class locks simultaneously.
pub(crate) fn with_reclaim<T, E>(allocate: impl Fn() -> Result<T, E>) -> Result<T, E> {
    if let Ok(value) = allocate() {
        return Ok(value);
    }
    for index in 0..CLASSES.len() {
        let mut class = lock(index);
        let slots = slots_per_chunk(index);
        while class.empty != 0 {
            let id = class
                .available
                .iter()
                .copied()
                .find(|&id| class.chunks[id].as_ref().is_some_and(|c| c.free_slots == slots))
                .unwrap_or_else(|| std::process::abort());
            class.empty -= 1;
            let chunk = class.remove_empty(id);
            release_chunk(index, chunk);
        }
    }
    {
        let mut state = lock_arena();
        if let ArenaState::Reserved(arena) = &mut *state {
            while let Some(slot) = arena.idle_spans.pop() {
                arena.release_span(slot);
            }
        }
    }
    allocate()
}

static CLASSES: [Mutex<Class>; SLOT_CAPACITIES.len()] = [const {
    Mutex::new(Class {
        chunks: Vec::new(),
        vacant_ids: Vec::new(),
        available: Vec::new(),
        empty: 0,
    })
}; SLOT_CAPACITIES.len()];

fn lock(class: usize) -> MutexGuard<'static, Class> {
    // No code path panics while holding a class lock; a poisoned lock means
    // the bookkeeping can no longer be trusted.
    lock_or_abort(&CLASSES[class])
}

/// Bitmap with one bit set for each of `slots` free slots.
fn all_free(slots: usize) -> Box<[u64]> {
    (0..slots.div_ceil(u64::BITS as usize))
        .map(|word| {
            let remaining = slots - word * u64::BITS as usize;
            if remaining >= u64::BITS as usize {
                u64::MAX
            } else {
                (1u64 << remaining) - 1
            }
        })
        .collect()
}

/// One slot of a locked chunk, owned by a single guarded value.
pub(crate) struct Slot {
    /// First secret byte.
    ptr: NonNull<u8>,
    class: usize,
    chunk: usize,
    index: usize,
}

// SAFETY: a slot is the exclusive owner of its byte range until it is dropped.
// The handle carries only that address and bookkeeping ids; the owning
// `GuardedBytes` serializes access to the bytes exactly as it does for a
// dedicated region.
#[allow(unsafe_code)]
unsafe impl Send for Slot {}
#[allow(unsafe_code)]
unsafe impl Sync for Slot {}

impl Slot {
    /// Pointer to the first secret byte; valid for [`Self::capacity`] bytes,
    /// with a canary directly before and after that range.
    pub(crate) fn secret_ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    /// Secret bytes the slot can hold.
    pub(crate) fn capacity(&self) -> usize {
        SLOT_CAPACITIES[self.class]
    }

    /// Position of the slot's leading canary; see [`crate::canary`].
    pub(crate) fn canary_seed(&self) -> usize {
        self.ptr.as_ptr().addr() - CANARY_LEN
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        // Wipe the whole slot while this handle still owns it, so a free slot
        // is always zero whatever its previous owner wrote.
        // SAFETY: the slot's byte range is live, writable and exclusively owned.
        #[allow(unsafe_code)]
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.capacity()).zeroize();
        }

        let slots = slots_per_chunk(self.class);
        let released = {
            let mut class = lock(self.class);
            let class = &mut *class;
            let Some(chunk) = class.chunks.get_mut(self.chunk).and_then(Option::as_mut) else {
                std::process::abort();
            };
            let (word, bit) = (
                self.index / u64::BITS as usize,
                1u64 << (self.index % u64::BITS as usize),
            );
            if chunk.free[word] & bit != 0 {
                // Double free: the bookkeeping is corrupt.
                std::process::abort();
            }
            if chunk.free_slots == 0 {
                chunk.available_at = class.available.len();
                class.available.push(self.chunk);
            }
            chunk.free[word] |= bit;
            chunk.free_slots += 1;
            if chunk.free_slots != slots {
                None
            } else if class.empty < RETAINED_EMPTY_CHUNKS {
                class.empty += 1;
                None
            } else {
                Some(class.remove_empty(self.chunk))
            }
        };
        // Check, wipe and return the page outside the class lock. The chunk
        // was removed from the class above, so nothing else can reach it.
        if let Some(chunk) = released {
            release_chunk(self.class, chunk);
        }
    }
}

fn release_chunk(class: usize, chunk: Chunk) {
    if !chunk.is_pristine(class) {
        std::process::abort();
    }
    // SAFETY: the chunk owns its whole writable page and no slot is live.
    #[allow(unsafe_code)]
    unsafe {
        std::slice::from_raw_parts_mut(chunk.base.as_ptr(), platform::page_size()).zeroize();
    }
    release_page(chunk.page, chunk.base);
}

/// Reserve a zeroed slot for a secret of `secret_len` bytes.
///
/// Returns `None` when the secret exceeds the largest slot capacity, or when a new
/// chunk is needed and the arena is full or the OS refuses to lock a page.
/// The lock verdict is synchronous: it is known before the caller writes any
/// secret byte.
pub(crate) fn allocate(secret_len: usize) -> Option<Slot> {
    let class_index = SLOT_CAPACITIES.iter().position(|capacity| secret_len <= *capacity)?;
    let slots = slots_per_chunk(class_index);

    let mut class = lock(class_index);
    let class = &mut *class;
    let chunk_id = if let Some(id) = class.available.last().copied() {
        id
    } else {
        let (page, base, charge) = commit_page()?;
        let chunk = Chunk {
            _charge: charge,
            base,
            page,
            free: all_free(slots),
            free_slots: slots,
            available_at: class.available.len(),
        };
        chunk.write_canaries(class_index);
        let id = if let Some(id) = class.vacant_ids.pop() {
            class.chunks[id] = Some(chunk);
            id
        } else {
            class.chunks.push(Some(chunk));
            class.chunks.len() - 1
        };
        class.available.push(id);
        class.empty += 1;
        id
    };
    let Some(chunk) = class.chunks.get_mut(chunk_id).and_then(Option::as_mut) else {
        std::process::abort();
    };
    if chunk.free_slots == slots {
        class.empty -= 1;
    }
    let Some(word) = chunk.free.iter().position(|word| *word != 0) else {
        // An available chunk always has a free slot.
        std::process::abort();
    };
    let bit = chunk.free[word].trailing_zeros() as usize;
    chunk.free[word] &= !(1u64 << bit);
    chunk.free_slots -= 1;
    if chunk.free_slots == 0 {
        // Allocation always serves the last available chunk, so a chunk that
        // just filled is the last entry.
        class.available.pop();
    }
    let index = word * u64::BITS as usize + bit;
    // SAFETY: `index < slots`, so the slot and the canary after it lie inside the page.
    #[allow(unsafe_code)]
    let ptr = unsafe { chunk.canary_ptr(class_index, index).add(CANARY_LEN) };
    let Some(ptr) = NonNull::new(ptr) else {
        std::process::abort();
    };
    let slot = Slot {
        ptr,
        class: class_index,
        chunk: chunk_id,
        index,
    };
    // A free slot is zero: its last owner wiped it. Anything else is a write
    // through a stale or stray pointer while the slot was free.
    // SAFETY: the slot's byte range is live and now exclusively owned.
    #[allow(unsafe_code)]
    let dirty = unsafe { std::slice::from_raw_parts(slot.secret_ptr(), slot.capacity()) }
        .iter()
        .fold(0u8, |seen, byte| seen | byte);
    if dirty != 0 {
        std::process::abort();
    }
    Some(slot)
}

/// Serializes the tests that allocate from the largest size class or assert on
/// its bookkeeping: `cargo miri test` runs the unit tests in parallel threads
/// of one process (nextest gives each its own).
#[cfg(test)]
pub(crate) static LARGEST_CLASS: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod bounded;
#[cfg(test)]
mod properties;

#[cfg(test)]
mod tests {
    use super::*;

    const LARGEST: usize = SLOT_CAPACITIES.len() - 1;

    fn chunk_counts(class: usize) -> (usize, usize) {
        let class = lock(class);
        (class.chunks.iter().flatten().count(), class.empty)
    }

    fn holds(slot: &Slot, byte: u8) -> bool {
        // SAFETY: test-only view of a live slot the test exclusively owns.
        #[allow(unsafe_code)]
        let bytes = unsafe { std::slice::from_raw_parts(slot.secret_ptr(), slot.capacity()) };
        bytes.iter().all(|found| *found == byte)
    }

    fn fill(slot: &mut Slot, byte: u8) {
        // SAFETY: test-only view of a live slot the test exclusively owns.
        #[allow(unsafe_code)]
        unsafe { std::slice::from_raw_parts_mut(slot.secret_ptr(), slot.capacity()) }.fill(byte);
    }

    /// Both canaries of a slot, read from the page.
    fn canaries(slot: &Slot) -> (canary::Canary, canary::Canary) {
        let mut found = ([0; CANARY_LEN], [0; CANARY_LEN]);
        // SAFETY: a canary sits directly before and after every slot.
        #[allow(unsafe_code)]
        unsafe {
            std::ptr::copy_nonoverlapping(slot.secret_ptr().sub(CANARY_LEN), found.0.as_mut_ptr(), CANARY_LEN);
            std::ptr::copy_nonoverlapping(slot.secret_ptr().add(slot.capacity()), found.1.as_mut_ptr(), CANARY_LEN);
        }
        found
    }

    #[test]
    fn transient_slot_spans_as_many_pages_as_the_framed_value_needs() {
        use crate::{GuardedBytes, GuardedKey, Storage};

        let _serial = LARGEST_CLASS.lock().unwrap();
        let page = platform::page_size();
        let small = GuardedBytes::try_zeroed_transient(MAX_SLAB_LEN).unwrap();
        assert!(matches!(small.region, Storage::Pooled(_)));
        for len in [
            2033,
            2400,
            3168,
            4032,
            4896,
            page - 2 * CANARY_LEN,
            page - 2 * CANARY_LEN + 1,
            page * 7 + 31,
        ] {
            let mut value = GuardedBytes::try_zeroed_transient(len).unwrap();
            let Storage::PageSlot(slot) = &value.region else {
                panic!("expected an arena page slot")
            };
            assert_eq!(
                slot.0.as_ref().unwrap().payload_pages(),
                (len + 2 * CANARY_LEN).div_ceil(page)
            );
            value.with_bytes_mut(|bytes| {
                assert!(bytes.iter().all(|&b| b == 0));
                for (i, b) in bytes.iter_mut().enumerate() {
                    *b = (i % 251) as u8;
                }
            });
            value.with_bytes(|bytes| {
                assert_eq!(bytes.len(), len);
                assert!(bytes.iter().enumerate().all(|(i, &b)| b == (i % 251) as u8));
            });
        }
        let key = GuardedKey::<4896>::try_zeroed_transient().unwrap();
        assert!(matches!(key.bytes.region, Storage::PageSlot(_)));
        assert!(GuardedBytes::try_zeroed_transient(usize::MAX).is_none());
    }

    #[test]
    fn concurrent_page_slots_keep_independent_payloads() {
        let page = platform::page_size();
        for round in 0..3 {
            std::thread::scope(|scope| {
                let workers: Vec<_> = (1..=3u8)
                    .map(|tag| {
                        scope.spawn(move || {
                            let len = (1 + (usize::from(tag) + round) % 3) * page + 1;
                            let mut value = crate::GuardedBytes::try_zeroed_transient(len).unwrap();
                            assert!(matches!(value.region, crate::Storage::PageSlot(_)));
                            value.with_bytes_mut(|bytes| bytes.fill(tag));
                            (value, tag)
                        })
                    })
                    .collect();
                let live: Vec<_> = workers.into_iter().map(|worker| worker.join().unwrap()).collect();
                for (value, tag) in live {
                    scope.spawn(move || value.with_bytes(|bytes| assert!(bytes.iter().all(|&b| b == tag))));
                }
            });
        }
    }

    #[test]
    fn page_slot_runs_coalesce_and_failed_commits_restore_the_whole_range() {
        // Three adjacent two-page payloads, each with two guard pages.
        let mut arena = Arena::new(platform::reserve_arena(12).unwrap());
        let first = arena.allocate_span(2).unwrap();
        let middle = arena.allocate_span(2).unwrap();
        let last = arena.allocate_span(2).unwrap();
        assert!(arena.allocate_span(1).is_none());
        arena.release_span(first);
        arena.release_span(last);
        assert!(
            arena.allocate_span(3).is_none(),
            "disjoint holes cannot serve one value"
        );
        arena.release_span(middle);
        let refused = arena.commit_run(12, |_, _| None::<()>);
        assert!(refused.is_none());
        let whole = arena.allocate_span(10).unwrap();
        assert_eq!(whole.run, 0..12);
        arena.recycle_span(whole);
        assert!(arena.idle_spans.is_empty());
        assert_eq!(arena.free.len(), 1);
        assert_eq!(arena.free[0], 0..12);
    }

    #[test]
    fn page_slot_retention_is_bounded_and_reclaimable_across_sizes() {
        let mut arena = Arena::new(platform::reserve_arena(12).unwrap());
        let first = arena.allocate_span(2).unwrap();
        let first_run = first.run.clone();
        let second = arena.allocate_span(2).unwrap();
        let third = arena.allocate_span(2).unwrap();
        arena.recycle_span(first);
        let reused = arena.allocate_span(2).unwrap();
        assert_eq!(reused.run, first_run);
        arena.recycle_span(reused);
        arena.recycle_span(second);
        arena.recycle_span(third);
        assert_eq!(arena.idle_spans.len(), 2);
        let whole = arena.allocate_span(10).expect("evict idle spans to coalesce the arena");
        assert_eq!(whole.run, 0..12);
        assert!(arena.idle_spans.is_empty());
        arena.release_span(whole);
    }

    /// Every class cuts its page into whole slots with a canary before the
    /// first and after each; on a 4 KiB host the counts are pinned.
    #[test]
    fn every_class_fits_its_slots_and_canaries_in_one_page() {
        for class in 0..SLOT_CAPACITIES.len() {
            let slots = slots_per_chunk(class);
            assert!(slots >= 2, "class {class} shares nothing");
            assert!(slots * stride(class) + CANARY_LEN <= platform::page_size());
        }
        if platform::page_size() == 4096 {
            let per_page: Vec<usize> = (0..SLOT_CAPACITIES.len()).map(slots_per_chunk).collect();
            assert_eq!(per_page, [102, 56, 30, 15, 7, 4, 2]);
        }
    }

    #[test]
    fn neighbouring_slots_share_the_canary_between_them() {
        let slots: Vec<Slot> = (0..3).map(|_| allocate(200).unwrap()).collect();
        for slot in &slots {
            let (before, after) = canaries(slot);
            assert_eq!(
                (before, after),
                canary::pair(slot.canary_seed(), slot.capacity()),
                "canaries are derived from their own positions"
            );
        }
        let mut by_address: Vec<&Slot> = slots.iter().collect();
        by_address.sort_by_key(|slot| slot.secret_ptr().addr());
        for pair in by_address.windows(2) {
            if pair[0].chunk == pair[1].chunk && pair[1].index == pair[0].index + 1 {
                assert_eq!(
                    pair[0].secret_ptr().addr() + pair[0].capacity() + CANARY_LEN,
                    pair[1].secret_ptr().addr(),
                    "exactly one canary separates neighbours"
                );
                assert_eq!(canaries(pair[0]).1, canaries(pair[1]).0);
            }
        }
    }

    #[test]
    fn live_slots_are_disjoint_and_freed_slots_come_back_zeroed() {
        let mut slots: Vec<Slot> = (0..150).map(|_| allocate(100).unwrap()).collect();
        for (n, slot) in slots.iter_mut().enumerate() {
            assert!(holds(slot, 0), "fresh slot is zeroed");
            fill(slot, n as u8 + 1);
        }
        for (n, slot) in slots.iter().enumerate() {
            assert!(holds(slot, n as u8 + 1), "slots overlap");
            assert_eq!(canaries(slot), canary::pair(slot.canary_seed(), slot.capacity()));
        }
        drop(slots);
        let reused: Vec<Slot> = (0..150).map(|_| allocate(100).unwrap()).collect();
        for slot in &reused {
            assert!(holds(slot, 0), "reused slot is zeroed");
        }
    }

    #[test]
    fn empty_chunks_are_released_beyond_the_retained_reserve() {
        let _serial = LARGEST_CLASS.lock().unwrap();
        let per_chunk = slots_per_chunk(LARGEST);
        let wanted = RETAINED_EMPTY_CHUNKS + 3;
        let slots: Vec<Slot> = (0..wanted * per_chunk)
            .map(|_| allocate(MAX_SLAB_LEN).unwrap())
            .collect();
        assert_eq!(chunk_counts(LARGEST), (wanted, 0), "retained chunks are reused first");
        drop(slots);
        assert_eq!(chunk_counts(LARGEST), (RETAINED_EMPTY_CHUNKS, RETAINED_EMPTY_CHUNKS));
        // The retained chunks serve the next allocations without new pages.
        let again: Vec<Slot> = (0..RETAINED_EMPTY_CHUNKS * per_chunk)
            .map(|_| allocate(MAX_SLAB_LEN).unwrap())
            .collect();
        assert_eq!(chunk_counts(LARGEST), (RETAINED_EMPTY_CHUNKS, 0));
        drop(again);
    }

    #[test]
    fn released_pages_return_to_the_arena() {
        let _serial = LARGEST_CLASS.lock().unwrap();
        let per_chunk = slots_per_chunk(LARGEST);
        let wanted = RETAINED_EMPTY_CHUNKS + 2;
        let slots: Vec<Slot> = (0..wanted * per_chunk)
            .map(|_| allocate(MAX_SLAB_LEN).unwrap())
            .collect();
        let pages: std::collections::HashSet<usize> = {
            let class = lock(LARGEST);
            slots
                .iter()
                .map(|slot| class.chunks[slot.chunk].as_ref().unwrap().page)
                .collect()
        };
        assert_eq!(pages.len(), wanted);
        drop(slots);
        let state = lock_arena();
        let ArenaState::Reserved(arena) = &*state else {
            panic!("arena was reserved")
        };
        let returned = pages
            .iter()
            .filter(|page| arena.free.iter().any(|run| run.contains(page)))
            .count();
        assert_eq!(returned, 2);
    }

    #[test]
    fn a_full_chunk_becomes_available_again_when_any_slot_is_freed() {
        let _serial = LARGEST_CLASS.lock().unwrap();
        let per_chunk = slots_per_chunk(LARGEST);
        let mut slots: Vec<Slot> = (0..3 * per_chunk).map(|_| allocate(MAX_SLAB_LEN).unwrap()).collect();
        let (chunks, _) = chunk_counts(LARGEST);
        // Free one slot in the oldest chunk, then allocate: the freed slot is reused.
        let freed = slots.remove(0);
        let (address, chunk) = (freed.secret_ptr().addr(), freed.chunk);
        drop(freed);
        let reused = allocate(MAX_SLAB_LEN).unwrap();
        assert_eq!((reused.secret_ptr().addr(), reused.chunk), (address, chunk));
        assert_eq!(chunk_counts(LARGEST).0, chunks, "no page was brought into use");
    }

    #[test]
    fn concurrent_allocation_keeps_slots_exclusive() {
        const THREADS: usize = 4;
        let rounds = if cfg!(miri) { 20 } else { 2_000 };
        let workers: Vec<_> = (0..THREADS)
            .map(|thread| {
                std::thread::spawn(move || {
                    let mut held: Vec<(Slot, u8)> = Vec::new();
                    for round in 0..rounds {
                        let tag = (thread * 61 + round) as u8 | 1;
                        let mut slot = allocate(40 + (round % 3) * 70).unwrap();
                        assert!(holds(&slot, 0));
                        fill(&mut slot, tag);
                        held.push((slot, tag));
                        if held.len() > 9 {
                            let (slot, tag) = held.swap_remove(round % held.len());
                            assert!(holds(&slot, tag));
                        }
                    }
                    for (slot, tag) in &held {
                        assert!(holds(slot, *tag));
                    }
                })
            })
            .collect();
        for worker in workers {
            worker.join().expect("allocator thread");
        }
    }

    /// Every size class at once, from four threads: each transient value keeps
    /// the bytes its owner wrote, whatever its neighbours in the same chunks
    /// and spans do, and every slot comes back zero.
    #[test]
    fn concurrent_transient_values_across_every_class_keep_their_bytes() {
        const THREADS: usize = 4;
        let rounds = if cfg!(miri) { 12 } else { 300 };
        let _serial = LARGEST_CLASS.lock().unwrap();
        std::thread::scope(|scope| {
            for thread in 0..THREADS {
                scope.spawn(move || {
                    let lengths = [1usize, 32, 33, 100, 300, 512, 513, 1008, 1009, 2032, 2033, 3000];
                    let mut held: Vec<(crate::GuardedBytes, u8)> = Vec::new();
                    for round in 0..rounds {
                        let len = lengths[(round + thread) % lengths.len()];
                        let tag = (thread * 61 + round) as u8 | 1;
                        let mut value = crate::GuardedBytes::try_zeroed_transient(len).unwrap();
                        value.with_bytes(|bytes| assert!(bytes.iter().all(|&byte| byte == 0), "a fresh slot"));
                        value.with_bytes_mut(|bytes| bytes.fill(tag));
                        held.push((value, tag));
                        if held.len() > 12 {
                            let (value, tag) = held.swap_remove((round * 5 + thread) % held.len());
                            value.with_bytes(|bytes| assert!(bytes.iter().all(|&byte| byte == tag), "a live value"));
                        }
                    }
                    for (value, tag) in &held {
                        value.with_bytes(|bytes| assert!(bytes.iter().all(|&byte| byte == *tag), "a live value"));
                    }
                });
            }
        });
        for len in [1usize, 33, 100, 300, 513, 1009, 2033, 3000] {
            let value = crate::GuardedBytes::try_zeroed_transient(len).unwrap();
            value.with_bytes(|bytes| assert!(bytes.iter().all(|&byte| byte == 0), "a drained pool"));
        }
    }

    #[test]
    fn the_reservation_halves_until_the_kernel_admits_one() {
        let mut tried = Vec::new();
        let mut state = ArenaState::Unreserved;
        let arena = state
            .get(|pages| {
                tried.push(pages);
                (pages <= 512).then(|| platform::reserve_arena(pages)).flatten()
            })
            .expect("the kernel admits a small reservation");
        assert_eq!(arena.mapping.pages(), 512);
        assert_eq!(tried.first(), Some(&ARENA_PAGES));
        assert_eq!(tried.last(), Some(&512));
        assert!(tried.windows(2).all(|pair| pair[0] / 2 == pair[1]), "{tried:?}");
        // An admitted reservation is not asked for again.
        assert!(state.get(|_| panic!("the reservation was requested twice")).is_some());
    }

    /// Every size refused means no pool for the life of the process, and no
    /// later request pays for the reservation again.
    #[test]
    fn a_refused_reservation_stays_unavailable_without_being_retried() {
        let mut tried = Vec::new();
        let mut state = ArenaState::Unreserved;
        assert!(
            state
                .get(|pages| {
                    tried.push(pages);
                    None
                })
                .is_none()
        );
        assert_eq!(tried.first(), Some(&ARENA_PAGES));
        assert_eq!(tried.last(), Some(&MIN_ARENA_PAGES));
        assert!(tried.windows(2).all(|pair| pair[0] / 2 == pair[1]), "{tried:?}");
        assert!(
            state
                .get(|_| panic!("an unavailable arena was reserved again"))
                .is_none()
        );
    }

    /// Every canary of a fresh chunk holds the bytes the next slot's check
    /// reads, at every slot boundary, and the page beyond the last slot is zero.
    #[test]
    fn a_fresh_chunk_is_framed_with_canaries_and_a_zero_tail() {
        for class in 0..SLOT_CAPACITIES.len() {
            let (page, base, charge) = commit_page().expect("commit a slab page");
            let slots = slots_per_chunk(class);
            let chunk = Chunk {
                _charge: charge,
                base,
                page,
                free: all_free(slots),
                free_slots: slots,
                available_at: 0,
            };
            chunk.write_canaries(class);
            assert!(chunk.is_pristine(class), "class {class}: a freshly written chunk");
            // SAFETY: the chunk exclusively owns its committed page. Each borrow
            // lasts one statement: the chunk's own checks borrow the page too.
            #[allow(unsafe_code)]
            let page_bytes = || unsafe { std::slice::from_raw_parts_mut(base.as_ptr(), platform::page_size()) };
            let start = base.as_ptr().addr();
            for index in 0..=slots {
                let canary = chunk.canary_ptr(class, index).addr();
                assert_eq!(
                    &page_bytes()[canary - start..][..CANARY_LEN],
                    canary::at(canary),
                    "class {class}, canary {index}"
                );
            }
            // Each slot runs from its leading canary to the next one.
            let used = CANARY_LEN + slots * stride(class);
            assert!(
                page_bytes()[used..].iter().all(|&byte| byte == 0),
                "class {class}: unused tail"
            );
            assert!(chunk.is_pristine(class), "class {class}: a fresh page");
            drop(chunk);
            release_page(page, base);
        }
    }

    /// Releasing a chunk that is not the last available one moves the last one
    /// into its place; the moved chunk's recorded position must follow, or its
    /// own release would remove the wrong entry.
    #[test]
    fn releasing_a_chunk_that_is_not_last_keeps_the_available_queue_consistent() {
        let _serial = LARGEST_CLASS.lock().unwrap();
        const CLASS: usize = LARGEST;
        let per_chunk = slots_per_chunk(CLASS);
        // Six full chunks, in the order they were filled. None is available.
        let slots: Vec<Slot> = (0..6 * per_chunk)
            .map(|_| allocate(SLOT_CAPACITIES[CLASS]).unwrap())
            .collect();
        let mut by_chunk: std::collections::BTreeMap<usize, Vec<(usize, Slot)>> = std::collections::BTreeMap::new();
        for (n, slot) in slots.into_iter().enumerate() {
            by_chunk.entry(slot.chunk).or_default().push((n, slot));
        }
        // `(chunk id, its slots)`, in the order the chunks were first filled.
        let mut ordered: Vec<(usize, (usize, Vec<Slot>))> = by_chunk
            .into_values()
            .map(|slots| {
                let first = slots[0].0;
                let id = slots[0].1.chunk;
                (first, (id, slots.into_iter().map(|(_, slot)| slot).collect()))
            })
            .collect();
        ordered.sort_by_key(|(first, _)| *first);
        let mut chunks: Vec<(usize, Vec<Slot>)> = ordered.into_iter().map(|(_, chunk)| chunk).collect();
        assert!(chunks.len() >= 6, "six chunks were filled");
        let extra = chunks.len() - 6;
        let (victim, later) = (chunks[4].0, chunks[5].0);
        let released = {
            let class = lock(CLASS);
            [victim, later].map(|id| class.chunks[id].as_ref().unwrap().page)
        };

        // Four chunks drain first and are retained as the empty reserve.
        for (_, live) in &mut chunks[0..4] {
            live.clear();
        }
        let (_, empty) = chunk_counts(CLASS);
        assert_eq!(empty, 4);
        // The fifth chunk becomes available before the sixth...
        chunks[4].1.pop();
        chunks[5].1.pop();
        // ...and drains while the sixth is queued behind it.
        chunks[4].1.clear();
        chunks[5].1.clear();
        let (_, empty) = chunk_counts(CLASS);
        assert_eq!(empty, 4, "both were released, the reserve stays at four");
        {
            let state = lock_arena();
            let ArenaState::Reserved(arena) = &*state else {
                panic!("arena was reserved")
            };
            for page in &released {
                assert!(arena.free.iter().any(|run| run.contains(page)), "page {page}");
            }
        }
        // The retained chunks serve the next requests without a new page.
        let again: Vec<Slot> = (0..4 * per_chunk)
            .map(|_| allocate(SLOT_CAPACITIES[CLASS]).unwrap())
            .collect();
        assert_eq!(chunk_counts(CLASS), (4 + extra, 0));
        drop(again);
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    const CORRUPTION_MODE: &str = "GUARDED_MEMORY_POOL_CORRUPTION_CHILD";

    /// Child entry: a write through a stale pointer, or into a shared canary,
    /// is caught by the pool's own checks when the slot is next handed out or
    /// the chunk is released. No mode returns.
    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn pool_corruption_child_entry() {
        const CLASS: usize = 5;
        let Ok(mode) = std::env::var(CORRUPTION_MODE) else {
            return; // parent's own run: nothing to do
        };
        // A stuck child exits with SIGALRM instead of hanging the runner.
        #[allow(unsafe_code)]
        unsafe {
            libc::alarm(5);
        }
        let per_chunk = slots_per_chunk(CLASS);
        match mode.as_str() {
            // A freed slot is wiped, and a write through a stale pointer to it
            // is caught when the slot is next handed out.
            "stale_slot" => {
                let slots: Vec<Slot> = (0..per_chunk)
                    .map(|_| allocate(SLOT_CAPACITIES[CLASS]).unwrap())
                    .collect();
                let stale = slots[0].secret_ptr();
                drop(slots);
                // SAFETY: the chunk is retained and its page still mapped; this
                // is the stray write the allocator must notice.
                #[allow(unsafe_code)]
                unsafe {
                    *stale = 0x5a;
                }
                let _again = allocate(SLOT_CAPACITIES[CLASS]).unwrap();
                eprintln!("POOL-CORRUPTION-CHILD: a dirty free slot was handed out");
                std::process::exit(1);
            }
            // A damaged shared canary is caught when its chunk is released, if
            // no reader of either neighbour caught it before.
            "stray_canary" => {
                let mut slots: Vec<Slot> = (0..5 * per_chunk)
                    .map(|_| allocate(SLOT_CAPACITIES[CLASS]).unwrap())
                    .collect();
                // Four chunks drain first, so the damaged one is released.
                let victim: Vec<Slot> = slots.drain(4 * per_chunk..).collect();
                drop(slots);
                // SAFETY: the leading canary of a live slot is the `CANARY_LEN`
                // bytes before its first secret byte, on a writable pool page.
                #[allow(unsafe_code)]
                unsafe {
                    *victim[0].secret_ptr().sub(CANARY_LEN) ^= 0xff;
                }
                drop(victim);
                eprintln!("POOL-CORRUPTION-CHILD: a non-pristine chunk was released unnoticed");
                std::process::exit(1);
            }
            other => {
                eprintln!("POOL-CORRUPTION-CHILD: unknown mode {other}");
                std::process::exit(1);
            }
        }
    }

    #[cfg(all(target_os = "linux", not(miri)))]
    #[test]
    fn stray_writes_into_the_pool_are_caught_by_its_own_checks() {
        use std::os::unix::process::ExitStatusExt;
        for mode in ["stale_slot", "stray_canary"] {
            let output = crate::tests::run_child("pool::tests::pool_corruption_child_entry", CORRUPTION_MODE, mode);
            assert_eq!(output.status.signal(), Some(libc::SIGABRT), "{mode}: {}", output.status);
            assert!(output.stderr.is_empty(), "{mode}: the fatal path wrote to stderr");
        }
    }
}
