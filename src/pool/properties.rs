//! Property tests of the transient pool's bookkeeping: live slots of any class
//! stay disjoint and keep their bytes under any allocate/drop sequence, and
//! come back zeroed; the arena's free list tracks a model of takes and returns
//! through refused commits; whole-page slots partition the arena between live,
//! retained and free pages under any sequence of allocation, release and
//! recycling; and a freshly framed chunk is pristine until any one of its
//! bytes changes.

use std::ops::Range;

use proptest::prelude::*;

use crate::properties::{config, ops};

use super::{
    Arena, Chunk, LARGEST_CLASS, RETAINED_SPAN_PAGES, SLOT_CAPACITIES, Slot, SpanAllocation, all_free, allocate,
    commit_page, release_page, slots_per_chunk,
};
use crate::platform;

/// The first run of at least `pages` pages, taken out of a free list.
fn take_first_fit(free: &mut Vec<Range<usize>>, pages: usize) -> Option<Range<usize>> {
    let index = free.iter().position(|run| run.len() >= pages)?;
    let run = &mut free[index];
    let taken = run.start..run.start + pages;
    run.start = taken.end;
    if run.start == run.end {
        free.remove(index);
    }
    Some(taken)
}

/// Put a run back: a free list is the union of everything free, as sorted runs
/// that neither overlap nor touch.
fn return_to_free(free: &mut Vec<Range<usize>>, run: Range<usize>) {
    free.push(run);
    free.sort_by_key(|run| run.start);
    free.dedup_by(|later, earlier| {
        if earlier.end >= later.start {
            earlier.end = earlier.end.max(later.end);
            true
        } else {
            false
        }
    });
}

/// Whether every run is disjoint from the others.
fn disjoint(runs: &[Range<usize>]) -> bool {
    let mut sorted = runs.to_vec();
    sorted.sort_by_key(|run| run.start);
    sorted.windows(2).all(|pair| pair[0].end <= pair[1].start)
}

/// Read a live slot's whole capacity.
#[allow(unsafe_code)]
fn holds(slot: &Slot, byte: u8) -> bool {
    // SAFETY: test-only view of a live slot the case exclusively owns.
    unsafe { std::slice::from_raw_parts(slot.secret_ptr(), slot.capacity()) }
        .iter()
        .all(|found| *found == byte)
}

#[allow(unsafe_code)]
fn fill(slot: &mut Slot, byte: u8) {
    // SAFETY: test-only view of a live slot the case exclusively owns.
    unsafe { std::slice::from_raw_parts_mut(slot.secret_ptr(), slot.capacity()) }.fill(byte);
}

/// Live slots of one size class stay pairwise disjoint and keep their bytes
/// under any sequence of allocations and releases, across every class; a freed
/// slot is zero when it is next handed out, and every slot is zero again once
/// the sequence has drained.
#[test]
fn live_slots_keep_their_bytes_and_come_back_zeroed_under_any_sequence() {
    #[cfg(all(windows, not(miri)))]
    platform::prepare_pool_test_working_set();
    let most = ops(240).max(4);
    let _serial = LARGEST_CLASS.lock().expect("the largest class's lock");
    proptest!(
        config(),
        |(class in 0..SLOT_CAPACITIES.len(), ops in prop::collection::vec((any::<usize>(), any::<u8>()), 1..=most))| {
            let capacity = SLOT_CAPACITIES[class];
            let count = ops.len();
            let mut live: Vec<(Slot, u8)> = Vec::new();
            for (step, (draw, byte)) in ops.into_iter().enumerate() {
                if live.is_empty() || draw % 4 != 0 {
                    let mut slot = allocate(capacity).expect("a slot of its class");
                    prop_assert!(holds(&slot, 0), "class {class}: a freed slot was not wiped");
                    fill(&mut slot, byte);
                    live.push((slot, byte));
                } else {
                    let (slot, expected) = live.swap_remove(draw / 4 % live.len());
                    prop_assert!(holds(&slot, expected), "class {class}: a live slot changed under it");
                    drop(slot);
                }
                if step % 16 == 15 || step + 1 == count {
                    for (slot, expected) in &live {
                        prop_assert!(holds(slot, *expected), "class {class}: {} live slots", live.len());
                    }
                }
            }
            drop(live);
            for _ in 0..3 {
                let slot = allocate(capacity).expect("a slot of its class");
                prop_assert!(holds(&slot, 0), "class {class}: a drained class hands out a dirty slot");
            }
        }
    );
}

/// The arena's free list is the complement of the live runs through any
/// sequence of takes and returns: a take finds the first run that fits and
/// splits it, a refused commit hands the run back untouched and, with no idle
/// span to evict, yields nothing, and a return coalesces with its neighbours.
#[test]
fn the_arena_free_list_tracks_its_model_through_takes_and_returns() {
    proptest!(
        config(),
        |(pages in 8usize..=40, ops in prop::collection::vec((any::<bool>(), 1usize..=8, any::<bool>()), 1..=ops(80)))| {
            let mut arena = Arena::new(platform::reserve_arena(pages).expect("a reservation"));
            let mut free: Vec<Range<usize>> = std::iter::once(0..pages).collect();
            let mut live: Vec<Range<usize>> = Vec::new();
            for (take, wanted, refuse) in ops {
                if take || live.is_empty() {
                    let expected = take_first_fit(&mut free, wanted);
                    let found = arena.commit_run(wanted, |_, first| (!refuse).then_some(first));
                    // A refused commit hands the run straight back; with no
                    // idle span to evict, the arena then has nothing to offer.
                    let expected = if refuse {
                        if let Some(run) = expected {
                            return_to_free(&mut free, run);
                        }
                        None
                    } else {
                        expected
                    };
                    match (expected, found) {
                        (None, None) => {}
                        (Some(run), Some((found_run, first))) => {
                            prop_assert_eq!(found_run, run.clone());
                            prop_assert_eq!(first, run.start);
                            live.push(run);
                        }
                        (Some(run), None) => prop_assert!(false, "the arena had no run of {wanted} pages where the model took {run:?}"),
                        (None, Some((found_run, _))) => {
                            prop_assert!(false, "the arena took {found_run:?} where the model found no run of {wanted} pages");
                        }
                    }
                } else {
                    let run = live.swap_remove(wanted % live.len());
                    arena.return_run(run.clone());
                    return_to_free(&mut free, run);
                }
                prop_assert!(arena.free == free, "the arena's free list {:?} is not the model's {:?}", arena.free, free);
                prop_assert!(disjoint(&free));
            }
            drop(arena);
        }
    );
}

/// The whole-page slots of an arena: a span is a run of payload pages between
/// two guards out of the same free list as the slabs; a recycled span is kept
/// idle while at most four payload pages are idle in total, and an allocation
/// that finds no run evicts idle spans, most recently recycled first. Under
/// any sequence, live and idle spans are disjoint and with the free list cover
/// every page of the arena exactly once.
#[test]
fn whole_page_slots_partition_the_arena_under_any_sequence() {
    proptest!(
        config(),
        |(pages in 16usize..=40, ops in prop::collection::vec((any::<u8>(), 1usize..=6), 1..=ops(60)))| {
            let mut arena = Arena::new(platform::reserve_arena(pages).expect("a reservation"));
            let free: Vec<Range<usize>> = std::iter::once(0..pages).collect();
            let mut model = SpanModel {
                free,
                live: Vec::new(),
                idle: Vec::new(),
            };
            let mut held: Vec<SpanAllocation> = Vec::new();
            for (operation, payload) in ops {
                match operation % 3 {
                    0 if !held.is_empty() => {
                        let slot = held.swap_remove(payload % held.len());
                        arena.recycle_span(slot);
                        model.recycle(payload);
                    }
                    1 if !held.is_empty() => {
                        let slot = held.swap_remove(payload % held.len());
                        arena.release_span(slot);
                        model.release(payload);
                    }
                    _ => {
                        let found = arena.allocate_span(payload);
                        let expected = model.allocate(payload);
                        match (expected, found) {
                            (None, None) => {}
                            (Some(run), Some(slot)) => {
                                prop_assert_eq!(slot.payload_pages(), payload);
                                prop_assert_eq!(slot.run.clone(), run);
                                held.push(slot);
                            }
                            (Some(run), None) => prop_assert!(false, "the arena had no span of {payload} pages where the model gave {run:?}"),
                            (None, Some(slot)) => {
                                prop_assert!(false, "the arena gave a span at {:?} where the model gave none", slot.run);
                            }
                        }
                    }
                }
                prop_assert!(arena.free == model.free, "the arena's free list {:?} is not the model's {:?}", arena.free, model.free);
                prop_assert_eq!(
                    held.iter().map(|slot| slot.run.clone()).collect::<Vec<_>>(),
                    model.live.clone()
                );
                prop_assert_eq!(
                    arena.idle_spans.iter().map(|slot| slot.run.clone()).collect::<Vec<_>>(),
                    model.idle.clone()
                );
                let idle_pages: usize = arena.idle_spans.iter().map(SpanAllocation::payload_pages).sum();
                prop_assert!(idle_pages <= RETAINED_SPAN_PAGES, "{idle_pages} idle payload pages");
                let mut runs: Vec<Range<usize>> = arena.idle_spans.iter().map(|slot| slot.run.clone()).collect();
                runs.extend(held.iter().map(|slot| slot.run.clone()));
                prop_assert!(disjoint(&runs), "live and idle spans overlap: {runs:?}");
                let covered: usize =
                    runs.iter().map(Range::len).sum::<usize>() + arena.free.iter().map(Range::len).sum::<usize>();
                prop_assert_eq!(covered, pages, "every page is live, idle or free exactly once");
            }
            drop(held);
            drop(arena);
        }
    );
}

/// The arena's rule for whole-page slots, followed against a free list: reuse
/// an idle span of the same size, else take a run of `pages + 2` (the payload
/// and its two guards), evicting idle spans until one fits.
struct SpanModel {
    free: Vec<Range<usize>>,
    /// Spans handed out and not yet released or recycled.
    live: Vec<Range<usize>>,
    /// Recycled spans still retained, most recent last.
    idle: Vec<Range<usize>>,
}

impl SpanModel {
    fn allocate(&mut self, pages: usize) -> Option<Range<usize>> {
        if let Some(at) = self.idle.iter().position(|run| run.len() - 2 == pages) {
            let run = self.idle.swap_remove(at);
            self.live.push(run.clone());
            return Some(run);
        }
        loop {
            if let Some(run) = take_first_fit(&mut self.free, pages + 2) {
                self.live.push(run.clone());
                return Some(run);
            }
            let evicted = self.idle.pop()?;
            return_to_free(&mut self.free, evicted);
        }
    }

    fn release(&mut self, draw: usize) {
        let run = self.live.swap_remove(draw % self.live.len());
        return_to_free(&mut self.free, run);
    }

    fn recycle(&mut self, draw: usize) {
        let run = self.live.swap_remove(draw % self.live.len());
        let idle: usize = self.idle.iter().map(|run| run.len() - 2).sum();
        if run.len() - 2 <= RETAINED_SPAN_PAGES - idle {
            self.idle.push(run);
        } else {
            return_to_free(&mut self.free, run);
        }
    }
}

/// A freshly framed chunk of any class is pristine, and no single change to
/// any of its bytes, under any value, reads as pristine.
#[test]
fn a_fresh_chunk_is_pristine_under_every_single_byte_change() {
    proptest!(
        config(),
        |(class in 0..SLOT_CAPACITIES.len(), index in any::<usize>(), flip in 1u8..=255)| {
            let (page, base, charge) = commit_page().expect("commit a slab page");
            let chunk = Chunk {
                _charge: charge,
                base,
                page,
                free: all_free(slots_per_chunk(class)),
                free_slots: slots_per_chunk(class),
                available_at: 0,
            };
            chunk.write_canaries(class);
            prop_assert!(chunk.is_pristine(class));
            let at = index % platform::page_size();
            // SAFETY: the chunk exclusively owns its committed page for this case.
            #[allow(unsafe_code)]
            unsafe {
                *base.as_ptr().add(at) ^= flip;
            }
            prop_assert!(!chunk.is_pristine(class), "class {class}: byte {at} ^ {flip:#x}");
            // SAFETY: as above.
            #[allow(unsafe_code)]
            unsafe {
                *base.as_ptr().add(at) ^= flip;
            }
            prop_assert!(chunk.is_pristine(class));
            drop(chunk);
            release_page(page, base);
        }
    );
}
