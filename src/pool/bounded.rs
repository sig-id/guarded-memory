//! Exhaustive checks of the pool's pure layout rules over their whole (small)
//! domains: every secret length the pool could serve maps to
//! the smallest class that holds it and nothing beyond the largest slot does;
//! the free bitmap of a chunk sets exactly its slot count of bits for every
//! count a page can hold; and a freshly framed chunk of every class is
//! pristine until any one of its bytes changes.

use super::*;

/// Every secret length up to the largest slot, and the first byte past it.
#[test]
fn every_secret_length_maps_to_the_smallest_fitting_class() {
    let _serial = LARGEST_CLASS.lock().expect("the largest class's lock");
    for len in 0..=MAX_SLAB_LEN + 1 {
        let slot = allocate(len);
        match SLOT_CAPACITIES.iter().position(|capacity| len <= *capacity) {
            Some(class) => {
                let slot = slot.unwrap_or_else(|| panic!("a secret of {len} bytes fits class {class}"));
                assert_eq!(slot.class, class, "secret of {len} bytes");
                assert!(slot.capacity() >= len);
                assert!(
                    class == 0 || SLOT_CAPACITIES[class - 1] < len,
                    "secret of {len} bytes: a smaller class holds it"
                );
            }
            None => assert!(slot.is_none(), "a secret of {len} bytes fits no slot"),
        }
    }
    for len in [MAX_SLAB_LEN + 2, 1 << 20, usize::MAX] {
        assert!(allocate(len).is_none(), "a secret of {len} bytes fits no slot");
    }
}

/// The free bitmap of a chunk holds exactly its slot count of bits, for every
/// count up to the most slots the smallest class draws from a page on this host.
#[test]
fn the_free_bitmap_sets_exactly_the_slot_count_of_bits() {
    let most = slots_per_chunk(0) + 1;
    for slots in 0..=most {
        let bitmap = all_free(slots);
        let set: usize = bitmap.iter().map(|word| word.count_ones() as usize).sum();
        assert_eq!(set, slots, "{slots} slots");
        for index in 0..slots {
            let word = &bitmap[index / u64::BITS as usize];
            assert!(
                word & (1u64 << (index % u64::BITS as usize)) != 0,
                "bit {index} of {slots}"
            );
        }
        for index in slots..most {
            let Some(word) = bitmap.get(index / u64::BITS as usize) else {
                continue;
            };
            assert_eq!(
                word & (1u64 << (index % u64::BITS as usize)),
                0,
                "bit {index} of {slots}"
            );
        }
    }
}

/// A freshly framed chunk of every class is pristine, and any single changed
/// byte, wherever it lies, is not: natively every byte is changed in turn;
/// under Miri, where the page is interpreted, every twenty-ninth.
#[test]
fn a_fresh_chunk_is_pristine_until_any_one_of_its_bytes_changes() {
    let step = if cfg!(miri) { 29 } else { 1 };
    for class in 0..SLOT_CAPACITIES.len() {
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
        assert!(chunk.is_pristine(class), "class {class}: freshly framed");
        // SAFETY: the chunk exclusively owns its committed page. Each borrow
        // lasts one statement: the chunk's own checks borrow the page too.
        #[allow(unsafe_code)]
        let page_bytes = || unsafe { std::slice::from_raw_parts_mut(base.as_ptr(), platform::page_size()) };
        for at in (0..platform::page_size()).step_by(step) {
            for flip in [1u8, 0x80] {
                page_bytes()[at] ^= flip;
                assert!(
                    !chunk.is_pristine(class),
                    "class {class}: byte {at} changed by {flip:#x} reads as pristine"
                );
                page_bytes()[at] ^= flip;
            }
        }
        assert!(chunk.is_pristine(class), "class {class}: restored");
        drop(chunk);
        release_page(page, base);
    }
}
