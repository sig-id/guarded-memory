//! Property tests of the guarded region layout for every page size a host may
//! report, not only the powers of two Kani proves: the
//! payload span is the smallest whole number of pages holding the frame, both
//! guard pages fit around it, and the layout overflows only where those pages
//! exceed Rust’s allocation limit.

use proptest::prelude::*;

use crate::properties::config;

use super::guarded_region_layout;

fn payload() -> impl Strategy<Value = usize> {
    prop_oneof![
        3 => 0usize..=1 << 16,
        1 => (isize::MAX as usize - (1 << 16))..=isize::MAX as usize,
        1 => (usize::MAX - (1 << 16))..=usize::MAX,
        1 => Just(usize::MAX),
    ]
}

fn page() -> impl Strategy<Value = usize> {
    prop_oneof![
        2 => 1usize..=1 << 16,
        1 => Just(1usize << 12),
        1 => Just(1usize << 13),
        1 => Just(1usize << 16),
    ]
}

#[test]
fn the_layout_rounds_every_frame_up_to_whole_pages_or_overflows() {
    proptest!(config(), |(payload in payload(), page in page())| {
        // The rule in wider arithmetic: the pages the frame needs, the span they
        // make, and the room both guards still have.
        let frame = payload.max(1) as u128;
        let page = page as u128;
        let span = frame.div_ceil(page) * page;
        let total = span + 2 * page;
        let expected = (total <= isize::MAX as u128).then_some((span as usize, total as usize));
        prop_assert_eq!(guarded_region_layout(payload, page as usize), expected);
        if let Some((span, total)) = expected {
            let frame = payload.max(1);
            prop_assert!(span >= frame && span - frame < page as usize, "the smallest whole-page span");
            prop_assert!(span.is_multiple_of(page as usize));
            prop_assert_eq!(total, span + 2 * page as usize);
        }
    });
}
