#![no_main]
//! The bounded guarded readers (`GuardedBytes::read_from`, `read_from_limited`)
//! over a scripted reader: the capacity of the region follows its doubling rule,
//! the prefix is exact, the sentinel stays zero, an interrupted read resumes,
//! a failing reader's error is returned as is, and an input over the limit is
//! refused after `limit + 1` bytes. The oracle is the crate's
//! `guarded_read_model`, shared with its property tests; the static cases
//! (EOF at an exact capacity without growth; a byte past the limit;
//! four growths; an interruption at the sentinel; a reader failing after one
//! growth; a limit below the input) run on every input.
//!
//! Input: `initial (2, little-endian, bounded to 1024) || limit (2, little-
//! endian; 0 means none, otherwise `value - 1` bounded to 2048) || chunks (2:
//! each `1 + byte % 64`) || interrupts (1: bit `c` of the call number) ||
//! fail after (2: 0 means none, otherwise `value % 2048`) || failure kind (1)
//! || payload`.

use std::io;

use guarded_memory::guarded_read_model::{self, Scenario};
use libfuzzer_sys::fuzz_target;

const FAILURES: [io::ErrorKind; 3] = [
    io::ErrorKind::PermissionDenied,
    io::ErrorKind::ConnectionReset,
    io::ErrorKind::FileTooLarge,
];

fuzz_target!(|data: &[u8]| {
    for (scenario, initial, limit) in static_cases() {
        guarded_read_model::check(&scenario, initial, limit)
            .unwrap_or_else(|violation| panic!("static case {initial} + {limit:?}: {violation}"));
    }
    let (scenario, initial, limit) = parse(data);
    guarded_read_model::check(&scenario, initial, limit)
        .unwrap_or_else(|violation| panic!("{violation}: {scenario:?} from {initial} + {limit:?}"));
});

fn static_cases() -> Vec<(Scenario, usize, Option<usize>)> {
    let input: Vec<u8> = (0..16_384usize).map(|n| n as u8).collect();
    vec![
        (Scenario::plain(b""), 0, None),
        (Scenario::plain(b""), 0, Some(0)),
        (Scenario::plain(b"abcde"), 0, Some(5)),
        // EOF at an exact capacity does not grow the region.
        (Scenario::plain(&input[..4096]), 4096, None),
        (Scenario::plain(&input[..4096]), 4096, Some(4096)),
        // One byte past the limit is refused after the sentinel byte.
        (Scenario::plain(&input[..4097]), 4096, Some(4096)),
        (Scenario::plain(&input[..16_384]), 4096, Some(8192)),
        // Five growths, in one-byte calls.
        (
            Scenario {
                input: input[..5000].to_vec(),
                chunks: vec![1],
                interrupts: vec![false],
                fail_after: None,
            },
            256,
            None,
        ),
        // Interrupted on every other call, including at the sentinel byte.
        (
            Scenario {
                input: input[..5].to_vec(),
                chunks: vec![2, 3],
                interrupts: vec![true, false],
                fail_after: None,
            },
            4,
            None,
        ),
        // The reader fails after the first growth.
        (
            Scenario {
                input: input[..5000].to_vec(),
                chunks: vec![4096],
                interrupts: vec![false],
                fail_after: Some((4097, io::ErrorKind::PermissionDenied)),
            },
            4096,
            None,
        ),
        // The reader fails at EOF: its own error wins over the end of the input.
        (
            Scenario {
                input: input[..3].to_vec(),
                chunks: vec![8],
                interrupts: vec![false],
                fail_after: Some((3, io::ErrorKind::Other)),
            },
            8,
            None,
        ),
        // A limit below the input refuses after the sentinel byte.
        (Scenario::plain(&input[..3]), 0, Some(2)),
    ]
}

fn parse(data: &[u8]) -> (Scenario, usize, Option<usize>) {
    let at = |index: usize| data.get(index).copied().unwrap_or(0);
    let word = |index: usize| usize::from(u16::from_le_bytes([at(index), at(index + 1)]));
    let initial = word(0) % 1024;
    let limit_word = word(2);
    let limit = (limit_word != 0).then(|| (limit_word - 1) % 2048);
    let chunks = vec![1 + usize::from(at(4)) % 64, 1 + usize::from(at(5)) % 64];
    let mask = at(6);
    let interrupts: Vec<bool> = (0..8).map(|bit| mask & (1 << bit) != 0).collect();
    // A reader interrupted on every call would be retried forever.
    let interrupts = if interrupts.iter().all(|&interrupted| interrupted) {
        vec![false]
    } else {
        interrupts
    };
    let fail_word = word(7);
    let fail_after = (fail_word != 0).then(|| (fail_word % 2048, FAILURES[usize::from(at(9)) % FAILURES.len()]));
    let input = data[10.min(data.len())..].to_vec();
    (
        Scenario {
            input,
            chunks,
            interrupts,
            fail_after,
        },
        initial,
        limit,
    )
}
