//! Corruption sentinels around guarded secrets.
//!
//! A canary is the SipHash-2-4 of its own position under a key drawn once per
//! process and kept in a guarded region of its own. Nothing is drawn or stored per value: the expected bytes are
//! recomputed whenever a frame is checked. Binding the value to the position
//! means a canary copied from one place does not pass at another.
//!
//! Layout of one frame, which a dedicated region holds once and a pool chunk
//! repeats with each inner canary shared by two neighbours:
//!
//! ```text
//! | canary | secret (len) | zero padding (capacity - len) | canary |
//! ```

use std::sync::{Mutex, OnceLock};

use subtle::ConstantTimeEq;

use crate::AllocationMode;
use crate::{budget, platform};

/// Size of one canary.
pub(crate) const CANARY_LEN: usize = 8;

pub(crate) type Canary = [u8; CANARY_LEN];

const KEY_LEN: usize = 16;

/// The process-wide canary key, in a guarded region of its own.
///
/// The region is locked, flanked by guard pages and excluded from dumps and
/// forked children like any other, and stays mapped read-only once the key
/// is written: every canary check reads it. It carries no canaries itself,
/// since those would need the key.
struct Key(budget::Region);

static KEY: OnceLock<Key> = OnceLock::new();

/// Make sure the canary key exists before a guarded value is allocated.
///
/// Returns `None` when a fallible caller cannot get locked memory for the
/// key; a required caller aborts inside the allocation instead. Once the key
/// exists this is one atomic load.
pub(crate) fn ensure_key(mode: AllocationMode) -> Option<()> {
    static INIT: Mutex<()> = Mutex::new(());
    if KEY.get().is_some() {
        return Some(());
    }
    // Serialize the initial charge as well as publication. A failed attempt
    // leaves KEY empty so a later caller can retry after limits change.
    let init = crate::lock_or_abort(&INIT);
    if KEY.get().is_some() {
        return Some(());
    }
    let result = initialize_key(mode);
    drop(init);
    #[cfg(all(target_os = "macos", not(miri), any(test, feature = "tracing")))]
    platform::report_core_dump_exclusion();
    result
}

fn initialize_key(mode: AllocationMode) -> Option<()> {
    // The key precedes all pooled allocations, so there is nothing to reclaim.
    let region = budget::Region::allocate(KEY_LEN, mode, budget::ChargeKind::Dedicated).or_else(|| {
        budget::failed(budget::ChargeKind::Dedicated);
        None
    })?;
    // SAFETY: a new region is writable and holds at least `KEY_LEN` bytes.
    #[allow(unsafe_code)]
    let key = unsafe { std::slice::from_raw_parts_mut(region.payload_ptr(), KEY_LEN) };
    getrandom::fill(key).unwrap_or_else(|_| std::process::abort());
    platform::unprotect_page_read(&region);
    KEY.set(Key(region)).unwrap_or_else(|_| std::process::abort());
    Some(())
}

/// Expected canary bytes for `position`.
///
/// `position` is the canary's address on the native backends. The Miri model
/// reallocates a payload on every protection change, so it supplies a stable
/// per-region number instead.
pub(crate) fn at(position: usize) -> Canary {
    let (low, high) = key_words();
    siphash24(low, high, position as u64).to_le_bytes()
}

fn key_words() -> (u64, u64) {
    let Key(region) = KEY.get().unwrap_or_else(|| {
        ensure_key(AllocationMode::Required).unwrap_or_else(|| std::process::abort());
        KEY.get().unwrap_or_else(|| std::process::abort())
    });
    // SAFETY: the key region stays readable for the life of the process and
    // holds KEY_LEN initialized bytes. The byte arrays require byte alignment.
    #[allow(unsafe_code)]
    let [low, high] = unsafe { &*region.payload_ptr().cast::<[[u8; 8]; KEY_LEN / 8]>() };
    (u64::from_le_bytes(*low), u64::from_le_bytes(*high))
}

/// SipHash-2-4 of one 8-byte little-endian message under the key `(k0, k1)`.
///
/// Written out because the standard library exposes SipHash only through
/// `RandomState`, whose algorithm it leaves unspecified. The fixed message
/// length removes the block loop: one message block, then the length block.
fn siphash24(k0: u64, k1: u64, message: u64) -> u64 {
    fn round(v: &mut [u64; 4]) {
        v[0] = v[0].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(13) ^ v[0];
        v[0] = v[0].rotate_left(32);
        v[2] = v[2].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(16) ^ v[2];
        v[0] = v[0].wrapping_add(v[3]);
        v[3] = v[3].rotate_left(21) ^ v[0];
        v[2] = v[2].wrapping_add(v[1]);
        v[1] = v[1].rotate_left(17) ^ v[2];
        v[2] = v[2].rotate_left(32);
    }

    let mut v = [
        k0 ^ 0x736f_6d65_7073_6575,
        k1 ^ 0x646f_7261_6e64_6f6d,
        k0 ^ 0x6c79_6765_6e65_7261,
        k1 ^ 0x7465_6462_7974_6573,
    ];
    // The message block, then the final block: no trailing bytes, and the
    // message length (8) in the top byte.
    for block in [message, 8 << 56] {
        v[3] ^= block;
        round(&mut v);
        round(&mut v);
        v[0] ^= block;
    }
    v[2] ^= 0xff;
    for _ in 0..4 {
        round(&mut v);
    }
    v[0] ^ v[1] ^ v[2] ^ v[3]
}

/// The two canaries of a frame whose leading canary sits at `seed`.
pub(crate) fn pair(seed: usize, capacity: usize) -> (Canary, Canary) {
    let (low, high) = key_words();
    let end = seed.wrapping_add(CANARY_LEN).wrapping_add(capacity);
    (
        siphash24(low, high, seed as u64).to_le_bytes(),
        siphash24(low, high, end as u64).to_le_bytes(),
    )
}

/// Bytes a frame of `capacity` secret bytes occupies; `None` on overflow.
pub(crate) fn framed_len(capacity: usize) -> Option<usize> {
    capacity.checked_add(CANARY_LEN)?.checked_add(CANARY_LEN)
}

/// Write both canaries of a frame.
///
/// # Safety
///
/// `secret` must point `CANARY_LEN` bytes into a writable allocation with at
/// least `capacity + CANARY_LEN` bytes after it.
#[allow(unsafe_code)]
pub(crate) unsafe fn write(secret: *mut u8, capacity: usize, before: &Canary, after: &Canary) {
    // SAFETY: the caller guarantees both canary ranges are writable.
    unsafe {
        std::ptr::copy_nonoverlapping(before.as_ptr(), secret.sub(CANARY_LEN), CANARY_LEN);
        std::ptr::copy_nonoverlapping(after.as_ptr(), secret.add(capacity), CANARY_LEN);
    }
}

/// Whether a frame is intact: both canaries match and the padding between the
/// secret and the trailing canary is still zero.
///
/// The canaries are compared in constant time. The padding holds no secret, so
/// it is folded without that care.
///
/// # Safety
///
/// `secret` must point `CANARY_LEN` bytes into a readable allocation with at
/// least `capacity + CANARY_LEN` bytes after it, and `len <= capacity`.
#[allow(unsafe_code)]
pub(crate) unsafe fn intact(secret: *const u8, len: usize, capacity: usize, before: &Canary, after: &Canary) -> bool {
    // SAFETY: the caller guarantees the whole frame is readable.
    unsafe {
        let found_before = std::slice::from_raw_parts(secret.sub(CANARY_LEN), CANARY_LEN);
        let found_after = std::slice::from_raw_parts(secret.add(capacity), CANARY_LEN);
        let padding = std::slice::from_raw_parts(secret.add(len), capacity - len);
        let canaries_ok: bool = (found_before.ct_eq(before) & found_after.ct_eq(after)).into();
        canaries_ok & (padding.iter().fold(0u8, |seen, byte| seen | byte) == 0)
    }
}

#[cfg(kani)]
#[allow(unsafe_code)]
mod kani_proofs {
    use super::*;

    const MAX_PROOF_CAPACITY: usize = 8;

    /// Every `usize` capacity: a frame adds exactly two canaries, and overflow
    /// is reachable only for lengths no slice can have (`> isize::MAX`).
    #[kani::proof]
    fn memguard_framed_len_total() {
        let capacity: usize = kani::any();
        match framed_len(capacity) {
            Some(framed) => assert_eq!(framed, capacity + 2 * CANARY_LEN),
            None => assert!(capacity > usize::MAX - 2 * CANARY_LEN),
        }
        if capacity <= isize::MAX as usize {
            assert!(framed_len(capacity).is_some());
        }
    }

    /// Secrets up to 8 bytes in slots up to 8 bytes: `write` and `intact`
    /// stay in bounds, a fresh frame is intact, and changing any byte outside
    /// the secret (either canary or the padding) is detected.
    #[kani::proof]
    #[kani::unwind(26)]
    fn memguard_frame_helpers_bounded() {
        let before: Canary = kani::any();
        let after: Canary = kani::any();
        let capacity: usize = kani::any_where(|capacity: &usize| *capacity <= MAX_PROOF_CAPACITY);
        let len: usize = kani::any_where(|len: &usize| *len <= capacity);
        let mut buffer = [0u8; MAX_PROOF_CAPACITY + 2 * CANARY_LEN];
        let frame = &mut buffer[..framed_len(capacity).expect("bounded capacity")];
        let secret: [u8; MAX_PROOF_CAPACITY] = kani::any();
        frame[CANARY_LEN..CANARY_LEN + len].copy_from_slice(&secret[..len]);

        unsafe {
            write(frame.as_mut_ptr().add(CANARY_LEN), capacity, &before, &after);
            assert!(intact(frame.as_ptr().add(CANARY_LEN), len, capacity, &before, &after));
        }
        assert_eq!(&frame[CANARY_LEN..CANARY_LEN + len], &secret[..len]);

        let tampered: usize = kani::any_where(|index: &usize| {
            *index < frame.len() && (*index < CANARY_LEN || *index >= CANARY_LEN + len)
        });
        let flip: u8 = kani::any_where(|flip: &u8| *flip != 0);
        frame[tampered] ^= flip;
        assert!(!unsafe { intact(frame.as_ptr().add(CANARY_LEN), len, capacity, &before, &after) });
    }

    /// For every key and every 8-byte message, the hand-written SipHash-2-4 is
    /// the reference algorithm over the message's bytes: each 8-byte block is
    /// absorbed with two compression rounds, the length forms the final block,
    /// and four more rounds precede the XOR of the four state words.
    #[kani::proof]
    #[kani::unwind(34)]
    fn memguard_siphash24_is_the_reference() {
        let k0: u64 = kani::any();
        let k1: u64 = kani::any();
        let message: u64 = kani::any();
        assert_eq!(
            siphash24(k0, k1, message),
            reference_siphash_2_4(k0, k1, &message.to_le_bytes())
        );
    }

    /// SipHash-2-4 over a byte string, spelled as the reference `siphash.c`.
    fn reference_siphash_2_4(k0: u64, k1: u64, message: &[u8]) -> u64 {
        fn compress(state: &mut [u64; 4], block: u64) {
            state[3] ^= block;
            for _ in 0..2 {
                state[0] = state[0].wrapping_add(state[1]);
                state[1] = state[1].rotate_left(13);
                state[1] ^= state[0];
                state[0] = state[0].rotate_left(32);
                state[2] = state[2].wrapping_add(state[3]);
                state[3] = state[3].rotate_left(16);
                state[3] ^= state[2];
                state[0] = state[0].wrapping_add(state[3]);
                state[3] = state[3].rotate_left(21);
                state[3] ^= state[0];
                state[2] = state[2].wrapping_add(state[1]);
                state[1] = state[1].rotate_left(17);
                state[1] ^= state[2];
                state[2] = state[2].rotate_left(32);
            }
            state[0] ^= block;
        }
        let mut state = [
            k0 ^ 0x736f_6d65_7073_6575,
            k1 ^ 0x646f_7261_6e64_6f6d,
            k0 ^ 0x6c79_6765_6e65_7261,
            k1 ^ 0x7465_6462_7974_6573,
        ];
        let mut blocks = message.chunks_exact(8);
        for block in &mut blocks {
            compress(&mut state, u64::from_le_bytes(block.try_into().expect("eight bytes")));
        }
        let tail = blocks.remainder();
        // The final block: the whole message's length in its top byte, then the tail.
        let mut last = (u64::from(message.len() as u8)) << 56;
        for (at, &byte) in tail.iter().enumerate() {
            last |= u64::from(byte) << (8 * at);
        }
        compress(&mut state, last);
        state[2] ^= 0xff;
        // The four finalization rounds: two compressions of an empty block.
        for _ in 0..2 {
            compress(&mut state, 0);
        }
        state[0] ^ state[1] ^ state[2] ^ state[3]
    }
}

#[cfg(test)]
mod properties;

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference vector from the SipHash paper's test suite: key `00..0f`,
    /// message `00..07`.
    #[test]
    fn siphash24_matches_the_reference_vector_for_an_eight_byte_message() {
        let k0 = u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7]);
        let k1 = u64::from_le_bytes([8, 9, 10, 11, 12, 13, 14, 15]);
        let message = u64::from_le_bytes([0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            siphash24(k0, k1, message).to_le_bytes(),
            [0x62, 0x24, 0x93, 0x9a, 0x79, 0xf5, 0xf5, 0x93]
        );
    }

    /// The key lives in guarded memory, mapped read-only, not in a static.
    #[cfg(target_os = "linux")]
    #[cfg_attr(miri, ignore = "reads /proc/self/smaps")]
    #[test]
    fn the_canary_key_is_held_in_a_locked_read_only_region() {
        let _ = at(0);
        let Some(Key(region)) = KEY.get() else {
            panic!("computing a canary creates the key");
        };
        let address = region.payload_ptr().addr();
        let smaps = std::fs::read_to_string("/proc/self/smaps").expect("read smaps");
        let mut lines = smaps.lines().skip_while(|line| {
            let Some((range, _)) = line.split_once(' ') else {
                return true;
            };
            let Some((start, end)) = range.split_once('-') else {
                return true;
            };
            let (Ok(start), Ok(end)) = (usize::from_str_radix(start, 16), usize::from_str_radix(end, 16)) else {
                return true;
            };
            !(start <= address && address < end)
        });
        let header = lines.next().expect("key region is mapped");
        assert!(
            header
                .split_whitespace()
                .nth(1)
                .is_some_and(|perms| perms.starts_with("r--")),
            "{header}"
        );
        let flags = lines.find(|line| line.starts_with("VmFlags:")).expect("VmFlags");
        assert!(flags.split_whitespace().any(|flag| flag == "dd"), "{flags}");
        assert!(
            flags.split_whitespace().any(|flag| flag == "lo") || header.ends_with("/secretmem (deleted)"),
            "{header} {flags}"
        );
    }

    /// A canary is the same bytes every time a position is checked, and no
    /// position among a run of neighbours yields another's: a canary copied
    /// from one place does not pass at another.
    #[test]
    fn canaries_are_stable_per_position_and_differ_between_positions() {
        assert_eq!(at(4096), at(4096));
        let distinct: std::collections::HashSet<Canary> = (0..4096usize).map(|slot| at(slot * 8)).collect();
        assert_eq!(distinct.len(), 4096);
    }

    #[test]
    #[allow(unsafe_code)]
    fn a_frame_detects_changes_to_either_canary_and_to_the_padding() {
        const CAPACITY: usize = 32;
        const LEN: usize = 20;
        let mut frame = [0u8; CAPACITY + 2 * CANARY_LEN];
        let (before, after) = pair(frame.as_ptr().addr(), CAPACITY);
        // SAFETY: `frame` holds one whole frame of `CAPACITY` secret bytes.
        let intact_now =
            |frame: &[u8]| unsafe { intact(frame.as_ptr().add(CANARY_LEN), LEN, CAPACITY, &before, &after) };
        // SAFETY: as above.
        unsafe { write(frame.as_mut_ptr().add(CANARY_LEN), CAPACITY, &before, &after) };
        frame[CANARY_LEN..CANARY_LEN + LEN].fill(0xa5);
        assert!(intact_now(&frame));

        for index in (0..CANARY_LEN).chain(CANARY_LEN + LEN..frame.len()) {
            frame[index] ^= 1;
            assert!(!intact_now(&frame), "change at byte {index} went unnoticed");
            frame[index] ^= 1;
        }
        // The secret itself is the owner's to change.
        frame[CANARY_LEN] ^= 0xff;
        assert!(intact_now(&frame));
    }
}
