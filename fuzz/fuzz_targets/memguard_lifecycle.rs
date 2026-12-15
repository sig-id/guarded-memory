#![no_main]
//! Guarded-memory lifecycles of `guarded-memory`: every constructor round-trips
//! the bytes it was given (and wipes the source it took over); nested reads,
//! write scopes, emergency zeroization, residency and owned reads keep the
//! frame intact; transient values of every edge length share the pool with
//! whole-page slots, which are committed, released and reused; and a secret
//! string built from the input equals itself across placements. On Linux an
//! odd first byte runs the same lifecycle with `memfd_secret` refused, through
//! the anonymous-mmap fallback.
//!
//! Input: `control (9) || material`. With `data[1]` odd, `data[0]` indexes the
//! edge lengths, which are relative to the host's page size: both sides of
//! every slab class, of the page edge a canary can straddle (the longest secret
//! whose frame is one page) and of the two-page edge, then `page + 1`,
//! `3 * page + 1` and 8192; otherwise the little-endian `data[0..2]`, bounded
//! to 8 KiB, is the secret length. `data[2..9]` drive the write scope, the
//! zeroization, the pool churn's size class and live count, the early drop and
//! the page-slot recycling. Every edge length is exercised on every input. A
//! host that refuses all guarded memory (a drained UID ledger) ends a scenario
//! at its one-byte probe; within a scenario, every fallible constructor must
//! succeed.

use guarded_memory::{Choice, ConstantTimeEq, Guarded, GuardedBytes, GuardedKey, SecretString};
use libfuzzer_sys::fuzz_target;

const MAX_SECRET_LEN: usize = 8 * 1024;

fuzz_target!(|data: &[u8]| {
    exercise_lifecycle(data);

    #[cfg(target_os = "linux")]
    if data.first().is_some_and(|byte| byte & 1 == 1) {
        guarded_memory::fuzzing::with_mmap_fallback(|| exercise_lifecycle(&data[1..]));
    }
});

/// The host's page size, read from the public layout: an empty frame is one page.
fn page() -> usize {
    GuardedBytes::locked_bytes_for_len(0).expect("an empty frame is one page")
}

/// The lengths at which the layout changes, relative to the host's page size.
fn edge_lengths() -> Vec<usize> {
    let page = page();
    // The longest secret whose frame (two canaries) is one page, read from the
    // public layout rather than assumed.
    let full_page = (1..=page)
        .rev()
        .find(|len| GuardedBytes::locked_bytes_for_len(*len) == Some(page))
        .expect("a frame of exactly one page");
    let mut edges = vec![
        0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1007, 1008, 1009, 2031,
        2032, 2033,
    ];
    edges.extend([
        full_page - 1,
        full_page,
        full_page + 1,
        2 * full_page - 1,
        2 * full_page,
        2 * full_page + 1,
        page + 1,
        3 * page + 1,
        8192,
    ]);
    edges
}

fn exercise_lifecycle(data: &[u8]) {
    // A host that refuses all guarded memory ends the scenario here; past the
    // probe, every fallible constructor below must succeed for a value of at
    // most four pages.
    let Some(probe) = GuardedBytes::try_zeroed(1) else {
        return;
    };
    drop(probe);

    let edges = edge_lengths();
    exercise_edge_lengths(&edges);
    let secret_len = selected_secret_len(data, &edges);
    let secret = material(data, secret_len, 0xA5);

    exercise_guarded_bytes(secret, data);
    exercise_record(data);
    exercise_guarded_key::<1>(data, 0x11);
    exercise_guarded_key::<32>(data, 0x22);
    exercise_guarded_key::<64>(data, 0x33);
    exercise_guarded_key::<2400>(data, 0x44);
    exercise_secret_string(data);
    exercise_transient(data, secret_len);
    exercise_pool_churn(data);
}

/// A transient value of every edge length starts zeroed, keeps what it is
/// given through nested reads, a write, zeroization and residency, and comes
/// back zeroed for the next owner of its slot.
fn exercise_edge_lengths(edges: &[usize]) {
    for (round, &len) in edges.iter().enumerate() {
        let expected = (0..len)
            .map(|index| (index % 251) as u8 ^ (round as u8))
            .collect::<Vec<_>>();
        let mut value = GuardedBytes::try_zeroed_transient(len).expect("a transient region");
        assert!(
            value.with_bytes(|bytes| bytes.iter().all(|byte| *byte == 0)),
            "{len}: a fresh slot is zero"
        );
        assert_eq!(value.len(), len);
        assert_eq!(value.is_empty(), len == 0);
        value.with_bytes_mut(|bytes| bytes.copy_from_slice(&expected));
        let outer = value.read();
        let inner = value.read();
        assert_eq!(outer.as_bytes(), inner.as_bytes());
        drop(outer);
        assert_eq!(inner.as_bytes(), expected.as_slice());
        drop(inner);
        if round % 3 == 0 {
            value = value.into_resident();
            assert!(value.is_resident());
            assert_eq!(value.read().as_bytes(), expected.as_slice());
        }
        if round % 2 == 0 {
            value.zeroize();
            assert!(value.read().iter().all(|byte| *byte == 0), "{len}: zeroized");
        }
        drop(value);
        let next = GuardedBytes::try_zeroed_transient(len).expect("a transient region");
        assert!(
            next.with_bytes(|bytes| bytes.iter().all(|byte| *byte == 0)),
            "{len}: a freed slot is zero"
        );
    }
}

fn selected_secret_len(data: &[u8], edges: &[usize]) -> usize {
    if data.is_empty() {
        return 0;
    }

    if data.get(1).is_some_and(|byte| byte & 1 == 1) {
        return edges[usize::from(data[0]) % edges.len()];
    }

    let raw = match data {
        [lo, hi, ..] => u16::from_le_bytes([*lo, *hi]) as usize,
        [only] => usize::from(*only),
        [] => 0,
    };
    raw.min(MAX_SECRET_LEN)
}

fn material(data: &[u8], len: usize, salt: u8) -> Vec<u8> {
    if len == 0 {
        return Vec::new();
    }

    let fallback = [salt];
    let source = if data.is_empty() { fallback.as_slice() } else { data };
    (0..len)
        .map(|index| source[index % source.len()] ^ salt.wrapping_add(index as u8))
        .collect()
}

/// A control byte of the input, zero past its end.
fn byte_at(data: &[u8], at: usize) -> u8 {
    data.get(at).copied().unwrap_or(0)
}

fn exercise_guarded_bytes(secret: Vec<u8>, control: &[u8]) {
    let expected = secret.clone();
    let mut source = secret;
    let mut guarded = GuardedBytes::new(&mut source);

    assert!(source.iter().all(|byte| *byte == 0), "source bytes must be zeroized");
    assert_eq!(guarded.len(), expected.len());
    assert_eq!(guarded.is_empty(), expected.is_empty());
    guarded.with_bytes(|bytes| assert_eq!(bytes, expected.as_slice()));

    {
        let first = guarded.read();
        let second = guarded.read();
        assert_eq!(first.as_bytes(), expected.as_slice());
        assert_eq!(second.as_bytes(), expected.as_slice());
        drop(first);
        assert_eq!(second.as_bytes(), expected.as_slice());
    }

    let moved = GuardedBytes::from_vec(expected.clone());
    moved.with_bytes(|bytes| assert_eq!(bytes, expected.as_slice()));
    drop(moved);

    // A resident value keeps its bytes through reads, and an owned read hands
    // a transport the same bytes.
    let resident = GuardedBytes::from_vec(expected.clone()).into_resident();
    assert!(resident.is_resident());
    assert_eq!(resident.read().as_bytes(), expected.as_slice());
    drop(resident);
    let owner = GuardedBytes::from_vec(expected.clone()).into_owned_read();
    assert_eq!(owner.as_ref(), expected.as_slice());
    drop(owner);

    if !expected.is_empty() {
        let mut mutated = expected;
        let index = usize::from(byte_at(control, 2)) % mutated.len();
        let replacement = byte_at(control, 3);

        guarded.with_bytes_mut(|bytes| {
            bytes[index] = replacement;
            let prefix_len = bytes.len().min(16);
            for (offset, byte) in bytes[..prefix_len].iter_mut().enumerate() {
                *byte ^= byte_at(control, 4 + offset);
            }
            mutated.copy_from_slice(bytes);
        });

        guarded.with_bytes(|bytes| assert_eq!(bytes, mutated.as_slice()));
    }

    if byte_at(control, 5) & 1 == 0 {
        guarded.zeroize();
        guarded.with_bytes(|bytes| assert!(bytes.iter().all(|byte| *byte == 0)));
    }
}

fn exercise_record(data: &[u8]) {
    let mut pair = Guarded::<[[u8; 16]; 2]>::try_zeroed().expect("typed region");
    let expected = material(data, 32, 0x77);
    pair.with_mut(|keys| {
        assert_eq!(*keys, [[0; 16]; 2]);
        keys.as_flattened_mut().copy_from_slice(&expected);
    });
    pair.with(|keys| assert_eq!(keys.as_flattened(), expected.as_slice()));
    Guarded::<[[u8; 16]; 2]>::zeroed().with(|keys| assert_eq!(*keys, [[0; 16]; 2]));
}

fn exercise_guarded_key<const N: usize>(control: &[u8], salt: u8) {
    let material = material(control, N, salt);
    let mut key_bytes = [0u8; N];
    key_bytes.copy_from_slice(&material);

    let expected = key_bytes;
    let mut guarded = GuardedKey::<N>::new(&mut key_bytes);

    assert_eq!(key_bytes, [0u8; N], "source key bytes must be zeroized");
    assert_eq!(GuardedKey::<N>::LEN, N);
    guarded.with_key_bytes(|bytes| assert_eq!(bytes, &expected));

    let replacement = byte_at(control, 6).max(1) ^ salt;
    let mut mutated = expected;
    guarded.with_key_bytes_mut(|bytes| {
        bytes[0] = replacement;
        mutated.copy_from_slice(bytes);
    });
    guarded.with_key_bytes(|bytes| assert_eq!(bytes, &mutated));

    let original = GuardedKey::from_slice(&expected);
    assert_eq!(bool::from(original.ct_eq(&guarded)), expected == mutated);
    let bit = byte_at(control, 7) & 1;
    let mut selected = GuardedKey::try_zeroed_transient().expect("selection destination");
    selected.ct_select(&original, &guarded, Choice::from(bit));
    selected.with_key_bytes(|bytes| assert_eq!(bytes, if bit == 0 { &expected } else { &mutated }));

    guarded.zeroize();
    guarded.with_key_bytes(|bytes| assert_eq!(bytes, &[0u8; N]));
    let bytes = guarded.into_guarded_bytes();
    let zeros = vec![0u8; N];
    assert_eq!(bytes.read().as_bytes(), zeros.as_slice());
}

fn exercise_secret_string(data: &[u8]) {
    let text = String::from_utf8_lossy(&data[..data.len().min(512)]).into_owned();
    let mut secret = SecretString::from(text.clone());

    assert_eq!(secret.len(), text.len());
    assert_eq!(secret.is_empty(), text.is_empty());
    assert_eq!(secret.expose_secret().as_str(), text);
    assert_eq!(secret.clone(), secret);
    assert_eq!(
        SecretString::try_from_borrowed_transient(&text).expect("a transient region"),
        secret
    );

    let mut upper = text;
    upper.make_ascii_uppercase();
    secret.expose_secret_mut().make_ascii_uppercase();
    assert_eq!(secret.expose_secret().as_str(), upper);
}

/// Keep slab slots and whole-page slots of different lengths live together.
fn exercise_transient(data: &[u8], secret_len: usize) {
    let lengths = [secret_len, secret_len / 3, 32, 33, 2032, 2033, 4896, 3 * 4096 + 1];
    let mut live: Vec<(GuardedBytes, Vec<u8>)> = Vec::new();
    for (round, len) in lengths.into_iter().enumerate() {
        let expected = material(data, len, 0x60 + round as u8);
        let mut guarded = GuardedBytes::try_zeroed_transient(len).expect("transient allocation");
        guarded.with_bytes(|bytes| assert!(bytes.iter().all(|byte| *byte == 0), "slot must start zeroed"));
        guarded.with_bytes_mut(|bytes| bytes.copy_from_slice(&expected));
        live.push((guarded, expected));
    }
    if data.first().is_some_and(|byte| byte & 2 == 2) {
        live.swap_remove(usize::from(data[0]) % live.len());
    }
    for (guarded, expected) in &live {
        let outer = guarded.read();
        guarded.with_bytes(|bytes| assert_eq!(bytes, expected.as_slice()));
        assert_eq!(outer.as_bytes(), expected.as_slice());
    }
    drop(live);

    let mut key = GuardedKey::<32>::try_zeroed_transient().expect("transient key");
    key.with_key_bytes_mut(|bytes| bytes.copy_from_slice(&material(data, 32, 0x71)));
    key.with_key_bytes(|bytes| assert_eq!(bytes.as_slice(), material(data, 32, 0x71)));
    key.zeroize();
    key.with_key_bytes(|bytes| assert_eq!(bytes, &[0u8; 32]));

    // A resident key stays readable between reads and still takes writes.
    let mut resident = GuardedKey::<32>::from_slice(&[0x72; 32]).into_resident();
    let outer = resident.read();
    resident.with_key_bytes(|bytes| assert_eq!(bytes, &[0x72; 32]));
    drop(outer);
    resident.with_key_bytes_mut(|bytes| bytes.copy_from_slice(&material(data, 32, 0x73)));
    resident.with_key_bytes(|bytes| assert_eq!(bytes.as_slice(), material(data, 32, 0x73)));

    let text = String::from_utf8_lossy(&data[..data.len().min(512)]).into_owned();
    let secret = SecretString::try_from_borrowed_transient(&text).expect("transient string");
    assert_eq!(secret.expose_secret().as_str(), text);
    assert_eq!(secret, SecretString::from(text));
}

/// Chunks and whole-page slots under churn: a size class chosen by the input
/// fills more chunks than the pool retains empty, so pages are committed,
/// released and reused while the live values keep their bytes; then six
/// two-page slots exceed the retained idle pages, and a four-page value takes
/// a fresh or an evicted run.
fn exercise_pool_churn(data: &[u8]) {
    let class = usize::from(byte_at(data, 7) % 7);
    let len = [32usize, 64, 128, 256, 512, 1008, 2032][class];
    let count = 5 + usize::from(byte_at(data, 8) % 110);
    let mut live: Vec<(GuardedBytes, u8)> = (0..count)
        .map(|n| {
            let tag = (n % 255) as u8 + 1;
            let mut value = GuardedBytes::try_zeroed_transient(len).expect("transient allocation");
            assert!(
                value.with_bytes(|bytes| bytes.iter().all(|byte| *byte == 0)),
                "a fresh slot is zero"
            );
            value.with_bytes_mut(|bytes| bytes.fill(tag));
            (value, tag)
        })
        .collect();
    while live.len() > count / 2 {
        let (value, tag) = live.swap_remove(usize::from(byte_at(data, 9)) % live.len());
        assert!(
            value.with_bytes(|bytes| bytes.iter().all(|byte| *byte == tag)),
            "a live value changed"
        );
    }
    for (value, tag) in &live {
        assert!(
            value.with_bytes(|bytes| bytes.iter().all(|byte| *byte == *tag)),
            "a live value changed"
        );
    }
    drop(live);
    for _ in 0..3 {
        let value = GuardedBytes::try_zeroed_transient(len).expect("transient allocation");
        assert!(
            value.with_bytes(|bytes| bytes.iter().all(|byte| *byte == 0)),
            "a drained slot is zero"
        );
    }

    let page = page();
    let mut slots: Vec<GuardedBytes> = (0..6)
        .map(|_| GuardedBytes::try_zeroed_transient(page + 1).expect("transient allocation"))
        .collect();
    for value in &mut slots {
        assert!(
            value.with_bytes(|bytes| bytes.iter().all(|byte| *byte == 0)),
            "a fresh span is zero"
        );
        value.with_bytes_mut(|bytes| bytes[page] = 0x5c);
    }
    drop(slots);
    let mut big = GuardedBytes::try_zeroed_transient(3 * page + 1).expect("transient allocation");
    assert!(
        big.with_bytes(|bytes| bytes.iter().all(|byte| *byte == 0)),
        "a reused span is zero"
    );
    big.with_bytes_mut(|bytes| bytes[3 * page] = 0x5d);
    assert_eq!(
        big.with_bytes(|bytes| (bytes[3 * page], bytes.len())),
        (0x5d, 3 * page + 1)
    );
}
