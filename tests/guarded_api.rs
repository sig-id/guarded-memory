#![allow(clippy::unwrap_used)]

//! Public API coverage against the actual feature-selected library.

use guarded_memory::{Choice, ConstantTimeEq, Guarded, GuardedBytes, GuardedKey};
use zerocopy::{FromBytes, Immutable, IntoBytes, KnownLayout, Unaligned};

#[repr(C)]
#[derive(FromBytes, IntoBytes, Immutable, KnownLayout, Unaligned)]
struct Record {
    prefix: [u8; 3],
    key: [u8; 32],
}

#[test]
fn typed_record_is_initialized_in_place_and_survives_a_move() {
    let mut record = Guarded::<Record>::try_zeroed().unwrap();
    record.with_mut(|r| {
        assert!(r.as_bytes().iter().all(|byte| *byte == 0));
        r.prefix.fill(1);
        r.key.fill(2);
    });
    #[cfg(not(miri))]
    let address = record.with(|r| std::ptr::from_ref(r).addr());
    let moved = Box::new(record);
    moved.with(|r| {
        #[cfg(not(miri))]
        assert_eq!(std::ptr::from_ref(r).addr(), address);
        assert_eq!(r.prefix, [1; 3]);
        assert_eq!(r.key, [2; 32]);
    });
    assert_eq!(format!("{moved:?}"), "Guarded([REDACTED])");
}

#[test]
fn typed_write_scope_closes_on_unwind() {
    let mut record = Guarded::<Record>::zeroed();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        record.with_mut(|r| {
            r.key[1] = 17;
            panic!("interrupted write");
        });
    }));
    assert!(result.is_err());
    record.with(|r| assert_eq!(r.key[1], 17));
    record.with_mut(|r| r.key.fill(0));
}

#[test]
fn equality_checks_every_position_and_the_entire_length() {
    let a = GuardedBytes::zeroed(32).into_resident();
    let mut b = GuardedBytes::try_zeroed_transient(32).unwrap();
    assert!(bool::from(a.ct_eq(&a)));
    assert!(bool::from(a.ct_eq(&b)));
    for i in 0..32 {
        b.with_bytes_mut(|bytes| bytes[i] = 1);
        assert!(!bool::from(a.ct_eq(&b)));
        b.with_bytes_mut(|bytes| bytes[i] = 0);
    }
    for delta in [1, 256, 65_536] {
        let longer = GuardedBytes::zeroed(a.len() + delta);
        assert!(!bool::from(a.ct_eq(&longer)));
        assert!(!bool::from(longer.ct_eq(&a)));
    }
}

#[test]
fn selection_writes_both_choices_and_rejects_mismatched_lengths_before_writing() {
    let a = GuardedBytes::from_slice(&[1, 2, 3]);
    let b = GuardedBytes::from_slice(&[4, 5, 6]);
    let short = GuardedBytes::zeroed(2);
    let mut out = GuardedBytes::try_zeroed_transient(3).unwrap();
    for (bit, expected) in [(1, &b), (0, &a)] {
        let choice = Choice::from(bit);
        assert_eq!(out.ct_select(&a, &b, choice), Some(()));
        assert!(bool::from(out.ct_eq(expected)));
        assert_eq!(out.ct_select(&a, &short, choice), None);
        assert_eq!(out.ct_select(&short, &b, choice), None);
        assert_eq!(out.ct_select(&short, &short, choice), None);
        assert!(bool::from(out.ct_eq(expected)));
    }
}

#[test]
fn key_selection_accepts_a_comparison_without_converting_it_to_bool() {
    let a = GuardedKey::<32>::zeroed();
    let b = GuardedKey::from_slice(&[0xff; 32]).into_resident();
    let mut out = GuardedKey::try_zeroed_transient().unwrap();
    out.ct_select(&a, &b, a.ct_eq(&b));
    assert!(bool::from(out.ct_eq(&a)));
    out.ct_select(&a, &b, a.ct_eq(&a));
    assert!(bool::from(out.ct_eq(&b)));
}

#[test]
fn owners_support_redacted_debug_and_default_key_type() {
    #[derive(Debug)]
    struct State {
        key: GuardedKey,
        bytes: GuardedBytes,
    }
    let key: GuardedKey = GuardedKey::allocate().unwrap();
    let state = State {
        key,
        bytes: GuardedBytes::take_vec(b"sample".to_vec()).unwrap(),
    };
    assert_eq!(state.key.read().len(), 32);
    assert_eq!(state.bytes.len(), 6);
    assert_eq!(
        format!("{state:?}"),
        "State { key: GuardedKey([REDACTED]), bytes: GuardedBytes([REDACTED]) }"
    );
}

#[test]
fn allocation_errors_distinguish_layout_and_preserve_os_source() {
    use guarded_memory::AllocationError;
    use std::error::Error;
    assert!(matches!(
        GuardedBytes::allocate(usize::MAX),
        Err(AllocationError::InvalidLayout)
    ));
    assert!(matches!(
        GuardedBytes::allocate_transient(usize::MAX),
        Err(AllocationError::InvalidLayout)
    ));
    let error = AllocationError::Os(std::io::Error::from_raw_os_error(5));
    let source = error.source().unwrap().downcast_ref::<std::io::Error>().unwrap();
    assert_eq!(source.raw_os_error(), Some(5));
}

#[cfg(feature = "serde")]
#[test]
fn serialization_requires_an_explicit_field_policy() {
    use guarded_memory::SecretString;
    #[derive(serde::Serialize, serde::Deserialize)]
    struct Config {
        #[serde(skip_serializing)]
        token: SecretString,
    }
    #[derive(serde::Serialize, serde::Deserialize)]
    struct Wire {
        #[serde(serialize_with = "guarded_memory::plaintext::serialize")]
        token: SecretString,
    }
    let json = r#"{"token":"sample"}"#;
    let config: Config = serde_json::from_str(json).unwrap();
    assert_eq!(serde_json::to_string(&config).unwrap(), "{}");
    let wire: Wire = serde_json::from_str(json).unwrap();
    assert_eq!(config.token, wire.token);
    assert_eq!(serde_json::to_string(&wire).unwrap(), json);
}
