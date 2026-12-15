#![no_main]
//! Secret strings over arbitrary bytes: the text constructors (borrowed,
//! owned, transient, a clone, a concatenation at a character boundary) all
//! yield the same UTF-8 text and compare equal to it; `try_from_utf8` accepts
//! exactly the valid byte strings; a zero-padded copy never compares equal,
//! whatever the length delta; the mutable exposure applies `str` operations
//! and keeps the bytes valid UTF-8; the plaintext serde adapters carry every
//! escape and refuse non-string JSON; the bytes as a JSON document never
//! panic and, when they decode, hold their own string; and the views redact.
//!
//! Input: `flags (1) || bytes`. Bit 0 of the flags moves the concatenation
//! split to the second character boundary; the bytes are decoded lossily for
//! the text constructors and taken as they are for `try_from_utf8` and JSON.

use guarded_memory::plaintext::{self, serialize, serialize_list, serialize_option};
use guarded_memory::{GuardedBytes, SecretString};
use libfuzzer_sys::fuzz_target;

/// The JSON a plaintext adapter writes, as text.
fn json_of(write: impl FnOnce(&mut serde_json::Serializer<Vec<u8>>) -> Result<(), serde_json::Error>) -> String {
    let mut serializer = serde_json::Serializer::new(Vec::new());
    write(&mut serializer).expect("serializes");
    String::from_utf8(serializer.into_inner()).expect("JSON is UTF-8")
}

fuzz_target!(|data: &[u8]| {
    let (&flags, bytes) = data.split_first().unwrap_or((&0, data));
    let text = String::from_utf8_lossy(bytes).into_owned();
    let secret = SecretString::from(text.as_str());
    assert_eq!(secret.expose_secret().as_str(), text);
    assert_eq!(secret.len(), text.len());
    assert_eq!(format!("{secret:?}"), "SecretString(\"[REDACTED]\")");

    for other in [
        SecretString::from(text.clone()),
        SecretString::try_from_borrowed(&text).expect("a dedicated region"),
        SecretString::try_from_borrowed_transient(&text).expect("a transient region"),
        SecretString::try_from_owned(text.clone()).expect("a dedicated region"),
        SecretString::try_from_owned_transient(text.clone()).expect("a transient region"),
        secret.clone(),
        secret.try_clone_transient().expect("a transient region"),
        text.parse::<SecretString>().expect("infallible"),
    ] {
        assert_eq!(secret, other);
        assert_eq!(other, secret);
        assert_eq!(other.expose_secret().as_str(), text);
    }

    // A concatenation at a character boundary chosen by the flags.
    let boundaries = text
        .char_indices()
        .map(|(at, _)| at)
        .chain(std::iter::once(text.len()))
        .collect::<Vec<_>>();
    let split = boundaries[usize::from(flags & 1) % boundaries.len()];
    let (head, tail) = text.split_at(split);
    for joined in [
        SecretString::try_concat(&[head, tail]).expect("a dedicated region"),
        SecretString::try_concat_transient(&[head, tail]).expect("a transient region"),
    ] {
        assert_eq!(joined, secret);
        assert_eq!(joined.expose_secret().as_str(), text);
    }

    // `try_from_utf8` accepts exactly the valid byte strings.
    match (
        std::str::from_utf8(bytes),
        SecretString::try_from_utf8(GuardedBytes::from_slice(bytes)),
    ) {
        (Ok(expected), Ok(secret)) => assert_eq!(secret.expose_secret().as_str(), expected),
        (Err(expected), Err(error)) => assert_eq!(error.valid_up_to(), expected.valid_up_to()),
        (expected, found) => panic!("try_from_utf8 gave {found:?} where the standard library gives {expected:?}"),
    }

    // Zero padding never compares equal, whatever the delta, in both directions.
    for delta in [1usize, 255, 256, 257, 512] {
        let padded =
            SecretString::try_from_borrowed(&format!("{text}{}", "\0".repeat(delta))).expect("a dedicated region");
        assert_ne!(secret, padded, "padded by {delta}");
        assert_ne!(padded, secret, "padded by {delta}");
    }

    // The mutable exposure applies `str` operations and keeps UTF-8.
    let mut upper = secret.clone();
    upper.expose_secret_mut().make_ascii_uppercase();
    assert_eq!(upper.expose_secret().as_str(), text.to_ascii_uppercase());
    assert_eq!(
        format!("{:?}", upper.expose_secret_mut()),
        "SecretStrMut(\"[REDACTED]\")"
    );
    let mut lower = secret.clone();
    lower.expose_secret_mut().make_ascii_lowercase();
    assert_eq!(lower.expose_secret().as_str(), text.to_ascii_lowercase());

    // The plaintext adapters carry every escape; a non-string is refused.
    let codes: Vec<SecretString> = (0..text.len() % 3).map(|_| SecretString::from(text.as_str())).collect();
    let recovery = (!text.is_empty()).then(|| SecretString::from(text.as_str()));
    let list_json = serde_json::to_string(&vec![text.as_str(); text.len() % 3]).expect("serializes");
    let option_json = serde_json::to_string(&recovery.as_ref().map(|_| text.as_str())).expect("serializes");
    assert_eq!(
        json_of(|serializer| serialize(&secret, serializer)),
        serde_json::to_string(&text).expect("serializes")
    );
    assert_eq!(json_of(|serializer| serialize_list(&codes, serializer)), list_json);
    assert_eq!(
        json_of(|serializer| serialize_option(&recovery, serializer)),
        option_json
    );
    let back = plaintext::transient::deserialize(&mut serde_json::Deserializer::from_str(
        &serde_json::to_string(&text).expect("serializes"),
    ))
    .expect("a JSON string");
    assert_eq!(back, secret);
    let back =
        plaintext::transient::deserialize_list(&mut serde_json::Deserializer::from_str(&list_json)).expect("a list");
    assert_eq!(back.len(), codes.len());
    assert!(back.iter().zip(&codes).all(|(decoded, code)| decoded == code));
    let back = plaintext::transient::deserialize_option(&mut serde_json::Deserializer::from_str(&option_json))
        .expect("an option");
    assert_eq!(back, recovery);
    let back = plaintext::transient::deserialize_option(&mut serde_json::Deserializer::from_str("null")).expect("null");
    assert!(back.is_none());
    for rejected in ["1", "true", "[]", "{}", "null"] {
        assert!(
            plaintext::transient::deserialize(&mut serde_json::Deserializer::from_str(rejected)).is_err(),
            "{rejected}"
        );
        assert!(serde_json::from_str::<SecretString>(rejected).is_err(), "{rejected}");
    }

    // The bytes as a JSON document never panic and, when they decode, hold
    // their own string.
    if let Ok(document) = std::str::from_utf8(bytes)
        && let Ok(expected) = serde_json::from_str::<&str>(document)
    {
        let decoded: SecretString = serde_json::from_str(document).expect("a JSON string");
        assert_eq!(decoded.expose_secret().as_str(), expected);
        assert_eq!(format!("{:?}", decoded.expose_secret()), "SecretStr(\"[REDACTED]\")");
        assert_eq!(decoded.expose_secret().to_string(), expected);
    }
});
