//! Property tests of [`SecretString`]: every constructor yields exactly the
//! source text for any valid UTF-8 (multi-byte characters, control characters
//! and NUL included) and redacts its `Debug`; equality is text equality in both
//! directions and across placements whatever the two lengths; the mutable
//! exposure applies `str` operations and keeps the bytes valid UTF-8;
//! `try_from_utf8` accepts exactly the valid byte strings; concatenation
//! splices its parts in order; and the plaintext serde adapters carry every
//! escape and refuse each non-string input.

use std::iter::once;

use proptest::prelude::*;
use serde::Deserialize;
use serde::de::value::StrDeserializer;

use super::config;
#[cfg(all(target_os = "linux", not(miri)))]
use crate::Storage;
use crate::pool::{LARGEST_CLASS, MAX_SLAB_LEN};
use crate::{GuardedBytes, SecretString, plaintext};

/// Text of any Unicode: control characters, NUL, combining marks, the astral
/// plane.
fn unicode() -> impl Strategy<Value = String> {
    prop::collection::vec(prop::char::any(), 0..24).prop_map(|chars| chars.into_iter().collect())
}

fn text() -> impl Strategy<Value = String> {
    prop_oneof![
        1 => "[a-z]{0,24}",
        1 => "[\\x00-\\x7f]{0,32}",
        2 => unicode(),
    ]
}

/// The byte strings a caller may hand to `try_from_utf8`: arbitrary bytes, and
/// valid text cut at any byte, which lands inside a multi-byte character or
/// not.
fn byte_strings() -> impl Strategy<Value = Vec<u8>> {
    prop_oneof![
        2 => prop::collection::vec(any::<u8>(), 0..=12),
        2 => (unicode(), any::<usize>()).prop_map(|(text, cut)| text.as_bytes()[..cut % (text.len() + 1)].to_vec()),
    ]
}

/// A character boundary of `text`, the `draw`-th one, for a two-part split.
fn split_at(text: &str, draw: u8) -> usize {
    let boundaries = text.chars().count() + 1;
    text.char_indices()
        .nth(usize::from(draw) % boundaries)
        .map_or(text.len(), |(at, _)| at)
}

#[test]
fn every_constructor_yields_exactly_the_source_text() {
    proptest!(config(), |(text in text(), draw in any::<u8>())| {
        let (head, tail) = text.split_at(split_at(&text, draw));
        let json = serde_json::to_string(&text).expect("any text is JSON");
        let made: Vec<(&str, SecretString)> = [
            ("From<&str>", SecretString::from(text.as_str())),
            ("From<String>", SecretString::from(text.clone())),
            ("new(String)", SecretString::new(text.clone())),
            ("new(&str)", SecretString::new(text.as_str())),
            ("FromStr", text.parse::<SecretString>().expect("infallible")),
            (
                "try_from_borrowed",
                SecretString::try_from_borrowed(&text).expect("a dedicated region"),
            ),
            (
                "try_from_borrowed_transient",
                SecretString::try_from_borrowed_transient(&text).expect("a transient region"),
            ),
            (
                "try_from_owned",
                SecretString::try_from_owned(text.clone()).expect("a dedicated region"),
            ),
            (
                "try_from_owned_transient",
                SecretString::try_from_owned_transient(text.clone()).expect("a transient region"),
            ),
            ("try_concat", SecretString::try_concat(&[head, tail]).expect("a dedicated region")),
            (
                "try_concat_transient",
                SecretString::try_concat_transient(&[head, tail]).expect("a transient region"),
            ),
            (
                "try_from_utf8",
                SecretString::try_from_utf8(GuardedBytes::from_slice(text.as_bytes())).expect("valid UTF-8"),
            ),
            ("Deserialize", serde_json::from_str::<SecretString>(&json).expect("a JSON string")),
            (
                "plaintext::transient::deserialize",
                plaintext::transient::deserialize(StrDeserializer::<serde::de::value::Error>::new(&text))
                    .expect("a transient region"),
            ),
        ]
        .into_iter()
        .collect();
        for (name, secret) in &made {
            let shown = secret.expose_secret();
            prop_assert_eq!(shown.as_str(), text.as_str(), "{}", name);
            prop_assert_eq!(shown.as_bytes(), text.as_bytes());
            prop_assert_eq!(shown.to_string(), text.as_str(), "Display {}", name);
            prop_assert_eq!(shown.chars().count(), text.chars().count(), "Deref to str {}", name);
            let borrowed: &str = shown.as_ref();
            prop_assert_eq!(borrowed, text.as_str(), "AsRef<str> {}", name);
            prop_assert_eq!(
                format!("{shown:?}"),
                "SecretStr(\"[REDACTED]\")",
                "the view redacts ({})",
                name
            );
            drop(shown);
            prop_assert_eq!(secret.len(), text.len(), "{}", name);
            prop_assert_eq!(secret.is_empty(), text.is_empty(), "{}", name);
            prop_assert_eq!(
                format!("{secret:?}"),
                "SecretString(\"[REDACTED]\")",
                "the owner redacts ({})",
                name
            );
        }
    });
}

#[test]
fn equality_is_text_equality_in_both_directions_and_across_placements() {
    // The zero-padded operand reaches into the largest size class.
    let _serial = LARGEST_CLASS.lock().expect("the largest class's lock");
    proptest!(config(), |(left in text(), right in text(), pad in 0u8..=4)| {
        let a = SecretString::from(left.as_str());
        let same = left == right;
        for b in [
            SecretString::from(right.as_str()),
            SecretString::try_from_borrowed_transient(&right).expect("a transient region"),
            SecretString::from(right.as_str()).into_resident(),
            right.parse::<SecretString>().expect("infallible"),
        ] {
            prop_assert_eq!(a == b, same, "{:?} vs {:?}", left.as_str(), right.as_str());
            prop_assert_eq!(b == a, same, "{:?} vs {:?}", right.as_str(), left.as_str());
            prop_assert_eq!(a != b, !same);
        }

        // A clone, of either placement, is equal and independent of the original.
        let clone = a.clone();
        let transient = a.try_clone_transient().expect("a transient region");
        prop_assert!(clone == a);
        prop_assert!(transient == a);
        let mut changed = a.clone();
        changed.expose_secret_mut().make_ascii_uppercase();
        prop_assert!(clone == a, "the clone does not share the original's region");
        prop_assert!(transient == a);

        // A zero-padded operand differs by any length delta, in both directions.
        let padded = SecretString::try_from_borrowed(&format!("{left}{}", "\0".repeat(usize::from(pad) * 256)))
            .expect("a dedicated region");
        if pad == 0 {
            prop_assert!(a == padded);
        } else {
            prop_assert!(a != padded, "{:?} padded by {}", left.as_str(), usize::from(pad) * 256);
            prop_assert!(padded != a);
        }
    });
}

#[test]
fn the_mutable_exposure_applies_str_operations_and_keeps_utf8() {
    proptest!(config(), |(text in text(), operation in 0u8..=3)| {
        let mut secret = SecretString::from(text.as_str());
        // The view's `DerefMut` to `str` serves the `str` methods, including a
        // split at a character boundary followed by a change to each part.
        let expected = match operation {
            0 => {
                secret.expose_secret_mut().make_ascii_uppercase();
                text.to_ascii_uppercase()
            }
            1 => {
                secret.expose_secret_mut().make_ascii_lowercase();
                text.to_ascii_lowercase()
            }
            _ => {
                let at = split_at(&text, operation);
                let mut exposed = secret.expose_secret_mut();
                let (head, tail) = exposed.split_at_mut(at);
                tail.make_ascii_uppercase();
                head.make_ascii_lowercase();
                let expected = text.split_at(at);
                format!("{}{}", expected.0.to_ascii_lowercase(), expected.1.to_ascii_uppercase())
            }
        };
        let shown = secret.expose_secret();
        prop_assert_eq!(shown.as_str(), expected.as_str());
        prop_assert_eq!(shown.as_bytes(), expected.as_bytes());
        drop(shown);
        prop_assert_eq!(secret.len(), expected.len());
        let mut exposed = secret.expose_secret_mut();
        prop_assert_eq!(format!("{exposed:?}"), "SecretStrMut(\"[REDACTED]\")");
        prop_assert_eq!(exposed.as_mut_str(), expected.as_str());
    });
}

#[test]
fn try_from_utf8_accepts_exactly_the_valid_byte_strings() {
    proptest!(config(), |(bytes in byte_strings())| {
        let expected = std::str::from_utf8(&bytes);
        match SecretString::try_from_utf8(GuardedBytes::from_slice(&bytes)) {
            Ok(secret) => {
                let shown = secret.expose_secret();
                prop_assert_eq!(shown.as_str(), expected.expect("valid"));
            }
            Err(error) => prop_assert_eq!(error.valid_up_to(), expected.expect_err("invalid").valid_up_to()),
        }
    });
}

#[test]
fn concatenation_splices_the_parts_in_order() {
    proptest!(config(), |(parts in prop::collection::vec(text(), 0..=6))| {
        let expected: String = parts.concat();
        let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
        for joined in [
            SecretString::try_concat(&parts).expect("a dedicated region"),
            SecretString::try_concat_transient(&parts).expect("a transient region"),
        ] {
            let shown = joined.expose_secret();
            prop_assert_eq!(shown.as_str(), expected.as_str());
            drop(shown);
            prop_assert_eq!(joined.len(), expected.len());
        }
    });
}

#[derive(Debug, Deserialize, serde::Serialize)]
struct Request {
    #[serde(with = "plaintext::transient")]
    password: SecretString,
    #[serde(
        serialize_with = "plaintext::serialize_option",
        deserialize_with = "plaintext::transient::deserialize_option"
    )]
    recovery: Option<SecretString>,
    #[serde(
        serialize_with = "plaintext::serialize_list",
        deserialize_with = "plaintext::transient::deserialize_list"
    )]
    codes: Vec<SecretString>,
}

#[test]
fn the_plaintext_adapters_carry_every_credential_and_refuse_non_strings() {
    proptest!(
        config(),
        |(password in text(), recovery in prop::option::of(text()), codes in prop::collection::vec(text(), 0..=3))| {
            let request = Request {
                password: SecretString::from(password.as_str()),
                recovery: recovery.as_ref().map(|text| SecretString::from(text.as_str())),
                codes: codes.iter().map(|text| SecretString::from(text.as_str())).collect(),
            };
            // The wire form is the plain JSON of the same fields, escapes included.
            let wire = serde_json::to_string(&request).expect("serializes");
            let plain = serde_json::to_string(&Plain {
                password: password.as_str(),
                recovery: recovery.as_deref(),
                codes: codes.iter().map(String::as_str).collect(),
            })
            .expect("serializes");
            prop_assert_eq!(wire.as_str(), plain.as_str());

            // And it comes back as the same credentials.
            let back: Request = serde_json::from_str(&wire).expect("the wire form parses");
            let shown = back.password.expose_secret();
            prop_assert_eq!(shown.as_str(), password.as_str());
            drop(shown);
            let recovered: Option<String> = back.recovery.as_ref().map(|secret| {
                let shown = secret.expose_secret();
                shown.to_string()
            });
            prop_assert_eq!(recovered.as_deref(), recovery.as_deref());
            let decoded: Vec<String> = back
                .codes
                .iter()
                .map(|secret| {
                    let shown = secret.expose_secret();
                    shown.to_string()
                })
                .collect();
            prop_assert!(decoded == codes, "{decoded:?} vs {codes:?}");
            for secret in once(&back.password).chain(back.recovery.iter()).chain(&back.codes) {
                prop_assert!(secret.len() <= MAX_SLAB_LEN, "the generated credentials fit a slab slot");
                #[cfg(all(target_os = "linux", not(miri)))]
                prop_assert!(matches!(secret.bytes.region, Storage::Pooled(_)), "a decoded credential is pooled");
            }

            // A non-string input is refused for each adapter before any guarded
            // copy is made (`null` is the absent optional, and `[]` an empty
            // list, so each is left out of the position where it is valid).
            for rejected in ["1", "true", "[]", "{}", "null"] {
                let error = serde_json::from_str::<SecretString>(rejected).expect_err("not a string");
                prop_assert_eq!(error.classify(), serde_json::error::Category::Data, "{}", rejected);
                prop_assert!(error.to_string().contains("a UTF-8 secret string"), "{}", error);
            }
            for document in [
                r#"{"password":1,"recovery":null,"codes":[]}"#,
                r#"{"password":true,"recovery":null,"codes":[]}"#,
                r#"{"password":[],"recovery":null,"codes":[]}"#,
                r#"{"password":{},"recovery":null,"codes":[]}"#,
                r#"{"password":null,"recovery":null,"codes":[]}"#,
                r#"{"password":"pw","recovery":1,"codes":[]}"#,
                r#"{"password":"pw","recovery":true,"codes":[]}"#,
                r#"{"password":"pw","recovery":[],"codes":[]}"#,
                r#"{"password":"pw","recovery":{},"codes":[]}"#,
                r#"{"password":"pw","recovery":null,"codes":1}"#,
                r#"{"password":"pw","recovery":null,"codes":true}"#,
                r#"{"password":"pw","recovery":null,"codes":{}}"#,
                r#"{"password":"pw","recovery":null,"codes":null}"#,
            ] {
                let error = serde_json::from_str::<Request>(document).expect_err("not a string");
                prop_assert_eq!(error.classify(), serde_json::error::Category::Data, "{}", document);
            }
            // `null` is the one spelling of an absent optional credential.
            let absent: Request = serde_json::from_str(r#"{"password":"pw","recovery":null,"codes":[]}"#).expect("parses");
            prop_assert!(absent.recovery.is_none());
        }
    );
}

/// The same fields as plain text, for the wire oracle.
struct Plain<'a> {
    password: &'a str,
    recovery: Option<&'a str>,
    codes: Vec<&'a str>,
}

impl serde::Serialize for Plain<'_> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut state = serializer.serialize_struct("Request", 3)?;
        state.serialize_field("password", &self.password)?;
        state.serialize_field("recovery", &self.recovery)?;
        state.serialize_field("codes", &self.codes)?;
        state.end()
    }
}
