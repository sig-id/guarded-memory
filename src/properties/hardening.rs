//! Property tests of the hardening error reports: whatever OS error a
//! required protection fails with, the operator reads which control failed and
//! the kernel's reason, and the error chain carries that error to the caller.

use std::io;

use proptest::prelude::*;

use super::config;
use crate::{MemoryLockError, ProcessHardeningError, ProcessProtection};

/// The errno range with a name on every supported platform.
fn errno() -> impl Strategy<Value = i32> {
    prop_oneof![
        3 => 1i32..=133,
        1 => Just(libc::EPERM),
        1 => Just(libc::ENOMEM),
        1 => Just(libc::EINVAL),
    ]
}

#[test]
fn a_failed_control_is_named_with_the_kernel_s_reason() {
    proptest!(config(), |(raw in errno(), control in any::<bool>())| {
        let source = io::Error::from_raw_os_error(raw);
        let rendered = source.to_string();
        let protection = if control {
            ProcessProtection::CoreDumpLimit
        } else {
            ProcessProtection::Dumpability
        };
        let failed = ProcessHardeningError::new(protection, io::Error::from_raw_os_error(raw));
        let text = failed.to_string();
        match protection {
            ProcessProtection::CoreDumpLimit => {
                prop_assert!(text.starts_with("disabling core dumps (setrlimit RLIMIT_CORE=0) failed: "), "{}", text);
            }
            ProcessProtection::Dumpability => {
                prop_assert!(text.starts_with("clearing process dumpability failed: "), "{}", text);
            }
        }
        prop_assert!(text.ends_with(&rendered), "{} vs {rendered}", text);
        let carried = std::error::Error::source(&failed)
            .and_then(|source| source.downcast_ref::<io::Error>())
            .expect("the OS error is on the chain");
        prop_assert_eq!(carried.raw_os_error(), Some(raw));

        let lock = MemoryLockError::new(io::Error::from_raw_os_error(raw));
        prop_assert_eq!(lock.to_string(), format!("locking all process memory failed: {rendered}"));
        let carried = std::error::Error::source(&lock)
            .and_then(|source| source.downcast_ref::<io::Error>())
            .expect("the OS error is on the chain");
        prop_assert_eq!(carried.raw_os_error(), Some(raw));
    });
}
