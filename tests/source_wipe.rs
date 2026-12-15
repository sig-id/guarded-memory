//! Owned source buffers are zeroed before they are freed: when the guarded
//! copy exists, and when guarded memory is refused. A recording global
//! allocator reads every watched block in `dealloc`, before the allocator can
//! hand it out again.
#![cfg(not(miri))] // Miri substitutes its own allocator: this hook never runs there
#![allow(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Mutex;

use guarded_memory::{GuardedBytes, SecretString};

/// `(address, size, every byte zero)` of each block freed on a watching thread.
static FREED: Mutex<Vec<(usize, usize, bool)>> = Mutex::new(Vec::new());

thread_local! {
    /// Size of the block this thread is watching for.
    static WATCHING: Cell<Option<usize>> = const { Cell::new(None) };
}

struct Audit;

// SAFETY: every call is forwarded to `System` unchanged; the hook only reads a
// block that is still allocated when `dealloc` is entered.
unsafe impl GlobalAlloc for Audit {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as `GlobalAlloc::alloc` documents.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if WATCHING.with(Cell::get) == Some(layout.size()) {
            // SAFETY: the block is still allocated when `dealloc` is entered.
            let bytes = unsafe { std::slice::from_raw_parts(ptr, layout.size()) };
            FREED
                .lock()
                .unwrap()
                .push((ptr.addr(), layout.size(), bytes.iter().all(|&byte| byte == 0)));
        }
        // SAFETY: `System` allocated this block with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Audit = Audit;

/// Run `f` with every deallocation of a `size`-byte block on this thread recorded.
fn watch<R>(size: usize, f: impl FnOnce() -> R) -> R {
    FREED.lock().unwrap().clear();
    WATCHING.with(|watching| watching.set(Some(size)));
    let result = f();
    WATCHING.with(|watching| watching.set(None));
    result
}

/// Require the block at `address` to have been freed while watched, all zero.
fn assert_wiped(address: usize, constructor: &str) {
    let freed = FREED.lock().unwrap();
    let Some((_, _, zeroed)) = freed.iter().find(|(freed, _, _)| *freed == address) else {
        panic!("{constructor}: the source block at {address:#x} was not freed while watched; freed: {freed:?}");
    };
    assert!(
        zeroed,
        "{constructor}: the source block still held bytes when it was freed"
    );
}

fn bytes_of(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i % 251) as u8 + 1).collect()
}

fn text_of(len: usize) -> String {
    (0..len).map(|i| char::from(b'a' + (i % 26) as u8)).collect()
}

#[test]
fn owned_sources_are_zeroed_before_they_are_freed() {
    for len in [1, 300, 5001] {
        let source = bytes_of(len);
        let (address, size) = (source.as_ptr().addr(), source.capacity());
        watch(size, || {
            let guarded = GuardedBytes::from_vec(source);
            assert_eq!(guarded.read().len(), len);
        });
        assert_wiped(address, "GuardedBytes::from_vec");

        let source = bytes_of(len);
        let (address, size) = (source.as_ptr().addr(), source.capacity());
        watch(size, || assert!(GuardedBytes::try_from_vec(source).is_some()));
        assert_wiped(address, "GuardedBytes::try_from_vec");

        let source = text_of(len);
        let (address, size) = (source.as_ptr().addr(), source.capacity());
        watch(size, || {
            let secret = SecretString::from(source);
            assert_eq!(secret.len(), len);
        });
        assert_wiped(address, "SecretString::from");

        let source = text_of(len);
        let (address, size) = (source.as_ptr().addr(), source.capacity());
        watch(size, || assert_eq!(SecretString::new(source).len(), len));
        assert_wiped(address, "SecretString::new");

        let source = text_of(len);
        let (address, size) = (source.as_ptr().addr(), source.capacity());
        watch(size, || assert!(SecretString::try_from_owned(source).is_some()));
        assert_wiped(address, "SecretString::try_from_owned");

        let source = text_of(len);
        let (address, size) = (source.as_ptr().addr(), source.capacity());
        watch(size, || {
            assert!(SecretString::try_from_owned_transient(source).is_some());
        });
        assert_wiped(address, "SecretString::try_from_owned_transient");
    }
}

/// A `String` that was truncated keeps its former text in the spare capacity:
/// the wipe must cover the whole allocation, not the text that is left.
#[test]
fn the_spare_capacity_of_a_truncated_string_is_wiped_too() {
    let mut source = String::with_capacity(4096);
    source.push_str(&"discard-me-".repeat(300));
    source.truncate(7);
    let (address, size) = (source.as_ptr().addr(), source.capacity());
    assert_eq!(size, 4096, "the fixture keeps its former text in spare capacity");
    watch(size, || {
        let secret = SecretString::try_from_owned(source).unwrap();
        assert_eq!(secret.expose_secret().as_str(), "discard");
    });
    assert_wiped(address, "SecretString::try_from_owned");
}

/// When guarded memory is refused the fallible constructors still wipe the
/// buffer they took over. The limit is process-wide, so a fresh process.
#[test]
fn a_refused_guarded_allocation_still_wipes_the_source() {
    const CHILD: &str = "GUARDED_MEMORY_VERIFY_WIPE_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "a_refused_guarded_allocation_still_wipes_the_source",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        return;
    }
    let limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: lower only this isolated child's locked-memory limit.
    unsafe {
        assert_eq!(libc::setrlimit(libc::RLIMIT_MEMLOCK, &raw const limit), 0);
    }

    let source = bytes_of(300);
    let (address, size) = (source.as_ptr().addr(), source.capacity());
    watch(size, || assert!(GuardedBytes::try_from_vec(source).is_none()));
    assert_wiped(address, "GuardedBytes::try_from_vec");

    let source = text_of(300);
    let (address, size) = (source.as_ptr().addr(), source.capacity());
    watch(size, || assert!(SecretString::try_from_owned(source).is_none()));
    assert_wiped(address, "SecretString::try_from_owned");

    let source = text_of(300);
    let (address, size) = (source.as_ptr().addr(), source.capacity());
    watch(size, || {
        assert!(SecretString::try_from_owned_transient(source).is_none());
    });
    assert_wiped(address, "SecretString::try_from_owned_transient");
}
