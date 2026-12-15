//! Owned source buffers are zeroed before they are freed: when the guarded
//! copy exists, and when guarded memory is refused. A recording global
//! allocator reads the exact watched block in `dealloc`, before the allocator can
//! hand it out again.
#![cfg(not(miri))] // Miri substitutes its own allocator: this hook never runs there
#![allow(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use guarded_memory::{GuardedBytes, SecretString};

#[derive(Clone, Copy)]
struct Watch {
    address: usize,
    size: usize,
    zeroed: Option<bool>,
}

thread_local! {
    // Constant initialization, no destructor, no allocation in the allocator.
    static WATCHING: Cell<Option<Watch>> = const { Cell::new(None) };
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
        let _ = WATCHING.try_with(|cell| {
            let Some(mut watch) = cell.get() else { return };
            if watch.address == ptr.addr() && watch.size == layout.size() && watch.zeroed.is_none() {
                // SAFETY: the tests initialize the entire watched allocation,
                // including spare capacity, and observe only its first free.
                let bytes = unsafe { std::slice::from_raw_parts(ptr, watch.size) };
                watch.zeroed = Some(bytes.iter().all(|&byte| byte == 0));
                cell.set(Some(watch));
            }
        });
        // SAFETY: `System` allocated this block with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Audit = Audit;

/// The source is still live when this watch is installed. Test fixtures
/// initialize every byte of its allocation before passing it to a constructor.
fn watch(address: usize, size: usize, constructor: &str, f: impl FnOnce()) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            WATCHING.with(|cell| cell.set(None));
        }
    }
    let _reset = Reset;
    WATCHING.with(|cell| {
        cell.set(Some(Watch {
            address,
            size,
            zeroed: None,
        }))
    });
    f();
    let zeroed = WATCHING.with(Cell::get).and_then(|watch| watch.zeroed);
    assert_eq!(zeroed, Some(true), "{constructor} must wipe and free its source");
}

fn bytes_of(len: usize) -> Vec<u8> {
    vec![0xa5; len]
}

fn text_of(len: usize) -> String {
    String::from_utf8(vec![b'a'; len]).unwrap()
}

#[test]
fn owned_sources_are_zeroed_before_they_are_freed() {
    for len in [1, 300, 5001] {
        let source = bytes_of(len);
        let (address, size) = (source.as_ptr().addr(), source.capacity());
        watch(address, size, "GuardedBytes::from_vec", || {
            let guarded = GuardedBytes::from_vec(source);
            assert_eq!(guarded.read().len(), len);
        });

        let source = bytes_of(len);
        let (address, size) = (source.as_ptr().addr(), source.capacity());
        watch(address, size, "GuardedBytes::try_from_vec", || {
            assert!(GuardedBytes::try_from_vec(source).is_some())
        });

        let source = text_of(len);
        let (address, size) = (source.as_ptr().addr(), source.capacity());
        watch(address, size, "SecretString::from", || {
            let secret = SecretString::from(source);
            assert_eq!(secret.len(), len);
        });

        let source = text_of(len);
        let (address, size) = (source.as_ptr().addr(), source.capacity());
        watch(address, size, "SecretString::new", || {
            assert_eq!(SecretString::new(source).len(), len)
        });

        let source = text_of(len);
        let (address, size) = (source.as_ptr().addr(), source.capacity());
        watch(address, size, "SecretString::try_from_owned", || {
            assert!(SecretString::try_from_owned(source).is_some())
        });

        let source = text_of(len);
        let (address, size) = (source.as_ptr().addr(), source.capacity());
        watch(address, size, "SecretString::try_from_owned_transient", || {
            assert!(SecretString::try_from_owned_transient(source).is_some());
        });
    }
}

/// A `String` that was truncated keeps its former text in the spare capacity:
/// the wipe must cover the whole allocation, not the text that is left.
#[test]
fn the_spare_capacity_of_a_truncated_string_is_wiped_too() {
    let mut source = text_of(4096);
    source.replace_range(..7, "discard");
    source.truncate(7);
    let (address, size) = (source.as_ptr().addr(), source.capacity());
    assert_eq!(size, 4096, "the fixture keeps its former text in spare capacity");
    watch(address, size, "SecretString::try_from_owned", || {
        let secret = SecretString::try_from_owned(source).unwrap();
        assert_eq!(secret.expose_secret().as_str(), "discard");
    });
}

/// When guarded memory is refused the fallible constructors still wipe the
/// buffer they took over. The limit is process-wide, so a fresh process.
#[cfg(unix)]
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
    watch(address, size, "GuardedBytes::try_from_vec", || {
        assert!(GuardedBytes::try_from_vec(source).is_none())
    });

    let source = text_of(300);
    let (address, size) = (source.as_ptr().addr(), source.capacity());
    watch(address, size, "SecretString::try_from_owned", || {
        assert!(SecretString::try_from_owned(source).is_none())
    });

    let source = text_of(300);
    let (address, size) = (source.as_ptr().addr(), source.capacity());
    watch(address, size, "SecretString::try_from_owned_transient", || {
        assert!(SecretString::try_from_owned_transient(source).is_none());
    });
}
