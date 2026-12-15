#![allow(clippy::unwrap_used)]

use std::io::{self, Read};

use guarded_memory::GuardedBytes;

#[test]
fn eof_at_initial_and_later_boundaries_keeps_the_current_region() {
    let input = [0x5a; 16_384];
    for capacity in [4096, 8192, 16_384] {
        let (contents, len) = GuardedBytes::read_from(&input[..capacity], 4096).unwrap();
        assert_eq!(len, capacity);
        assert_eq!(contents.len(), capacity + 1);
        contents.with_bytes(|bytes| {
            assert_eq!(&bytes[..len], &input[..capacity]);
            assert_eq!(bytes[len], 0);
        });
    }
}

#[test]
fn short_reads_retry_at_the_boundary_and_preserve_the_guarded_lookahead() {
    struct ShortReader {
        input: &'static [u8],
        interrupted: bool,
        #[cfg(not(miri))]
        first_region_end: usize,
    }

    impl Read for ShortReader {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            #[cfg(not(miri))]
            {
                if self.input == b"abcde" {
                    self.first_region_end = output.as_ptr().addr() + 4;
                } else if self.input == b"e" {
                    assert_eq!(output.as_ptr().addr(), self.first_region_end);
                }
            }
            if self.input == b"e" {
                assert_eq!(output.len(), 1);
                if !std::mem::replace(&mut self.interrupted, true) {
                    return Err(io::ErrorKind::Interrupted.into());
                }
            }
            let chunk_len = output.len().min(2);
            self.input.read(&mut output[..chunk_len])
        }
    }

    let reader = ShortReader {
        input: b"abcde",
        interrupted: false,
        #[cfg(not(miri))]
        first_region_end: 0,
    };
    let (contents, len) = GuardedBytes::read_from(reader, 4).unwrap();
    assert_eq!(len, 5);
    assert_eq!(contents.len(), 9);
    contents.with_bytes(|bytes| {
        assert_eq!(&bytes[..len], b"abcde");
        assert_eq!(&bytes[len..], &[0; 4]);
    });
}

/// The limit bounds the very first region, even when the caller asks for a
/// larger initial capacity.
#[test]
fn a_limit_below_the_initial_capacity_bounds_the_first_region() {
    let (contents, len) = GuardedBytes::read_from_limited("0123456789".as_bytes(), 4096, 10).unwrap();
    assert_eq!(len, 10);
    assert_eq!(
        contents.len(),
        11,
        "the region never exceeds the limit plus the EOF sentinel"
    );
    contents.with_bytes(|bytes| assert_eq!(&bytes[..len], b"0123456789"));
}

#[test]
fn empty_input_with_zero_initial_capacity_returns_an_empty_prefix() {
    let (contents, len) = GuardedBytes::read_from(io::empty(), 0).unwrap();
    assert_eq!(len, 0);
    contents.with_bytes(|bytes| assert!(bytes.iter().all(|&byte| byte == 0)));
}

#[test]
fn read_and_allocation_errors_propagate() {
    struct FailingReader;

    impl Read for FailingReader {
        fn read(&mut self, _output: &mut [u8]) -> io::Result<usize> {
            Err(io::ErrorKind::PermissionDenied.into())
        }
    }

    let reader = b"abcd".as_slice().chain(FailingReader);
    assert!(
        matches!(GuardedBytes::read_from(reader, 4), Err(error) if error.kind() == io::ErrorKind::PermissionDenied)
    );
    // Also after the region has grown once: the error is the reader's, not a
    // limit or allocation failure.
    let input = [0x5a; 5000];
    let reader = input[..].chain(FailingReader);
    assert!(
        matches!(GuardedBytes::read_from(reader, 4096), Err(error) if error.kind() == io::ErrorKind::PermissionDenied)
    );
    assert!(
        matches!(GuardedBytes::read_from(io::empty(), usize::MAX), Err(error) if error.kind() == io::ErrorKind::Other)
    );
}

#[test]
fn limited_read_accepts_exactly_the_limit_and_refuses_one_byte_more() {
    let input = [0x5a; 5000];
    let (contents, len) = GuardedBytes::read_from_limited(&input[..4096], 256, 4096).unwrap();
    assert_eq!(len, 4096);
    assert_eq!(
        contents.len(),
        4097,
        "the region never exceeds the limit plus the EOF sentinel"
    );
    contents.with_bytes(|bytes| assert_eq!(&bytes[..len], &input[..4096]));
    assert!(matches!(
        GuardedBytes::read_from_limited(&input[..], 256, 4096),
        Err(error) if error.kind() == io::ErrorKind::InvalidData
    ));
    let (contents, len) = GuardedBytes::read_from_limited(io::empty(), 0, 0).unwrap();
    assert_eq!(len, 0);
    assert_eq!(contents.len(), 1);
}

/// The limit bounds the allocation: a counting reader proves the call stops
/// at the first byte past the limit instead of draining the stream.
#[test]
fn limited_read_stops_reading_past_the_limit() {
    struct CountingReader {
        remaining: usize,
        served: usize,
    }

    impl Read for CountingReader {
        fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
            let len = output.len().min(self.remaining);
            self.remaining -= len;
            self.served += len;
            output[..len].fill(0x5a);
            Ok(len)
        }
    }

    let mut reader = CountingReader {
        remaining: 64 * 1024 * 1024,
        served: 0,
    };
    let error = GuardedBytes::read_from_limited(&mut reader, 1026, 1026)
        .err()
        .expect("oversized input refused");
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert_eq!(
        reader.served, 1027,
        "one region at the cap plus the sentinel byte, then no more"
    );
}
