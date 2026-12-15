//! The contract of the bounded guarded readers ([`GuardedBytes::read_from`],
//! [`GuardedBytes::read_from_limited`]), stated once for the property tests and
//! the `memguard_guarded_read` fuzz harness: a reader scripted by a
//! `Scenario`, and the `Outcome` every scenario must produce.
//!
//! The reader fills a region of `capacity + 1` bytes. The capacity starts at
//! the requested initial capacity (at least one byte, at most the limit) and
//! doubles, never past the limit, each time a read has filled the region
//! through its sentinel byte. A value of `len` bytes therefore ends in the
//! first capacity of that sequence which holds `len`; EOF at an exact capacity
//! does not grow the region, and an input longer than the limit is refused,
//! with `InvalidData`, once its `limit + 1`-th byte has been read. An
//! `Interrupted` error is retried without losing a byte, any other error ends
//! the read, and every call is offered the room left in the region: never an
//! empty buffer, never more than the region holds past the bytes read so far.

use std::io::{self, Read};

use crate::GuardedBytes;

/// What a scripted reader does on each call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scenario {
    /// The bytes the reader supplies, in order.
    pub input: Vec<u8>,
    /// At most this many bytes per call; the sizes cycle with the calls, and
    /// each call supplies at least one byte. Never empty.
    pub chunks: Vec<usize>,
    /// Whether each call is interrupted: `interrupts[call % len]`. Never empty,
    /// and never `true` throughout: a reader that is interrupted on every
    /// call is retried forever.
    pub interrupts: Vec<bool>,
    /// Once this many bytes have been served, every call fails with this kind.
    /// Never `Interrupted`.
    pub fail_after: Option<(usize, io::ErrorKind)>,
}

impl Scenario {
    /// A reader that supplies every byte in one call and never fails.
    pub fn plain(input: &[u8]) -> Self {
        Self {
            input: input.to_vec(),
            chunks: vec![input.len().max(1)],
            interrupts: vec![false],
            fail_after: None,
        }
    }

    fn interrupted(&self, call: usize) -> bool {
        self.interrupts[call % self.interrupts.len()]
    }

    fn chunk(&self, call: usize) -> usize {
        self.chunks[call % self.chunks.len()].max(1)
    }
}

/// How a read ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    /// The bytes in the value; for a refusal, those read before it.
    pub len: usize,
    /// The capacity of the region when the read ended.
    pub capacity: usize,
    /// The bytes the reader served.
    pub served: usize,
    /// The largest buffer any call was offered.
    pub largest_buffer: usize,
    /// `None` when the read returned its value; the error kind of a refusal
    /// otherwise.
    pub refusal: Option<io::ErrorKind>,
}

impl Outcome {
    fn refused(kind: io::ErrorKind, len: usize, capacity: usize, largest_buffer: usize) -> Self {
        Self {
            len,
            capacity,
            served: len,
            largest_buffer,
            refusal: Some(kind),
        }
    }
}

/// The outcome a scenario must produce: the rule above, followed call by call.
pub fn expected(scenario: &Scenario, initial_capacity: usize, limit: Option<usize>) -> Outcome {
    let cap = limit.unwrap_or(usize::MAX);
    let mut capacity = initial_capacity.max(1).min(cap);
    let mut served = 0;
    let mut call = 0;
    let mut largest_buffer = 0;
    loop {
        // Every call, serving or not, is offered the room left in the region.
        largest_buffer = largest_buffer.max(capacity + 1 - served);
        if let Some((_, kind)) = scenario.fail_after.filter(|(after, _)| served >= *after) {
            return Outcome::refused(kind, served, capacity, largest_buffer);
        }
        if served == scenario.input.len() {
            // The next call yields EOF.
            return Outcome {
                len: served,
                capacity,
                served,
                largest_buffer,
                refusal: None,
            };
        }
        if scenario.interrupted(call) {
            call += 1;
            continue;
        }
        // A call fills at most the room left in the region, and never more
        // than the input has left.
        served += scenario
            .chunk(call)
            .min(capacity + 1 - served)
            .min(scenario.input.len() - served);
        call += 1;
        if served == capacity + 1 {
            if served > cap {
                return Outcome::refused(io::ErrorKind::InvalidData, served, capacity, largest_buffer);
            }
            capacity = capacity.saturating_mul(2).min(cap);
        }
    }
}

/// A reader that follows a `Scenario` and records what it was offered.
#[derive(Debug)]
pub struct ScriptedReader<'s> {
    scenario: &'s Scenario,
    call: usize,
    served: usize,
    /// The largest buffer any call was offered.
    pub largest_buffer: usize,
}

impl<'s> ScriptedReader<'s> {
    pub fn new(scenario: &'s Scenario) -> Self {
        Self {
            scenario,
            call: 0,
            served: 0,
            largest_buffer: 0,
        }
    }

    /// Bytes supplied so far.
    pub fn served(&self) -> usize {
        self.served
    }
}

impl Read for ScriptedReader<'_> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        assert!(!output.is_empty(), "the reader was offered an empty buffer");
        self.largest_buffer = self.largest_buffer.max(output.len());
        let (after, kind) = self.scenario.fail_after.unwrap_or((usize::MAX, io::ErrorKind::Other));
        if self.served >= after {
            return Err(kind.into());
        }
        if self.scenario.interrupted(self.call) {
            self.call += 1;
            return Err(io::ErrorKind::Interrupted.into());
        }
        let n = self
            .scenario
            .chunk(self.call)
            .min(output.len())
            .min(self.scenario.input.len() - self.served);
        output[..n].copy_from_slice(&self.scenario.input[self.served..self.served + n]);
        self.served += n;
        self.call += 1;
        Ok(n)
    }
}

/// Run `scenario` through `read_from`, and through `read_from_limited` under
/// `limit` when there is one, and require the expected outcome: the exact
/// prefix, the final capacity of the doubling rule, a zero sentinel past the
/// prefix, every byte the reader served accounted for, and no buffer other
/// than the room left in the region. Returns the first violation.
pub fn check(scenario: &Scenario, initial_capacity: usize, limit: Option<usize>) -> Result<(), String> {
    for limited in [false, true] {
        if limited && limit.is_none() {
            continue;
        }
        // The unlimited reader follows the same rule without a limit.
        let under = if limited { limit } else { None };
        let expected = expected(scenario, initial_capacity, under);
        let mut reader = ScriptedReader::new(scenario);
        let result = if limited {
            GuardedBytes::read_from_limited(&mut reader, initial_capacity, limit.unwrap_or(0))
        } else {
            GuardedBytes::read_from(&mut reader, initial_capacity)
        };
        let accounted = (reader.largest_buffer == expected.largest_buffer)
            .then_some(())
            .ok_or_else(|| {
                format!(
                    "the largest buffer offered was {}, the rule's rooms give {}",
                    reader.largest_buffer, expected.largest_buffer
                )
            })
            .and_then(|()| {
                (reader.served() == expected.served).then_some(()).ok_or_else(|| {
                    format!(
                        "the reader served {} bytes, the rule consumes {}",
                        reader.served(),
                        expected.served
                    )
                })
            });
        let verdict = match (result, expected.refusal) {
            (Ok((mut value, len)), None) => {
                let Outcome {
                    len: wanted, capacity, ..
                } = expected;
                accounted.and_then(|()| {
                    if len != wanted || value.len() != wanted {
                        return Err(format!(
                            "reported {len} and exposed {} of {wanted} input bytes",
                            value.len()
                        ));
                    }
                    if value.allocation_len() != capacity + 1 {
                        return Err(format!(
                            "the allocation holds {} bytes, expected {}",
                            value.allocation_len(),
                            capacity + 1
                        ));
                    }
                    if !value.with_bytes(|bytes| bytes == &scenario.input[..len]) {
                        return Err("the exposed bytes differ from the input".to_owned());
                    }
                    // Only the test oracle can inspect the private tail.
                    value.len = value.allocation_len();
                    value.with_bytes(|bytes| {
                        if !bytes[len..].iter().all(|&byte| byte == 0) {
                            return Err("the sentinel bytes past the prefix are not zero".to_owned());
                        }
                        Ok(())
                    })
                })
            }
            (Err(error), Some(kind)) => {
                if error.kind() != kind {
                    return Err(format!("refused with {error:?}, the rule gives {kind:?}"));
                }
                if kind == io::ErrorKind::InvalidData && error.to_string() != "input exceeds the guarded read limit" {
                    return Err(format!("the limit's refusal reads {error:?}"));
                }
                accounted
            }
            (Ok((_, len)), Some(kind)) => Err(format!("accepted {len} bytes the rule refuses with {kind:?}")),
            (Err(error), None) => Err(format!("refused {} readable bytes: {error}", expected.len)),
        };
        verdict?;
    }
    Ok(())
}
