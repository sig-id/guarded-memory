#![allow(clippy::unwrap_used)]

//! Fixed workloads with synthetic values. All operations include guard teardown.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use guarded_memory::{ConstantTimeEq, Guarded, GuardedBytes, GuardedKey};

fn allocation(c: &mut Criterion) {
    let mut group = c.benchmark_group("allocate_and_drop");
    for len in [32, 2032, 2033, 4096] {
        group.bench_with_input(BenchmarkId::new("dedicated", len), &len, |b, &n| {
            b.iter(|| drop(black_box(GuardedBytes::try_zeroed(n).unwrap())));
        });
        group.bench_with_input(BenchmarkId::new("transient", len), &len, |b, &n| {
            let _warm = GuardedBytes::try_zeroed_transient(n).unwrap();
            b.iter(|| drop(black_box(GuardedBytes::try_zeroed_transient(n).unwrap())));
        });
    }
    group.finish();
}

fn access(c: &mut Criterion) {
    let mut group = c.benchmark_group("read_32");
    for (mode, key) in [
        ("dedicated", GuardedKey::<32>::zeroed()),
        ("resident", GuardedKey::zeroed().into_resident()),
        ("transient", GuardedKey::try_zeroed_transient().unwrap()),
    ] {
        group.bench_function(mode, |b| b.iter(|| key.with_key_bytes(|k| black_box(k)[0])));
    }
    let pair = Guarded::<[[u8; 16]; 2]>::zeroed();
    group.bench_function("typed", |b| b.iter(|| pair.with(|k| black_box(k)[0][0])));
    group.finish();
}

fn compare(c: &mut Criterion) {
    let mut group = c.benchmark_group("resident_compare_32");
    let a = GuardedKey::<32>::zeroed().into_resident();
    for (label, position) in [("equal", None), ("first", Some(0)), ("last", Some(31))] {
        let mut other = GuardedKey::zeroed();
        if let Some(i) = position {
            other.with_key_bytes_mut(|key| key[i] = 1);
        }
        let other = other.into_resident();
        group.bench_function(label, |b| b.iter(|| black_box(a.ct_eq(&other))));
    }
    group.finish();
}

criterion_group!(benches, allocation, access, compare);
criterion_main!(benches);
