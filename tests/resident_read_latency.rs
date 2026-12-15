#![cfg(not(miri))]

use std::hint::black_box;
use std::sync::Barrier;
use std::thread;
use std::time::Instant;

use guarded_memory::GuardedKey;

#[test]
#[ignore = "manual resident read latency measurement"]
fn resident_read_latency() {
    const READS: u32 = 50_000;
    let key = GuardedKey::<32>::zeroed().into_resident();
    for readers in [1, 4, 16] {
        let barrier = Barrier::new(readers);
        let mut trials = [0.; 3];
        for trial in &mut trials {
            *trial = thread::scope(|scope| {
                let workers: Vec<_> = (0..readers)
                    .map(|_| {
                        scope.spawn(|| {
                            barrier.wait();
                            let start = Instant::now();
                            for _ in 0..READS {
                                black_box(key.read().as_bytes()[0]);
                            }
                            start.elapsed().as_secs_f64() * 1e9 / f64::from(READS)
                        })
                    })
                    .collect();
                workers.into_iter().map(|thread| thread.join().unwrap()).sum::<f64>() / readers as f64
            });
        }
        trials.sort_by(f64::total_cmp);
        println!(
            "{readers:2} readers: {:.1} ns/read (median of three mean per-reader times)",
            trials[1]
        );
    }
}
