use std::{hint::black_box, time::Duration};

use castor::algebra::{BinaryField, Poly128, ntt};
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use rand::{SeedableRng, rngs::StdRng};

const SEED: u64 = 20261119;

fn bench_cantor_ntt(criterion: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(SEED);
    for log_k in [10usize, 14] {
        let k = 1usize << log_k;
        let msg: Vec<Poly128> = (0..k).map(|_| Poly128::random(&mut rng)).collect();

        let mut group = criterion.benchmark_group(format!("cantor_ntt/k2^{log_k}"));
        group.throughput(Throughput::Elements((k << 3) as u64));
        group.bench_function("encode_blowup3", |b| {
            b.iter(|| black_box(ntt::encode(&msg, 3)));
        });
        group.finish();
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(10).measurement_time(Duration::from_secs(2));
    targets = bench_cantor_ntt
}
criterion_main!(benches);
