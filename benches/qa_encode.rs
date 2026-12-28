use std::{hint::black_box, time::Duration};

use castor::algebra::{BinaryField, Poly128, QaEncoder, forward_transform, inverse_transform};
use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use rand::{SeedableRng, rngs::StdRng};

const SEED: u64 = 20261119;

fn bench_qa_encode(criterion: &mut Criterion) {
    let mut rng = StdRng::seed_from_u64(SEED);
    let log_rows = 5usize;
    let rows = 1usize << log_rows;

    for log_cols in [11usize, 15] {
        let cols = 1usize << log_cols;
        let total = rows * cols;
        let witness: Vec<Poly128> = (0..total).map(|_| Poly128::random(&mut rng)).collect();

        for log_inv_rate in [1usize, 2] {
            let inv_rate = 1usize << log_inv_rate;
            let spectra: Vec<Poly128> = (0..(inv_rate - 1) * cols)
                .map(|_| Poly128::random(&mut rng))
                .collect();
            let encoder = QaEncoder::new(log_cols, log_inv_rate, spectra);

            let mut group = criterion
                .benchmark_group(format!("qa_encode/m{}/c{inv_rate}", log_rows + log_cols));
            group.throughput(Throughput::Elements(total as u64));
            group.bench_function("encode_parity", |b| {
                b.iter(|| black_box(encoder.encode_parity(&witness, rows)));
            });
            group.finish();
        }

        let mut group = criterion.benchmark_group(format!("qa_fft/k2^{log_cols}"));
        let vec_data: Vec<Poly128> = (0..cols).map(|_| Poly128::random(&mut rng)).collect();
        group.throughput(Throughput::Elements(cols as u64));
        group.bench_function("forward_width1", |b| {
            b.iter_batched(
                || vec_data.clone(),
                |mut v| {
                    forward_transform(&mut v, 1);
                    black_box(v)
                },
                BatchSize::LargeInput,
            );
        });
        group.bench_function("inverse_width1", |b| {
            b.iter_batched(
                || vec_data.clone(),
                |mut v| {
                    inverse_transform(&mut v, 1);
                    black_box(v)
                },
                BatchSize::LargeInput,
            );
        });
        group.finish();
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(10).measurement_time(Duration::from_secs(2));
    targets = bench_qa_encode
}
criterion_main!(benches);
