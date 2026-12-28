use std::{hint::black_box, time::Duration};

use castor::{
    BinaryField, Blake3Hash, CastorConfig, ChallengeField as F, InnerSchedulePreset, Params,
    Transcript,
};
use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use rand::{SeedableRng, rngs::StdRng};

const SEED: u64 = 20261119;

fn fixture(m: usize) -> (Vec<F>, Vec<F>) {
    let mut rng = StdRng::seed_from_u64(SEED);
    let witness = (0..1 << m).map(|_| F::random(&mut rng)).collect();
    let point = (0..m).map(|_| F::random(&mut rng)).collect();
    (witness, point)
}

fn transcript() -> Transcript<Blake3Hash> {
    Transcript::new(b"castor/criterion")
}

fn bench_castor(criterion: &mut Criterion, m: usize, c: usize, schedule: InnerSchedulePreset) {
    let (witness, point) = fixture(m);
    let config = CastorConfig::derive(Params {
        num_variables: m,
        log_rows: 5,
        inv_rate: c,
        security_bits: 100,
        schedule,
        ..Params::default()
    })
    .unwrap();
    let pcs = config
        .setup::<Blake3Hash>(&mut StdRng::seed_from_u64(SEED ^ 1))
        .unwrap();
    let (commitment, data) = pcs.commit(witness.clone()).unwrap();
    let (value, proof, _) = pcs.eval(&data, &point, &mut transcript()).unwrap();
    let verifier = pcs.verifier();
    verifier
        .verify(&commitment, &point, value, &proof, &mut transcript())
        .unwrap();

    let mut group = criterion.benchmark_group(format!("pcs/m{m}/c{c}/{}", schedule.name()));
    group.throughput(Throughput::Elements(1 << m));
    group.bench_function("commit", |b| {
        b.iter_batched(
            || witness.clone(),
            |table| black_box(pcs.commit(table).unwrap()),
            BatchSize::LargeInput,
        );
    });
    group.bench_function("eval", |b| {
        b.iter(|| black_box(pcs.eval(&data, &point, &mut transcript()).unwrap()));
    });
    group.bench_function("verify", |b| {
        b.iter(|| {
            black_box(
                verifier
                    .verify(&commitment, &point, value, &proof, &mut transcript())
                    .unwrap(),
            );
        });
    });
    group.finish();
}

fn pcs_benchmarks(criterion: &mut Criterion) {
    for m in [16, 20] {
        for c in [2, 4] {
            bench_castor(criterion, m, c, InnerSchedulePreset::Balanced);
        }
    }
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(10).measurement_time(Duration::from_secs(2));
    targets = pcs_benchmarks
}
criterion_main!(benches);
