use std::{hint::black_box, time::Duration};

use castor::{
    BinaryField, CastorPcs, ChallengeField as F, EmbedInto, F4Poly16, F4Poly32, F4Poly64,
    JohnsonRadiusMode, PcsParams, ProximityBudget, RsBeepConfig, Transcript,
};
use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use rand::{SeedableRng, rngs::StdRng};

const SEED: u64 = 20261119;

fn fixture<W: BinaryField>(m: usize) -> (Vec<W>, Vec<F>) {
    let mut rng = StdRng::seed_from_u64(SEED);
    let witness = (0..1 << m).map(|_| W::random(&mut rng)).collect();
    let point = (0..m).map(|_| F::random(&mut rng)).collect();
    (witness, point)
}

fn configs(m: usize, r: usize, c: usize) -> (PcsParams, RsBeepConfig) {
    let log_cols = m - r;
    let log_inv_rate = c.ilog2() as usize;
    let budget =
        ProximityBudget::derive(r, log_cols, c, JohnsonRadiusMode::Endpoint, 100, None).unwrap();
    let params = PcsParams::new(
        m,
        r,
        log_inv_rate,
        budget.queries(),
        budget.outer_tags(),
        0,
    )
    .unwrap();
    let mut inner = RsBeepConfig::default();
    inner.queries = inner.derive_queries(log_cols, log_inv_rate, 100).unwrap();
    (params, inner)
}

fn transcript() -> Transcript {
    Transcript::new(b"castor/criterion")
}

fn bench_castor<W: EmbedInto<F>>(criterion: &mut Criterion, m: usize, c: usize) {
    let (witness, point) = fixture::<W>(m);
    let (params, inner) = configs(m, 5, c);
    let pcs = CastorPcs::setup(params, inner, &mut StdRng::seed_from_u64(SEED ^ 1)).unwrap();
    let (commitment, data) = pcs.commit::<W>(witness.clone()).unwrap();
    let (value, proof, _) = pcs.eval::<W>(&data, &point, &mut transcript()).unwrap();
    let verifier = pcs.verifier();
    verifier
        .verify(&commitment, &point, value, &proof, &mut transcript())
        .unwrap();
    let mut group =
        criterion.benchmark_group(format!("castor/m{m}/c{c}/f4poly{}", W::NUM_BYTES * 8));
    group.throughput(Throughput::Elements(1 << m));
    group.bench_function("commit", |b| {
        b.iter_batched(
            || witness.clone(),
            |table| black_box(pcs.commit::<W>(table).unwrap()),
            BatchSize::LargeInput,
        )
    });
    group.bench_function("eval", |b| {
        b.iter(|| black_box(pcs.eval::<W>(&data, &point, &mut transcript()).unwrap()))
    });
    group.bench_function("verify", |b| {
        b.iter(|| {
            black_box(
                verifier
                    .verify(&commitment, &point, value, &proof, &mut transcript())
                    .unwrap(),
            )
        })
    });
    group.finish();
}

fn pcs_comparison(criterion: &mut Criterion) {
    for m in [16, 20] {
        for c in [2, 4] {
            bench_castor::<F4Poly32>(criterion, m, c);
        }
    }
    bench_castor::<F4Poly16>(criterion, 20, 2);
    bench_castor::<F4Poly64>(criterion, 20, 2);
    bench_castor::<F>(criterion, 20, 2);
}

criterion_group! {
    name = benches;
    config = Criterion::default().sample_size(10).measurement_time(Duration::from_secs(2));
    targets = pcs_comparison
}
criterion_main!(benches);
