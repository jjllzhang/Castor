
### Flock Hash Compression SNARK Summary (median over iters=3, K_* = 2^18, hash=blake3, 32T, lambda=100b pure RBR, 0-bit PoW)

- Native 1T scalar software `SHA-256` (K=2^18): **3.17 M/s** (`T_native,1T = 82.784 ms`)
- Native 1T scalar software `BLAKE3` (K=2^18): **9.37 M/s** (`T_native,1T = 27.983 ms`)

| Hash | Dense PCS Backend | 1T Prove/Native | 1T Throughput (k/s) | 32T Throughput (k/s) | 1T Dense PCS Share (%) | 1T Verify (ms) | Total Proof (KiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SHA-256` | Binius [DP25] | 148.1x | 21.38 | 135.74 | 30.3% | 68.53 | 4053.50 |
| `SHA-256` | Blaze [BCF+25] | 487.6x | 6.50 | 37.73 | 77.7% | 50.51 | 1809.83 |
| `SHA-256` | Ligerito [NA25] | 265.6x | 11.93 | 73.17 | 57.8% | 49.68 | 516.15 |
| `SHA-256` | FRI-Binius [DP24] | 203.7x | 15.54 | 86.20 | 44.4% | 49.58 | 585.16 |
| `SHA-256` | Castor (rho=1/2) | 150.3x | 21.07 | 136.09 | 27.6% | 48.22 | 380.95 |
| `SHA-256` | Castor (rho=1/4) | 170.9x | 18.53 | 117.18 | 38.3% | 47.99 | 279.80 |
| `BLAKE3` | Binius [DP25] | 218.6x | 42.86 | 280.67 | 33.3% | 64.42 | 3090.41 |
| `BLAKE3` | Blaze [BCF+25] | 690.5x | 13.55 | 71.30 | 79.3% | 47.09 | 1720.59 |
| `BLAKE3` | Ligerito [NA25] | 384.1x | 24.39 | 148.45 | 58.3% | 45.85 | 499.09 |
| `BLAKE3` | FRI-Binius [DP24] | 282.3x | 33.18 | 177.53 | 45.5% | 45.72 | 533.22 |
| `BLAKE3` | Castor (rho=1/2) | 208.3x | 44.97 | 265.26 | 29.6% | 44.31 | 363.44 |
| `BLAKE3` | Castor (rho=1/4) | 244.9x | 38.25 | 234.57 | 39.4% | 44.15 | 267.06 |
