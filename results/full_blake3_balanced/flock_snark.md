
### Flock Hash Compression SNARK Summary (median over iters=3, K_* = 2^18, hash=blake3, 32T, lambda=100b pure RBR, 0-bit PoW)

- Native 1T scalar software `SHA-256` (K=2^18): **3.17 M/s** (`T_native,1T = 82.681 ms`)
- Native 1T scalar software `BLAKE3` (K=2^18): **9.37 M/s** (`T_native,1T = 27.976 ms`)

| Hash | Dense PCS Backend | 1T Prove/Native | 1T Throughput (k/s) | 32T Throughput (k/s) | 1T Dense PCS Share (%) | 1T Verify (ms) | Total Proof (KiB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SHA-256` | Binius [DP25] | 229.8x | 13.80 | 93.27 | 19.3% | 67.05 | 4053.50 |
| `SHA-256` | Blaze [BCF+25] | 523.5x | 6.06 | 29.54 | 63.4% | 49.67 | 1488.58 |
| `SHA-256` | Ligerito [NA25] | 326.7x | 9.71 | 60.48 | 46.7% | 50.32 | 516.15 |
| `SHA-256` | FRI-Binius [DP24] | 279.2x | 11.35 | 70.42 | 32.8% | 102.77 | 585.16 |
| `SHA-256` | Castor (rho=1/2) | 233.4x | 13.58 | 87.08 | 19.2% | 48.49 | 380.95 |
| `SHA-256` | Castor (rho=1/4) | 253.7x | 12.50 | 71.24 | 27.2% | 102.38 | 279.80 |
| `BLAKE3` | Binius [DP25] | 343.0x | 27.32 | 189.80 | 21.4% | 62.74 | 3090.41 |
| `BLAKE3` | Blaze [BCF+25] | 770.3x | 12.17 | 56.83 | 65.0% | 45.80 | 1417.17 |
| `BLAKE3` | Ligerito [NA25] | 479.3x | 19.55 | 123.21 | 46.6% | 45.49 | 499.09 |
| `BLAKE3` | FRI-Binius [DP24] | 398.1x | 23.54 | 130.65 | 32.5% | 45.27 | 533.22 |
| `BLAKE3` | Castor (rho=1/2) | 339.9x | 27.57 | 177.04 | 20.4% | 44.41 | 363.44 |
| `BLAKE3` | Castor (rho=1/4) | 373.6x | 25.08 | 154.77 | 28.1% | 44.33 | 267.06 |
