
### Linear Code Encoding Summary (h = 32, GF(2^128), online matrix encoding median ms, iters=5)

| Scheme | Rate | N=2^20 (1T) | N=2^20 (32T) | N=2^24 (1T) | N=2^24 (32T) | N=2^28 (1T) | N=2^28 (32T) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Additive RS [LCH14, DP24] | 1/2 | 48.85 ms | 5.23 ms | 926.91 ms | 103.46 ms | 20058.61 ms | 1933.80 ms |
| Ternary QA [LLXYY26b] | 1/2 | 47.46 ms | 12.37 ms | 641.92 ms | 144.75 ms | 20971.21 ms | 5960.41 ms |
| Sketch+RS Bolt-max [GNR26] | 4/5 | 12.30 ms | 2.49 ms | 401.79 ms | 48.94 ms | 7497.40 ms | 822.04 ms |
| Packed RAA Blaze [BCF+25] | 1/4 | 94.98 ms | 18.93 ms | 1611.87 ms | 354.94 ms | 26861.81 ms | 5499.65 ms |
| Castor QA (rho=1/2) | 1/2 | 16.45 ms | 4.40 ms | 275.56 ms | 54.12 ms | 5956.59 ms | 1027.24 ms |
| Castor QA (rho=1/4) | 1/4 | 30.12 ms | 7.42 ms | 550.80 ms | 105.06 ms | 11656.39 ms | 2036.49 ms |
