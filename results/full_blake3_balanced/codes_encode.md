
### Linear Code Encoding Summary (h = 32, GF(2^128), online matrix encoding median ms, iters=5)

| Scheme | Rate | N=2^20 (1T) | N=2^20 (32T) | N=2^24 (1T) | N=2^24 (32T) | N=2^28 (1T) | N=2^28 (32T) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Additive RS [LCH14, DP24] | 1/2 | 48.67 ms | 5.48 ms | 927.07 ms | 103.92 ms | 20159.52 ms | 1940.22 ms |
| Ternary QA [LLXYY26b] | 1/2 | 47.48 ms | 12.27 ms | 644.99 ms | 144.46 ms | 20986.73 ms | 5958.65 ms |
| Sketch+RS Bolt-max [GNR26] | 4/5 | 12.18 ms | 2.50 ms | 404.21 ms | 51.66 ms | 7424.51 ms | 821.16 ms |
| Packed RAA Blaze [BCF+25] | 1/4 | 95.05 ms | 19.49 ms | 1605.90 ms | 358.87 ms | 26978.56 ms | 5484.94 ms |
| Castor QA (rho=1/2) | 1/2 | 30.61 ms | 6.50 ms | 278.61 ms | 56.54 ms | 5869.73 ms | 1026.62 ms |
| Castor QA (rho=1/4) | 1/4 | 29.99 ms | 7.92 ms | 551.11 ms | 103.65 ms | 10934.92 ms | 2038.64 ms |
