
### Linear Code Encoding Summary (h = 32, GF(2^128), online matrix encoding median ms, iters=5)

| Scheme | Rate | N=2^20 (1T) | N=2^20 (32T) | N=2^24 (1T) | N=2^24 (32T) | N=2^28 (1T) | N=2^28 (32T) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Additive RS [LCH14, DP24] | 1/2 | 50.31 ms | 5.87 ms | 946.79 ms | 104.24 ms | 20088.83 ms | 1953.59 ms |
| Ternary QA [LLXYY26b] | 1/2 | 48.80 ms | 13.23 ms | 648.63 ms | 145.04 ms | 21209.00 ms | 5990.45 ms |
| Sketch+RS Bolt-max [GNR26] | 4/5 | 13.65 ms | 2.89 ms | 410.91 ms | 51.33 ms | 7542.02 ms | 826.14 ms |
| Packed RAA Blaze [BCF+25] | 1/4 | 116.55 ms | 20.88 ms | 1649.22 ms | 358.55 ms | 26529.53 ms | 5506.84 ms |
| Castor QA (rho=1/2) | 1/2 | 31.55 ms | 7.36 ms | 298.01 ms | 59.50 ms | 5908.80 ms | 1727.02 ms |
| Castor QA (rho=1/4) | 1/4 | 42.56 ms | 9.99 ms | 556.69 ms | 116.93 ms | 11014.70 ms | 4164.47 ms |
