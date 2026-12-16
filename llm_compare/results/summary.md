# E12 results

The build rows compare with T2’s per-program values.

| Program | Config | Runs | Step coverage (selected / all) | Est. tokens | Accuracy | Macro-F1 | Correct/total | Unknown | Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| bit_reverse8 | full | 10/12 | 96.46% / 80.38% | 3,399,973 | 92.31% | 86.67% | 24/26 | 1 | scored |
| crc8_arith | full | 5/12 | 77.99% / 26.13% | 3,399,960 | 26.92% | 30.00% | 7/26 | 18 | scored |
| fib_rec | full | 11/12 | 70.75% / 43.21% | 3,399,970 | 90.48% | 89.78% | 19/21 | 0 | scored |
| mulmod_peasant | full | 12/12 | 100.00% / 100.00% | 2,891,773 | 75.00% | 71.88% | 18/24 | 4 | scored |
| bit_reverse8 | full_extended | 2/12 | 81.88% / 13.65% | 3,399,983 | 92.59% | 89.52% | 25/27 | 0 | scored |
| crc8_arith | full_extended | 2/12 | 97.21% / 8.23% | 3,399,962 | 74.07% | 66.18% | 20/27 | 3 | scored |
| fib_rec | full_extended | 10/12 | 95.17% / 35.32% | 3,399,984 | 95.24% | 93.33% | 20/21 | 0 | scored |
| mulmod_peasant | full_extended | 7/12 | 81.58% / 23.25% | 3,399,968 | 91.67% | 83.33% | 22/24 | 0 | scored |

## Pooled over (build, byte) rows

Compare these values with T2’s headline. A pool requires one scored build per program.

| Config | Programs scored | Byte rows | Pooled accuracy | Pooled macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| full | 4/4 | 97 | 70.10% | 73.74% |
| full_extended | 4/4 | 99 | 87.88% | 83.15% |

## Unweighted mean over scored programs

Each program contributes equally to the mean of the per-program values.

| Config | Programs scored | Mean accuracy | Mean macro-F1 |
| --- | ---: | ---: | ---: |
| full | 4/4 | 71.18% | 69.58% |
| full_extended | 4/4 | 88.39% | 83.09% |
