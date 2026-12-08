## About

This project compares two ways of proving that a neural network is robust: interval bound
propagation (IBP) and mixed-integer linear program (MILP). Both were run on a small
MNIST classifier  over 100 correctly classified test images, where ε is the maximum change
allowed per pixel (pixels in [0, 1]).

## Results

**Images proved robust (out of 100)**

| ε | IBP (naive) | IBP (margin) | MILP proved robust | MILP found an attack |
|---:|---:|---:|---:|---:|
| 0.01 | 3% | 10% | **96%** | 4% |
| 0.02 | 0% | 0% | **80%** | 20% |
| 0.05 | 0% | 0% | **13%** | 87% |
| 0.10 | 0% | 0% | **0%** | 100% |

The MILP reached a definite answer for every image (no timeouts), so every image
it did not prove robust has a confirmed adversarial example.

**Time per image**

| ε | IBP median | MILP median | MILP max | Mean binary variables (of 40) |
|---:|---:|---:|---:|---:|
| 0.01 | 0.27 ms | 0.89 s | 5.8 s | 7.5 |
| 0.02 | 0.28 ms | 2.52 s | 9.9 s | 13.8 |
| 0.05 | 0.22 ms | 3.08 s | 26.2 s | 27.6 |
| 0.10 | 0.22 ms | 3.89 s | 19.8 s | 35.7 |

**observations**

- Large cost of abstraction: at ε = 0.01, 96% of images are provably robust, but IBP can show it for only 10%.
- MILP cost grow quickly: Binary variables grow from about 8 to 36 of 40 as ε increases. 
