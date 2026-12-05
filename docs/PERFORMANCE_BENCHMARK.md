# Performance Benchmark

Real single-input inference latency, measured on this machine (Apple M2, MPS when available) using each modality's own already-trained local weights, loaded the same way `backend/main.py` would - no mocked models or synthetic timings.

X-Ray/MRI/Ultrasound use a real test-set image. CT and ECG use a correctly-shaped synthetic input in place of a real `.npy` patch - see this script's docstring for why that doesn't bias a latency measurement.

`peak_rss_mb_after` is the process's peak resident memory *so far*, measured right after that modality's runs - it is cumulative across the whole benchmark run (models loaded earlier are still in memory), not this modality's memory in isolation.

| Modality | Runs | Mean (ms) | Median (ms) | p95 (ms) | Max (ms) | Peak RSS so far (MB) |
|---|---|---|---|---|---|---|
| xray | 20 | 16.2 | 15.5 | 19.4 | 22.0 | 387.9 |
| ct | 20 | 1.1 | 1.1 | 1.3 | 1.4 | 387.9 |
| mri | 20 | 18.6 | 15.1 | 31.1 | 33.5 | 387.9 |
| ultrasound | 20 | 18.6 | 18.6 | 19.1 | 19.3 | 387.9 |
| ecg | 20 | 0.3 | 0.3 | 0.3 | 0.4 | 387.9 |
