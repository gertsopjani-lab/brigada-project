| Candidate | Golden accuracy | p50 / reference latency (ms) | Speedup vs 14B reference |
|---|---:|---:|---:|
| SetFit-style (SentenceTransformer + LogisticRegression) | 41.67% | 7.14 | 476.19x |
| QLoRA candidate (Qwen2.5-1.5B-Instruct) | 83.33% | 329.45 | 10.32x |
| Qwen3-14B-AWQ | — | 3400.00† | 1.00x |
| Distilled student | 83.33% | — | — |

CONTRACT: FAIL - 10.3x faster; average latency above 340 ms; 14B accuracy comparison not measured

† The 3400 ms 14B value is a course-supplied approximate average, not a measured p50.
SetFit's 7.14 ms is its recorded median; the distilled student's latency was not measured.
