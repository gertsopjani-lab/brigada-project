# Week 8 capstone presentation — six beats

## 1. Problem

Intent classification is one step in OXODIN's voice-assistant pipeline. The
course reference for Qwen3-14B-AWQ is approximately 3400 ms per classify call.
The capstone asks whether a smaller, specialised single-label router can make
that step materially faster.

## 2. Bar

The contract is at least 10x faster, average latency at or below 340 ms, and
within 2.0 accuracy points of the 14B on the same frozen golden set. The
frozen set has 12 examples across six intents.

## 3. Climb

- SetFit-style: 41.67% golden accuracy, 7.14 ms recorded median.
- Distilled student: 83.33% golden accuracy; latency unmeasured.
- QLoRA candidate: 83.33% golden accuracy; 329.45 ms p50 on a Google Colab
  GPU.

## 4. Proof

The generated table comes from `scorecard.json` through `generate_results.py`.

| Candidate | Golden accuracy | p50 / reference latency (ms) | Speedup vs 14B reference |
|---|---:|---:|---:|
| SetFit-style (SentenceTransformer + LogisticRegression) | 41.67% | 7.14 | 476.19x |
| QLoRA candidate (Qwen2.5-1.5B-Instruct) | 83.33% | 329.45 | 10.32x |
| Qwen3-14B-AWQ | — | 3400.00† | 1.00x |
| Distilled student | 83.33% | — | — |

CONTRACT: FAIL - 10.3x faster; average latency above 340 ms; 14B accuracy comparison not measured

† The 3400 ms figure is a course-supplied approximate average, not a measured
p50. QLoRA clears the p50 speed target, but it averages 377.26 ms and no 14B
golden accuracy exists for the comparison.

## 5. Honest limits

QLoRA's two frozen-set errors are `create_task → set_timer` for “Remind me to
buy milk” and German `create_task → out_of_scope` for “Schick eine E-Mail an
<EMAIL>.” The latter is the only observed multilingual gap; the small set
cannot prove wider language quality. There is no 14B prediction file, so
there is no measured head-to-head 14B win to show.

The router is single-label while OXODIN is multi-label. The bge-m3 k-NN route
is in-dev/NO-GO, Qwen3-4B is not shipped, and the Colab-trained QLoRA adapter
is not production deployed. The default demo loads the exported adapter on
local CPU; its latency is separate from the Colab scorecard. `--cached`
replays only recorded results because the inference proxy is not configured.

## 6. Next step

Measure the 14B against the same frozen rows, retain per-example predictions,
and benchmark every candidate under one environment. Then deploy the QLoRA
adapter behind a configured proxy and expand evaluation with multi-intent and
multilingual examples.
