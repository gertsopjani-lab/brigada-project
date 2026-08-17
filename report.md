# Week 8 capstone — Read, Run, Trust

## 1. Problem

OXODIN's general `Qwen3-14B-AWQ` handles intent classification as part of a
larger voice-assistant pipeline. This capstone narrows the task to a
single-label router: one sentence in, one of six structured intents out. The
goal is to reduce the course-supplied approximately 3.4-second classify step
without changing Whisper, rules, the executor, or F5-TTS.

## 2. The contract

The candidate must prove all of the following on the frozen 12-row golden set:

- at least 10x faster than the 14B reference;
- average latency at or below 340 ms; and
- no more than a 2.0 percentage-point accuracy drop versus a measured 14B
  golden accuracy.

The 14B's 3400 ms value is a course-supplied approximate *average*, not a
measured p50. No 14B golden predictions or accuracy were recorded, so the
accuracy-margin gate cannot be evaluated.

## 3. Baseline — Qwen3-14B-AWQ

The baseline latency reference is 3400 ms per classify call. It is the speed
target, not a complete baseline evaluation: its frozen-golden accuracy, p50,
p95, and per-example predictions are absent. This report therefore makes no
claim that any candidate matches or beats the 14B on accuracy.

## 4. Model ladder

- **SetFit-style:** `all-MiniLM-L6-v2` embeddings with logistic regression.
  It is very fast locally but scored 5/12 on the frozen golden set.
- **Distilled student:** trained from a 150-row manually backed-up
  teacher-labelling workflow. It reached 10/12, but no latency was recorded.
- **QLoRA candidate:** a `Qwen2.5-1.5B-Instruct` QLoRA fine-tune trained on a
  Google Colab GPU. It also reached 10/12 and has recorded latency samples.

## 5. Generated results table

`generate_results.py` reads `scorecard.json`, recomputes every speedup, sorts
known-latency rows fastest-first, and writes `results_table.md`. The table
below is its generated output.

| Candidate | Golden accuracy | p50 / reference latency (ms) | Speedup vs 14B reference |
|---|---:|---:|---:|
| SetFit-style (SentenceTransformer + LogisticRegression) | 41.67% | 7.14 | 476.19x |
| QLoRA candidate (Qwen2.5-1.5B-Instruct) | 83.33% | 329.45 | 10.32x |
| Qwen3-14B-AWQ | — | 3400.00† | 1.00x |
| Distilled student | 83.33% | — | — |

CONTRACT: FAIL - 10.3x faster; average latency above 340 ms; 14B accuracy comparison not measured

† The 3400 ms 14B value is a course-supplied approximate average, not a
measured p50. SetFit's 7.14 ms is its recorded median; the distilled
student's latency was not measured.

## 6. QLoRA confusion matrix

Rows are true intent; columns are predicted intent. The result is 10/12
correct (83.33%) on the frozen golden set.

| true \ predicted | answer_question | create_task | out_of_scope | place_call | save_memory | set_timer |
|---|---:|---:|---:|---:|---:|---:|
| answer_question | 2 | 0 | 0 | 0 | 0 | 0 |
| create_task | 0 | 0 | 1 | 0 | 0 | 1 |
| out_of_scope | 0 | 0 | 2 | 0 | 0 | 0 |
| place_call | 0 | 0 | 0 | 2 | 0 | 0 |
| save_memory | 0 | 0 | 0 | 0 | 2 | 0 |
| set_timer | 0 | 0 | 0 | 0 | 0 | 2 |

## 7. Latency and speedup

QLoRA was measured over 24 samples on a Google Colab GPU: p50 **329.45 ms**,
p95 **518.17 ms**, and average **377.26 ms**. Its disclosed speed comparison
is `3400 / 329.45 = 10.32x`, so it clears the 10x speed gate. It fails the
340 ms average-latency cap by 37.26 ms. The reference/candidate comparison
also crosses different latency definitions and environments, so it is a
course-scorecard comparison rather than a production benchmark.

## 8. Failure analysis

There are only two QLoRA off-diagonal cells in this 12-row frozen set; a
third QLoRA confusion cannot be named without fabricating an error.

1. **`create_task` → `set_timer`** — *“Remind me to buy milk”* was predicted
   as `set_timer`. The likely failure is overlap between reminder language and
   timer language without an explicit task/list marker.
2. **`create_task` → `out_of_scope`** — *“Schick eine E-Mail an <EMAIL>”*
   (“Send an email to <EMAIL>”) was predicted as `out_of_scope`. This is the
   observed multilingual gap: the German task wording was not recognised.
3. **Earlier-stage comparison, not a QLoRA error:** SetFit misrouted both
   frozen `answer_question` examples to `save_memory` (2 rows). This is the
   next-largest recorded confusion, but it belongs to SetFit's 5/12 result,
   not the QLoRA candidate.

The golden set contains one non-English example, the German email request; it
does not justify claims about French, Spanish, or broad multilingual quality.
Likewise, no 14B predictions exist for these rows, so this evaluation cannot
name a measured 14B-win example. The 14B remains the broader production
classifier, but that capability difference was not re-tested here.

## 9. Honest caveats

- This router is **single-label**. OXODIN's production classifier is
  multi-label and can return multiple intents for one utterance.
- The **bge-m3 k-NN semantic router is in development / NO-GO**. It is default
  off and did not pass the precision bar; it is not part of this shipped demo.
- A dedicated **Qwen3-4B classifier is not shipped** in OXODIN production.
  The live baseline remains Qwen3-14B-AWQ.
- The **QLoRA adapter was trained in Google Colab**, not production deployed.
  This proves a measured experiment, not a deployed serving system.
- The real-model path depends on the **OXODIN inference proxy**. It was not
  configured for this artifact. The included demo instead loads the exported
  adapter locally on CPU; its displayed latency is not the Colab scorecard
  latency. `--cached` replays only recorded golden results and never invents
  an unknown-sentence result.

## 10. What I would do next

Run the 14B on the identical golden rows and retain its per-example outputs;
that would resolve the accuracy-margin gate and make failure analysis
head-to-head. Then measure all candidates with the same warm-up, hardware,
and percentile definition; deploy the QLoRA adapter behind a configured proxy;
and expand the frozen set with multi-intent and multilingual examples before
making a production claim.

## Reflection

The biggest measured quality gain came from **distillation**: the SetFit-style
baseline reached 41.67% (5/12) on the golden set, while the distilled student
reached 83.33% (10/12), a 41.66-point increase. QLoRA preserved that 83.33%
result and is the first candidate with a recorded 329.45 ms p50, but its
377.26 ms average misses the cap and the 14B accuracy was not measured.
Therefore the honest conclusion is that distillation delivered the observed
accuracy jump, while QLoRA supplied a promising but incomplete speed proof.
