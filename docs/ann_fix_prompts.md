> **ARCHIVED (Dec 11, 2026).** These prompts belong to the old random-split run (results/archive_random_val/). Their
> numbers and file states are invalid for the current chronological build. Current state: `docs/status.md`;
> training run order: `docs/training_commands.md`.

# ANN Project – Fix Prompts (before the demo)

## Prompt 0 – Context (paste first)

```
We are fixing our ANN course project on encrypted TLS service classification
(CESNET-TLS22 via cesnet-datazoo, size "XS", train W-2021-40, test W-2021-41;
models: Random Forest, MLP on 11 flow statistics, 1D-CNN on the PPI sequence 3x30).
The code is in src/ and the results report is project_report.md (attached).

Rules for every task in this session:
- Do not change the train/test periods or the leakage rules: APP and ID are never
  inputs; every scaler, filter, encoder and class weight is fitted on train only.
- Do not invent numbers. Every number in the report must come from a file the code
  writes (JSON/CSV in results/). If a number is unknown, write "TBD" and tell me.
- Do not re-run the full CNN training unless the task says so. If a task needs a
  re-run, say how long it will take before starting.
- Pin every dependency with == in requirements.txt.
- After each task, list the files you changed and show the test or script output.
Reply "ready" and wait for task 1.
```

---

## Prompt 1 – Target variable and class names

```
Task 1: fix the target variable and map class codes to names.

Problem: the report calls the target CATEGORY, but there are 183 classes derived
from APP, so the model actually predicts the service (APP), not the category.
Class codes like '92' and '185.0' are shown instead of names.

Do this:
1. Check in the code which column is used as the label and print the number of
   unique labels before and after rare-class filtering.
2. Keep APP (service) as the target. Rename the target everywhere in code, logs and
   figures to "service (APP)". Do not call it CATEGORY.
3. Use cesnet-datazoo's own mapping (the dataset's service/category map) to build
   artifacts/label_map.json: for every class index -> {"app_code", "service_name",
   "category_name"}. Fix the float codes (e.g. '185.0' -> 185) so codes are integers.
4. Regenerate every table and figure that shows classes (per-class F1, confused
   pairs, weakest classes) using service names. No re-training is needed: reuse the
   saved predictions; if predictions were not saved, write a script that loads the
   saved models and predicts on the test set once, and save
   results/test_predictions_{model}.npz.

Done when: label_map.json covers all 183 indices, no table or figure shows a bare
code, and you report the before/after class counts.
```

---

## Prompt 2 – Freeze preprocessing and models (artifacts)

```
Task 2: freeze all preprocessing artifacts and trained models so the demo can reuse
them without re-implementing anything.

1. Save to artifacts/:
   - scaler.joblib (the fitted StandardScaler for the 11 flow features)
   - feature_order.json (the exact 11 feature names in input order)
   - ppi_config.json (sequence length 30, channel order [ipt, direction, size],
     ipt unit and transform (log1p of ms), size divisor 1500, padding value,
     clipping bounds if any)
   - label_map.json (from task 1)
2. Refactor src/preprocess.py so that one function builds the RF/MLP vector and one
   builds the CNN tensor from raw arrays, both using these artifacts. Training code
   must call these same functions.
3. Save models/: cnn.pt (state_dict + architecture config), rf.joblib, mlp.pt, and
   models/manifest.json with: test macro-F1 and accuracy per model (mean and std
   over seeds), test period, number of classes, cesnet-datazoo version, and a
   SHA-256 hash of every artifact file.
4. Write tests/test_artifacts.py: load artifacts and models, predict on 1,000 test
   flows, and check the macro-F1 equals the reported one on that subset within 1e-6
   of the value from the original pipeline.

Done when: the test passes and manifest.json exists with real numbers.
```

---

## Prompt 3 – Verify PPI definitions against the dataset

```
Task 3: verify how the dataset defines the PPI features. The demo must compute them
the same way from live packets.

From the CESNET paper we know: PPI = first 30 packets of the bidirectional flow that
carry TCP payload (pure ACKs are skipped), size = TCP payload length, direction +1
client->server and -1 server->client. Not yet confirmed: the inter-packet time unit
and the exact definition of PPI_ROUNDTRIPS, BYTES and PACKETS.

Using 500 rows from the training data, write scripts/verify_ppi.py that:
1. Prints min/median/max of the raw inter-packet times and states the unit (ms or s).
2. Checks whether the first IPT is always 0.
3. Recomputes PPI_ROUNDTRIPS from the direction array with candidate rules
   (count of client->server->client changes; count of direction changes / 2) and
   reports which rule matches the stored value in what % of rows.
4. Checks PPI_LEN == number of non-padded packets and PPI_DURATION == sum of IPTs.
5. Checks whether BYTES >= sum of client payload sizes in PPI (hint about IP length
   vs payload length) and whether PACKETS >= client packets in PPI.
Write the findings to docs/ppi_definition.md as a short table: feature, definition,
evidence (% rows matching). Do not guess: if no rule matches, say so.

Done when: docs/ppi_definition.md exists with a match % for every row.
```

---

## Prompt 4 – MLP sanity check

```
Task 4: the MLP result (test macro-F1 0.4068 ± 0.0002) is suspiciously low and its
std is suspiciously small. Before we claim "trees are far superior", check if the
MLP is under-trained or buggy.

Run with ONE seed and report a table:
1. Current MLP: train macro-F1, val macro-F1, epoch at early stop, final train loss.
2. Logistic regression (sklearn, class_weight balanced, same 11 features).
3. MLP without dropout.
4. MLP with 3x more max epochs and early-stopping patience 10.
5. MLP with a higher learning rate (x3) and a lower one (/3).
Also check: are the inputs actually standardized (print mean/std of 3 columns of the
train matrix after scaling)? Are class weights applied correctly? Are the seeds
really different across the 5 runs (print the first 5 initial weights per seed)?

If one variant is clearly better, re-run that variant with 5 seeds and update the
results JSON. If nothing helps, keep the result and give me two sentences explaining
why, based only on the numbers above.

Done when: results/mlp_sanity.csv exists and you state which MLP config is final.
```

---

## Prompt 5 – Missing numbers and run details

```
Task 5: collect the numbers the report is missing. Use logs and saved files only.

1. Rows removed in cleaning and in rare-class filtering, per split (train/val/test).
2. How the validation set was built (the report says it is also from W-2021-40):
   random split of the same week? Which seed? State it exactly.
3. Train macro-F1 for every model (to show over/under-fitting).
4. Epochs trained per seed for MLP and CNN.
5. CNN training time: per seed or total for 5 seeds? Hardware (CPU/GPU model, RAM).
6. Inference time per 1,000 flows on CPU for RF, MLP, CNN (measure it now, 3 runs,
   report the mean).
7. Full per-class table (service name, support in test, precision, recall, F1) for
   the CNN, saved as results/per_class_cnn.csv. Use zero_division=0 and list every
   class with test support = 0 separately.
8. Check class 185 (or its new name): it is listed as rare but the filter removed
   classes with < 500 training rows. Explain the contradiction from the data.
9. Which RF class weighting was actually used: balanced_subsample or 1/sqrt(n)?
   Print the RF config.
Write all answers to results/run_details.json and show me a short summary.
```

---

## Prompt 6 – Rewrite the report sections

```
Task 6: update project_report.md using ONLY numbers from results/ and the findings of
tasks 1–5. Do not change the structure more than needed.

Fix these points:
1. Target: say "service (APP), 183 classes". Remove every claim that the target is
   CATEGORY.
2. Expansion: PPI = "per-packet information", not "Packet Profile Info".
3. Feature section: state that TCP_FLAGS/TCP_FLAGS_REV were excluded and give the
   reason in one sentence (if there is no reason, say it was a simplification and
   list it as a limitation).
4. Class weights: one correct sentence per model (from task 5, item 9).
5. Validation: state exactly how it was built (task 5, item 2) and that it comes from
   the same week as train.
6. RQ on drift: write val->test drops in percentage points AND relative %, e.g.
   "0.8764 -> 0.8485 (-2.8 pp, -3.2% relative)". Replace "concept drift confirmed"
   with "consistent with a temporal shift between weeks"; a val/test gap from one week
   is not proof of concept drift.
7. RF vs MLP: rewrite with the task 4 results. Remove "trees are far superior" unless
   the sanity check supports it.
8. CNN vs flow-statistic models: add one sentence that the comparison changes both
   the input (first 30 packets vs whole-flow statistics) and the model, so the gain
   cannot be credited to the architecture alone.
9. Error analysis: use service names. Any explanation of why two services are
   confused (CDN, telemetry, etc.) must be marked as a hypothesis unless supported by
   data.
10. Confusion matrix: replace the 183x183 figure with the top-20 most confused classes
    (or top-15 pairs as a table); keep the full matrix as an appendix file.
11. Add: rows removed, train metrics, epochs, training time with hardware, inference
    time per 1,000 flows, a link to the per-class CSV.
12. Add a short Related Work paragraph citing the CESNET-TLS22 paper (Luksan et al.,
    "Fine-grained TLS services classification with reject option") and the
    cesnet-datazoo library.
13. Embed the figures with relative paths and check each path exists.
14. Remove the stray ``` and any leftover chat lines at the end of the file.
15. Pin cesnet-datazoo to the exact version used (==).

Show me a diff summary: section -> what changed.
```

---

## Prompt 7 – Final consistency check

```
Task 7: final check of project_report.md. Do not change anything yet; only report.

1. List every number in the report and the results/ file it comes from. Flag any
   number with no source.
2. Check that the same metric has the same value everywhere it appears (abstract,
   tables, discussion).
3. Check that every figure path exists and every table has units/labels.
4. Check that no class appears as a bare code.
5. Check that the words "CATEGORY", "Packet Profile", "concept drift confirmed" and
   "far superior" do not appear.
Give the result as a checklist with pass/fail. Then fix only the failing items and
show the diff.
```