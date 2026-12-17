# Settings Record: Every Setting Chosen, Every Alternative Tried, and Why

For the FYP report (methodology and results chapters). Every number below comes from the saved result files of the named notebook. "Points" means percentage points of macro F1 on validation data unless stated otherwise.

## 1. How settings were chosen

**Data used for choosing.** Settings were only ever chosen on validation data. The test folds were never used to choose anything.

- Notebooks 04–10 used one fixed split: 664 records for fitting, 168 for validation and 210 for testing.
- From notebook 14 onwards, the project used 5-fold grouped cross-validation (stratified by sex and ethnicity; records with identical measurements are kept on the same side of every split). Tuning in notebooks 16–25 used validation splits made inside the notebook 14 training folds.
- The final result (notebook 23) and the final comparison (notebooks 28 and 30) use 15 new test folds: 5 folds repeated 3 times (fold seeds 101, 102, 103). They were made after tuning ended.

**Decision rule (notebooks 18–25).** The rule was fixed before any of these notebooks ran. An alternative was adopted only if both of these held:

1. Its mean validation macro F1 gain was larger than the **noise level**, **0.48 points**. The noise level is the standard deviation of the mean macro F1 over 5 training seeds (42, 123, 2026, 7, 99), so it is how much the score moves when only the random start changes (notebook 18).
2. It was better in at least **10 of the 15 runs** (5 validation splits × 3 seeds: 42, 123, 2026).

The rule stops a change that looks better only by chance from being adopted. Two changes that notebook 16 had adopted (min-max scaling and 1 convolution layer) were retested under this rule in notebook 18 and failed it (section 3).

**Threshold.** A record is estimated male if the model output is at least 0.5. The threshold was never tuned, because tuning it on the test folds would bias the result.

## 2. Final QCNN settings

The final model has 4 qubits and 24 trainable parameters: 8 for encoding, 12 for convolution, 1 for pooling and 3 for readout.

| Setting | Final value | Alternatives tried | Why this value |
| --- | --- | --- | --- |
| Inputs | 4: orbital width, orbital height (each the average of right and left), nasal width, nasal height | All 8 measurements; 6 inputs (nb 19); orbital only, nasal only (nb 10) | The only alternative that passed the rule: +0.79 points, better in 10 of 15 runs (nb 19). Right and left values repeat the averages, so removing them gives the same information with fewer parameters (24 instead of 34). Orbital-only (61.6% F1) and nasal-only (71.7%) were both worse than all eight (72.4%), so both regions are needed (nb 10). |
| Qubit order | Original (orbital width, orbital height, nasal width, nasal height) | Alternate order; 3 random orders (nb 19) | Every other order was worse (−0.59 to −1.61 points). |
| Input scaling | Standardised (mean 0, SD 1, from training records only) | Min-max to [0, π] (initial QCNN; nb 16, nb 18) | Notebook 16 showed +1.14 points for min-max (4 of 5 folds), with one seed. Retested in notebook 18 with 3 seeds: +0.29 points, 8 of 15 runs, below noise. Standardised was kept. |
| Encoding | Trainable RY(w·z + b) per input | Fixed RY(z) (nb 16); RX, RY+RZ (nb 21) | Fixed encoding −0.08 points (better in 1 of 5 folds). RX −0.11, RY+RZ −0.60. The trainable weight lets the model decide how much each measurement matters, which the initial QCNN could not do (nb 15). |
| Starting input scale | π/6 | π/8, π/4, π/3 (nb 20) | All within ±0.11 points, well inside noise. |
| Starting circuit weights | Uniform in ±0.1 | ±0.01, ±0.5, ±π (nb 20) | ±0.01 +0.16 (5/15), ±0.5 −0.12, ±π −1.30. None passed. |
| Convolution layers | 2, with shared weights | 1 and 3 (nb 16); 1 retested (nb 18); unshared weights (nb 21) | Notebook 16: 1 layer +0.89 (4 of 5 folds), 3 layers −0.32. Retested in notebook 18: 1 layer +0.19, 7 of 15 runs, below noise. Unshared weights: +0.14 with twice the parameters (48), 9 of 15 runs. |
| Entangling gate | CNOT | CZ, CRZ, IsingZZ (nb 21) | CZ −1.08, CRZ −1.11, IsingZZ −0.64. |
| Connections | Line (0–1, 2–3, then 1–2) | Ring (nb 21) | Ring −0.83. |
| Pooling | CRY | CRX + CRZ; no pooling (nb 21) | CRX+CRZ +0.24 (8/15), none +0.09 (6/15). Both below noise. |
| Qubits read out | Every second qubit (2 of 4) | All 4; only 1 (nb 21) | All −0.36, one −0.32. |
| Readout | Learned weights, then sigmoid | Fixed average of outputs (nb 04, nb 16); clipped linear (nb 08) | Learned readout beat the fixed average (70.1% vs 66.4% validation F1, nb 04/05; −0.91 points when removed, nb 16). Sigmoid beat clipped linear (72.4% vs 71.6%, nb 08) and gives a probability between 0 and 1. |
| Learning rate | 0.01 (Adam) | 0.005, 0.02 (nb 06, nb 16, nb 18) | Notebook 06: 0.005 70.6%, 0.01 71.6%, 0.02 71.6% but with 4 times the spread between seeds (SD 1.3 vs 0.35 points). Notebook 16: 0.02 +0.55 but better in only 2 of 5 folds. Notebook 18: 0.02 −0.02. |
| Batch size | 32 | 16, 64 (nb 16) | 16 −0.46, 64 +0.17 (3 of 5 folds). |
| Epoch limit and early stopping | Up to 100 epochs, stop after 10 epochs without improvement in validation loss | 30 vs 60 epochs (nb 09); 30 epochs, patience 5 (nb 16); patience 20 (nb 20) | 60 epochs gave the same F1 as 30 (72.4%, nb 09). Short training +0.10 (2 of 5 folds, nb 16). Patience 20 −0.23 (nb 20). The limit is rarely reached; the final model stopped at epoch 9. |
| Learning-rate schedule | Fixed | Cosine, reduce on plateau (nb 20) | Cosine +0.50, just above noise but better in only 7 of 15 runs; plateau +0.13. |
| Weight decay | None | 0.0001, 0.001, 0.01 (nb 20) | +0.12, +0.14 (9/15), −0.02. None passed. |
| Class weights | None | Weighted by class size (nb 22) | −0.02 points. Female recall rose but male recall fell by about the same. |
| Ethnicity | Not an input | Group scaling, readout bias, encoding offset, encoding weights (nb 24) | Best was +0.19 (readout bias, 9/15). None passed. Ethnicity also did not help logistic regression (nb 13), and the final QCNN shows no significant difference between groups (p = 0.75, nb 26/28). So a skull can be estimated without knowing ethnicity. |
| Data re-uploading | None | Shared or separate, 2 or 3 layers, plus a 3-layer control (nb 25) | All worse: −0.13 to −2.01 points. |
| Training seed | 42 for the final model | 42, 123, 2026, 7, 99 | Not a setting to choose. Seeds were used only to measure noise and to repeat runs. |

## 3. Why some notebook 16 choices were reversed

Notebook 16 changed one setting at a time with one seed and 5 folds, and adopted two changes: min-max scaling (+1.14 points) and 1 convolution layer (+0.89 points). Notebook 18 then measured the seed noise (0.48 points) and retested both with 3 seeds:

| Change | Notebook 16 (1 seed) | Notebook 18 (3 seeds) | Decision |
| --- | --- | --- | --- |
| Min-max scaling | +1.14, 4 of 5 folds | +0.29, 8 of 15 runs | Not adopted |
| 1 convolution layer | +0.89, 4 of 5 folds | +0.19, 7 of 15 runs | Not adopted |
| Both together | — | −0.19, 6 of 15 runs | Not adopted |
| Learning rate 0.02 | +0.55, 2 of 5 folds | −0.02, 6 of 15 runs | Not adopted |

Both gains shrank to noise once more seeds were used. That is why the stricter rule was used from notebook 18 onwards.

## 4. How the QCNN improved

| Stage | Notebook | Parameters | Macro F1 | Accuracy | Evaluation |
| --- | --- | --- | --- | --- | --- |
| Initial QCNN | 04, scored in 14 | 13 | 67.7% | 68.9% | 5-fold CV (notebook 14 folds) |
| Improved QCNN (trainable encoding, standardised inputs, learned sigmoid readout) | 15 | 34 | 76.2% | 76.6% | 5-fold CV (notebook 14 folds) |
| Tuned QCNN (4 inputs), the final model | 18–23 | 24 | 76.9% | 77.4% (95% range 74.8–79.9%) | 15 new test folds |

In notebooks 18–25, 43 alternatives were tested on validation data. Only one passed the rule: using 4 inputs.

## 5. Evaluation settings

| Setting | Value | Why |
| --- | --- | --- |
| Train–test ratio | Not chosen by score; 5-fold CV (80:20 per fold) | Notebook 12 repeated each ratio 30 times. The mean score barely changed with the ratio (logistic regression 75.9–76.2% macro F1 from 60:40 to 90:10), but the spread grew as the test set shrank (SD 1.6 points at 60:40, 3.9 at 90:10). One split is unreliable, so cross-validation tests every record. |
| Folds | 5 folds × 3 repeats = 15 test folds | Every record is tested 3 times. Repeats show how much the score depends on the split. |
| Grouping | Identical records always on the same side | Stops the model being tested on a record it has already seen. |
| Stratification | Sex × ethnicity | Every fold has the same mix of sexes and groups. |
| Main metric | Macro F1 | Females are 44% of the records. Macro F1 weights female and male equally, so a model cannot score well by favouring males. |

## 6. Classical models: settings tried and chosen (notebook 30)

For a fair comparison, every classical model got the same 4 inputs as the QCNN and the same tuning: the same validation splits, the same noise level (0.48 points) and the same rule. The models are deterministic, so there is one run per split, and an alternative had to be better in at least 4 of the 5 splits. The starting settings are those of notebook 03.

| Model | Start (notebook 03) | Alternatives tried | Gain (points), splits better | Chosen |
| --- | --- | --- | --- | --- |
| Logistic regression | C = 1.0 | C = 0.01, 0.1, 10, 100 | −0.15 (2/5), −0.39 (1/5), 0.00, 0.00 | C = 1.0 (none passed) |
| MLP | Hidden (64, 32), alpha 0.0001 | Hidden (16), (32), (64), (32, 16); alpha 0.01; (32, 16) with alpha 0.01 | +5.60 (5/5), **+6.00 (5/5)**, +5.28 (4/5), +1.10 (3/5), +0.13 (2/5), +1.15 (2/5) | Hidden (32), the largest gain that passed |
| XGBoost | 100 trees, depth 3, learning rate 0.1 | Depth 2, depth 4, learning rate 0.05, 300 trees with learning rate 0.05, 300 trees with depth 2, 50 trees | +0.39 (4/5), −1.26 (0/5), +1.35 (3/5), −0.18 (2/5), −0.62 (2/5), **+1.22 (4/5)** | 50 trees |
| CNN | 16 filters, 16 dense units | 8 filters and 8 dense; 8 filters; 32 filters; 32 dense; 32 filters and 32 dense | +0.51 (2/5), **+1.48 (5/5)**, +0.87 (4/5), +0.38 (4/5), +1.21 (3/5) | 8 filters |

Results on the 15 test folds (the comparison table for the report):

| Model | Inputs | Parameters | Accuracy | Macro F1 | QCNN vs model, Wilcoxon p |
| --- | --- | --- | --- | --- | --- |
| **QCNN** | 4 | **24** | **77.4%** | **76.9%** | — |
| MLP (tuned) | 4 | 193 | 77.0% | 76.3% | 0.33 |
| Logistic regression | 4 | 5 | 76.8% | 76.3% | 0.12 |
| CNN (tuned) | 4 | 321 | 76.7% | 76.2% | 0.15 |
| XGBoost (tuned) | 4 | 712 tree nodes | 76.6% | 76.0% | 0.048 |

The 15 folds are three repeats of the same records, so the p values are somewhat too small. Only the difference from XGBoost is significant.
