# Extension: Updated Dataset

These notebooks use the updated workbook the collaborators sent on 16 Dec 2026 (1,135 records: 93 added, 48 corrected, with orbital and nasal circumference). That workbook was mainly for the collaborators' own craniofacial classification work, so the project's main results stay on the original 1,042 records (`notebooks/01` to `notebooks/30`). This work is kept for future work and possible publication.

The workbook is read by `dataset.load_updated_dataset()` and must sit next to the original one, outside the repository: `Orbital_Nasal_Craniofacial_Updated_Objective1_2026-12-16.xlsx`.

| Notebook | Question | Results |
| --- | --- | --- |
| 30 | How do the final models score on the updated data, with 4 inputs and with 4 + the two circumferences? | `results/updated_dataset_final_models` |
| 31 | Fair tuning of every model for 6 inputs, and of the classical models for 4 inputs | `results/fair_model_tuning` |
| 32 | Feature ablation for the 6-input QCNN | `results/feature_ablation` |
| 33 | Fairness by ethnicity and age on the updated data | `results/fairness_updated_dataset` |
| 34 | Circuit designs for the 6-input QCNN | `results/six_input_circuit_designs` |
| 35 | Fair tuning and test with 4 inputs + nasal circumference only | `results/nasal_circumference` |
| 36 | The tuned 4-, 5- and 6-input models on 15 new test folds (seeds 201 to 203), no retuning | `results/new_test_folds` |

Run them in order from `extension/notebooks`; each reads the one before it. They also read some results of the main notebooks (18 to 28).

Main findings:

- With the same 4 inputs, the extra 93 records did not change accuracy (QCNN 77.1% vs 77.4%), but 63 of them are female and female recall rose.
- Adding orbital and nasal circumference raised every model by 5 to 8 points of macro F1 (QCNN 82.7% accuracy with 6 inputs after tuning).
- After fair tuning, the QCNN showed no significant difference from logistic regression, CNN or MLP with 4 or 6 inputs.
- No input could be removed and no other circuit design passed the decision rule.
- With 6 inputs the QCNN showed no significant difference in accuracy by ethnicity or age group.
- Nasal circumference alone (5 inputs) raised every model by 1.3 to 2.2 points of macro F1 (QCNN 76.9% to 78.5%, better in 11 of 15 folds). Adding orbital circumference on top raised every model by a further 4.1 to 5.4 points, better in all 15 folds.
- On 15 new test folds (notebook 36) every model's macro F1 moved by less than 0.5 points and both circumference gains held. With 4 or 5 inputs the QCNN still showed no significant difference from logistic regression, CNN or MLP; with 6 inputs the MLP was significantly higher (83.7% vs 82.5% macro F1, p = 0.010), which on the old folds was just short of significance (p = 0.055).
