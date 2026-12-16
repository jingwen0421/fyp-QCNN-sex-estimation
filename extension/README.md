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

Run them in order from `extension/notebooks`; each reads the one before it. They also read some results of the main notebooks (18 to 28).

Main findings:

- With the same 4 inputs, the extra 93 records did not change accuracy (QCNN 77.1% vs 77.4%), but 63 of them are female and female recall rose.
- Adding orbital and nasal circumference raised every model by 5 to 8 points of macro F1 (QCNN 82.7% accuracy with 6 inputs after tuning).
- After fair tuning, the QCNN showed no significant difference from logistic regression, CNN or MLP with 4 or 6 inputs.
- No input could be removed and no other circuit design passed the decision rule.
- With 6 inputs the QCNN showed no significant difference in accuracy by ethnicity or age group.
