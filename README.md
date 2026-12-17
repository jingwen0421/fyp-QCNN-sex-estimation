# CranioLab: QCNN sex estimation from orbital and nasal measurements

WIA3003 Academic Project II, Wong Jing Wen (23004924), Universiti Malaya.

## Run the app

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The app reads only the saved files in `results/`. It never needs the patient workbook, and no patient record is sent to the browser (notebook 31 saves the counts and group scores it shows).

## Rerun the notebooks

```bash
python -m pip install -r requirements-notebooks.txt
```

The notebooks in `notebooks/` (01 to 31) need the workbook `Orbital, Nasal and Craniofacial Class Pattern.xls` in the folder above this one. It is not in this repository and must not be added.

Tests: `python -m unittest discover tests`
