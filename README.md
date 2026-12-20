# Student Performance Analysis — GUI Edition

## Run the GUI on Windows

1. Extract this ZIP file.
2. Open the extracted `Student_Performance_GUI` folder in VS Code.
3. Open Terminal in that folder.
4. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

5. Start the GUI:

```bash
python -m streamlit run app.py
```

A browser tab will open with the project interface. If it does not open automatically, copy the Local URL shown in the terminal (usually http://localhost:8501) into your browser.

## Features
- Load official UCI Student Performance data or upload a CSV.
- Inspect rows, columns, missing values, duplicates, and data types.
- Visualize the dataset before cleaning.
- Remove exact duplicate rows.
- Visualize after cleaning and compare grade distributions.
- Apply imputation, encoding, and scaling in model pipelines.
- Train Linear Regression and KNN.
- View regression/classification metrics and charts.
- Download the cleaned dataset.

## Notes
- The supplied `student-mat.csv` dataset is included in `Student_Performance_GUI/dataset/`, so the UCI dataset option can load it locally without downloading it.
- If the local dataset is removed, the app can download the official UCI dataset on first use, so an internet connection is then required.
- `pathlib`, `zipfile`, and `urllib` are part of Python's standard library and do not need pip installation.
- The app reports actual missing/duplicate values; it does not fabricate data issues.
- Join is not used because this dataset is a single table.
- KNN classification categories are derived from the selected numeric target. The selected target is excluded from model features to prevent target leakage.
