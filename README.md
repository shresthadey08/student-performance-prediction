# Student Performance Prediction using Machine Learning

A regression project that predicts a student's **Performance Index** from study habits and academic information.

## Project objective
Build and compare machine-learning regression models, select the best model using test-set R², save the complete preprocessing-and-model pipeline, and use it in a Streamlit app.

## Features used
- Hours Studied
- Previous Scores
- Extracurricular Activities
- Sleep Hours
- Sample Question Papers Practiced

Target: `Performance Index`

## Algorithms
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor

## Repository structure
```text
student-performance-prediction/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   └── README.md
├── models/
│   └── .gitkeep
├── reports/
│   └── .gitkeep
└── src/
    └── train_model.py
```

## 1. Get the dataset
Download `Student_Performance.csv` from:
https://www.kaggle.com/datasets/nikhil7280/student-performance

Put it in `data/Student_Performance.csv`. Check `data/README.md` for the expected columns.

## 2. Create a virtual environment (Windows)
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Train and evaluate
```bash
python src/train_model.py
```

The script:
1. Loads and checks the dataset.
2. Removes duplicate rows and rows with missing target values.
3. Splits data into training and testing sets (80/20).
4. Scales numeric columns and one-hot encodes the categorical column.
5. Trains three regression algorithms.
6. Reports MAE, RMSE and R².
7. Saves the best complete pipeline to `models/student_performance_model.pkl`.
8. Saves model comparison metrics to `reports/metrics.json`.

## 4. Run the web app
```bash
streamlit run app.py
```
Enter student information and click **Predict Performance**.

## 5. Run in Google Colab
1. Upload this repository ZIP to Colab and extract it, or create the same folders.
2. Install dependencies:
   ```python
   !pip install -r requirements.txt
   ```
3. Upload the CSV to `data/Student_Performance.csv`.
4. Train:
   ```python
   !python src/train_model.py
   ```
5. Download the model file (only after training finishes):
   ```python
   from google.colab import files
   files.download("models/student_performance_model.pkl")
   ```

**Important:** `files.download()` only works after the model has been successfully created. If you get `FileNotFoundError`, run the training cell again and check that `models/student_performance_model.pkl` exists.

## Evaluation metrics
- **MAE:** average absolute prediction error; lower is better.
- **RMSE:** gives more penalty to large errors; lower is better.
- **R²:** proportion of target variation explained by the model; closer to 1 is better.

## Limitations
The model estimates a numerical performance index based on the dataset. It does not prove causation, guarantee grades, or replace teacher assessment. Results depend on dataset quality and representativeness.

## Future improvements
- Add more student and school context features.
- Tune hyperparameters with cross-validation.
- Add visualizations and prediction history.
- Deploy the Streamlit app.

## Author
Add your name, university, course, and project guide here before publishing.
