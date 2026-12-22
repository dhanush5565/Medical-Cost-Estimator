# Medical Cost Estimator (Python Mini Project)

A beginner-friendly machine-learning project that estimates an example insurance charge from **age, BMI and smoking status** using **Random Forest Regression**.

> **Important:** This project is for learning and demonstration only. It is not a medical tool, a real hospital-cost calculator, or an insurance quote. The included CSV is a **synthetic teaching dataset**, created for this project; its values are not actual patient or insurer records. The output is shown in illustrative USD-style units.

## 1. Project files

```text
Medical_Cost_Estimator/
├── app.py                       # Streamlit user interface
├── model_utils.py               # Data preparation, training and prediction
├── train_model.py               # Train and save the ML model
├── requirements.txt              # Required Python packages
├── run_windows.bat               # Optional Windows setup launcher
├── README.md                     # This guide
├── data/
│   └── insurance_sample.csv      # Synthetic example dataset
└── models/                       # Trained model files are created here
```

## 2. Requirements

- Python 3.10 or newer
- Visual Studio Code
- VS Code Python extension
- Internet connection for installing Python packages the first time

## 3. Run in VS Code (Windows)

1. Download and extract `Medical_Cost_Estimator.zip`.
2. Open VS Code.
3. Select **File → Open Folder** and choose the extracted `Medical_Cost_Estimator` folder.
4. Open **Terminal → New Terminal**.
5. Create a virtual environment:

   ```powershell
   python -m venv .venv
   ```

6. Activate it:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, use Command Prompt terminal and run:

   ```bat
   .venv\Scripts\activate.bat
   ```

7. Install the packages:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

8. Train the model (optional; the app can train automatically on first launch):

   ```bash
   python train_model.py
   ```

9. Start the app:

   ```bash
   streamlit run app.py
   ```

10. A local browser tab opens. Enter age, BMI and smoking status, then click **Estimate cost**.

### Easy Windows option

You can also double-click `run_windows.bat`. It creates a virtual environment, installs packages and launches the app. If Windows prevents the script from running, follow the terminal steps above.

## 4. How the project works

1. **Dataset:** Reads example rows from `data/insurance_sample.csv`.
2. **Input features:** Uses age, BMI and smoker status.
3. **Preprocessing:** Converts the yes/no smoking value into numeric model features using One-Hot Encoding.
4. **Training:** Splits the data into 80% training data and 20% testing data.
5. **Regression:** A Random Forest Regressor learns patterns between the input features and the example charge.
6. **Evaluation:** Reports Mean Absolute Error (MAE) and R² on the test set.
7. **Prediction:** The Streamlit page accepts new values and displays a predicted example charge.

## 5. Technologies used

- Python
- Pandas
- Scikit-learn
- Joblib
- Streamlit

## 6. Dataset columns

| Column | Meaning |
|---|---|
| age | Age in years |
| bmi | Body Mass Index value |
| smoker | `yes` or `no` |
| charges | Synthetic target value for model practice |

The dataset is generated with a fixed random seed so the project is reproducible. It is not suitable for real-world decisions.

## 7. Common problems

- **`python` is not recognized:** Install Python and select the option to add Python to PATH, then restart VS Code.
- **`streamlit` is not recognized:** Activate `.venv` and run `pip install -r requirements.txt` again. You can also use `python -m streamlit run app.py`.
- **Module not found:** Confirm the VS Code terminal is in the project folder and the virtual environment is activated.
- **App not opening:** Run `python -m streamlit run app.py` and open the local URL printed in the terminal.

## 8. Mini-project presentation points

**Title:** Medical Cost Estimator Using Machine Learning

**Objective:** To build a simple regression model that estimates an illustrative insurance charge from age, BMI and smoking status.

**Algorithm:** Random Forest Regression.

**Output:** A predicted example insurance charge and basic model evaluation scores.

**Future enhancement:** Add more input fields, compare Linear Regression with Random Forest, and use a properly licensed, verified dataset before any research beyond classroom demonstration.
