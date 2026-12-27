# Construction Cost Overrun Analysis Using Machine Learning

A beginner-friendly end-to-end Data Science & Machine Learning project in Python (Google Colab) to explore construction project cost patterns and predict **Cost Overrun Percentage (`cost_overrun_pct`)**.

## Project Overview
Construction projects frequently exceed their initial budget due to schedule delays, scope changes, material price fluctuations, and labor constraints. This project analyzes project attributes and compares regression models to estimate expected cost overrun percentage on new projects.

## Dataset & Features
The script generates and saves `construction_cost_data.csv` (200 sample projects) with the following columns:
- **Categorical Features:** `project_type` (`Residential`, `Commercial`, `Infrastructure`), `contract_type` (`Fixed Price`, `Unit Rate`, `Cost Plus`)
- **Numerical Features:** `estimated_budget_lakhs`, `planned_duration_months`, `delay_months`, `change_orders`, `material_price_hike_pct`, `labor_availability_score`
- **Excluded / Target Columns:** `project_id` (identifier), `actual_cost_lakhs` (dropped during training to prevent data leakage), and `cost_overrun_pct` (target variable)

## Workflow
1. **Dataset Creation & Saving:** Generates `construction_cost_data.csv` and loads it cleanly.
2. **Exploratory Data Analysis (EDA):** Visualizes cost overrun distribution, average overrun by project type, schedule delay vs. cost overrun, and feature correlations.
3. **Preprocessing & Train/Test Split:** Applies `StandardScaler` to numerical features and `OneHotEncoder` to categorical features inside a `ColumnTransformer`, using an 80/20 train-test split (`random_state=42`).
4. **Model Building & Evaluation:** Trains and compares **Linear Regression**, **Random Forest Regressor**, and **Gradient Boosting Regressor** using `R² Score`, `RMSE`, and `MAE`.
5. **Sample Prediction:** Predicts cost overrun percentage and estimated final cost (in Lakhs) for a sample new project.

## How to Run (Google Colab)
1. Open Google Colab and create a new notebook.
2. Paste the project code into a code cell and run it (`Shift + Enter`).
3. Inspect the EDA plots, model evaluation metrics (`R²`, `RMSE`, `MAE`), and sample prediction output.

## Repository Structure
```text
construction-cost-overrun-ml/
├── construction_cost_data.csv
├── construction_cost_overrun_analysis.ipynb
├── README.md
└── requirements.txt

