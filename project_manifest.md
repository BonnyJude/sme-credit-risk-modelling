## End-to-End SME Credit Risk Modelling Project Manifest
This project manifest outlines the blueprint for building a mathematically sound, end-to-end credit risk engine. The project simulates a realistic Small and Medium Enterprise (SME) lending portfolio, engineers predictive features using SQL, and builds robust machine learning models to predict default probabilities.
## High-Level Success Criteria


| Metric | Target |
| :--- | :--- |
| **Total Portfolio Volume** | 10,000 unique companies |
| **Target Default Rate** | 8–10% (Traditional Bank) |
| **Baseline Performance (Logistic Regression)** | ROC-AUC \ge 0.80 (Gini \ge 0.60) |
| **Advanced Performance (XGBoost / LightGBM)** | ROC-AUC \ge 0.88 (Gini \ge 0.76) |
| **Feature Parameters** | 15–20 Observable Drivers | 2–3 Hidden Simulation Variables |
| **Data Integrity & Calibration** | Zero target leakage | Well-calibrated probability curves |


## Notebook 1: Synthetic Data Generation (Python)
**Goal:** Create a realistic synthetic credit portfolio that replicates the performance and risk distribution of a commercial bank's SME lending book.
### Objectives & Implementation Layers
 * **Layer 1: Schema & Framework Design**
   * Define the structural schema for all observable features to ensure downstream compatibility.
 * **Layer 2: Hidden Variable Simulation**
   * Establish 3 latent variables: **Business Quality**, **Management Quality**, and **Economic Sensitivity**. These variables drive the simulation but will be excluded from the final machine learning dataset.
 * **Layer 3: Company Profile Generation (Step 1)**
   * Generate 10,000 firms with features: Company ID, Company Name, Industry Sector, Geopolitical Zone, Registration Date, and Business Age.
 * **Layer 4: Financial Statement Generation (Step 2)**
   * Simulate two years (2024–2025) of economically consistent financial metrics correlated via the hidden latent variables:
     * Annual Revenue & Revenue Growth
     * Total Debt & Average Bank Balance
     * Operating Margin, Current Ratio, & Interest Coverage Ratio (ICR)
     * Cash Flow Volatility
 * **Layer 5: Loan Application & Underwriting Engine (Steps 3 & 4)**
   * Generate application profiles: Loan Amount, Term, Estimated Monthly Payment, Loan-to-Revenue Ratio, and Interest Rate.
   * Construct a continuous scoring model driven by 14–16 weighted continuous observable metrics.
   * Pass the continuous credit score through a logistic function (Sigmoid) to generate a true **Probability of Default (PD)**, resolving the final default state via a Bernoulli trial.
 * **Layer 6: Statistical Calibration & Export (Step 5)**
   * Calibrate the portfolio default rate using the logistic intercept as the primary tuning parameter.
   * Export data into a structured SQLite database with three core tables: sme_companies, financial_records, and loan_history.
## Notebook 2: SQL Feature Engineering
**Goal:** Cleanse, join, and transform raw database tables to reconstruct the underwriting engine's logical drivers without exposing hidden simulation variables.
### Objectives & Engineered Features
 * **Objective:** Extract records from SQLite and use robust relational queries to build analytical data pipelines while strictly avoiding target leakage.
 * **Feature Engineering Checklist:**
   1. **Leverage & Coverage:** Debt-to-Revenue, Loan-to-Revenue, Coverage, Cash-to-Debt, Current, and Interest Coverage Ratios.
   2. **Operational Metrics:** Revenue Growth, Operating Margin, Business Vintage, and Revenue per Year in Operation.
   3. **Risk & Macro Disaggregation:** Sector Risk Flag, Regional Risk Flag, Volatility Category, Revenue Size Bucket, and Loan Size Bucket.
   4. **Trend & Trajectory:** Net Debt Change over the 2-year window, Estimated Monthly Payments, and justified interaction terms.
## Notebook 3: Machine Learning & Evaluation
**Goal:** Train, evaluate, and interpret predictive models to classify borrower defaults, validating their ranking power and statistical calibration against the simulator's ground truth.
### 1. Exploratory Data Analysis (EDA)
 * Assess class balance profiles.
 * Construct a feature correlation matrix to evaluate multicollinearity.
 * Analyse distribution anomalies across continuous variables.
 * Calculate historical default rates segmented by industry sector and geographic region.
### 2. Preprocessing & Pipeline Architecture
 * Partition data into clean train/test splits.
 * Apply one-hot encoding for categorical variables.
 * Implement feature scaling (essential for the Logistic Regression baseline).
 * Encapsulate transformations inside repeatable pipeline objects.
### 3. Model Training & Selection
 * **Model 1: Logistic Regression** — Baseline scorecard providing high interpretability.
 * **Model 2: Random Forest** — Serves as a conceptual middle ground, demonstrating the ensemble bagging effect without sequential boosting complexity.
 * **Model 3: XGBoost** — Advanced tree ensemble capturing complex non-linear interactions.
 * **Model 4: LightGBM** — Highly efficient gradient boosting implementation to compare head-to-head with XGBoost on tabular training speed and performance.
### 4. Credit Risk Evaluation Metrics
 * **Discrimination & Ranking Metrics:**
   * **ROC-AUC & Precision-Recall (PR) Curves**
   * **Gini Coefficient:** Calculated as 2 \times \text{AUC} - 1 to align with standard banking benchmarks.
   * **Kolmogorov-Smirnov (KS) Statistic:** Measuring the maximum vertical separation between the cumulative distributions of defaults and non-defaults.
 * **Operational Classification Metrics:**
   * Confusion Matrix, Precision, Recall, and F1-Score.
### 5. Probability Calibration Check
 * **Objective:** Verify that the predicted probabilities align with actual default frequencies.
 * **Implementation:** Construct a **Reliability Diagram** by plotting predicted probabilities against actual default rates across binned intervals. Because the simulator generates true underlying PDs, this step explicitly audits whether the models are well-calibrated rather than just highly predictive rankers.
### 6. Model Explainability & Transparency
 * Extract and translate Logistic Regression coefficients into traditional risk weights.
 * Map global feature importances for tree-based models (Random Forest, XGBoost, LightGBM).
 * Compute local and global **SHAP values** to audit decision transparency and ensure logical consistency with the original data generation rules.