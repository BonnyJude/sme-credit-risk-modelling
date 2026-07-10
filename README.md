# Nigerian SME Credit Risk Modelling: End-to-End Predictive Engine

This repository contains a mathematically sound, end-to-end credit risk modelling pipeline. It simulates a realistic Small and Medium Enterprise (SME) lending portfolio in Nigeria, engineers predictive credit features using SQL, and trains robust machine learning models to predict default probabilities.

***

## Project Overview

This project provides a realistic blueprint for building and auditing credit risk scorecards. It replicates the risk dynamics and economic environment of commercial bank lending to Small and Medium Enterprises (SMEs) in Nigeria.

### Why the Nigerian SME Lending Context?
Lending to SMEs in Nigeria is a high-stakes, high-yield business. This setting was chosen to ground the simulator in a complex, volatile real-world credit environment:
* **Interest Rate Environment:** SME commercial loans in Nigeria consist of high risk-based pricing, typically ranging between **18% and 32% per annum**, driven by macroeconomic volatility and high structural costs.
* **Geopolitical Risk Zones:** Economic activity and security conditions vary drastically across Nigeria's **six geopolitical zones**, creating distinct geographic risk tiers.
* **Diverse Economic Sectors:** The portfolio models 10 different industry sectors—ranging from low-risk utilities to high-risk agricultural and oil service firms—each experiencing unique microeconomic headwinds.

Rather than using random noise, this project builds a credit portfolio simulator from first principles, ensuring complete **internal economic consistency**. It offers a clear, pedagogical pathway for data professionals transitioning into credit risk analytics, quantitative finance, or database engineering.

***

## The Core Design Philosophy

The project is built on strict data engineering and financial principles to ensure a realistic simulation and prevent target leakage.

```mermaid
graph TD
    A[Latent Variables: Business Quality, Management Quality, Economic Sensitivity] --> B[Raw Demographics & Financials]
    B --> C[Underwriting Engine: Weighted Score]
    C --> D[True Probability of Default]
    D --> E[Bernoulli Trial]
    E --> F[Default Flag target variable]
    B --> G[(SQLite Database Layer)]
    F --> G
    G --> H[SQL Analytical Feature Layer]
    H --> I[Machine Learning Models]
    style A fill:#f9f,stroke:#333,stroke-width:2px
    style G fill:#bbf,stroke:#333,stroke-width:2px
```

### 1. Latent Variables (The Ground-Truth Drivers)
To replicate real-world credit dynamics, we simulate three hidden latent variables:
1. **Business Quality:** Underlying business model resilience.
2. **Management Quality:** Operational execution and governance strength.
3. **Economic Sensitivity:** Vulnerability to national macroeconomic shocks.

These latent variables generate and correlate all observable financial statements. However, by deliberate architectural design, **they are never written to the SQLite database**. In the real world, a credit analyst cannot directly query a borrower’s "Management Quality" as a database column; they must infer it from observable proxies (e.g., margins, vintage, revenue growth). Excluding these variables forces our models to learn solely from realistic, observable features.

### 2. Underwriting Engine & The Sigmoid Mapping
The underwriting engine calculates a continuous credit score by applying a weighted linear sum to 14 observable metrics. This credit score is then passed through a logistic function (Sigmoid) to generate a true **Probability of Default (PD)**. The final default state ($0$ or $1$) is resolved via a Bernoulli trial ($PD$ vs. Random Uniform Draw). This design allows us to audit model probabilities against the *true* underlying default probabilities, a luxury rarely available in real-world credit projects.

### 3. Financial and Internal Consistency
Features are not sampled independently; they are derived systematically to prevent economic contradictions. For example, the **Interest Coverage Ratio (ICR)** is calculated directly from revenue, operating margin, debt size, and interest rate. This ensures a firm with high debt and low margins cannot accidentally be simulated with a strong interest coverage position.

### 4. Separation of Storage and Feature Layers
We enforce a strict boundary between:
* **Raw Storage Layer:** Raw transactional tables representing database records at application time.
* **Analytical Feature Layer:** Restructuring, cleaning, and aggregating raw records using SQL into a single wide analytical dataset.

This structure replicates production banking pipelines, where SQL transformations convert raw ledger entries into training features while auditing and preventing target leakage.

***

## Project Architecture

The pipeline consists of three sequential Jupyter notebooks that must be run in order:

```
[Notebook 1: Data Generation] ---> [nigerian_sme_credit.db]
                                           |
                                           v
[Notebook 3: Machine Learning] <--- [sme_features.csv] <--- [Notebook 2: SQL Features]
```

### The Three-Notebook Pipeline
1. **[01_data_generation.ipynb](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/notebooks/01_data_generation.ipynb):** Generates 10,000 synthetic company profiles, simulates two years of financial history (2024–2025), executes the underwriting engine, runs Bernoulli trials for loan default flags, and exports the data to a SQLite database.
2. **[02_sql_feature_engineering.ipynb](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/notebooks/02_sql_feature_engineering.ipynb):** Cleanse, joins, and aggregates the database tables using a layered Common Table Expression (CTE) query to generate a wide analytical dataset of engineered credit features.
3. **[03_eda_and_ml.ipynb](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/notebooks/03_eda_and_ml.ipynb):** Performs Exploratory Data Analysis, sets up preprocessing pipelines, trains baseline and advanced predictive models, evaluates discrimination and calibration, and extracts SHAP-based feature explanations.

### Database Tables in `nigerian_sme_credit.db`
* **`sme_companies`:** Basic company profile demographics (sector, zone, registration date, business age).
* **`financial_records`:** Financial statements (revenue, growth, debt, balance, operating margin, current ratio, ICR, cash volatility) for years 2024 and 2025.
* **`loan_history`:** Loan terms (amount, rate, term, estimated monthly payment) and the historical loan performance target variable (`default_flag`).
* **`simulation_diagnostics`:** Contains the true latent variables and the simulator's true underlying `probability_of_default`. This table is strictly isolated from features to prevent target leakage and is used only in Notebook 3 for calibration audits.

### Centralised Project Configuration
All global project variables (seeds, paths, portfolio size, default targets) are centralised in [config.py](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/config/config.py) for easy pipeline tuning.

***

## Dataset Summary

The simulated portfolio models a traditional commercial bank's SME credit portfolio:
* **Total Volume:** 10,000 unique companies, 20,000 yearly financial records, and 10,000 loan outcomes.
* **Portfolio Default Rate:** **9.45%** (falling within the traditional banking target range of 8% to 10%).

![Class Balance](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/reports/figures/nb3_01_class_balance.png)

* **Industry Sectors:** 10 sectors categorised into risk classes:
  * *Low Risk (0):* Healthcare & Pharmaceuticals, Education
  * *Medium-Low Risk (1):* Technology & Telecoms
  * *Medium Risk (2):* Retail & Wholesale Trade, Transportation & Logistics, Manufacturing
  * *Medium-High Risk (3):* Construction & Real Estate
  * *High Risk (4):* Agriculture & Agro-processing, Hospitality & Food Service, Oil & Gas Services
* **Geopolitical Zones:** 6 geographic zones with distinct risk classes:
  * *Low (0):* South West (economic hub, lowest default risk)
  * *Medium-Low (1):* South East
  * *Medium (2):* South South, North Central
  * *High (3):* North West
  * *Very High (4):* North East (highest structural default risk)

![Default Rates by Sector and Region](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/reports/figures/nb3_02_default_rates.png)

* **Borrowing and Revenue Limits:**
  * *Annual Revenue:* ₦5M to ₦500M (micro to medium-sized enterprises).
  * *Loan Size:* ₦1M to ₦100M.
  * *Interest Rates:* 18% to 32% (risk-based pricing, set dynamically based on sector and zone risk classes).
* **Financial Horizon:** Covers years 2024 (historical context) and 2025 (current loan application year). 2024 revenue growth is recorded as `NULL` by design as no 2023 financial baseline was simulated, reflecting realistic database constraints.

![Feature Distributions](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/reports/figures/nb3_03_distributions.png)

***

## Feature Engineering

The feature layer constructed in [02_sql_feature_engineering.ipynb](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/notebooks/02_sql_feature_engineering.ipynb) generates a wide table of shape **(10000, 34)** containing 30 feature variables, 2 demographic strings, 1 identifier, and the target variable. Out of the 30 features, 14 are raw columns and 16 are engineered indicators.

![Feature Correlation Matrix](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/reports/figures/nb3_04_correlation.png)

### The Common Table Expression (CTE) Query Chain
The SQL script is structured as a logical pipeline:
1. **`base`:** Joins demographics, loan history, and the 2025 financials (the decision-basis year) into a single row per company.
2. **`financials_2024`:** Isolates the historical 2024 financials to compute year-on-year trends.
3. **`computed`:** Derives financial ratios, lifetime growth metrics, and logarithmic revenue size scaling.
4. **`risk_encoded`:** Maps sector and zone strings to ordinal risk integers and high-risk flags.
5. **`bucketed`:** Groups continuous metrics (revenue, loan size, volatility) into operational bins.
6. **`interactions`:** Builds compounding risk interactions.

### Key Engineered Features and Economic Rationale
* **`debt_to_revenue` (Leverage):** Measures the ratio of total debt to annual revenue. This serves as the primary leverage check for bank credit analysts.
* **`debt_service_ratio` (Repayment Burden):** Compares the monthly loan payment to monthly revenue. It captures flow-to-flow repayment capacity, which is more sensitive to monthly cash flow constraints than static balance sheet ratios.
* **`cash_to_debt_ratio` (Liquidity Buffer):** Compares cash reserves to debt. Values above 1.0 indicate the firm holds cash exceeding its debt obligations.
* **`revenue_per_year_in_operation` (Operational Efficiency):** Computes lifetime revenue generation efficiency, helping differentiate younger fast-growth firms from older stagnating entities.
* **`leverage_volatility_interaction` (Compounding Risk):** Represents the product of leverage and cash flow volatility. While a highly leveraged firm with stable cash flows can service its debt, a volatile cash flow structure makes that same leverage ratio dangerous. This interaction captures that non-linear risk.
* **`sector_zone_risk_interaction` (Structural Risk):** Multiplies sector risk and zone risk. It isolates compounded regional headwinds, such as an Oil & Gas service firm operating in the North East.

### SQLite Infrastructure and Auditing
SQLite does not possess a native logarithm function. To support logarithmic feature scaling, Python's `math.log` was registered dynamically in the SQLite database connection using Python's `conn.create_function("LOG", 1, math.log)`. 

A leakage audit is run at the end of the query to guarantee no diagnostic simulation variables accidentally leaked into the training features.

***

## Models Trained

Four classification models were built in [03_eda_and_ml.ipynb](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/notebooks/03_eda_and_ml.ipynb):
1. **Logistic Regression (LR):** The baseline linear model.
2. **Random Forest (RF):** Serves as an ensemble bagging baseline.
3. **XGBoost (XGB):** Tree-based gradient boosting using leaf-wise growth.
4. **LightGBM (LGBM):** Tree-based gradient boosting optimized for speed.

### Class Imbalance Handling
Because default rates are low (~9.45%), we address class imbalance to avoid conservative predicting:
* *Logistic Regression & Random Forest:* Handled using the built-in `class_weight='balanced'` parameter.
* *XGBoost & LightGBM:* Handled using `scale_pos_weight`, set to the ratio of negative to positive training samples ($\approx 9.58$).

### Pipeline Preprocessing and Feature Sets
To prevent data leakage during preprocessing, features are transformed inside `scikit-learn` Pipeline objects. Preprocessing and feature representation differ between linear and tree models:

| Dimension | Linear Model (Logistic Regression) | Tree Models (RF, XGB, LGBM) |
| :--- | :--- | :--- |
| **Numeric Treatment** | Standardised (`StandardScaler`) | Passthrough (unscaled) |
| **Categorical Treatment**| One-Hot Encoded (`OneHotEncoder`) | Ordinal Risk Encoded (compact mapping) |
| **Risk Encodings** | Excluded (avoids multicollinearity) | Included (`sector_risk_numeric`, `zone_risk_numeric`) |

***

## Results

Below is the complete metrics table evaluated on the out-of-sample test set (2,000 companies):

| Model | ROC-AUC | Gini | KS Statistic | PR-AUC | Precision | Recall | F1 Score | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.8196** | **0.6391** | **0.4870** | **0.3845** | 0.2148 | **0.7672** | 0.3356 | 0.1853 |
| **Random Forest** | 0.8071 | 0.6143 | 0.4805 | 0.3768 | 0.2857 | 0.5820 | **0.3833** | 0.1257 |
| **XGBoost** | 0.7803 | 0.5606 | 0.4225 | 0.3339 | **0.3535** | 0.4021 | 0.3762 | **0.0946** |
| **LightGBM** | 0.7797 | 0.5595 | 0.3963 | 0.2901 | 0.2989 | 0.4127 | 0.3467 | 0.1060 |

![ROC and Precision-Recall Curves](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/reports/figures/nb3_05_roc_pr_curves.png)

![Confusion Matrices](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/reports/figures/nb3_06_confusion_matrices.png)

### Target Performance Review
* **Logistic Regression:** Easily achieved the baseline target of $\ge 0.80$, finishing at **0.8196** (Gini **0.6391**).
* **Tree Models:** Missed the target of $\ge 0.88$, peaking at **0.7803** (XGBoost).

### Why Did Trees Underperform the Baseline?
In credit modelling, tree ensembles are typically expected to outperform linear models. In this project, the opposite occurred. This is a mathematically sound, explainable result:
1. **Linear Underlying Structure:** The underwriting engine's score calculation is a weighted linear sum of standardised variables. Because this linear score is passed through a sigmoid function to compute default probability, the underlying data-generating process is *strictly logistic*.
2. **Functional Boundary Mismatch:** Logistic Regression approximates this functional form almost perfectly. Tree models attempt to approximate a smooth, continuous linear boundary using piecewise axis-aligned splits, which is structurally less efficient.
3. **No Feature Bottleneck:** To audit this mismatch, tree models were retrained using One-Hot Encoded strings instead of ordinal numeric risks. XGBoost's AUC moved insignificantly from **0.7803** to **0.7876**, verifying that feature representation was not the limiting factor. The functional form mismatch explains the performance gap.

### Standout Analytical Finding: Ranking vs. Calibration
Comparing the models' predicted default probabilities against the simulator's true underlying probabilities revealed a significant credit risk trade-off:

```
Logistic Regression (Better Ranker)  ---> AUC: 0.820 | MSE vs True PD: 0.117 (Poorly Calibrated)
XGBoost (Better Probability-Estimator) ---> AUC: 0.780 | MSE vs True PD: 0.027 (Highly Calibrated)
```

* **Logistic Regression** is the superior ranker (higher AUC). However, its absolute predicted probabilities deviate significantly from the true underlying default probabilities (**MSE = 0.1168**). This occurs because using `class_weight='balanced'` aggressively shifts predicted probabilities upward to maximise recall, damaging probability calibration.
* **XGBoost** has weaker ranking power (lower AUC), but its predicted probabilities track the true underlying default probabilities very closely (**MSE = 0.0266**).
* **Operational Consequence:** Banks require **ranking** to set automated approval/rejection thresholds. However, they require **calibrated probabilities** for pricing loans, setting capital reserves (loss provisioning), and calculating expected loss. Using Logistic Regression with balanced weights for expected loss calculations would severely overestimate default risk, showing the importance of auditing both metrics.

![Probability Calibration Reliability Diagram](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/reports/figures/nb3_10_calibration.png)

All four models show a strong correlation against the true underlying PD (Pearson $r \ge 0.79$), confirming they successfully extracted the risk signal from the features.

***

## Explainability and Decision Auditing

We extract and compare explanation signals across the models to ensure alignment with banking rules.

### 1. Logistic Regression Coefficients
Because numeric features were standardised during preprocessing, we can compare coefficients directly:
* **Protective Factors (Reduce Default Risk):** Operating Margin (-0.44) and Hospitality & Food Service sector (-0.32). Technology & Telecoms sector (-2.36) exhibits the strongest protective signal.
* **Risk Factors (Increase Default Risk):** Retail & Wholesale Trade (+0.63), High-Risk Sector flag (+0.53), Transportation & Logistics sector (+0.52), Manufacturing sector (+0.51), Debt-to-Revenue (+0.36), and Loan-to-Revenue ratio (+0.31).

![Logistic Regression Coefficients](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/reports/figures/nb3_07_lr_coefficients.png)

### 2. XGBoost Feature Importance (Gain)
We measure XGBoost feature importance using **Gain** (the average improvement in loss when a feature is used for a split). Gain is more valuable than frequency (weight) or coverage for credit risk because it reflects the quality of decisions made on split boundaries:
1. `leverage_volatility_interaction` (0.093)
2. `high_risk_sector_flag` (0.086)
3. `interest_coverage_ratio` (0.083)

![XGBoost Feature Importance](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/reports/figures/nb3_08_xgb_importance.png)

### 3. SHAP (SHapley Additive exPlanations)
We compute SHAP values for the XGBoost model to provide local and global explanations:
* **Global Importance:** Confirm that the interaction term `leverage_volatility_interaction`, `high_risk_sector_flag`, and `interest_coverage_ratio` dominate model decisions.
* **Beeswarm Interpretation:** Shows directionality. For example, high values of `leverage_volatility_interaction` (red dots) push the SHAP value positive (increasing risk), while high values of `interest_coverage_ratio` (red dots) push the SHAP value negative (reducing risk), confirming the model has learned logical financial behaviours.

![SHAP Beeswarm Explanation](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/reports/figures/nb3_09_shap.png)

***

## Known Limitations

* **Linear Simulator:** The simulator's underwriting engine is linear by design, giving Logistic Regression a structural advantage. In real-world banking datasets, the true risk boundaries are unknown and likely non-linear.
* **No Hyperparameter Tuning:** All models were trained using default or basic configuration settings. Applying cross-validated tuning (e.g., Optuna) would likely improve tree models.
* **No Rejection Selection Bias Filter:** The dataset models all loan applicants. In real banks, the worst applicants are rejected and never observed (selection bias), which is not captured here.
* **Relying on Bernoulli Seeds:** The 9.45% default rate represents random Bernoulli draws. Different seeds will produce slight default rate variations.
* **No Temporal Validation:** The train/test split was completed randomly. In production, a time-based out-of-time (OOT) test split is preferred.

***

## Potential Extensions

1. **Hyperparameter Optimisation:** Introduce systematic grid search or Optuna to optimise model parameters.
2. **Asymmetric Cost Optimisation:** Implement threshold tuning based on the cost of credit defaults (false negatives are significantly more expensive than false positives).
3. **Scorecard Calibration (Notebook 4):** Group continuous variables into bins, calculate Weight of Evidence (WoE) and Information Value (IV), and construct a classic banking points-based scorecard.
4. **Rejection Inference:** Simulate rejected applications and infer their performance to train a model that corrects for selection bias.
5. **Multiple Loan Vintages:** Expand the simulator to generate multi-year lending cohorts to track default rates over time.

***

## How to Run

### Prerequisites
Install the dependencies listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### Execution Order
Run the notebooks in the following order:
1. Run **[01_data_generation.ipynb](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/notebooks/01_data_generation.ipynb)**: Generates the raw data and saves it to [nigerian_sme_credit.db](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/data/nigerian_sme_credit.db).
2. Run **[02_sql_feature_engineering.ipynb](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/notebooks/02_sql_feature_engineering.ipynb)**: Reads the database tables and outputs the engineered features table to [sme_features.csv](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/data/sme_features.csv).
3. Run **[03_eda_and_ml.ipynb](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/notebooks/03_eda_and_ml.ipynb)**: Imports the features and runs the EDA, machine learning training, and model evaluations.

### Tuning the Portfolio
To modify the size or seed of the portfolio, update [config.py](file:///C:/Users/PC-USER/Downloads/sme-credit-risk-modelling/config/config.py):
* `RANDOM_SEED`: Change to generate a different, equally valid credit portfolio.
* `N_COMPANIES`: Scale up (e.g., to 100,000) for a larger dataset, or down (e.g., to 1,000) for faster development testing.
* `TARGET_DEFAULT_RATE`: Adjust the baseline default target. Changing this seed will shift the portfolio default rate slightly from 9.45% due to new Bernoulli draws.

***

## Project Structure

```
sme-credit-risk-modelling/
├── config/
│   ├── config.py              # Centralised collaborator instructions and guidelines
├── data/
│   ├── nigerian_sme_credit.db # SQLite database storing demographic and financial tables
│   └── sme_features.csv       # SQL-engineered analytical training features
├── notebooks/
│   ├── 01_data_generation.ipynb # Notebook 1: Synthetic data generation
│   ├── 02_sql_feature_engineering.ipynb # Notebook 2: Common Table Expression feature logic
│   └── 03_eda_and_ml.ipynb    # Notebook 3: Preprocessing, modelling, explainability
├── reports/
│   └── figures/               # Saved diagnostic plots (nb3_01.png to nb3_10.png)
├── README.md                  # Comprehensive portfolio documentation (this file)
|
└── requirements.txt           # Required Python packages
```

***

## References

* **Claude Sonnet 4.6 (Anthropic, 2025)**  
  Used as an AI collaborator to assist with project scaffolding, SQL feature engineering, pipeline debugging, and interpretation.  
  *Anthropic. (2025). Claude Sonnet 4.6 [Large language model]. https://www.anthropic.com*

* **SHAP Library**  
  Lundberg, S. M., & Lee, S. I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems, 30 (NeurIPS 2017).* https://github.com/shap/shap

* **Nigerian SME Default Rate Baseline Justification**  
  The 8–10% target default rate is grounded in commercial realities. While the overall Nigerian banking sector Non-Performing Loan (NPL) ratio was reported at 3.9% to 5.1% across 2024 (CBN, 2024; World Bank, 2024), this blended average includes large corporate and secured lending portfolios. SME lending portfolios consistently show higher NPL rates due to collateral constraints and sensitivity to macroeconomic headwinds (Aina & Emeto, 2024).  
  * *Central Bank of Nigeria. (2024). Credit Conditions Survey Report, Q4 2024. https://www.cbn.gov.ng/Out/2025/STD/DEC%202024%20CCS%20REPORT.pdf*
  * *World Bank. (2024). Nigeria Development Update. https://businessday.ng/companies/article/non-performing-loans-in-banks-hit-5-1-world-bank/*
  * *Aina, K., & Emeto, T. (2024). Non-performing loans and SME lending in Nigeria. Journal of Small Business Finance. Referenced in: ResearchGate (2026). Impact of Loan Defaults on Banks Performance in Nigeria. https://www.researchgate.net/publication/400930995*