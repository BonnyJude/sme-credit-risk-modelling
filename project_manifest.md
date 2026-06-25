# Project Manifest: SME Loan Risk Analysis & BI Pipeline

## 1. Project Objective
To build an end-toend credit resk assessment pripeline for Small and Medium Enterprises (SMEs). This project serves as a learning bridge transitioning into Business Intelligence (BI) and Data Engineering using relational databases.

## 2. Technical Stack
* **Data Generation:** Python, faker, numpy
* **Data Storage & Engineering:** sqlite3, SQL (Joins, Aggregations)
* **Data Science & Analytics:** pandas, matplotlib, seaborn, scikit-learn /xgboost

## 3. Steps

### Stage 1: Data Generation & database ingestion (notebooks\01_data_generation.ipynb)
**Goal:** Create a realistic, relational database environment from scratch using programmatic data generation.
* [] **Objective 1.1:** Initialize faker generator and set a random seed to ensure data generation is reproducible.
* [] **Objective 1.2:** Generate the **Firmographics Table** (sme_companies) containing baseline company profile data (names, industry sectors, registration dates).
* [] **Objective 1.3:** Generate the **Financial Records Table** (financial_records) using logical distribitions to simulate annual revenues, average bank balances, and cash floe volatility.
* [] **Objective 1.4:** Generate the **Loan History Table** (loan_history) containing loan amounts, terms, interest rates, and an engineered default_status flag based on hidden risk rules (e.g., high volatility or low revenue increases default probability).
* [] **Objective 1.5:** Establish a local connection using sqlite3 and write the generated DataFrames into three distinct tables within data/sme_credit_risk.db.
* [] **Objective 1.6:** Run basic SQL verification queries (SELECT* LIMIT 5) to confirm the schema and constraints are properly configured in the database file.

### Stage 2: Preprocessing & Feature Extraction (notebooks\02_sql_preprocessing.ipynb)
**Goal:** Act as a BI Developer / Data Engineer to query, join, and aggregate raw data into a clean analytical dataset.
* [] **Objective 2.1:** Open a connection to sme_credit_risk.db within the notebook and test pulling data into Pandas using pd.read_sql_query().
* [] **Objective 2.2:** Write complec SQL queries utilizing INNER JOIN statements to link companies with their respective financial records and loan outcomes.
* [] **Objective 2.3:** Calculate key financial risk metrics directly within the SQL query using mahtematical operations (e.g., calculating a proxy for a business's leverage by comparing total debt to annual revenue).
* [] **Objective 2.4:** Calculate the company "vintage" (age of the business at the time of the loan) using SQL date/time functions on the registration date.
* [] **Objective 2.5:** Filter out any intentionally injected anomalous rows or missing data fields using SQL WHERE clauses.
* [] **Objective 2.6:** Export the final consolidated query results into a structured Pandas DataFrame (report_df) and save it as a baseline file for the next phase.

### Stage 3: Exploratory Data Analysis & Predictive Modelling (0notebooks\3_eda_and_modelling.ipynb)
**Goal:** Discover the hidden risk patterns through visual reporting and train a machine learning model to predict default risks.
* [] **Objective 3.1:** Inspect the structured report_df for data types, missing values, or distribution imbalances, handling any final preprocessing.
* [] **Objective 3.2:** Conduct Business Intelligence EDA by buildign visualisations (e.g., default rates broken down by industry sector or business age) to uncover the risk rules.
* [] **Objective 3.3:** Split the dataset into training and testing sets, ensuring proper stratification since loan defaults are typically imbalanced (fewer defaults than non-defaults).
* [] **Objective 3.4:** Set up a baseline classification pipeline (such as Logistic Regression for interpretability) followed by a tree-based ensemble model (like XGBoost or Random Forest) to capture non-lnear relationships.
* [] **Objective 3.5:** Evaluate the models using BI-focused classification metris: Precision (to minimize false approvals), Recall (to catch as many defaults as possible), and ROC-AUC.
* [] **Objective 3.6:** Unpack the model's decision-making process using feature importance plots to identify the top driving indicators of SME loan default.
