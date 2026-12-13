# Credit Risk Scorecard: Probability of Default

A **bank-style credit scorecard** that predicts whether a borrower will become 90+ days delinquent within two years, and turns the model into a transparent **points-based credit score**. It is validated with the metrics banks use (AUC, Gini, KS, PSI, calibration) and benchmarked against XGBoost. Includes a **Streamlit app** that scores applicants and simulates lending cut-offs.

**Live demo:** _add your Streamlit Cloud link here_

## Business problem
Lenders must approve good borrowers and reject risky ones, and they must be able to **explain every decision** to customers and regulators. A Weight-of-Evidence (WoE) logistic scorecard is the industry standard because each point in the score can be traced to a specific characteristic.

## Dataset
[Give Me Some Credit (Kaggle)](https://www.kaggle.com/c/GiveMeSomeCredit): 150,000 borrowers, 10 features (revolving utilisation, age, past-due history, debt ratio, income, credit lines, dependents). Default rate is 6.7%.

## Approach
1. **Data quality**: 96/98 placeholder codes in the past-due counts, 20% missing income (where the debt ratio then holds absolute debt), extreme outliers. Each is handled with a dedicated *Missing* bin rather than imputation.
2. **Stratified 70/30 split**: bins are learned on the training data only, to avoid leakage.
3. **WoE binning** (own implementation in `scorecard.py`): quantile bins merged until every bin holds ≥ 5% of borrowers with a **monotonic** default rate (U-shapes only where the data shows them)
4. **Information Value** for feature ranking (IV ≥ 0.02) plus a VIF check
5. **Logistic regression** on WoE features with a coefficient-sign check and significance-based selection, giving a 9-variable scorecard
6. **Score scaling**: base score 600 at 50:1 odds, PDO = 20 (+20 points doubles the odds of repaying)
7. **Validation**: AUC, Gini, KS, ROC and KS charts, risk grades A–G, calibration, PSI
8. **Cut-off strategy**: approval rate vs bad rate trade-off
9. **Benchmark**: XGBoost challenger model

## Results (45,000-borrower test set)

| Model | AUC | Gini | KS | Interpretable |
|---|---|---|---|---|
| **WoE Logistic Scorecard** | **0.856** | **0.712** | **0.558** | Points per bin |
| XGBoost (challenger) | 0.867 | 0.734 | 0.579 | Needs SHAP |

- Train AUC 0.855 vs test 0.856, so no overfitting. **PSI = 0.0003**, so scores are stable.
- Risk grades rank-order default from **~47% (grade G)** down to **<1% (grade A)**.
- A cut-off of 540 approves ~90% of applicants while rejecting over half of future defaulters.
- XGBoost gains only about 0.011 AUC, so the transparent scorecard is the better production model, with XGBoost kept as a challenger.

**Top risk drivers (by Information Value):** revolving utilisation (1.02), 90+ days late (0.89), 30–59 days late (0.74), 60–89 days late (0.60), age (0.24).

## App
- **Score an applicant**: score gauge, risk grade, probability of default, approve/decline at the chosen cut-off, a points breakdown and the main reasons for a lower score (reason codes)
- **Cut-off & performance**: move the cut-off to see the approval rate, bad rate and defaulters rejected; ROC, score distribution and calibration charts
- **Scorecard**: the full points table, downloadable as CSV

## Run it
```bash
pip install -r requirements.txt
jupyter notebook credit_risk_scorecard.ipynb   # full analysis
streamlit run app.py                           # app
```

## Project structure
```
├── credit_risk_scorecard.ipynb   # analysis notebook
├── scorecard.py                  # WoE binning, IV, scorecard scaling, KS & PSI
├── app.py                        # Streamlit app
├── data/cs-training.csv
└── requirements.txt
```

## Limitations
No application dates (so no out-of-time validation), no exposure or loss-given-default data for expected-loss pricing, and no reject inference (only approved borrowers are observed).

## Tech stack
Python · pandas · scikit-learn · statsmodels · XGBoost · Streamlit · Plotly · matplotlib · seaborn
