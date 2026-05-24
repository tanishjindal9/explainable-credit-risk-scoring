# Data Card

## Dataset Name

Credit Risk Dataset

## Source

Kaggle Credit Risk Dataset.

## Target Variable

`loan_status`

- `0`: non-default / low risk
- `1`: default / high risk

## Feature Groups

### Borrower information

- person_age
- person_income
- person_home_ownership
- person_emp_length

### Loan information

- loan_intent
- loan_grade
- loan_amnt
- loan_int_rate
- loan_percent_income

### Credit history

- cb_person_default_on_file
- cb_person_cred_hist_length

## Known Limitations

- Public dataset may not represent real lending populations.
- Protected attributes such as race are unavailable.
- Some features may act as proxies for socioeconomic status.
- `loan_grade` may introduce leakage because it may already encode lender assessment.

## Intended Use

Educational credit-risk modelling and explainable AI demonstration.

## Not Intended Use

Real lending decisions, automated loan approval, automated rejection, or financial decision-making.