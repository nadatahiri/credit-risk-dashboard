# Credit Risk Prediction and Profit Optimization Dashboard

This project analyzes credit risk using a machine learning model and builds an interactive dashboard to support lending decisions.

The objective is to determine the **optimal probability of default (PD) threshold** that maximizes profit while controlling credit risk.

The project combines:
- Python for data processing and modeling
- Machine learning for credit default prediction
- Profit simulation under different decision thresholds
- Power BI for interactive dashboard visualization

---

# Project Overview

Financial institutions must decide whether to **approve or reject loan applications**.  
Using predicted probabilities of default (PD), we simulate different decision thresholds to determine which strategy maximizes profitability.

A decision rule is applied:

- If **PD < threshold → ACCEPT loan**
- If **PD ≥ threshold → REFUSE loan**

Each decision produces a financial outcome.



# Profit Simulation

The profit rules used in this project:

|      Situation       | Profit  |

Accepted & good client | +10,000 |
Accepted & default     | -50,000 |
Refused & good client  |  -5,000 |
Refused & default      |    0    |

The threshold is optimized by simulating profit across multiple possible thresholds.



# Key Results

Optimal threshold identified:

**16.74%**

Results at optimal threshold:

- Profit: **1.585 billion**
- Default rate (accepted clients): **7.11%**
- Acceptance rate: **77.95%**
- Model accuracy: **74.94%**

---

# Dashboard (Power BI)

The Power BI dashboard provides an interactive view of model performance and decision outcomes.

### Page 1 — Credit Risk Performance

Includes:

- Total profit
- Profit per client
- Default rate
- Acceptance rate
- Model accuracy
- Profit by decision
- Confusion matrix
- Risk distribution

### Page 2 — Threshold Optimization

Includes:

- Profit vs threshold analysis
- Optimal threshold identification
- Decision distribution
- Top high-risk clients

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Power BI

---

# Project Structure

credit risk/
│
├── data/
│ Dataset used for credit risk modeling
│
├── images/
│ Dashboard screenshots
│
├── output/
│ Python code used for modeling and profit simulation
│
├── power BI/
│ Power BI dashboard file (.pbix)
│
├── README.md
└── requirements.txt
---
## Dataset

The dataset used in this project is from the **Home Credit Default Risk** dataset.

Due to GitHub file size limitations, the dataset is not included in this repository.

You can download it from Kaggle:

https://www.kaggle.com/competitions/home-credit-default-risk/data

After downloading, place the file in the following folder:
data/application_train.csv

# How to Run the Project

Install dependencies:

pip install -r requirements.txt


Run the Python script:   python credit_risk.py


---

# Author

Nada Et-tahiri  
INSEA — Applied Economics, Statistics and Big Data
