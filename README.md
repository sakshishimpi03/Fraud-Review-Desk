# 🛡️ Fraud Review Desk
### Privacy-Preserving Fraud Detection Using Differential Privacy and Federated Learning

**Live Demo:** [Open Fraud Review Desk](https://fraud-review-desk-eg8pmqg5mzy7nrqd9hrpld.streamlit.app/)

## 📌 Project Overview

Fraud Review Desk is a web-based application developed to demonstrate credit card fraud detection while considering transaction data privacy.

The project compares a normally trained fraud detection model with a privacy-protected model trained using Differentially Private Stochastic Gradient Descent (DP-SGD).

It also explores Federated Learning, where multiple simulated financial institutions can collaboratively train models without directly sharing their raw transaction data.

The application provides transaction-level predictions, model comparisons, confusion matrix results, and research performance analysis.

## 🎯 Project Objectives

- Develop a machine learning-based credit card fraud detection system.
- Apply Differential Privacy to protect sensitive transaction information.
- Explore Federated Learning using three simulated financial institutions.
- Compare model performance under different privacy settings.
- Understand the trade-off between privacy protection and fraud detection performance.

## 🚀 Key Features

### 1. Transaction Fraud Detection
- Upload transaction data using a CSV file.
- View individual transaction predictions.
- Compare normal and privacy-protected models.
- Display fraud probability scores.
- Classify transactions as Fraud or Genuine.

### 2. Model Explainability
- Display the top five features influencing the model score.
- Show whether features move the prediction towards fraud or genuine.
- View individual transaction feature values.

*Feature effects indicate model influence, not the actual cause of fraud.*

### 3. Fraud Detection Performance
- Display confusion matrices for both models.
- Compare precision and recall.
- Understand false positives and false negatives.

### 4. Research Results
- Visualize privacy and utility trade-offs.
- Compare different privacy noise levels.
- Analyze performance across five experimental splits.
- Compare different stages of the privacy comparison experiment.
- Explore federated learning results across three simulated institutions.

## 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning model |
| Streamlit | Web application |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Differential Privacy | Privacy protection |
| DP-SGD | Private model training |
| Federated Learning | Collaborative model training |
| FedAvg | Model aggregation |

## 📊 Research Methodology

The project explores three main approaches:

**1. Centralized Learning**

A model is trained using centralized transaction data without differential privacy protection.

**2. Differentially Private Learning**

DP-SGD is applied using gradient clipping and Gaussian noise to reduce the privacy risk associated with individual training records.

**3. Federated Learning**

Three simulated financial institutions train models locally. Model updates are combined using Federated Averaging (FedAvg), without directly sharing raw transaction data.

## 📁 Project Structure

```text
fraud-review-desk/
│
├── app.py
├── requirements.txt
├── demo_transactions.csv
├── demo_models.pt
├── confusion_full_test.csv
│
├── results_split42/
│   ├── fair_comparison_ladder.csv
│   ├── privacy_utility_runs.csv
│   └── federated_runs.csv
│
├── results_split43/
│   └── experimental result files
│
├── results_split44/
│   └── experimental result files
│
├── results_split45/
│   └── experimental result files
│
└── results_split46/
    └── experimental result files
```

## ⚙️ Installation and Setup

**Step 1: Clone the repository**

```bash
git clone https://github.com/YOUR-USERNAME/fraud-review-desk.git
```

**Step 2: Open the project folder**

```bash
cd fraud-review-desk
```

**Step 3: Install dependencies**

```bash
pip install -r requirements.txt
```

**Step 4: Run the application**

```bash
streamlit run app.py
```

The application will open in your browser.

## 📂 Dataset Format

The application accepts CSV files containing the following transaction features:

- `Time`
- `V1` to `V28`
- `Amount`

An optional `Class` column can be included when actual labels are available.

Class values:
- `0` – Genuine transaction
- `1` – Fraudulent transaction

A sample dataset named `demo_transactions.csv` is included in the repository.

## 🔬 Experimental Evaluation

The research results include:

- A comparison of privacy settings.
- Precision, recall and AUPRC performance measurements.
- Analysis of privacy and utility trade-offs.
- Federated learning performance comparisons.
- Confusion matrix evaluation.

The research results displayed in the application are based on five experimental splits (42–46). The confusion matrix page uses the full test-set results from split 42.

## 🌐 Live Application

Try the deployed application here:

**[Fraud Review Desk – Live Demo](https://fraud-review-desk-eg8pmqg5mzy7nrqd9hrpld.streamlit.app/)**

The application is hosted using Streamlit Community Cloud.

## ⚠️ Limitations

- The application uses a demonstration model and dataset.
- The V1–V28 features are anonymized.
- Feature influence should not be interpreted as proof of fraud causation.
- The three financial institutions are simulated.
- The application is intended for academic and research demonstration, not real-world financial decision-making.

## 🔮 Future Scope

- Integrate real-time transaction monitoring.
- Explore deployment with real financial institutions.
- Improve model explainability.
- Extend federated learning experiments.
- Explore stronger privacy guarantees and privacy accounting.
- Develop a more scalable fraud detection platform.

## 📄 Research Paper

### Privacy–Utility Trade-off in Centralized and Federated Fraud Detection

This research investigates the trade-off between fraud detection performance and data privacy using Differential Privacy and Federated Learning.

**Research Contributions:**
- Compared centralized and privacy-preserving fraud detection models.
- Applied DP-SGD using gradient clipping and Gaussian noise.
- Evaluated the individual impact of Poisson sampling, gradient clipping and noise on model performance.
- Studied Federated Learning using three simulated financial institutions.
- Analyzed privacy budgets using Rényi Differential Privacy (RDP) and Privacy Random Variable (PRV) accounting.

**Key Research Findings:**
- The tuned non-private model achieved a test AUPRC of 0.774.
- DP-SGD with noise 1.0 (ε ≈ 1.10) achieved an AUPRC of 0.666.
- Gradient clipping contributed approximately 38% of the total performance gap, while noise contributed approximately 59%.
- Federated training experienced a higher performance cost from DP noise than centralized training.
- Results were evaluated across five independent experimental splits.

**Research Type:** Quantitative Experimental Research

**Research Domain:** Machine Learning | Data Privacy | Financial Fraud Detection | Federated Learning

### 📥 Research Document

[View Research Paper](<RESEARCH PAPER-SAKSHI SHIMPI.pdf>)

*The research document covers the literature review, research gaps, proposed methodology, pilot study results, experimental evaluation, limitations and future scope.*

## 👩‍💻 Author

**Sakshi Shimpi**

B.Sc. Information Technology

**Project Domain:** Machine Learning | Cybersecurity | Data Privacy | Financial Fraud Detection

---

⭐ If you find this project interesting, feel free to explore the repository and live demonstration.
