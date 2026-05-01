# TalentRetain ML Platform

An end-to-end employee attrition prediction system built on Azure Machine Learning.

![Azure ML](https://img.shields.io/badge/Azure%20ML-SDK%20v2-blue)
![Python](https://img.shields.io/badge/Python-3.10-green)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange)

## 🎯 Business Problem

Employee attrition costs companies millions annually in recruiting and training. This platform predicts which employees are at risk of leaving, enabling proactive retention interventions.

## 🛠️ Tech Stack

- **Cloud Platform:** Azure Machine Learning
- **SDK:** Azure ML Python SDK v2 (azure-ai-ml)
- **ML Tracking:** MLflow
- **Model:** Random Forest Classifier
- **Pipeline:** Multi-step Azure ML Pipeline

## 📁 Project Structure
talent-retain-ml/
├── config/                  # Azure ML configuration
├── data/                    # Dataset storage
├── environments/            # Conda environment definitions
├── src/
│   ├── data_prep/          # Data preprocessing
│   ├── training/           # Model training
│   └── evaluation/         # Model evaluation
├── pipelines/              # Azure ML job scripts
└── README.md
## 🚀 Getting Started

### Prerequisites
- Azure subscription
- Python 3.10+
- Azure CLI

### Setup

1. Clone this repository
2. Create virtual environment: `python3 -m venv .venv`
3. Activate: `source .venv/bin/activate`
4. Install: `pip install -r requirements.txt`
5. Create `config/config.py` with your Azure details
6. Login: `az login`
7. Run: `python pipelines/05_training_pipeline.py`

## 📘 DP-100 Concepts Covered

- ✅ Azure ML Workspace & MLClient
- ✅ Data Assets & Datastores  
- ✅ Compute Clusters
- ✅ Custom Environments
- ✅ Command Jobs
- ✅ MLflow Tracking
- ✅ Multi-step Pipelines

## 👤 Author

**Zalak Patel**

## 📄 License

MIT License