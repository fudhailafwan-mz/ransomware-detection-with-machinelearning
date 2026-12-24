# 🛡️ XplainRansom: Ransomware Detection with Machine Learning

Hybrid Explainable AI for ransomware detection using Random Forest.

## 📚 About Data
The model analyses processed CSV event logs and classifies each event as ransomware or goodware. The baseline model uses 47 features.

## 💡 Highlights
- Reduced features from 47 to 10 (78.72% reduction) using EMTVR
- Combined four explainable AI methods: SHAP, LIME, PDP and PFI
- Final model: 96.73% accuracy, 91.02% precision, 71.03% recall, 79.79% F1 score and 95.84% ROC-AUC

## 📊 Visualization

### Upload Dataset
![Upload page](images/upload.png)

### Detection Overview
![Detection overview](images/overview.png)

### Model Performance (10 features)
![Model performance](images/performance.png)

### SHAP Analysis (baseline model)
![SHAP beeswarm](images/shap.png)

### Local Explanation
![Local explanation](images/local.png)

### EMTVR Feature Ranking
![EMTVR ranking](images/emtvr.png)
