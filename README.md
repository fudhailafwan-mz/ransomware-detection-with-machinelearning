# 🛡️ XplainRansom: Ransomware Detection Based on behavioral analysis with Machine Learning

Hybrid Explainable AI for ransomware detection using Random Forest.

## 📚 About Data
The model analyses processed CSV event logs and classifies each event as ransomware or goodware. The baseline model uses 47 features.

## 💡 Highlights
- Reduced features from 47 to 10 (78.72% reduction) using EMTVR
- Combined four explainable AI methods: SHAP, LIME, PDP and PFI
- Final model: 96.73% accuracy, 91.02% precision, 71.03% recall, 79.79% F1 score and 95.84% ROC-AUC

## 📊 Visualization

### Upload Dataset
![Upload page](Images/1.png)

### Detection Overview
![Detection overview](Images/2.png)

### Model Performance (10 features)
![Model performance](Images/3.png)

### SHAP Analysis (baseline model)
![SHAP beeswarm](Images/4.png)

### Local Explanation
![Local explanation](Images/5.png)

### EMTVR Feature Ranking
![EMTVR ranking](Images/6.png)
