# 🛡️ Fake Product Review Detection System
> Production Flask App | Software Engineering for AI - Group 34, UNT

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)]()
[![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)]()
[![XGBoost](https://img.shields.io/badge/XGBoost-337AB7?style=for-the-badge)]()
[![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)]()

## Overview
A production-ready Flask web application detecting fake e-commerce product reviews using a 7-model ML ensemble combined with a 9-rule detection engine. Built across 4 phases as a Software Engineering for AI course project at the University of North Texas.

## 🏆 Actual Model Results (Trained on 90,840 Reviews)
| Model | Accuracy | AUC-ROC | Rank |
|-------|----------|---------|------|
| **XGBoost** | **92.5%** | **0.927** | 🥇 Best |
| AdaBoost | 92.0% | 0.910 | 🥈 |
| Gradient Boosting | 92.0% | 0.905 | 🥉 |
| SVM | 89.2% | 0.638 | 4th |
| Random Forest | 85.8% | 0.904 | 5th |
| Logistic Regression | 82.4% | 0.882 | 6th |
| Naive Bayes | 78.4% | 0.688 | 7th |

Hybrid Scoring: **70% ML ensemble + 30% rule engine**

## 📊 System Scale
| Metric | Value |
|--------|-------|
| Reviews in Database | 90,840 |
| Python Lines of Code | 4,824 |
| Python Modules | 10 |
| HTML Templates | 17 |
| API Routes | 29 |
| Auth Roles | 4 (Admin/Analyst/API/Viewer) |

## Architecture
```
fraud-detection-system/
├── app/
│   ├── app.py                 # Flask app, 29 routes
│   ├── ml_models.py           # 7-model ensemble
│   ├── auth_service.py        # JWT + bcrypt
│   ├── rule_based_detection.py # 9 detection rules
│   ├── reviewer_analytics.py  # Behavior analysis
│   ├── webhook_gateway.py     # Real-time integration
│   └── batch_processor.py    # CSV bulk processing
├── templates/                 # 17 HTML templates
├── static/                    # CSS + JavaScript
├── models/                    # Pre-trained .pkl files
├── data/                      # SQLite (90,840 reviews)
├── config.py
└── run.py
```

## Features (Phases 2–4)
**Authentication:** JWT with bcrypt, 4 roles, 24hr tokens
**Batch Processing:** CSV upload, AJAX progress, JSON/CSV export
**Webhook Gateway:** Shopify, Amazon, WooCommerce, Magento
**Incremental Learning:** Auto-retrain at 1,000 review threshold
**Reviewer Analytics:** Behavioral fraud pattern detection
**17 HTML Templates:** Role-based rendering, color-coded risk levels

## How to Run
```bash
git clone https://github.com/Phoenixking-04/Fake-Product-Review-Detection.git
cd Fake-Product-Review-Detection
pip install -r requirements.txt
python run.py
# Open http://localhost:5000
# Default: admin / admin123
```

## Tech Stack
Python | Flask | XGBoost | Scikit-learn | SQLite | PyJWT | bcrypt | NLTK | Pandas | NumPy | TF-IDF

---
> Group 34 | Software Engineering for AI | UNT
> Developer: [kalyankumar-sandireddy.online](https://kalyankumar-sandireddy.online)
