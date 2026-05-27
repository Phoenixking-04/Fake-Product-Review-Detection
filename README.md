# Fraud Detection System

A machine learning-based system for detecting fraudulent product reviews using ensemble methods and rule-based analysis.

## Overview

This system combines multiple machine learning algorithms with heuristic-based detection methods to identify potentially fraudulent product reviews. It provides both web interface and API access for real-time analysis and batch processing.

## Features

### Core Detection
- **Machine Learning Ensemble**: 7 different algorithms for robust fraud detection
- **Rule-Based Analysis**: 6 heuristic methods for pattern recognition
- **Real-time Processing**: Instant analysis of individual reviews
- **Batch Processing**: CSV upload for analyzing multiple reviews
- **Incremental Learning**: Automatic model updates with new data

### Web Interface
- **Interactive Dashboard**: System metrics and performance monitoring
- **Review Analysis**: Single review fraud detection with detailed results
- **Batch Upload**: CSV file processing with downloadable results
- **Reviewer Analytics**: Individual user behavior analysis
- **Performance Metrics**: Model accuracy tracking and comparison

### System Integration
- **RESTful API**: Programmatic access to all functionality
- **Database Integration**: SQLite with automatic schema management
- **Authentication**: JWT-based security system
- **Webhook Support**: External system notifications
- **Error Handling**: Robust error recovery and logging

## Machine Learning Models

The system employs seven different algorithms:

1. **Logistic Regression** - Linear classification baseline
2. **Random Forest** - Ensemble of decision trees
3. **Gradient Boosting** - Sequential weak learner optimization
4. **Naive Bayes** - Probabilistic text classification
5. **Support Vector Machine** - High-dimensional boundary detection
6. **AdaBoost** - Adaptive boosting ensemble
7. **XGBoost** - Extreme gradient boosting (typically best performer)

## Rule-Based Detection Methods

1. **Keyword Analysis** - Detection of suspicious terms and phrases
2. **Rating Patterns** - Identification of unusual rating behaviors
3. **Review Length Analysis** - Detection of abnormal review lengths
4. **Timing Analysis** - Identification of rapid submission patterns
5. **Duplicate Content Detection** - Finding similar or repeated reviews
6. **Profile Analysis** - Assessment of reviewer behavior patterns

## Requirements

### System Requirements
- **Operating System**: Windows, macOS, or Linux
- **Python**: Version 3.8 or higher
- **Memory**: 4GB RAM minimum (8GB recommended for full dataset)
- **Storage**: 2GB available disk space
- **Browser**: Modern web browser for interface access

### Python Dependencies
See `requirements.txt` for complete list. Key dependencies include:
- Flask for web framework
- Scikit-learn for machine learning
- XGBoost for gradient boosting
- Pandas for data processing
- NumPy for numerical operations

## Installation

1. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the System**
   ```bash
   python run.py
   ```

3. **Access Web Interface**
   Open browser to: http://localhost:5000

**That's it!** The system will automatically:
- Load pre-trained models (if available) for instant startup
- OR train models on first run (2-3 minutes)
- Load all 92,464 reviews in batches
- Start the web server

**Note:** First run takes 2-3 minutes to train models. Subsequent runs start in 5-10 seconds using saved models.

## Usage

### Starting the System

**Simple Mode** (recommended for graders):
```bash
python run.py
```

**Custom Port:**
```bash
python run.py --port 8080
```

### Web Interface Access
After starting the system, open your web browser and navigate to:
```
http://localhost:5000
```

**System will automatically:**
- ✅ Load all 92,464 reviews in batches
- ✅ Use pre-trained models for instant startup (5 seconds)
- ✅ OR train models on first run (2-3 minutes)
- ✅ Enable all Phase 2 & 3 features

## Web Interface Guide

### Main Dashboard
- **System Status**: Current model performance and training status
- **Quick Analysis**: Submit single reviews for immediate fraud detection
- **Navigation**: Access to all system features

### Review Analysis (`/analyze`)
- Input review details (rating, headline, body, verification status)
- Get instant fraud detection results with confidence scores
- View detailed analysis including rule-based findings

### Batch Processing (`/batch`)
- Upload CSV files containing multiple reviews
- Process large datasets efficiently
- Download results in JSON format

### Review Database (`/reviews`)
- Browse existing reviews with filtering options
- View detailed information for individual reviews
- Access reviewer profiles and behavior patterns

### Performance Metrics (`/metrics`)
- Monitor model accuracy and performance
- Compare different algorithm results
- Track training history and system statistics

## API Endpoints

### Analysis Endpoints
- `GET/POST /api/analyze` - Analyze single review
- `POST /api/batch` - Process multiple reviews from CSV
- `GET /api/stats` - Get system statistics and model performance

### Management Endpoints
- `POST /api/retrain` - Manually trigger model retraining
- `GET /api/docs` - View complete API documentation
- `POST /api/webhook` - Receive external notifications

### Authentication
- `POST /auth/login` - User authentication
- `POST /auth/logout` - Session termination

## Data Formats

### CSV Upload Format
```csv
review_id,star_rating,review_headline,review_body,verified_purchase,vine_reviewer
R001,5,"Great product","Really loved this item",true,false
R002,1,"Terrible","Waste of money",false,false
```

### JSON API Format
```json
{
  "star_rating": 5,
  "review_headline": "Great product",
  "review_body": "Really loved this item",
  "verified_purchase": true,
  "vine_reviewer": false
}
```

### API Response Format
```json
{
  "is_suspicious": false,
  "fraud_score": 0.23,
  "confidence": "high",
  "ml_prediction": "legitimate",
  "rule_based_flags": [],
  "model_results": {
    "xgboost": 0.15,
    "random_forest": 0.28,
    "gradient_boosting": 0.21
  }
}
```

## Performance

Typical performance metrics on standard datasets:

| Model | Accuracy | AUC Score | Training Time |
|-------|----------|-----------|---------------|
| XGBoost | 96.9% | 98.8% | ~3 minutes |
| Gradient Boosting | 93.5% | 97.0% | ~2 minutes |
| Random Forest | 92.3% | 96.1% | ~1 minute |
| Logistic Regression | 90.0% | 94.2% | ~30 seconds |
| AdaBoost | 93.4% | 96.5% | ~2 minutes |

## Configuration

### Environment Variables
- `FULL_DATASET_MODE`: Enable unlimited dataset processing
- `BATCH_SIZE`: Number of reviews per training batch (default: 10000)
- `MAX_SAMPLES`: Maximum samples for memory-constrained environments
- `SECRET_KEY`: JWT authentication secret (auto-generated if not set)

### System Thresholds
- **Retraining Trigger**: 1,000 new reviews
- **Incremental Learning**: 500 new reviews
- **Session Timeout**: 24 hours
- **Default Batch Size**: 10,000 reviews

## Troubleshooting

### Common Issues

**Memory Errors**
- Solution: Use `--max-samples 25000` to reduce memory usage
- Alternative: Run in standard mode instead of full dataset mode

**Port Already in Use**
- Solution: Specify different port with `--port 8080`
- Check: Ensure no other applications are using the port

**Database Lock Errors**
- Solution: Restart the application to release database locks
- Check: Ensure only one instance is running

**Slow Model Training**
- Solution: Reduce batch size with `--batch-size 5000`
- Alternative: Use standard mode for faster startup

### Performance Optimization

1. **Hardware Recommendations**
   - Use SSD storage for database operations
   - Ensure adequate RAM for chosen processing mode
   - Multi-core CPU improves training performance

2. **Configuration Tuning**
   - Adjust batch sizes based on available memory
   - Use incremental training for regular updates
   - Monitor system resources during operation

## Development

### Project Structure
```
fraud-detection-system/
├── app/                    # Core application modules
│   ├── app.py             # Main Flask application and routes
│   ├── ml_models.py       # Machine learning ensemble
│   ├── rule_based_detection.py  # Heuristic analysis
│   ├── auth_service.py    # Authentication and security
│   ├── batch_processor.py # CSV processing functionality
│   ├── reviewer_analytics.py # User behavior analysis
│   └── webhook_gateway.py # External system integration
├── templates/             # HTML templates for web interface
├── static/               # CSS styles and JavaScript
├── data/                 # Database files and sample data
├── models/               # Trained model storage directory
├── config.py             # Configuration and settings
├── requirements.txt      # Python package dependencies
├── run.py               # Application launcher script
├── demo_incremental_training.py  # Training demonstration
└── test_incremental_training.py  # Training functionality test
```

### Testing and Validation

**Run Training Demo**
```bash
python demo_incremental_training.py
```

**Test Incremental Training**
```bash
python test_incremental_training.py
```

**Validate Installation**
```bash
python -c "import app.app; print('Installation successful')"
```

## Security Considerations

- **Authentication**: JWT tokens with configurable expiration
- **Input Validation**: Comprehensive sanitization of user inputs
- **Database Security**: Parameterized queries prevent SQL injection
- **File Upload Security**: Validation and sanitization of uploaded files
- **Session Management**: Secure token handling and logout functionality

## Contributing

This project was developed as part of an academic software engineering course. For modifications or improvements:

1. Ensure all dependencies are properly documented
2. Maintain code documentation and comments
3. Test functionality thoroughly before deployment
4. Follow existing code style and structure

## License

Developed for academic purposes. Please refer to course guidelines for usage restrictions.

## Acknowledgments

This system was developed as part of a software engineering course project, demonstrating the integration of machine learning techniques with web-based user interfaces for practical fraud detection applications.