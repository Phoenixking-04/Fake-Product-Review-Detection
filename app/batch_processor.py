"""Batch Processing Engine
CSV Upload and Bulk Analysis
"""

from flask import Blueprint, request, jsonify, send_file
import pandas as pd
import numpy as np
from datetime import datetime
import json
import os
import uuid
import threading
import time
from werkzeug.utils import secure_filename
import logging

batch_bp = Blueprint('batch', __name__, url_prefix='/batch')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BatchJobManager:
    """Manage batch processing jobs with progress tracking"""
    
    def __init__(self):
        self.jobs = {}
        self.upload_folder = 'uploads'
        self.results_folder = 'batch_results'
        self.max_file_size = 50 * 1024 * 1024  # 50MB
        self.allowed_extensions = {'csv', 'txt', 'tsv'}
        
        # Create directories if they don't exist
        os.makedirs(self.upload_folder, exist_ok=True)
        os.makedirs(self.results_folder, exist_ok=True)
    
    def allowed_file(self, filename):
        """Check if file extension is allowed"""
        return '.' in filename and filename.rsplit('.', 1)[1].lower() in self.allowed_extensions
    
    def create_job(self, filename, total_rows):
        """Create new batch processing job"""
        job_id = str(uuid.uuid4())
        self.jobs[job_id] = {
            'id': job_id,
            'filename': filename,
            'status': 'created',
            'total_rows': total_rows,
            'processed_rows': 0,
            'successful_rows': 0,
            'failed_rows': 0,
            'created_at': datetime.now().isoformat(),
            'started_at': None,
            'completed_at': None,
            'error': None,
            'results': {
                'suspicious_count': 0,
                'legitimate_count': 0,
                'high_risk_count': 0,
                'medium_risk_count': 0,
                'low_risk_count': 0,
                'average_fraud_score': 0.0
            },
            'progress_percentage': 0.0
        }
        return job_id
    
    def update_job_progress(self, job_id, processed_rows, results_update=None):
        """Update job progress"""
        if job_id in self.jobs:
            job = self.jobs[job_id]
            job['processed_rows'] = processed_rows
            job['progress_percentage'] = (processed_rows / job['total_rows']) * 100
            
            if results_update:
                for key, value in results_update.items():
                    if key in job['results']:
                        job['results'][key] = value
    
    def complete_job(self, job_id, success=True, error=None):
        """Mark job as completed"""
        if job_id in self.jobs:
            job = self.jobs[job_id]
            job['status'] = 'completed' if success else 'failed'
            job['completed_at'] = datetime.now().isoformat()
            if error:
                job['error'] = str(error)
    
    def get_job_status(self, job_id):
        """Get job status"""
        return self.jobs.get(job_id)
    
    def list_jobs(self):
        """List all jobs"""
        return list(self.jobs.values())

class BatchProcessor:
    """Process CSV files in batches with fraud detection analysis"""
    
    def __init__(self, ml_ensemble=None, job_manager=None):
        self.ml_ensemble = ml_ensemble
        self.job_manager = job_manager or BatchJobManager()
    
    def validate_csv_format(self, df):
        """Validate CSV format and required columns with database constraints"""
        required_columns = ['review_text', 'customer_id', 'product_id', 'star_rating']
        optional_columns = ['review_headline', 'verified_purchase', 'product_name', 
                          'marketplace', 'reviewer_id', 'review_date', 'helpful_votes', 'total_votes']
        
        missing_required = [col for col in required_columns if col not in df.columns]
        if missing_required:
            return False, f"Missing required columns: {', '.join(missing_required)}. Required: review_text, customer_id, product_id, star_rating"
        
        # Validate data integrity
        validation_errors = []
        
        # Check review_text minimum length
        short_texts = df[df['review_text'].str.len() < 10]
        if len(short_texts) > 0:
            validation_errors.append(f"{len(short_texts)} reviews have text shorter than 10 characters")
        
        # Check customer_id not empty
        empty_customers = df[df['customer_id'].isna() | (df['customer_id'].str.strip() == '')]
        if len(empty_customers) > 0:
            validation_errors.append(f"{len(empty_customers)} reviews have empty customer_id")
        
        # Check product_id not empty
        empty_products = df[df['product_id'].isna() | (df['product_id'].str.strip() == '')]
        if len(empty_products) > 0:
            validation_errors.append(f"{len(empty_products)} reviews have empty product_id")
        
        # Check star_rating range
        invalid_ratings = df[(df['star_rating'] < 1) | (df['star_rating'] > 5)]
        if len(invalid_ratings) > 0:
            validation_errors.append(f"{len(invalid_ratings)} reviews have invalid star_rating (must be 1-5)")
        
        if validation_errors:
            return False, "Data validation failed: " + "; ".join(validation_errors)
        
        return True, "Format validated successfully"
    
    def normalize_batch_data(self, df):
        """Normalize batch CSV data to standard format with validation"""
        # Create normalized dataframe
        normalized_df = pd.DataFrame()
        
        # Required fields - ensure they meet database constraints
        normalized_df['review_text'] = df['review_text'].fillna('').astype(str)
        normalized_df['customer_id'] = df['customer_id'].fillna('').astype(str).str.strip()
        normalized_df['product_id'] = df['product_id'].fillna('').astype(str).str.strip()
        normalized_df['star_rating'] = pd.to_numeric(df['star_rating'], errors='coerce').fillna(3).astype(int).clip(1, 5)
        
        # Optional fields with defaults
        normalized_df['review_headline'] = df.get('review_headline', '').fillna('').astype(str)
        normalized_df['verified_purchase'] = df.get('verified_purchase', False).fillna(False)
        normalized_df['product_name'] = df.get('product_name', '').fillna('Product (Auto-generated)').astype(str)
        normalized_df['marketplace'] = df.get('marketplace', 'US').fillna('US').astype(str)
        normalized_df['reviewer_id'] = df.get('reviewer_id', '').fillna('').astype(str)
        
        # Filter out rows that don't meet minimum requirements
        valid_mask = (
            (normalized_df['review_text'].str.len() >= 10) &
            (normalized_df['customer_id'].str.len() >= 3) &
            (normalized_df['product_id'].str.len() >= 3) &
            (normalized_df['star_rating'] >= 1) &
            (normalized_df['star_rating'] <= 5)
        )
        
        normalized_df = normalized_df[valid_mask].copy()
        
        # Generate IDs if missing
        if 'review_id' not in df.columns:
            normalized_df['review_id'] = [f"batch_{uuid.uuid4().hex[:8]}_{i}" for i in range(len(normalized_df))]
        else:
            normalized_df['review_id'] = df['review_id'].fillna('').astype(str)
        
        return normalized_df
    
    def process_batch_file(self, job_id, filepath):
        """Process uploaded CSV file in batches"""
        try:
            job = self.job_manager.get_job_status(job_id)
            if not job:
                return False, "Job not found"
            
            # Update job status
            job['status'] = 'processing'
            job['started_at'] = datetime.now().isoformat()
            
            # Read CSV file
            try:
                df = pd.read_csv(filepath, encoding='utf-8')
            except UnicodeDecodeError:
                try:
                    df = pd.read_csv(filepath, encoding='latin-1')
                except:
                    df = pd.read_csv(filepath, encoding='cp1252')
            
            # Validate format
            is_valid, message = self.validate_csv_format(df)
            if not is_valid:
                self.job_manager.complete_job(job_id, success=False, error=message)
                return False, message
            
            # Normalize data
            normalized_df = self.normalize_batch_data(df)
            
            # Process in batches
            batch_size = 100
            results = []
            total_rows = len(normalized_df)
            
            suspicious_count = 0
            legitimate_count = 0
            high_risk_count = 0
            medium_risk_count = 0
            low_risk_count = 0
            fraud_scores = []
            
            for i in range(0, total_rows, batch_size):
                batch = normalized_df.iloc[i:i+batch_size]
                
                # Process each review in batch
                for idx, row in batch.iterrows():
                    try:
                        # Run fraud detection
                        if self.ml_ensemble:
                            prediction = self.ml_ensemble.predict_fraud(
                                row['review_text'], 
                                row['review_headline']
                            )
                            
                            if 'error' not in prediction:
                                is_suspicious = prediction['is_suspicious']
                                fraud_prob = prediction['fraud_probability']
                                
                                # Determine risk level
                                if fraud_prob > 0.7:
                                    risk_level = 'high'
                                    high_risk_count += 1
                                elif fraud_prob > 0.3:
                                    risk_level = 'medium'
                                    medium_risk_count += 1
                                else:
                                    risk_level = 'low'
                                    low_risk_count += 1
                                
                                if is_suspicious:
                                    suspicious_count += 1
                                else:
                                    legitimate_count += 1
                                
                                fraud_scores.append(fraud_prob)
                            else:
                                # Default values for failed predictions
                                is_suspicious = False
                                fraud_prob = 0.0
                                risk_level = 'low'
                                legitimate_count += 1
                                fraud_scores.append(0.0)
                        else:
                            # No ML ensemble available
                            is_suspicious = False
                            fraud_prob = 0.0
                            risk_level = 'unknown'
                            legitimate_count += 1
                            fraud_scores.append(0.0)
                        
                        # Store result
                        result = {
                            'review_id': row['review_id'],
                            'review_text': row['review_text'][:100] + '...' if len(row['review_text']) > 100 else row['review_text'],
                            'review_headline': row['review_headline'],
                            'star_rating': row['star_rating'],
                            'is_suspicious': is_suspicious,
                            'fraud_probability': fraud_prob,
                            'risk_level': risk_level,
                            'processed_at': datetime.now().isoformat()
                        }
                        results.append(result)
                        
                    except Exception as e:
                        logger.error(f"Error processing row {idx}: {e}")
                        # Add failed result
                        result = {
                            'review_id': row.get('review_id', f'error_{idx}'),
                            'review_text': str(row.get('review_text', ''))[:100],
                            'review_headline': str(row.get('review_headline', '')),
                            'star_rating': row.get('star_rating', 0),
                            'is_suspicious': False,
                            'fraud_probability': 0.0,
                            'risk_level': 'error',
                            'error': str(e),
                            'processed_at': datetime.now().isoformat()
                        }
                        results.append(result)
                        legitimate_count += 1
                        fraud_scores.append(0.0)
                
                # Update progress
                processed_rows = min(i + batch_size, total_rows)
                average_fraud_score = np.mean(fraud_scores) if fraud_scores else 0.0
                
                results_update = {
                    'suspicious_count': suspicious_count,
                    'legitimate_count': legitimate_count,
                    'high_risk_count': high_risk_count,
                    'medium_risk_count': medium_risk_count,
                    'low_risk_count': low_risk_count,
                    'average_fraud_score': average_fraud_score
                }
                
                self.job_manager.update_job_progress(job_id, processed_rows, results_update)
                
                # Small delay to prevent overwhelming the system
                time.sleep(0.1)
            
            # Save results to file
            results_filename = f"batch_results_{job_id}.json"
            results_filepath = os.path.join(self.job_manager.results_folder, results_filename)
            
            with open(results_filepath, 'w') as f:
                json.dump({
                    'job_id': job_id,
                    'processed_at': datetime.now().isoformat(),
                    'summary': results_update,
                    'total_processed': len(results),
                    'results': results
                }, f, indent=2)
            
            # Complete job
            job['results_file'] = results_filename
            self.job_manager.complete_job(job_id, success=True)
            
            logger.info(f"Batch job {job_id} completed successfully. Processed {len(results)} reviews.")
            return True, "Batch processing completed successfully"
            
        except Exception as e:
            logger.error(f"Batch processing failed for job {job_id}: {e}")
            self.job_manager.complete_job(job_id, success=False, error=str(e))
            return False, str(e)

# Global batch processor instance
batch_processor = None
job_manager = BatchJobManager()

def init_batch_processor(ml_ensemble):
    """Initialize batch processor with ML ensemble"""
    global batch_processor
    batch_processor = BatchProcessor(ml_ensemble, job_manager)

@batch_bp.route('/upload', methods=['POST'])
def upload_batch_file():
    """Upload CSV file for batch processing"""
    if not batch_processor:
        return jsonify({
            'error': 'Batch processor not initialized',
            'status': 'failed'
        }), 503
    
    if 'file' not in request.files:
        return jsonify({
            'error': 'No file provided',
            'status': 'failed'
        }), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({
            'error': 'No file selected',
            'status': 'failed'
        }), 400
    
    if not job_manager.allowed_file(file.filename):
        return jsonify({
            'error': f'File type not allowed. Supported: {job_manager.allowed_extensions}',
            'status': 'failed'
        }), 400
    
    try:
        # Secure filename
        filename = secure_filename(file.filename)
        filepath = os.path.join(job_manager.upload_folder, filename)
        
        # Save file
        file.save(filepath)
        
        # Get file info
        try:
            df_preview = pd.read_csv(filepath, nrows=5)
            total_rows = sum(1 for line in open(filepath)) - 1  # Subtract header
        except Exception as e:
            os.remove(filepath)  # Clean up
            return jsonify({
                'error': f'Invalid CSV file: {str(e)}',
                'status': 'failed'
            }), 400
        
        # Validate format
        is_valid, message = batch_processor.validate_csv_format(df_preview)
        if not is_valid:
            os.remove(filepath)  # Clean up
            return jsonify({
                'error': message,
                'status': 'failed'
            }), 400
        
        # Create job
        job_id = job_manager.create_job(filename, total_rows)
        
        # Start processing in background thread
        def process_async():
            batch_processor.process_batch_file(job_id, filepath)
            # Clean up uploaded file after processing
            try:
                os.remove(filepath)
            except:
                pass
        
        thread = threading.Thread(target=process_async)
        thread.daemon = True
        thread.start()
        
        return jsonify({
            'job_id': job_id,
            'filename': filename,
            'total_rows': total_rows,
            'status': 'accepted',
            'message': 'File uploaded and processing started'
        }), 202
        
    except Exception as e:
        return jsonify({
            'error': f'Upload failed: {str(e)}',
            'status': 'failed'
        }), 500

@batch_bp.route('/status/<job_id>')
def get_job_status(job_id):
    """Get batch job status"""
    job = job_manager.get_job_status(job_id)
    
    if not job:
        return jsonify({
            'error': 'Job not found',
            'status': 'not_found'
        }), 404
    
    return jsonify(job), 200

@batch_bp.route('/results/<job_id>')
def get_job_results(job_id):
    """Get batch job results"""
    job = job_manager.get_job_status(job_id)
    
    if not job:
        return jsonify({
            'error': 'Job not found',
            'status': 'not_found'
        }), 404
    
    if job['status'] != 'completed':
        return jsonify({
            'error': 'Job not completed yet',
            'status': job['status'],
            'progress': job['progress_percentage']
        }), 202
    
    # Load results file
    if 'results_file' not in job:
        return jsonify({
            'error': 'Results file not found',
            'status': 'error'
        }), 500
    
    try:
        results_filepath = os.path.join(job_manager.results_folder, job['results_file'])
        with open(results_filepath, 'r') as f:
            results = json.load(f)
        
        return jsonify(results), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Failed to load results: {str(e)}',
            'status': 'error'
        }), 500

@batch_bp.route('/download/<job_id>')
def download_results(job_id):
    """Download batch job results as file"""
    job = job_manager.get_job_status(job_id)
    
    if not job:
        return jsonify({'error': 'Job not found'}), 404
    
    if job['status'] != 'completed':
        return jsonify({'error': 'Job not completed'}), 202
    
    try:
        results_filepath = os.path.join(job_manager.results_folder, job['results_file'])
        return send_file(results_filepath, as_attachment=True, 
                        download_name=f"fraud_analysis_results_{job_id}.json")
        
    except Exception as e:
        return jsonify({'error': f'Download failed: {str(e)}'}), 500

@batch_bp.route('/jobs')
def list_jobs():
    """List all batch jobs"""
    jobs = job_manager.list_jobs()
    return jsonify({
        'total_jobs': len(jobs),
        'jobs': jobs
    }), 200

@batch_bp.route('/status')
def batch_status():
    """Get batch processing system status"""
    status = {
        'batch_processor_available': batch_processor is not None,
        'ml_models_available': batch_processor.ml_ensemble is not None if batch_processor else False,
        'upload_folder': job_manager.upload_folder,
        'results_folder': job_manager.results_folder,
        'max_file_size_mb': job_manager.max_file_size / (1024 * 1024),
        'allowed_extensions': list(job_manager.allowed_extensions),
        'active_jobs': len([j for j in job_manager.jobs.values() if j['status'] == 'processing']),
        'total_jobs': len(job_manager.jobs),
        'timestamp': datetime.now().isoformat()
    }
    
    return jsonify(status), 200