"""Webhook API Gateway
Real-time Review Processing for E-commerce Platform Integration
"""

from flask import Blueprint, request, jsonify
from datetime import datetime
import json
import logging

webhook_bp = Blueprint('webhook', __name__, url_prefix='/webhook')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WebhookProcessor:
    """Process incoming webhook requests from e-commerce platforms"""
    
    def __init__(self, ml_ensemble=None, db_manager=None):
        self.ml_ensemble = ml_ensemble
        self.db_manager = db_manager
        self.supported_platforms = ['shopify', 'magento', 'woocommerce', 'amazon', 'generic']
    
    def validate_webhook_signature(self, platform, signature, payload):
        """Validate webhook signature (implementation depends on platform)"""
        # In production, implement actual signature validation
        # For now, return True for demonstration
        return True
    
    def normalize_review_data(self, platform, raw_data):
        """Normalize review data from different platforms to standard format"""
        try:
            if platform == 'shopify':
                return self._normalize_shopify_data(raw_data)
            elif platform == 'magento':
                return self._normalize_magento_data(raw_data)
            elif platform == 'woocommerce':
                return self._normalize_woocommerce_data(raw_data)
            elif platform == 'amazon':
                return self._normalize_amazon_data(raw_data)
            else:
                return self._normalize_generic_data(raw_data)
        except Exception as e:
            logger.error(f"Data normalization failed for platform {platform}: {e}")
            return None
    
    def _normalize_shopify_data(self, data):
        """Normalize Shopify webhook data"""
        return {
            'review_id': str(data.get('id', '')),
            'review_text': data.get('body', ''),
            'review_headline': data.get('title', ''),
            'star_rating': int(data.get('rating', 3)),
            'verified_purchase': True,  # Shopify reviews are typically verified
            'vine_reviewer': False,
            'product_id': str(data.get('product_id', '')),
            'customer_id': str(data.get('author', '')),
            'reviewer_id': str(data.get('author', '')),
            'review_date': data.get('created_at', datetime.now().isoformat()),
            'platform': 'shopify'
        }
    
    def _normalize_magento_data(self, data):
        """Normalize Magento webhook data"""
        return {
            'review_id': str(data.get('review_id', '')),
            'review_text': data.get('detail', ''),
            'review_headline': data.get('title', ''),
            'star_rating': int(data.get('rating_summary', 3)),
            'verified_purchase': bool(data.get('verified_buyer', False)),
            'vine_reviewer': False,
            'product_id': str(data.get('entity_pk_value', '')),
            'customer_id': str(data.get('customer_id', '')),
            'reviewer_id': str(data.get('customer_id', '')),
            'review_date': data.get('created_at', datetime.now().isoformat()),
            'platform': 'magento'
        }
    
    def _normalize_woocommerce_data(self, data):
        """Normalize WooCommerce webhook data"""
        return {
            'review_id': str(data.get('id', '')),
            'review_text': data.get('review', ''),
            'review_headline': data.get('summary', ''),
            'star_rating': int(data.get('rating', 3)),
            'verified_purchase': bool(data.get('verified', False)),
            'vine_reviewer': False,
            'product_id': str(data.get('product_id', '')),
            'customer_id': str(data.get('reviewer_email', '')),
            'reviewer_id': str(data.get('reviewer', '')),
            'review_date': data.get('date_created', datetime.now().isoformat()),
            'platform': 'woocommerce'
        }
    
    def _normalize_amazon_data(self, data):
        """Normalize Amazon webhook data"""
        return {
            'review_id': str(data.get('review_id', '')),
            'review_text': data.get('review_body', ''),
            'review_headline': data.get('review_headline', ''),
            'star_rating': int(data.get('star_rating', 3)),
            'verified_purchase': bool(data.get('verified_purchase', False)),
            'vine_reviewer': bool(data.get('vine_customer_review', False)),
            'product_id': str(data.get('product_id', '')),
            'customer_id': str(data.get('customer_id', '')),
            'reviewer_id': str(data.get('reviewer_id', '')),
            'review_date': data.get('review_date', datetime.now().isoformat()),
            'platform': 'amazon'
        }
    
    def _normalize_generic_data(self, data):
        """Normalize generic webhook data"""
        return {
            'review_id': str(data.get('id', data.get('review_id', ''))),
            'review_text': data.get('text', data.get('review_text', data.get('body', ''))),
            'review_headline': data.get('title', data.get('headline', data.get('summary', ''))),
            'star_rating': int(data.get('rating', data.get('stars', 3))),
            'verified_purchase': bool(data.get('verified', False)),
            'vine_reviewer': False,
            'product_id': str(data.get('product_id', '')),
            'customer_id': str(data.get('customer_id', data.get('user_id', ''))),
            'reviewer_id': str(data.get('reviewer_id', data.get('user_id', ''))),
            'review_date': data.get('date', data.get('created_at', datetime.now().isoformat())),
            'platform': 'generic'
        }
    
    def process_review(self, normalized_data):
        """Process normalized review through ML pipeline"""
        if not self.ml_ensemble:
            return {
                'error': 'ML models not available',
                'status': 'failed'
            }
        
        try:
            # Run fraud detection
            result = self.ml_ensemble.predict_fraud(
                normalized_data['review_text'],
                normalized_data['review_headline']
            )
            
            if 'error' in result:
                return {
                    'error': result['error'],
                    'status': 'failed'
                }
            
            # Add additional metadata
            analysis_result = {
                'review_id': normalized_data['review_id'],
                'platform': normalized_data.get('platform', 'unknown'),
                'is_suspicious': result['is_suspicious'],
                'fraud_probability': result['fraud_probability'],
                'risk_level': 'high' if result['fraud_probability'] > 0.7 else 'medium' if result['fraud_probability'] > 0.3 else 'low',
                'model_used': result['best_model'],
                'processed_at': datetime.now().isoformat(),
                'status': 'completed'
            }
            
            # Store in database if available
            if self.db_manager:
                try:
                    # Add fraud analysis results to normalized data
                    review_data = normalized_data.copy()
                    review_data.update({
                        'fraud_score': result['fraud_probability'],
                        'is_suspicious': result['is_suspicious'],
                        'confidence_level': analysis_result['risk_level'],
                        'processing_status': 'processed',
                        'created_at': datetime.now().isoformat()
                    })
                    
                    # Store in database (implementation depends on db_manager interface)
                    # self.db_manager.insert_review(review_data)
                    
                except Exception as db_e:
                    logger.error(f"Database storage failed: {db_e}")
                    # Continue processing even if storage fails
            
            return analysis_result
            
        except Exception as e:
            logger.error(f"Review processing failed: {e}")
            return {
                'error': f'Processing failed: {str(e)}',
                'status': 'failed'
            }

# Global webhook processor instance
webhook_processor = None

def init_webhook_processor(ml_ensemble, db_manager):
    """Initialize webhook processor with ML ensemble and database manager"""
    global webhook_processor
    webhook_processor = WebhookProcessor(ml_ensemble, db_manager)

@webhook_bp.route('/review/<platform>', methods=['POST'])
def receive_review_webhook(platform):
    """Receive review webhook from e-commerce platforms"""
    if not webhook_processor:
        return jsonify({
            'error': 'Webhook processor not initialized',
            'status': 'failed'
        }), 503
    
    if platform not in webhook_processor.supported_platforms:
        return jsonify({
            'error': f'Unsupported platform: {platform}',
            'supported_platforms': webhook_processor.supported_platforms,
            'status': 'failed'
        }), 400
    
    try:
        # Get webhook payload
        raw_data = request.get_json()
        if not raw_data:
            return jsonify({
                'error': 'No JSON payload provided',
                'status': 'failed'
            }), 400
        
        # Validate signature (if required)
        signature = request.headers.get('X-Webhook-Signature')
        if signature and not webhook_processor.validate_webhook_signature(platform, signature, raw_data):
            return jsonify({
                'error': 'Invalid webhook signature',
                'status': 'failed'
            }), 401
        
        # Normalize data
        normalized_data = webhook_processor.normalize_review_data(platform, raw_data)
        if not normalized_data:
            return jsonify({
                'error': 'Failed to normalize webhook data',
                'status': 'failed'
            }), 400
        
        # Process review
        result = webhook_processor.process_review(normalized_data)
        
        # Log successful processing
        logger.info(f"Processed review {result.get('review_id', 'unknown')} from platform {platform}")
        
        return jsonify(result), 200
        
    except Exception as e:
        logger.error(f"Webhook processing error for platform {platform}: {e}")
        return jsonify({
            'error': f'Webhook processing failed: {str(e)}',
            'status': 'failed'
        }), 500

@webhook_bp.route('/test', methods=['POST'])
def test_webhook():
    """Test webhook endpoint for development"""
    if not webhook_processor:
        return jsonify({
            'error': 'Webhook processor not initialized',
            'status': 'failed'
        }), 503
    
    try:
        # Sample test data
        test_data = {
            'review_id': 'test_001',
            'review_text': request.json.get('review_text', 'This is a test review for webhook processing'),
            'review_headline': request.json.get('review_headline', 'Test Review'),
            'star_rating': request.json.get('rating', 4),
            'verified_purchase': True,
            'vine_reviewer': False,
            'product_id': 'test_product_001',
            'customer_id': 'test_customer_001',
            'reviewer_id': 'test_reviewer_001',
            'review_date': datetime.now().isoformat(),
            'platform': 'test'
        }
        
        result = webhook_processor.process_review(test_data)
        return jsonify(result), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Test webhook failed: {str(e)}',
            'status': 'failed'
        }), 500

@webhook_bp.route('/status', methods=['GET'])
def webhook_status():
    """Get webhook system status"""
    status = {
        'webhook_processor': webhook_processor is not None,
        'ml_models_available': webhook_processor.ml_ensemble is not None if webhook_processor else False,
        'database_available': webhook_processor.db_manager is not None if webhook_processor else False,
        'supported_platforms': webhook_processor.supported_platforms if webhook_processor else [],
        'timestamp': datetime.now().isoformat()
    }
    
    return jsonify(status), 200