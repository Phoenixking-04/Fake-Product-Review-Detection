"""Reviewer Analytics Service
Behavioral Pattern Detection and Fraud Campaign Identification
"""

from flask import Blueprint, request, jsonify
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from collections import defaultdict
import json
import logging

analytics_bp = Blueprint('analytics', __name__, url_prefix='/analytics')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ReviewerAnalytics:
    """Analyze reviewer behavior patterns and detect fraud campaigns"""
    
    def __init__(self, db_manager=None):
        self.db_manager = db_manager
        self.fraud_indicators = {
            'excessive_posting': {'threshold': 10, 'weight': 0.3},
            'suspicious_timing': {'threshold': 5, 'weight': 0.2},
            'rating_manipulation': {'threshold': 0.8, 'weight': 0.25},
            'text_similarity': {'threshold': 0.7, 'weight': 0.15},
            'coordinated_behavior': {'threshold': 3, 'weight': 0.1}
        }
    
    def get_reviewer_history(self, reviewer_id, days_back=90):
        """Get reviewer's review history"""
        # In production, this would query the database
        # For now, simulate with sample data structure
        return {
            'reviewer_id': reviewer_id,
            'total_reviews': 0,
            'reviews': [],
            'first_review_date': None,
            'last_review_date': None
        }
    
    def analyze_posting_frequency(self, reviews):
        """Analyze review posting frequency patterns"""
        if not reviews:
            return {'score': 0.0, 'indicators': []}
        
        # Convert to DataFrame for analysis
        df = pd.DataFrame(reviews)
        
        if 'review_date' not in df.columns:
            return {'score': 0.0, 'indicators': ['No date information available']}
        
        try:
            df['review_date'] = pd.to_datetime(df['review_date'])
            df = df.sort_values('review_date')
            
            # Calculate daily posting frequency
            daily_counts = df.groupby(df['review_date'].dt.date).size()
            max_daily_posts = daily_counts.max() if not daily_counts.empty else 0
            
            # Calculate time gaps between reviews
            time_gaps = df['review_date'].diff().dt.total_seconds() / 3600  # Hours
            
            indicators = []
            score = 0.0
            
            # Check for excessive daily posting
            if max_daily_posts > self.fraud_indicators['excessive_posting']['threshold']:
                score += 0.4
                indicators.append(f'Posted {max_daily_posts} reviews in a single day')
            
            # Check for very short time gaps between reviews
            if len(time_gaps) > 1:
                short_gaps = time_gaps[time_gaps < 1].count()  # Reviews within 1 hour
                if short_gaps > 3:
                    score += 0.3
                    indicators.append(f'{short_gaps} reviews posted within 1-hour intervals')
            
            # Check for burst patterns (many reviews in short timespan)
            if len(reviews) > 5:
                recent_reviews = len([r for r in reviews if 
                                    datetime.fromisoformat(r.get('review_date', '2020-01-01')) > 
                                    datetime.now() - timedelta(days=7)])
                if recent_reviews > 8:
                    score += 0.2
                    indicators.append(f'{recent_reviews} reviews posted in the last week')
            
            return {
                'score': min(score, 1.0),
                'indicators': indicators,
                'max_daily_posts': int(max_daily_posts),
                'total_reviews': len(reviews),
                'avg_gap_hours': float(time_gaps.mean()) if len(time_gaps) > 1 else 0.0
            }
            
        except Exception as e:
            logger.error(f"Error analyzing posting frequency: {e}")
            return {'score': 0.0, 'indicators': ['Analysis failed'], 'error': str(e)}
    
    def analyze_rating_patterns(self, reviews):
        """Analyze suspicious rating patterns"""
        if not reviews:
            return {'score': 0.0, 'indicators': []}
        
        try:
            ratings = [float(r.get('star_rating', 0)) for r in reviews if r.get('star_rating')]
            
            if not ratings:
                return {'score': 0.0, 'indicators': ['No rating information available']}
            
            indicators = []
            score = 0.0
            
            # Calculate rating statistics
            avg_rating = np.mean(ratings)
            rating_std = np.std(ratings)
            extreme_ratings = sum(1 for r in ratings if r in [1, 5])
            
            # Check for extreme rating bias
            if avg_rating > 4.5 and len(ratings) > 3:
                score += 0.3
                indicators.append(f'Very high average rating: {avg_rating:.1f}')
            
            if avg_rating < 1.5 and len(ratings) > 3:
                score += 0.3
                indicators.append(f'Very low average rating: {avg_rating:.1f}')
            
            # Check for lack of rating variance (always same rating)
            if rating_std < 0.5 and len(ratings) > 5:
                score += 0.4
                indicators.append('Consistently identical ratings')
            
            # Check for excessive extreme ratings
            extreme_ratio = extreme_ratings / len(ratings)
            if extreme_ratio > 0.8 and len(ratings) > 4:
                score += 0.2
                indicators.append(f'{extreme_ratio:.1%} extreme ratings (1 or 5 stars)')
            
            return {
                'score': min(score, 1.0),
                'indicators': indicators,
                'average_rating': float(avg_rating),
                'rating_variance': float(rating_std),
                'extreme_rating_ratio': float(extreme_ratio)
            }
            
        except Exception as e:
            logger.error(f"Error analyzing rating patterns: {e}")
            return {'score': 0.0, 'indicators': ['Analysis failed'], 'error': str(e)}
    
    def analyze_text_patterns(self, reviews):
        """Analyze text similarity and suspicious patterns"""
        if not reviews:
            return {'score': 0.0, 'indicators': []}
        
        try:
            texts = [r.get('review_text', '') for r in reviews]
            headlines = [r.get('review_headline', '') for r in reviews]
            
            indicators = []
            score = 0.0
            
            # Check for very short reviews
            short_reviews = sum(1 for text in texts if len(text.strip()) < 20)
            if short_reviews > len(texts) * 0.7 and len(texts) > 3:
                score += 0.2
                indicators.append(f'{short_reviews} very short reviews')
            
            # Check for duplicate content
            unique_texts = len(set(text.strip().lower() for text in texts if text.strip()))
            if unique_texts < len(texts) * 0.8 and len(texts) > 3:
                score += 0.4
                indicators.append('High text similarity between reviews')
            
            # Check for template-like patterns
            common_phrases = defaultdict(int)
            for text in texts:
                words = text.lower().split()
                for i in range(len(words) - 2):
                    phrase = ' '.join(words[i:i+3])
                    common_phrases[phrase] += 1
            
            repeated_phrases = [phrase for phrase, count in common_phrases.items() 
                             if count > max(2, len(texts) * 0.3)]
            
            if repeated_phrases and len(texts) > 3:
                score += 0.3
                indicators.append(f'Repeated phrases detected: {len(repeated_phrases)} patterns')
            
            # Check for excessive punctuation or caps (spam indicators)
            caps_heavy = sum(1 for text in texts if sum(1 for c in text if c.isupper()) > len(text) * 0.3)
            if caps_heavy > len(texts) * 0.4 and len(texts) > 2:
                score += 0.2
                indicators.append('Excessive use of capital letters')
            
            return {
                'score': min(score, 1.0),
                'indicators': indicators,
                'text_uniqueness': float(unique_texts / len(texts)) if texts else 0.0,
                'average_length': float(np.mean([len(text) for text in texts])) if texts else 0.0,
                'repeated_phrase_count': len(repeated_phrases)
            }
            
        except Exception as e:
            logger.error(f"Error analyzing text patterns: {e}")
            return {'score': 0.0, 'indicators': ['Analysis failed'], 'error': str(e)}
    
    def analyze_product_patterns(self, reviews):
        """Analyze product targeting patterns"""
        if not reviews:
            return {'score': 0.0, 'indicators': []}
        
        try:
            products = [r.get('product_id', '') for r in reviews if r.get('product_id')]
            categories = [r.get('product_category', '') for r in reviews if r.get('product_category')]
            
            indicators = []
            score = 0.0
            
            # Check for single product obsession
            if products:
                unique_products = len(set(products))
                if unique_products == 1 and len(products) > 5:
                    score += 0.4
                    indicators.append('All reviews for single product')
                elif unique_products < len(products) * 0.3 and len(products) > 8:
                    score += 0.3
                    indicators.append('Heavy focus on few products')
            
            # Check for category targeting
            if categories:
                unique_categories = len(set(categories))
                if unique_categories == 1 and len(categories) > 10:
                    score += 0.2
                    indicators.append('All reviews in single category')
            
            return {
                'score': min(score, 1.0),
                'indicators': indicators,
                'unique_products': len(set(products)) if products else 0,
                'unique_categories': len(set(categories)) if categories else 0
            }
            
        except Exception as e:
            logger.error(f"Error analyzing product patterns: {e}")
            return {'score': 0.0, 'indicators': ['Analysis failed'], 'error': str(e)}
    
    def generate_risk_profile(self, reviewer_id, reviews=None):
        """Generate risk profile for reviewer"""
        if not reviews:
            reviewer_data = self.get_reviewer_history(reviewer_id)
            reviews = reviewer_data.get('reviews', [])
        
        if not reviews:
            return {
                'reviewer_id': reviewer_id,
                'risk_level': 'unknown',
                'overall_score': 0.0,
                'analysis': 'No review data available',
                'generated_at': datetime.now().isoformat()
            }
        
        # Run all analyses
        frequency_analysis = self.analyze_posting_frequency(reviews)
        rating_analysis = self.analyze_rating_patterns(reviews)
        text_analysis = self.analyze_text_patterns(reviews)
        product_analysis = self.analyze_product_patterns(reviews)
        
        # Calculate weighted overall score
        overall_score = (
            frequency_analysis['score'] * self.fraud_indicators['excessive_posting']['weight'] +
            rating_analysis['score'] * self.fraud_indicators['rating_manipulation']['weight'] +
            text_analysis['score'] * self.fraud_indicators['text_similarity']['weight'] +
            product_analysis['score'] * self.fraud_indicators['coordinated_behavior']['weight']
        )
        
        # Determine risk level
        if overall_score > 0.7:
            risk_level = 'high'
        elif overall_score > 0.4:
            risk_level = 'medium'
        elif overall_score > 0.1:
            risk_level = 'low'
        else:
            risk_level = 'minimal'
        
        # Compile all indicators
        all_indicators = (
            frequency_analysis.get('indicators', []) +
            rating_analysis.get('indicators', []) +
            text_analysis.get('indicators', []) +
            product_analysis.get('indicators', [])
        )
        
        return {
            'reviewer_id': reviewer_id,
            'risk_level': risk_level,
            'overall_score': float(overall_score),
            'component_scores': {
                'posting_frequency': frequency_analysis['score'],
                'rating_patterns': rating_analysis['score'],
                'text_patterns': text_analysis['score'],
                'product_targeting': product_analysis['score']
            },
            'detailed_analysis': {
                'frequency': frequency_analysis,
                'ratings': rating_analysis,
                'text': text_analysis,
                'products': product_analysis
            },
            'risk_indicators': all_indicators,
            'review_count': len(reviews),
            'analysis_period_days': 90,
            'generated_at': datetime.now().isoformat()
        }
    
    def detect_fraud_campaigns(self, reviewer_groups):
        """Detect coordinated fraud campaigns across multiple reviewers"""
        campaigns = []
        
        try:
            # Group reviewers by suspicious patterns
            high_risk_reviewers = []
            suspicious_patterns = defaultdict(list)
            
            for reviewer_data in reviewer_groups:
                profile = reviewer_data.get('risk_profile', {})
                if profile.get('risk_level') in ['high', 'medium']:
                    high_risk_reviewers.append(reviewer_data)
                    
                    # Group by similar indicators
                    for indicator in profile.get('risk_indicators', []):
                        suspicious_patterns[indicator].append(reviewer_data['reviewer_id'])
            
            # Identify potential campaigns
            for pattern, reviewers in suspicious_patterns.items():
                if len(reviewers) >= 3:  # At least 3 reviewers with same pattern
                    campaign = {
                        'campaign_id': f"campaign_{abs(hash(pattern + str(sorted(reviewers))))%10000:04d}",
                        'pattern_type': pattern,
                        'involved_reviewers': reviewers,
                        'reviewer_count': len(reviewers),
                        'detection_confidence': min(0.9, len(reviewers) / 10),
                        'detected_at': datetime.now().isoformat()
                    }
                    campaigns.append(campaign)
            
            return {
                'total_campaigns': len(campaigns),
                'high_risk_reviewers': len(high_risk_reviewers),
                'campaigns': campaigns,
                'analysis_timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error detecting fraud campaigns: {e}")
            return {
                'total_campaigns': 0,
                'error': str(e),
                'analysis_timestamp': datetime.now().isoformat()
            }

# Global analytics instance
reviewer_analytics = None

def init_reviewer_analytics(db_manager):
    """Initialize reviewer analytics with database manager"""
    global reviewer_analytics
    reviewer_analytics = ReviewerAnalytics(db_manager)

@analytics_bp.route('/reviewer/<reviewer_id>')
def analyze_reviewer(reviewer_id):
    """Analyze individual reviewer behavior patterns"""
    if not reviewer_analytics:
        return jsonify({
            'error': 'Analytics service not initialized',
            'status': 'failed'
        }), 503
    
    try:
        # In production, this would fetch real data from database
        # For demonstration, create sample data structure
        sample_reviews = [
            {
                'review_id': f'{reviewer_id}_001',
                'review_text': 'Sample review text for analysis',
                'review_headline': 'Sample Review',
                'star_rating': 5,
                'product_id': 'PROD001',
                'product_category': 'Electronics',
                'review_date': (datetime.now() - timedelta(days=1)).isoformat()
            }
        ]
        
        risk_profile = reviewer_analytics.generate_risk_profile(reviewer_id, sample_reviews)
        return jsonify(risk_profile), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Analysis failed: {str(e)}',
            'status': 'failed'
        }), 500

@analytics_bp.route('/campaigns')
def detect_campaigns():
    """Detect fraud campaigns across reviewers"""
    if not reviewer_analytics:
        return jsonify({
            'error': 'Analytics service not initialized',
            'status': 'failed'
        }), 503
    
    try:
        # In production, this would analyze actual reviewer data
        # For demonstration, create sample data
        sample_reviewer_groups = [
            {
                'reviewer_id': 'reviewer_001',
                'risk_profile': {
                    'risk_level': 'high',
                    'risk_indicators': ['Posted 15 reviews in a single day', 'Excessive use of capital letters']
                }
            },
            {
                'reviewer_id': 'reviewer_002',
                'risk_profile': {
                    'risk_level': 'high',
                    'risk_indicators': ['Posted 15 reviews in a single day', 'Very high average rating: 4.9']
                }
            }
        ]
        
        campaign_analysis = reviewer_analytics.detect_fraud_campaigns(sample_reviewer_groups)
        return jsonify(campaign_analysis), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Campaign detection failed: {str(e)}',
            'status': 'failed'
        }), 500

@analytics_bp.route('/batch-analyze', methods=['POST'])
def batch_analyze_reviewers():
    """Analyze multiple reviewers in batch"""
    if not reviewer_analytics:
        return jsonify({
            'error': 'Analytics service not initialized',
            'status': 'failed'
        }), 503
    
    data = request.get_json()
    if not data or 'reviewer_ids' not in data:
        return jsonify({
            'error': 'reviewer_ids field is required',
            'status': 'failed'
        }), 400
    
    reviewer_ids = data['reviewer_ids']
    if not isinstance(reviewer_ids, list) or len(reviewer_ids) > 100:
        return jsonify({
            'error': 'reviewer_ids must be a list with max 100 items',
            'status': 'failed'
        }), 400
    
    try:
        results = []
        for reviewer_id in reviewer_ids:
            # Generate sample data for each reviewer
            sample_reviews = []  # In production, fetch from database
            
            risk_profile = reviewer_analytics.generate_risk_profile(reviewer_id, sample_reviews)
            results.append(risk_profile)
        
        return jsonify({
            'total_analyzed': len(results),
            'high_risk_count': len([r for r in results if r['risk_level'] == 'high']),
            'medium_risk_count': len([r for r in results if r['risk_level'] == 'medium']),
            'results': results,
            'analysis_timestamp': datetime.now().isoformat()
        }), 200
        
    except Exception as e:
        return jsonify({
            'error': f'Batch analysis failed: {str(e)}',
            'status': 'failed'
        }), 500

@analytics_bp.route('/patterns')
def get_fraud_patterns():
    """Get fraud detection patterns and thresholds"""
    if not reviewer_analytics:
        return jsonify({
            'error': 'Analytics service not initialized',
            'status': 'failed'
        }), 503
    
    return jsonify({
        'fraud_indicators': reviewer_analytics.fraud_indicators,
        'risk_levels': {
            'high': 'Score > 0.7',
            'medium': '0.4 < Score <= 0.7',
            'low': '0.1 < Score <= 0.4',
            'minimal': 'Score <= 0.1'
        },
        'analysis_components': [
            'posting_frequency',
            'rating_patterns',
            'text_patterns',
            'product_targeting'
        ],
        'timestamp': datetime.now().isoformat()
    }), 200

@analytics_bp.route('/status')
def analytics_status():
    """Get analytics service status"""
    status = {
        'analytics_available': reviewer_analytics is not None,
        'database_connected': reviewer_analytics.db_manager is not None if reviewer_analytics else False,
        'supported_analyses': [
            'reviewer_risk_profiling',
            'fraud_campaign_detection',
            'behavioral_pattern_analysis',
            'batch_reviewer_analysis'
        ],
        'fraud_indicators': list(reviewer_analytics.fraud_indicators.keys()) if reviewer_analytics else [],
        'timestamp': datetime.now().isoformat()
    }
    
    return jsonify(status), 200