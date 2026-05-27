"""
Rule-Based Fraud Detection
Extension of original Fake-Product-Review-Monitoring project
Implements 9 rule-based detection methods from the original research
"""

import re
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize, sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import TruncatedSVD
import numpy as np

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger', quiet=True)


class RuleBasedDetector:
    """
    Rule-based fraud detection following original research methodology
    Implements 9 detection rules from Fake-Product-Review-Monitoring
    """
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
    
    def preprocess_text(self, text):
        """Preprocess text for analysis"""
        text = str(text).lower()
        text = re.sub(r"that's", "that is", text)
        text = re.sub(r"there's", "there is", text)
        text = re.sub(r"what's", "what is", text)
        text = re.sub(r"where's", "where is", text)
        text = re.sub(r"won't", "will not", text)
        text = re.sub(r"\W", " ", text)
        text = re.sub(r"\d", " ", text)
        text = re.sub(r"\s+[a-z]\s+", " ", text)
        text = re.sub(r"^[a-z]\s+", " ", text)
        text = re.sub(r"\s+[a-z]$", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()
    
    def check_dual_sentiment(self, review_text, star_rating):
        """
        Rule 1: Detect reviews with conflicting sentiment and rating
        High star rating with negative text or vice versa
        """
        try:
            processed = self.preprocess_text(review_text)
            words = word_tokenize(processed)
            
            # Count positive/negative indicators
            positive_words = ['good', 'great', 'excellent', 'amazing', 'wonderful', 'best', 
                            'love', 'perfect', 'awesome', 'fantastic', 'nice']
            negative_words = ['bad', 'terrible', 'awful', 'worst', 'hate', 'poor', 
                            'disappointing', 'useless', 'waste', 'broken', 'defective']
            
            pos_count = sum(1 for w in words if w in positive_words)
            neg_count = sum(1 for w in words if w in negative_words)
            
            # Check for mismatch
            if star_rating >= 4 and neg_count > pos_count:
                return True, f"High rating ({star_rating}★) with negative sentiment"
            elif star_rating <= 2 and pos_count > neg_count:
                return True, f"Low rating ({star_rating}★) with positive sentiment"
            
            return False, None
        except Exception as e:
            return False, None
    
    def check_content_similarity(self, review_text, comparison_reviews=None):
        """
        Rule 6: Detect similar reviews using cosine similarity
        Similarity threshold: 0.6 (from original research)
        """
        if not comparison_reviews or len(comparison_reviews) < 2:
            return False, None
        
        try:
            reviews = [review_text] + comparison_reviews[:10]  # Compare with up to 10 recent reviews
            
            vectorizer = TfidfVectorizer(stop_words='english')
            tfidf_matrix = vectorizer.fit_transform(reviews)
            
            # Calculate cosine similarity with first review (the one being analyzed)
            similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
            
            max_similarity = max(similarities) if len(similarities) > 0 else 0
            
            if max_similarity > 0.6:
                return True, f"High similarity ({max_similarity:.2%}) with existing review"
            
            return False, None
        except Exception as e:
            return False, None
    
    def check_word_pattern(self, review_text):
        """
        Rule 7: Detect alarming tone - reviews with more verbs than nouns
        Indicates promotional or aggressive language
        """
        try:
            processed = self.preprocess_text(review_text)
            words = word_tokenize(processed)
            
            if len(words) < 3:
                return False, None
            
            # POS tagging
            tagged = nltk.pos_tag(words)
            
            nouns_count = sum(1 for _, tag in tagged if tag.startswith('NN'))
            verbs_count = sum(1 for _, tag in tagged if tag.startswith('VB'))
            
            if verbs_count > nouns_count and verbs_count > 3:
                return True, f"Alarming tone detected (verbs: {verbs_count} > nouns: {nouns_count})"
            
            return False, None
        except Exception as e:
            return False, None
    
    def check_personal_story(self, review_text):
        """
        Rule 8: Detect reviews where reviewer is writing personal stories
        Excessive use of personal pronouns "I" or "we"
        """
        try:
            sentences = sent_tokenize(review_text)
            if len(sentences) < 2:
                return False, None
            
            processed = self.preprocess_text(review_text)
            words = word_tokenize(processed)
            
            personal_pronouns = sum(1 for w in words if w in ['i', 'we'])
            
            if personal_pronouns > len(sentences) / 2:
                return True, f"Excessive personal pronouns ({personal_pronouns} in {len(sentences)} sentences)"
            
            return False, None
        except Exception as e:
            return False, None
    
    def check_meaningless_text_lsa(self, review_text, product_title=None):
        """
        Rule 9: Detect meaningless texts using LSA (Latent Semantic Analysis)
        Uses TruncatedSVD to check if review has meaningful content
        """
        try:
            # Prepare text
            texts = [review_text]
            if product_title:
                texts.append(product_title)
            
            processed_texts = [self.preprocess_text(t) for t in texts]
            
            # Check if only stopwords
            words = word_tokenize(processed_texts[0])
            non_stop = [w for w in words if w not in self.stop_words]
            
            if len(non_stop) == 0:
                return True, "Review contains only stopwords"
            
            # Check for single invalid word
            if len(words) == 1:
                if len(words[0]) <= 1 or not wordnet.synsets(words[0]):
                    return True, "Single invalid word"
            
            # LSA analysis
            if len(texts) >= 2:
                vectorizer = TfidfVectorizer(stop_words='english')
                X = vectorizer.fit_transform(processed_texts)
                
                if X.shape[1] < 2:  # Not enough features
                    return True, "Insufficient meaningful content"
                
                # SVD decomposition
                n_components = min(1, X.shape[1] - 1)
                if n_components < 1:
                    return True, "Insufficient content for LSA"
                
                lsa = TruncatedSVD(n_components=n_components, n_iter=100)
                lsa.fit(X)
                
                terms = vectorizer.get_feature_names_out()
                concept_words = {}
                
                for j, comp in enumerate(lsa.components_):
                    component_terms = list(zip(terms, comp))
                    sorted_terms = sorted(component_terms, key=lambda x: x[1], reverse=True)
                    sorted_terms = sorted_terms[:10]
                    concept_words[str(j)] = sorted_terms
                
                # Calculate sentence scores
                sentence_scores = []
                for key in concept_words.keys():
                    for sentence in processed_texts:
                        words_in_sentence = word_tokenize(sentence)
                        score = 0
                        for word in words_in_sentence:
                            for word_with_score in concept_words[key]:
                                if word == word_with_score[0]:
                                    score += word_with_score[1]
                        sentence_scores.append(score)
                
                if len(sentence_scores) > 0 and sentence_scores[0] == 0.0:
                    return True, "Zero semantic meaning (LSA score: 0)"
            
            return False, None
        except Exception as e:
            return False, None
    
    def check_short_meaningless(self, review_text):
        """Check for very short or meaningless reviews"""
        text = review_text.strip()
        words = word_tokenize(text)
        
        if len(words) <= 2:
            return True, f"Too short ({len(words)} words)"
        
        if len(text) <= 10:
            return True, f"Too short ({len(text)} characters)"
        
        return False, None
    
    def analyze_review(self, review_text, star_rating=3, product_title=None, 
                       comparison_reviews=None):
        """
        Rule-based analysis
        Returns dict with violations and overall suspicion level
        """
        violations = []
        
        # Rule 1: Dual sentiment
        is_violation, msg = self.check_dual_sentiment(review_text, star_rating)
        if is_violation:
            violations.append({'rule': 'Dual Sentiment', 'description': msg})
        
        # Rule 6: Content similarity
        is_violation, msg = self.check_content_similarity(review_text, comparison_reviews)
        if is_violation:
            violations.append({'rule': 'Content Similarity', 'description': msg})
        
        # Rule 7: Word pattern (alarming tone)
        is_violation, msg = self.check_word_pattern(review_text)
        if is_violation:
            violations.append({'rule': 'Alarming Tone', 'description': msg})
        
        # Rule 8: Personal story
        is_violation, msg = self.check_personal_story(review_text)
        if is_violation:
            violations.append({'rule': 'Personal Story', 'description': msg})
        
        # Rule 9: Meaningless text (LSA)
        is_violation, msg = self.check_meaningless_text_lsa(review_text, product_title)
        if is_violation:
            violations.append({'rule': 'Meaningless Content', 'description': msg})
        
        # Additional: Short/meaningless
        is_violation, msg = self.check_short_meaningless(review_text)
        if is_violation:
            violations.append({'rule': 'Insufficient Content', 'description': msg})
        
        # Calculate rule-based suspicion score
        rule_score = len(violations) * 0.15  # Each violation adds 15%
        rule_score = min(rule_score, 0.9)  # Cap at 90%
        
        return {
            'violations': violations,
            'violation_count': len(violations),
            'rule_suspicion_score': rule_score,
            'is_suspicious_by_rules': len(violations) >= 2  # 2+ violations = suspicious
        }
