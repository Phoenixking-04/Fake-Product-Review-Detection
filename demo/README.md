# Demo Data for Fraud Detection System

This folder contains sample data for testing the fraud detection system.

## Files

### sample_reviews.csv
Sample product reviews for testing batch upload and individual review analysis.

**Columns:**
- `customer_id`: Unique customer identifier
- `product_id`: Amazon product ID
- `product_name`: Product name/title
- `star_rating`: Rating from 1-5 stars
- `review_headline`: Brief review summary
- `review_text`: Full review content
- `verified_purchase`: Y/N indicator
- `helpful_votes`: Number of helpful votes
- `total_votes`: Total number of votes
- `marketplace`: Country code (US, CA, UK, etc.)
- `product_category`: Product category

## Usage

### Batch Upload
1. Go to http://localhost:5000/batch
2. Upload `sample_reviews.csv`
3. View analysis results for all reviews

### Individual Review Test
Use any row from the CSV to test the "Add New Review" form at http://localhost:5000/add-review

### Example Reviews Included
1. **Legitimate Review** - Royal SE 2800 Spot Cleaner (detailed, balanced, helpful)
2. **High Quality** - Wireless Headphones (positive, verified purchase)
3. **Mixed Review** - Water Bottle (balanced pros/cons)
4. **Suspicious** - Running Shoes (extreme negative, unverified, all caps)
5. **Verified Purchase** - USB-C Cable (positive with specific details)
6. **Legitimate Negative** - Kitchen Knife Set (constructive criticism)
7. **High Quality** - Laptop Backpack (detailed positive feedback)

## Testing Scenarios

### Test Case 1: Legitimate Detailed Review
- Customer: CUSTOMER_54
- Product: Royal SE 2800 Spot Cleaner
- Expected: Low fraud score (legitimate classification)

### Test Case 2: Suspicious Negative Review
- Customer: CUSTOMER_1523
- Product: Running Shoes
- Expected: High fraud score (suspicious/fraudulent classification)
- Red flags: Unverified purchase, extreme language, all caps, excessive exclamation marks

### Test Case 3: Balanced Reviews
- Multiple examples with realistic pros and cons
- Expected: Legitimate classification with varying scores

## Notes
- All data is synthetic and created for demonstration purposes
- Reviews represent different fraud detection scenarios
- Use for testing ML models, rule-based detection, and UI functionality
