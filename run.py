#!/usr/bin/env python3
"""
Fraud Detection System
Main application entry point with full dataset support
"""

import os
import sys
import argparse

# Force UTF-8 console output on Windows so unicode status symbols
# do not crash startup logging with charmap encoding errors.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add current directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)
sys.path.insert(0, os.path.join(current_dir, 'app'))

def main():
    parser = argparse.ArgumentParser(description='Fraud Detection System')
    parser.add_argument('--port', type=int, default=5000,
                        help='Port to run server on (default: 5000)')
    parser.add_argument('--batch-size', type=int, default=20000,
                        help='Batch size for data loading (default: 20000)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("FRAUD DETECTION SYSTEM - PHASE 4 FINAL VERSION")
    print("FULL DATASET MODE - COMPLETE DATA PROCESSING")
    print(f"   Batch Size: {args.batch_size:,} reviews per batch")
    print(f"   Dataset: ALL 92,464 reviews")
    print(f"   Training: 7-model ensemble (96.3% accuracy)")
    print(f"   Features: Model persistence + Incremental learning")
    
    # Set environment variables for batch processing
    os.environ['FULL_DATASET_MODE'] = 'true'
    os.environ['BATCH_SIZE'] = str(args.batch_size)
    print("=" * 60)
    
    try:
        # Import and run the app
        from app import app
        
        print(f"Server starting on http://localhost:{args.port}")
        
        # Run with debug mode for development
        app.run(host='0.0.0.0', port=args.port, debug=True)
        
    except Exception as e:
        print(f"Error starting application: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    main()