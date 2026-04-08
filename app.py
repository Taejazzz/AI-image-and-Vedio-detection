"""
Main entry point for AI Content Detector.

Run this file to start the application:
    python app.py

This will start the Flask server and serve both the API
and the frontend web interface.
"""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.app import app
from config import SERVER_CONFIG


if __name__ == "__main__":
    print()
    print("=" * 54)
    print("   AI Content Detector v1.0")
    print("   Detect AI-Generated Text & Images")
    print("=" * 54)
    print(f"   Web UI:  http://localhost:{SERVER_CONFIG['port']}")
    print(f"   API:     http://localhost:{SERVER_CONFIG['port']}/predict-text")
    print(f"            http://localhost:{SERVER_CONFIG['port']}/predict-image")
    print("=" * 54)
    print()
    
    app.run(
        host=SERVER_CONFIG["host"],
        port=SERVER_CONFIG["port"],
        debug=SERVER_CONFIG["debug"],
    )
