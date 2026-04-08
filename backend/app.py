"""
Flask Backend API for AI Content Detector.

Provides RESTful endpoints for text and image detection.

Endpoints:
    POST /predict-text   → Analyze text for AI generation
    POST /predict-image  → Analyze image for AI generation
    GET  /health         → Health check
    GET  /               → Serve frontend

Author: AI Content Detector Team
"""

import os
import sys
import traceback
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SERVER_CONFIG, DETECTION_THRESHOLDS
from backend.utils import allowed_file, validate_image_size


# ---------------------------------------------------------------
#  APP INITIALIZATION
# ---------------------------------------------------------------

app = Flask(
    __name__,
    static_folder=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "frontend"
    ),
)
CORS(app)  # Enable Cross-Origin requests

# Configure upload settings
app.config["MAX_CONTENT_LENGTH"] = SERVER_CONFIG["max_content_length"]

# Upload directory
UPLOAD_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "uploads"
)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── Lazy-load models (loaded on first request) ──
# This avoids blocking startup and reduces memory if only one module is used
_text_detector = None
_image_detector = None


def get_text_detector():
    """Lazy-load text detector model."""
    global _text_detector
    if _text_detector is None:
        print("[API] Loading text detector model...")
        from backend.text_detector import TextDetector
        _text_detector = TextDetector()
    return _text_detector


def get_image_detector():
    """Lazy-load image detector model."""
    global _image_detector
    if _image_detector is None:
        print("[API] Loading image detector model...")
        from backend.image_detector import ImageDetector
        _image_detector = ImageDetector()
    return _image_detector


# ---------------------------------------------------------------
#  ROUTES
# ---------------------------------------------------------------

# ── Frontend Routes ──────────────────────────────────────────

@app.route("/")
def serve_frontend():
    """Serve the main frontend page."""
    return send_from_directory(app.static_folder, "index.html")


@app.route("/<path:path>")
def serve_static(path):
    """Serve static files (CSS, JS, images)."""
    return send_from_directory(app.static_folder, path)


# ── Health Check ─────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health_check():
    """
    Health check endpoint.
    
    Returns system status and model availability.
    """
    return jsonify({
        "status": "healthy",
        "models": {
            "text_detector": _text_detector is not None,
            "image_detector": _image_detector is not None,
        },
        "version": "1.0.0",
    })


# ── Text Detection Endpoint ─────────────────────────────────

@app.route("/predict-text", methods=["POST"])
def predict_text():
    """
    Analyze text to detect if it's AI-generated.
    
    Request Body (JSON):
        {
            "text": "The text to analyze..."
        }
    
    Response (JSON):
        {
            "success": true,
            "prediction": "AI-Generated",
            "confidence": 0.92,
            "probabilities": {
                "Human-Written": 0.08,
                "AI-Generated": 0.92
            },
            "features": {
                "char_entropy": 4.12,
                "word_entropy": 8.56,
                "burstiness_score": 0.34,
                ...
            },
            "highlighted_text": [
                {"text": "word", "score": 0.8, "suspicious": true},
                ...
            ]
        }
    """
    try:
        # ── Validate request ──
        data = request.get_json()
        
        if not data or "text" not in data:
            return jsonify({
                "success": False,
                "error": "Missing 'text' field in request body",
            }), 400
        
        text = data["text"].strip()
        
        if not text:
            return jsonify({
                "success": False,
                "error": "Text cannot be empty",
            }), 400
        
        if len(text) < 20:
            return jsonify({
                "success": False,
                "error": "Text too short. Please provide at least 20 characters.",
            }), 400
        
        # ── Run prediction ──
        detector = get_text_detector()
        result = detector.predict(text)
        
        return jsonify({
            "success": True,
            **result,
        })
    
    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": f"Internal server error: {str(e)}",
        }), 500


# ── Image Detection Endpoint ────────────────────────────────

@app.route("/predict-image", methods=["POST"])
def predict_image():
    """
    Analyze an uploaded image to detect if it's AI-generated.
    
    Request: multipart/form-data with 'image' file field
    
    Response (JSON):
        {
            "success": true,
            "prediction": "AI-Generated",
            "confidence": 0.87,
            "probabilities": {
                "Real Image": 0.13,
                "AI-Generated": 0.87
            },
            "features": {
                "spectral_centroid_x": 0.50,
                "high_freq_ratio": 0.43,
                ...
            },
            "heatmap": "base64-encoded-png-string..."
        }
    """
    try:
        # ── Validate request ──
        if "image" not in request.files:
            return jsonify({
                "success": False,
                "error": "No image file provided. Use 'image' field.",
            }), 400
        
        file = request.files["image"]
        
        if file.filename == "":
            return jsonify({
                "success": False,
                "error": "No file selected",
            }), 400
        
        # Check file extension
        if not allowed_file(file.filename, SERVER_CONFIG["allowed_image_extensions"]):
            return jsonify({
                "success": False,
                "error": f"Invalid file type. Allowed: {', '.join(SERVER_CONFIG['allowed_image_extensions'])}",
            }), 400
        
        # ── Read image bytes ──
        image_bytes = file.read()
        
        if not validate_image_size(len(image_bytes)):
            return jsonify({
                "success": False,
                "error": "Image too large. Maximum 16 MB allowed.",
            }), 400
        
        # ── Run prediction ──
        detector = get_image_detector()
        result = detector.predict(image_bytes, filename=file.filename)
        
        return jsonify({
            "success": True,
            **result,
        })
    
    except Exception as e:
        traceback.print_exc()
        return jsonify({
            "success": False,
            "error": f"Internal server error: {str(e)}",
        }), 500


# ---------------------------------------------------------------
#  ERROR HANDLERS
# ---------------------------------------------------------------

@app.errorhandler(413)
def too_large(e):
    """Handle file too large errors."""
    return jsonify({
        "success": False,
        "error": "File too large. Maximum 16 MB allowed.",
    }), 413


@app.errorhandler(404)
def not_found(e):
    """Handle 404 errors."""
    return jsonify({
        "success": False,
        "error": "Endpoint not found",
    }), 404


@app.errorhandler(500)
def server_error(e):
    """Handle internal server errors."""
    return jsonify({
        "success": False,
        "error": "Internal server error",
    }), 500


# ---------------------------------------------------------------
#  MAIN
# ---------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  AI Content Detector API Server")
    print("=" * 60)
    print(f"  Frontend: http://localhost:{SERVER_CONFIG['port']}")
    print(f"  API Docs:")
    print(f"    POST /predict-text  - Analyze text")
    print(f"    POST /predict-image - Analyze image")
    print(f"    GET  /health        - Health check")
    print("=" * 60)
    
    app.run(
        host=SERVER_CONFIG["host"],
        port=SERVER_CONFIG["port"],
        debug=SERVER_CONFIG["debug"],
    )
