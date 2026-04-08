"""
Utility functions for AI Content Detector.
Includes text preprocessing, feature extraction, and image utilities.
"""

import re
import math
import numpy as np
from collections import Counter


# ═══════════════════════════════════════════════════════════════
#  TEXT UTILITIES
# ═══════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """
    Clean and normalize input text.
    
    Steps:
    1. Remove extra whitespace
    2. Remove special characters (keep basic punctuation)
    3. Normalize unicode characters
    
    Args:
        text: Raw input text
    Returns:
        Cleaned text string
    """
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove non-printable characters
    text = re.sub(r'[^\x20-\x7E\n\t]', '', text)
    return text


def calculate_perplexity_features(text: str) -> dict:
    """
    Calculate perplexity-related features from text.
    
    Perplexity measures how "surprised" a model is by the text.
    AI-generated text tends to have LOWER perplexity (more predictable).
    Human text tends to have HIGHER perplexity (more varied/creative).
    
    We use character-level n-gram approximation here as a lightweight
    alternative to full model-based perplexity.
    
    Args:
        text: Input text string
    Returns:
        Dictionary with perplexity-related features
    """
    if not text or len(text) < 10:
        return {"char_entropy": 0.0, "word_entropy": 0.0}
    
    # ── Character-level entropy ──
    char_counts = Counter(text.lower())
    total_chars = len(text)
    char_probs = [count / total_chars for count in char_counts.values()]
    char_entropy = -sum(p * math.log2(p) for p in char_probs if p > 0)
    
    # ── Word-level entropy ──
    words = text.lower().split()
    if len(words) < 2:
        return {"char_entropy": char_entropy, "word_entropy": 0.0}
    
    word_counts = Counter(words)
    total_words = len(words)
    word_probs = [count / total_words for count in word_counts.values()]
    word_entropy = -sum(p * math.log2(p) for p in word_probs if p > 0)
    
    return {
        "char_entropy": round(char_entropy, 4),
        "word_entropy": round(word_entropy, 4),
    }


def calculate_burstiness(text: str) -> dict:
    """
    Calculate burstiness features from text.
    
    Burstiness measures the variation in sentence length.
    - AI text tends to have UNIFORM sentence lengths (low burstiness)
    - Human text tends to have VARIED sentence lengths (high burstiness)
    
    Args:
        text: Input text string
    Returns:
        Dictionary with burstiness features
    """
    # Split into sentences
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if len(sentences) < 2:
        return {
            "burstiness_score": 0.0,
            "avg_sentence_length": 0.0,
            "sentence_length_std": 0.0,
        }
    
    # Calculate sentence lengths (in words)
    lengths = [len(s.split()) for s in sentences]
    avg_length = np.mean(lengths)
    std_length = np.std(lengths)
    
    # Burstiness = std / mean (coefficient of variation)
    # Higher burstiness → more likely human-written
    burstiness = std_length / avg_length if avg_length > 0 else 0.0
    
    return {
        "burstiness_score": round(float(burstiness), 4),
        "avg_sentence_length": round(float(avg_length), 4),
        "sentence_length_std": round(float(std_length), 4),
    }


def calculate_stylometric_features(text: str) -> dict:
    """
    Extract stylometric (writing style) features from text.
    
    These features capture the unique "fingerprint" of writing style:
    - Vocabulary richness (type-token ratio)
    - Average word length
    - Punctuation frequency
    - Function word usage
    
    Args:
        text: Input text string
    Returns:
        Dictionary with stylometric features
    """
    words = text.lower().split()
    
    if not words:
        return {
            "vocabulary_richness": 0.0,
            "avg_word_length": 0.0,
            "punctuation_ratio": 0.0,
            "unique_word_ratio": 0.0,
            "long_word_ratio": 0.0,
            "short_sentence_ratio": 0.0,
            "question_ratio": 0.0,
            "exclamation_ratio": 0.0,
        }
    
    # ── Vocabulary richness (Type-Token Ratio) ──
    # Higher TTR → richer vocabulary → more likely human
    unique_words = set(words)
    vocabulary_richness = len(unique_words) / len(words)
    
    # ── Average word length ──
    clean_words = [re.sub(r'[^\w]', '', w) for w in words]
    clean_words = [w for w in clean_words if w]
    avg_word_length = np.mean([len(w) for w in clean_words]) if clean_words else 0
    
    # ── Punctuation ratio ──
    punct_count = sum(1 for c in text if c in '.,;:!?-()[]{}"\'/\\')
    punctuation_ratio = punct_count / len(text) if text else 0
    
    # ── Unique word ratio ──
    unique_word_ratio = len(unique_words) / len(words)
    
    # ── Long word ratio (words > 6 chars) ──
    long_words = [w for w in clean_words if len(w) > 6]
    long_word_ratio = len(long_words) / len(clean_words) if clean_words else 0
    
    # ── Sentence analysis ──
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    if sentences:
        short_sentences = [s for s in sentences if len(s.split()) < 5]
        short_sentence_ratio = len(short_sentences) / len(sentences)
        
        questions = text.count('?')
        exclamations = text.count('!')
        total_sentences = len(sentences)
        question_ratio = questions / total_sentences
        exclamation_ratio = exclamations / total_sentences
    else:
        short_sentence_ratio = 0.0
        question_ratio = 0.0
        exclamation_ratio = 0.0
    
    return {
        "vocabulary_richness": round(float(vocabulary_richness), 4),
        "avg_word_length": round(float(avg_word_length), 4),
        "punctuation_ratio": round(float(punctuation_ratio), 4),
        "unique_word_ratio": round(float(unique_word_ratio), 4),
        "long_word_ratio": round(float(long_word_ratio), 4),
        "short_sentence_ratio": round(float(short_sentence_ratio), 4),
        "question_ratio": round(float(question_ratio), 4),
        "exclamation_ratio": round(float(exclamation_ratio), 4),
    }


def get_all_text_features(text: str) -> dict:
    """
    Extract ALL text features for analysis/display.
    
    Combines perplexity, burstiness, and stylometric features
    into a single feature dictionary.
    
    Args:
        text: Input text string
    Returns:
        Combined feature dictionary
    """
    features = {}
    features.update(calculate_perplexity_features(text))
    features.update(calculate_burstiness(text))
    features.update(calculate_stylometric_features(text))
    return features


def get_feature_vector(text: str) -> list:
    """
    Convert text features to a numerical vector for model input.
    
    Args:
        text: Input text string
    Returns:
        List of float values representing the feature vector
    """
    features = get_all_text_features(text)
    return list(features.values())


def highlight_suspicious_text(text: str, word_scores: dict) -> list:
    """
    Create highlighted spans indicating suspicious (AI-generated) portions.
    
    Args:
        text: Original text
        word_scores: Dictionary mapping word positions to suspicion scores
    Returns:
        List of dicts with 'text', 'score', and 'suspicious' fields
    """
    words = text.split()
    highlighted = []
    
    for i, word in enumerate(words):
        score = float(word_scores.get(i, 0.5))
        highlighted.append({
            "text": word,
            "score": round(score, 3),
            "suspicious": bool(score > 0.7),  # Mark if > 70% suspicious
        })
    
    return highlighted


# ═══════════════════════════════════════════════════════════════
#  IMAGE UTILITIES
# ═══════════════════════════════════════════════════════════════

def allowed_file(filename: str, allowed_extensions: set) -> bool:
    """
    Check if the uploaded file has an allowed extension.
    
    Args:
        filename: Name of uploaded file
        allowed_extensions: Set of allowed extensions (e.g. {'png', 'jpg'})
    Returns:
        True if file extension is allowed
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in allowed_extensions


def validate_image_size(file_size: int, max_size_mb: int = 16) -> bool:
    """
    Validate that uploaded image doesn't exceed max size.
    
    Args:
        file_size: Size in bytes
        max_size_mb: Maximum allowed size in megabytes
    Returns:
        True if file size is within limits
    """
    return file_size <= max_size_mb * 1024 * 1024
