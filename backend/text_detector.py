"""
Text Detection Module for AI Content Detector.

This module provides TWO detection modes:

1. LIGHTWEIGHT MODE (default, instant):
   - Uses statistical analysis and handcrafted features
   - No model download required
   - Works immediately out of the box
   - Uses perplexity, burstiness, and stylometric features

2. TRANSFORMER MODE (optional, after training):
   - Uses RoBERTa-based transformer model
   - Requires downloading ~500MB model
   - Higher accuracy after fine-tuning
   - Activate by training with train_text_model.py
"""

import os
import re
import math
import numpy as np

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TEXT_CONFIG
from backend.utils import (
    clean_text,
    get_all_text_features,
    get_feature_vector,
    highlight_suspicious_text,
)


# ---------------------------------------------------------------
#  LIGHTWEIGHT STATISTICAL DETECTOR (No model download needed)
# ---------------------------------------------------------------

class LightweightTextDetector:
    """
    Fast text detector that uses ONLY statistical features.
    
    Detection signals used:
    1. Burstiness: AI text has LOW burstiness (uniform sentence lengths)
    2. Vocabulary Richness: AI text has moderate, consistent vocabulary
    3. Perplexity (entropy): AI text tends to have specific entropy patterns
    4. Sentence Structure: AI text has predictable sentence structures
    5. Punctuation: AI text uses punctuation more consistently
    6. Word Length: AI text tends to use medium-length words
    
    This provides INSTANT results without any model loading.
    """
    
    def __init__(self):
        # Weights learned from analysis of AI vs Human text patterns:
        # These thresholds are based on research into AI text characteristics
        self.weights = {
            "burstiness_score": -2.5,      # Low burstiness → AI (negative weight)
            "vocabulary_richness": -1.8,    # Moderate vocab → AI
            "avg_word_length": 0.8,         # Longer words → AI
            "punctuation_ratio": 1.2,       # Consistent punctuation → AI
            "char_entropy": -0.5,           # Lower entropy → AI
            "word_entropy": -0.7,           # Lower word entropy → AI
            "long_word_ratio": 1.5,         # More long words → AI
            "short_sentence_ratio": -1.0,   # Fewer short sentences → AI
            "question_ratio": -0.6,         # Fewer questions → AI
            "exclamation_ratio": -0.8,      # Fewer exclamations → AI
        }
        
        # Reference means for normalization (from typical AI text)
        self.ai_means = {
            "burstiness_score": 0.25,
            "vocabulary_richness": 0.65,
            "avg_word_length": 5.5,
            "punctuation_ratio": 0.045,
            "char_entropy": 4.2,
            "word_entropy": 7.5,
            "long_word_ratio": 0.35,
            "short_sentence_ratio": 0.1,
            "question_ratio": 0.02,
            "exclamation_ratio": 0.01,
        }
        
        self.human_means = {
            "burstiness_score": 0.55,
            "vocabulary_richness": 0.72,
            "avg_word_length": 4.8,
            "punctuation_ratio": 0.055,
            "char_entropy": 4.5,
            "word_entropy": 8.5,
            "long_word_ratio": 0.25,
            "short_sentence_ratio": 0.25,
            "question_ratio": 0.08,
            "exclamation_ratio": 0.05,
        }
        
        print("[TextDetector] Lightweight mode initialized (instant analysis)")
    
    @staticmethod
    def _amplify_confidence(prob: float, strength: float = 2.0) -> float:
        """
        Push probability toward 0 or 1 using power-curve amplification.
        Converts weak signals (0.55) into strong ones (0.80+).
        """
        centered = prob - 0.5
        sign = 1 if centered >= 0 else -1
        magnitude = abs(centered) * 2  # Scale to 0..1
        amplified = magnitude ** (1.0 / strength)
        result = 0.5 + sign * amplified * 0.5
        return max(0.02, min(0.98, result))
    
    def predict(self, text: str) -> dict:
        """Analyze text using statistical features only."""
        
        cleaned = clean_text(text)
        words = cleaned.split()
        word_count = len(words)
        
        if word_count < 3:
            return {
                "prediction": "Unknown",
                "confidence": 0.0,
                "probabilities": {"Human-Written": 0.5, "AI-Generated": 0.5},
                "features": {},
                "highlighted_text": [],
                "error": "Text too short. Please provide at least 3 words.",
            }
        
        # Extract all features
        features = get_all_text_features(cleaned)
        
        # Calculate AI score based on how close features are to AI patterns
        ai_score = 0.0
        human_score = 0.0
        total_weight = 0.0
        
        for feature_name, weight in self.weights.items():
            if feature_name in features:
                value = features[feature_name]
                ai_mean = self.ai_means.get(feature_name, 0)
                human_mean = self.human_means.get(feature_name, 0)
                
                ai_dist = abs(value - ai_mean)
                human_dist = abs(value - human_mean)
                
                if ai_dist + human_dist > 0:
                    ai_similarity = 1.0 - (ai_dist / (ai_dist + human_dist))
                else:
                    ai_similarity = 0.5
                
                abs_weight = abs(weight)
                ai_score += ai_similarity * abs_weight
                human_score += (1 - ai_similarity) * abs_weight
                total_weight += abs_weight
        
        # Additional heuristic checks (MAJOR scoring factor)
        heuristic_signals = self._check_heuristics(cleaned, features)
        ai_score += heuristic_signals["ai_boost"]
        human_score += heuristic_signals["human_boost"]
        total_weight += heuristic_signals["weight"]
        
        # SHORT TEXT BIAS: Short casual text is almost always human-written.
        # AI models typically produce longer, more structured outputs.
        if word_count < 30:
            # Strong human bias for short text
            length_boost = (30 - word_count) / 30.0 * 3.0  # Up to 3.0 boost
            human_score += length_boost
            total_weight += length_boost
        
        # FORMALITY CHECK: Casual/informal text is almost always human
        formality = self._measure_formality(cleaned)
        if formality < 0.3:  # Very informal
            human_score += 4.0
            total_weight += 4.0
        elif formality < 0.5:  # Somewhat informal
            human_score += 2.0
            total_weight += 2.0
        elif formality > 0.8:  # Very formal
            ai_score += 2.0
            total_weight += 2.0
        
        
        # Normalize to probabilities
        if total_weight > 0:
            raw_ai_prob = ai_score / (ai_score + human_score)
        else:
            raw_ai_prob = 0.5
        
        # CONFIDENCE AMPLIFICATION: Push scores toward extremes
        # This converts a weak 0.6 into a strong 0.85+
        ai_prob = self._amplify_confidence(raw_ai_prob, strength=2.0)
        human_prob = 1.0 - ai_prob
        
        # THRESHOLD: Require >= 60% to label as AI-Generated.
        # This reduces false positives on borderline/casual text.
        if ai_prob >= 0.60:
            prediction = "AI-Generated"
            confidence = ai_prob
        else:
            prediction = "Human-Written"
            confidence = human_prob
        
        # Generate word-level suspicion scores
        word_scores = self._score_words(cleaned, ai_prob)
        highlighted = highlight_suspicious_text(cleaned, word_scores)
        
        return {
            "prediction": prediction,
            "confidence": round(float(confidence), 4),
            "probabilities": {
                "Human-Written": round(float(human_prob), 4),
                "AI-Generated": round(float(ai_prob), 4),
            },
            "features": features,
            "highlighted_text": highlighted,
        }
    
    def _measure_formality(self, text: str) -> float:
        """
        Measure text formality on a 0-1 scale.
        0 = very informal/casual, 1 = very formal/academic.
        """
        text_lower = text.lower()
        words = text_lower.split()
        if not words:
            return 0.5
        
        formality_score = 0.5  # Start neutral
        
        # --- INFORMAL INDICATORS (decrease formality) ---
        
        # Abbreviations and slang
        slang_words = {
            "u", "ur", "r", "y", "k", "ok", "yep", "nope", "yeah", "yea",
            "nah", "lol", "lmao", "haha", "hehe", "omg", "wtf", "smh",
            "tbh", "imo", "imho", "idk", "idc", "ikr", "bruh", "bro",
            "gonna", "wanna", "gotta", "kinda", "sorta", "dunno",
            "ain't", "btw", "ngl", "fr", "rn", "bc", "cuz", "tho",
            "pls", "plz", "thx", "ty", "np", "ofc", "ily", "bff",
        }
        clean_words = [re.sub(r'[^\w]', '', w) for w in words]
        slang_count = sum(1 for w in clean_words if w in slang_words)
        formality_score -= slang_count * 0.12
        
        # Repeated punctuation ("??", "!!", "...")
        if re.search(r'[?!]{2,}', text):
            formality_score -= 0.15
        if '...' in text:
            formality_score -= 0.08
        
        # All lowercase (no capitalization)
        if text == text.lower():
            formality_score -= 0.1
        
        # Very short words on average (casual = shorter words)
        avg_len = np.mean([len(w) for w in clean_words if w]) if clean_words else 0
        if avg_len < 4.0:
            formality_score -= 0.1
        
        # Contractions
        contractions = ["don't", "can't", "won't", "isn't", "aren't",
                       "i'm", "i've", "i'll", "i'd", "it's", "that's",
                       "there's", "what's", "who's", "let's", "couldn't",
                       "shouldn't", "wouldn't", "didn't", "doesn't"]
        contr_count = sum(1 for c in contractions if c in text_lower)
        formality_score -= contr_count * 0.03
        
        # --- FORMAL INDICATORS (increase formality) ---
        
        # Academic/formal vocabulary
        formal_words = {
            "furthermore", "moreover", "consequently", "nevertheless",
            "comprehensive", "multifaceted", "encompasses", "significant",
            "fundamental", "demonstrates", "facilitates", "subsequently",
            "paradigm", "stakeholders", "innovative", "transformative",
            "holistic", "discourse", "implications", "perspectives",
            "framework", "methodology", "implementation", "infrastructure",
            "optimization", "utilization", "conceptualization",
        }
        formal_count = sum(1 for w in clean_words if w in formal_words)
        formality_score += formal_count * 0.1
        
        # Long average word length (formal text uses bigger words)
        if avg_len > 6.0:
            formality_score += 0.1
        
        # Passive voice indicators
        passive_markers = ["is being", "was being", "has been", "have been",
                          "had been", "will be", "can be", "could be",
                          "should be", "must be", "might be"]
        passive_count = sum(1 for p in passive_markers if p in text_lower)
        formality_score += passive_count * 0.05
        
        # Clamp to [0, 1]
        return max(0.0, min(1.0, formality_score))
    
    def _check_heuristics(self, text: str, features: dict) -> dict:
        """
        Apply additional heuristic checks for AI detection.
        
        These are patterns commonly found in AI-generated text.
        """
        ai_boost = 0.0
        human_boost = 0.0
        weight = 0.0
        
        # 1. Check for overly formal language patterns
        formal_phrases = [
            "it is important to note", "in conclusion", "furthermore",
            "moreover", "in the realm of", "it is worth noting",
            "comprehensive", "multifaceted", "encompasses",
            "significant", "fundamental", "essential",
            "demonstrates", "illustrates", "facilitates",
            "subsequently", "consequently", "nevertheless",
            "stakeholders", "paradigm", "leverage",
            "innovative", "transformative", "holistic",
        ]
        text_lower = text.lower()
        formal_count = sum(1 for phrase in formal_phrases if phrase in text_lower)
        if formal_count >= 3:
            ai_boost += 2.0
            weight += 2.0
        elif formal_count >= 1:
            ai_boost += 0.8
            weight += 1.0
        
        # 2. Check for casual/informal language (STRONG human indicators)
        informal_markers = [
            "lol", "haha", "hehe", "omg", "tbh", "imo", "idk",
            "gonna", "wanna", "gotta", "kinda", "sorta", "dunno",
            "...", "!!", "??", "btw", "ngl", "fr", "rn",
            "bruh", "bro", "dude", "yo", "yep", "nope", "yea",
            "nah", "smh", "lmao", "rofl", "xd",
        ]
        informal_count = sum(1 for marker in informal_markers if marker in text_lower)
        if informal_count >= 3:
            human_boost += 5.0
            weight += 5.0
        elif informal_count >= 2:
            human_boost += 3.5
            weight += 3.5
        elif informal_count >= 1:
            human_boost += 2.0
            weight += 2.0
        
        # 2b. Check for abbreviations like "u" for "you", "r" for "are"
        abbrev_words = {"u", "ur", "r", "y", "k", "pls", "plz", "thx", "ty",
                        "bc", "cuz", "tho", "w/", "b4", "2" }
        text_words = [re.sub(r'[^\w]', '', w).lower() for w in text.split()]
        abbrev_count = sum(1 for w in text_words if w in abbrev_words)
        if abbrev_count >= 1:
            human_boost += 3.0
            weight += 3.0
        
        # 3. Check sentence length uniformity (AI tends to be uniform)
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        if len(sentences) >= 3:
            lengths = [len(s.split()) for s in sentences]
            cv = np.std(lengths) / np.mean(lengths) if np.mean(lengths) > 0 else 0
            if cv < 0.3:  # Very uniform -> likely AI
                ai_boost += 1.5
                weight += 1.5
            elif cv > 0.7:  # Very varied -> likely human
                human_boost += 1.5
                weight += 1.5
        
        # 4. Check for first-person + personal narrative (human-like)
        first_person = ["i think", "i believe", "i feel", "in my opinion",
                        "personally", "my experience", "i've", "i'm",
                        "i was", "i had", "i remember", "i love", "i hate",
                        "i like", "i want", "i need", "i know", "i don't",
                        "my friend", "my mom", "my dad", "my cat", "my dog"]
        fp_count = sum(1 for fp in first_person if fp in text_lower)
        if fp_count >= 3:
            human_boost += 3.0
            weight += 3.0
        elif fp_count >= 1:
            human_boost += 2.0
            weight += 2.0
        
        # 5. Check for hedging language (AI tends to hedge more formally)
        hedging = ["it could be argued", "one might say", "it is possible that",
                   "research suggests", "studies have shown", "evidence indicates",
                   "it is worth noting", "it should be noted"]
        hedge_count = sum(1 for h in hedging if h in text_lower)
        if hedge_count >= 2:
            ai_boost += 2.0
            weight += 2.0
        elif hedge_count >= 1:
            ai_boost += 1.0
            weight += 1.0
        
        # 6. Check if text has emotional/personal tone
        emotional_words = ["love", "hate", "amazing", "awesome", "terrible",
                          "horrible", "beautiful", "ugly", "happy", "sad",
                          "angry", "excited", "scared", "funny", "crazy",
                          "cool", "cute", "weird", "boring"]
        emotion_count = sum(1 for e in emotional_words if e in text_lower)
        if emotion_count >= 2:
            human_boost += 2.0
            weight += 2.0
        elif emotion_count >= 1:
            human_boost += 1.0
            weight += 1.0
        
        # 7. Questions directed at reader (very human)
        direct_questions = ["do you", "don't you", "have you", "are you",
                           "can you", "would you", "what do you", "how do you",
                           "right?", "isn't it", "don't u", "do u"]
        q_count = sum(1 for q in direct_questions if q in text_lower)
        if q_count >= 1:
            human_boost += 2.5
            weight += 2.5
        
        return {
            "ai_boost": ai_boost,
            "human_boost": human_boost,
            "weight": max(weight, 0.01),
        }
    
    def _score_words(self, text: str, ai_prob: float) -> dict:
        """Score individual words for highlighting."""
        words = text.split()
        word_scores = {}
        
        # Words that are strong AI indicators
        ai_words = {
            "comprehensive", "multifaceted", "encompasses", "furthermore",
            "moreover", "significant", "fundamental", "demonstrates",
            "facilitates", "subsequently", "consequently", "nevertheless",
            "stakeholders", "paradigm", "leverage", "innovative",
            "transformative", "holistic", "crucial", "pivotal",
            "realm", "landscape", "nuanced", "robust",
        }
        
        for i, word in enumerate(words):
            clean_word = re.sub(r'[^\w]', '', word).lower()
            
            if clean_word in ai_words:
                word_scores[i] = min(1.0, ai_prob + 0.2)
            else:
                # Base score proportional to overall AI probability
                base = ai_prob * 0.4
                # Add slight variation
                variation = np.sin(i * 0.7) * 0.1
                word_scores[i] = max(0.0, min(1.0, base + variation))
        
        return word_scores


# ---------------------------------------------------------------
#  TRANSFORMER-BASED DETECTOR (requires model training)
# ---------------------------------------------------------------

class TransformerTextDetector:
    """
    Full RoBERTa-based detector. Only used when a trained model exists.
    This is activated after running: python training/train_text_model.py
    """
    
    def __init__(self):
        import torch
        import torch.nn as nn
        from transformers import RobertaTokenizer, RobertaModel
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.class_names = TEXT_CONFIG["class_names"]
        
        print(f"[TextDetector] Loading RoBERTa tokenizer...")
        self.tokenizer = RobertaTokenizer.from_pretrained(TEXT_CONFIG["model_name"])
        
        # Import and load model
        self.model = self._build_model(torch, nn, RobertaModel)
        self._load_model(torch)
        self.model.to(self.device)
        self.model.eval()
        
        print(f"[TextDetector] Transformer mode ready on {self.device}")
    
    def _build_model(self, torch, nn, RobertaModel):
        """Build the model architecture."""
        from backend.text_detector_model import TextDetectorModel
        return TextDetectorModel()
    
    def _load_model(self, torch):
        """Load trained weights."""
        if os.path.exists(TEXT_CONFIG["model_path"]):
            checkpoint = torch.load(TEXT_CONFIG["model_path"], map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"[TextDetector] Trained model loaded from {TEXT_CONFIG['model_path']}")
    
    def predict(self, text: str) -> dict:
        """Run transformer-based prediction."""
        import torch
        
        cleaned = clean_text(text)
        features = get_all_text_features(cleaned)
        feature_vector = get_feature_vector(cleaned)
        
        encoding = self.tokenizer(
            cleaned, max_length=TEXT_CONFIG["max_length"],
            padding="max_length", truncation=True, return_tensors="pt",
        )
        
        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)
        style_tensor = torch.tensor([feature_vector], dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            logits, attention_weights = self.model(input_ids, attention_mask, style_tensor)
            probabilities = torch.softmax(logits, dim=-1)
        
        probs = probabilities[0].cpu().numpy()
        predicted_class = int(np.argmax(probs))
        confidence = float(probs[predicted_class])
        
        word_scores = {}
        words = cleaned.split()
        for i in range(len(words)):
            if predicted_class == 1:
                word_scores[i] = min(1.0, max(0.0, confidence * 0.5 + np.sin(i * 0.5) * 0.2 + 0.3))
            else:
                word_scores[i] = max(0.0, (1 - confidence) * 0.3)
        
        highlighted = highlight_suspicious_text(cleaned, word_scores)
        
        return {
            "prediction": self.class_names[predicted_class],
            "confidence": round(confidence, 4),
            "probabilities": {
                name: round(float(p), 4)
                for name, p in zip(self.class_names, probs)
            },
            "features": features,
            "highlighted_text": highlighted,
        }


# ---------------------------------------------------------------
#  SMART DETECTOR FACTORY
# ---------------------------------------------------------------

class TextDetector:
    """
    Smart text detector that automatically picks the best available mode:
    
    1. If a trained model exists → Use TransformerTextDetector (high accuracy)
    2. Otherwise → Use LightweightTextDetector (instant, no download)
    """
    
    def __init__(self, model_path=None, force_lightweight=False):
        self.model_path = model_path or TEXT_CONFIG["model_path"]
        
        if not force_lightweight and os.path.exists(self.model_path):
            print("[TextDetector] Trained model found! Using transformer mode.")
            try:
                self._detector = TransformerTextDetector()
                self.mode = "transformer"
            except Exception as e:
                print(f"[TextDetector] Failed to load transformer: {e}")
                print("[TextDetector] Falling back to lightweight mode.")
                self._detector = LightweightTextDetector()
                self.mode = "lightweight"
        else:
            if not force_lightweight:
                print("[TextDetector] No trained model found.")
                print("[TextDetector] Using lightweight mode (instant analysis).")
                print("[TextDetector] Train for higher accuracy: python training/train_text_model.py")
            self._detector = LightweightTextDetector()
            self.mode = "lightweight"
    
    def predict(self, text: str) -> dict:
        result = self._detector.predict(text)
        result["mode"] = self.mode
        return result
