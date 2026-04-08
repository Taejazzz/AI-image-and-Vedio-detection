/**
 * AI Content Detector - Frontend JavaScript
 * 
 * Handles:
 * - Text analysis API calls
 * - Image upload and analysis API calls
 * - Dynamic UI updates with results
 * - Drag & drop file upload
 * - Smooth animations and transitions
 */

// ═══════════════════════════════════════════════════════════════
//  CONFIGURATION
// ═══════════════════════════════════════════════════════════════

const API_BASE = window.location.origin;
const ENDPOINTS = {
    predictText: `${API_BASE}/predict-text`,
    predictImage: `${API_BASE}/predict-image`,
    health: `${API_BASE}/health`,
};


// ═══════════════════════════════════════════════════════════════
//  DOM ELEMENTS
// ═══════════════════════════════════════════════════════════════

// Text Detection
const textInput = document.getElementById('text-input');
const charCount = document.getElementById('char-count');
const btnAnalyzeText = document.getElementById('btn-analyze-text');
const btnClearText = document.getElementById('btn-clear-text');
const textLoading = document.getElementById('text-loading');
const textResults = document.getElementById('text-results');
const btnCloseTextResults = document.getElementById('btn-close-text-results');

// Text Results
const textPredictionCard = document.getElementById('text-prediction-card');
const textPredictionIcon = document.getElementById('text-prediction-icon');
const textPredictionLabel = document.getElementById('text-prediction-label');
const textConfidence = document.getElementById('text-confidence');
const textConfidenceFill = document.getElementById('text-confidence-fill');
const textHumanProb = document.getElementById('text-human-prob');
const textAiProb = document.getElementById('text-ai-prob');
const textFeatures = document.getElementById('text-features');
const highlightedTextOutput = document.getElementById('highlighted-text-output');

// Image Detection
const imageInput = document.getElementById('image-input');
const dropzone = document.getElementById('dropzone');
const imagePreview = document.getElementById('image-preview');
const previewImg = document.getElementById('preview-img');
const previewName = document.getElementById('preview-name');
const btnChangeImage = document.getElementById('btn-change-image');
const btnAnalyzeImage = document.getElementById('btn-analyze-image');
const imageLoading = document.getElementById('image-loading');
const imageResults = document.getElementById('image-results');
const btnCloseImageResults = document.getElementById('btn-close-image-results');

// Image Results
const imagePredictionCard = document.getElementById('image-prediction-card');
const imagePredictionIcon = document.getElementById('image-prediction-icon');
const imagePredictionLabel = document.getElementById('image-prediction-label');
const imageConfidence = document.getElementById('image-confidence');
const imageConfidenceFill = document.getElementById('image-confidence-fill');
const imageRealProb = document.getElementById('image-real-prob');
const imageAiProb = document.getElementById('image-ai-prob');
const imageFeatures = document.getElementById('image-features');
const heatmapImg = document.getElementById('heatmap-img');
const heatmapSection = document.getElementById('heatmap-section');

// Navigation
const navText = document.getElementById('nav-text');
const navImage = document.getElementById('nav-image');

// State
let selectedFile = null;


// ═══════════════════════════════════════════════════════════════
//  UTILITY FUNCTIONS
// ═══════════════════════════════════════════════════════════════

/**
 * Show a toast notification.
 * @param {string} message - Message to display
 * @param {string} type - 'error' or 'success'
 */
function showToast(message, type = 'error') {
    // Remove existing toasts
    document.querySelectorAll('.toast').forEach(t => t.remove());

    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.innerHTML = `
        <span>${type === 'error' ? '❌' : '✅'}</span>
        <span>${message}</span>
    `;
    document.body.appendChild(toast);

    // Auto-remove after 3 seconds
    setTimeout(() => toast.remove(), 3000);
}

/**
 * Format a feature name from snake_case to Title Case.
 */
function formatFeatureName(name) {
    return name
        .replace(/_/g, ' ')
        .replace(/\b\w/g, c => c.toUpperCase());
}

/**
 * Create a feature card element.
 */
function createFeatureCard(name, value) {
    const card = document.createElement('div');
    card.className = 'feature-card';
    card.innerHTML = `
        <div class="feature-name">${formatFeatureName(name)}</div>
        <div class="feature-value">${typeof value === 'number' ? value.toFixed(4) : value}</div>
    `;
    return card;
}


// ═══════════════════════════════════════════════════════════════
//  TEXT DETECTION
// ═══════════════════════════════════════════════════════════════

// Character count update
textInput.addEventListener('input', () => {
    const len = textInput.value.length;
    charCount.textContent = `${len} character${len !== 1 ? 's' : ''}`;
});

// Clear text
btnClearText.addEventListener('click', () => {
    textInput.value = '';
    charCount.textContent = '0 characters';
    textResults.classList.add('hidden');
    textInput.closest('.input-area').classList.remove('hidden');
});

// Close results
btnCloseTextResults.addEventListener('click', () => {
    textResults.classList.add('hidden');
    textInput.closest('.input-area').classList.remove('hidden');
});

// Analyze text
btnAnalyzeText.addEventListener('click', async () => {
    const text = textInput.value.trim();

    if (!text) {
        showToast('Please enter some text to analyze.');
        return;
    }

    if (text.length < 20) {
        showToast('Text too short. Please enter at least 20 characters.');
        return;
    }

    // Show loading
    textInput.closest('.input-area').classList.add('hidden');
    textResults.classList.add('hidden');
    textLoading.classList.remove('hidden');

    try {
        const response = await fetch(ENDPOINTS.predictText, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text }),
        });

        const data = await response.json();

        if (!data.success) {
            throw new Error(data.error || 'Analysis failed');
        }

        displayTextResults(data);
    } catch (error) {
        console.error('Text analysis error:', error);
        showToast(error.message || 'Failed to analyze text. Make sure the server is running.');
        textInput.closest('.input-area').classList.remove('hidden');
    } finally {
        textLoading.classList.add('hidden');
    }
});

/**
 * Display text analysis results.
 */
function displayTextResults(data) {
    const isAI = data.prediction === 'AI-Generated';
    const confidence = Math.round(data.confidence * 100);

    // Update prediction card
    textPredictionCard.className = `prediction-card ${isAI ? 'ai-detected' : 'human-detected'}`;
    textPredictionIcon.textContent = isAI ? '🤖' : '✍️';
    textPredictionLabel.textContent = data.prediction;
    textConfidence.textContent = `${confidence}%`;

    // Update confidence bar
    const aiProb = data.probabilities?.['AI-Generated'] || (isAI ? data.confidence : 1 - data.confidence);
    const humanProb = data.probabilities?.['Human-Written'] || (isAI ? 1 - data.confidence : data.confidence);
    
    textConfidenceFill.style.width = `${Math.round(aiProb * 100)}%`;
    textHumanProb.textContent = `${Math.round(humanProb * 100)}%`;
    textAiProb.textContent = `${Math.round(aiProb * 100)}%`;

    // Update features grid
    textFeatures.innerHTML = '';
    if (data.features) {
        Object.entries(data.features).forEach(([name, value]) => {
            textFeatures.appendChild(createFeatureCard(name, value));
        });
    }

    // Update highlighted text
    highlightedTextOutput.innerHTML = '';
    if (data.highlighted_text && data.highlighted_text.length > 0) {
        data.highlighted_text.forEach(word => {
            const span = document.createElement('span');
            span.className = `word-highlight ${word.suspicious ? 'suspicious' : 'normal'}`;
            span.textContent = word.text + ' ';
            span.title = `Suspicion score: ${(word.score * 100).toFixed(1)}%`;
            highlightedTextOutput.appendChild(span);
        });
    }

    // Show results
    textResults.classList.remove('hidden');
}


// ═══════════════════════════════════════════════════════════════
//  IMAGE DETECTION
// ═══════════════════════════════════════════════════════════════

// Dropzone click
dropzone.addEventListener('click', () => {
    imageInput.click();
});

// File input change
imageInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (file) handleImageFile(file);
});

// Drag & Drop
dropzone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('drag-over');
});

dropzone.addEventListener('dragleave', () => {
    dropzone.classList.remove('drag-over');
});

dropzone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('drag-over');
    const file = e.dataTransfer.files[0];
    if (file) handleImageFile(file);
});

// Change image button
btnChangeImage.addEventListener('click', () => {
    imageInput.click();
});

/**
 * Handle selected image file.
 */
function handleImageFile(file) {
    // Validate file type
    const validTypes = ['image/png', 'image/jpeg', 'image/jpg', 'image/webp', 'image/bmp'];
    if (!validTypes.includes(file.type)) {
        showToast('Invalid file type. Please upload PNG, JPG, JPEG, WebP, or BMP.');
        return;
    }

    // Validate file size (16MB)
    if (file.size > 16 * 1024 * 1024) {
        showToast('Image too large. Maximum size is 16MB.');
        return;
    }

    selectedFile = file;

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImg.src = e.target.result;
        previewName.textContent = file.name;
        dropzone.classList.add('hidden');
        imagePreview.classList.remove('hidden');
        btnAnalyzeImage.disabled = false;
    };
    reader.readAsDataURL(file);
}

// Close image results
btnCloseImageResults.addEventListener('click', () => {
    imageResults.classList.add('hidden');
    dropzone.classList.remove('hidden');
    imagePreview.classList.add('hidden');
    btnAnalyzeImage.disabled = true;
    selectedFile = null;
});

// Analyze image
btnAnalyzeImage.addEventListener('click', async () => {
    if (!selectedFile) {
        showToast('Please select an image first.');
        return;
    }

    // Show loading
    document.getElementById('upload-area').classList.add('hidden');
    imageResults.classList.add('hidden');
    imageLoading.classList.remove('hidden');

    try {
        const formData = new FormData();
        formData.append('image', selectedFile);

        const response = await fetch(ENDPOINTS.predictImage, {
            method: 'POST',
            body: formData,
        });

        const data = await response.json();

        if (!data.success) {
            throw new Error(data.error || 'Analysis failed');
        }

        displayImageResults(data);
    } catch (error) {
        console.error('Image analysis error:', error);
        showToast(error.message || 'Failed to analyze image. Make sure the server is running.');
        document.getElementById('upload-area').classList.remove('hidden');
    } finally {
        imageLoading.classList.add('hidden');
    }
});

/**
 * Display image analysis results.
 */
function displayImageResults(data) {
    const isAI = data.prediction === 'AI-Generated';
    const confidence = Math.round(data.confidence * 100);

    // Update prediction card
    imagePredictionCard.className = `prediction-card ${isAI ? 'ai-detected' : 'human-detected'}`;
    imagePredictionIcon.textContent = isAI ? '🤖' : '📷';
    imagePredictionLabel.textContent = data.prediction;
    imageConfidence.textContent = `${confidence}%`;

    // Update confidence bar
    const aiProb = data.probabilities?.['AI-Generated'] || (isAI ? data.confidence : 1 - data.confidence);
    const realProb = data.probabilities?.['Real Image'] || (isAI ? 1 - data.confidence : data.confidence);
    
    imageConfidenceFill.style.width = `${Math.round(aiProb * 100)}%`;
    imageRealProb.textContent = `${Math.round(realProb * 100)}%`;
    imageAiProb.textContent = `${Math.round(aiProb * 100)}%`;

    // Update features grid
    imageFeatures.innerHTML = '';
    if (data.features) {
        Object.entries(data.features).forEach(([name, value]) => {
            imageFeatures.appendChild(createFeatureCard(name, value));
        });
    }

    // Update heatmap
    if (data.heatmap) {
        heatmapImg.src = `data:image/png;base64,${data.heatmap}`;
        heatmapSection.classList.remove('hidden');
    } else {
        heatmapSection.classList.add('hidden');
    }

    // Show results
    document.getElementById('upload-area').classList.remove('hidden');
    imageResults.classList.remove('hidden');
}


// ═══════════════════════════════════════════════════════════════
//  NAVIGATION
// ═══════════════════════════════════════════════════════════════

navText.addEventListener('click', (e) => {
    e.preventDefault();
    navText.classList.add('active');
    navImage.classList.remove('active');
    document.getElementById('text-section').scrollIntoView({ behavior: 'smooth' });
});

navImage.addEventListener('click', (e) => {
    e.preventDefault();
    navImage.classList.add('active');
    navText.classList.remove('active');
    document.getElementById('image-section').scrollIntoView({ behavior: 'smooth' });
});

// Update nav on scroll
window.addEventListener('scroll', () => {
    const textSection = document.getElementById('text-section');
    const imageSection = document.getElementById('image-section');
    
    const scrollPos = window.scrollY + 200;
    
    if (imageSection && scrollPos >= imageSection.offsetTop) {
        navImage.classList.add('active');
        navText.classList.remove('active');
    } else {
        navText.classList.add('active');
        navImage.classList.remove('active');
    }
});


// ═══════════════════════════════════════════════════════════════
//  INITIALIZATION
// ═══════════════════════════════════════════════════════════════

// Check server health on load
window.addEventListener('DOMContentLoaded', async () => {
    try {
        const response = await fetch(ENDPOINTS.health);
        const data = await response.json();
        if (data.status === 'healthy') {
            console.log('✅ Server is healthy', data);
        }
    } catch (error) {
        console.warn('⚠️ Server not reachable. Start with: python app.py');
    }
});
