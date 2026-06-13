document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const reviewInput = document.getElementById('review-input');
    const charsUsed = document.getElementById('chars-used');
    const analyzeBtn = document.getElementById('analyze-btn');
    const btnText = document.getElementById('btn-text');
    const loader = document.getElementById('loader');
    const clearBtn = document.getElementById('clear-btn');
    const exampleChips = document.querySelectorAll('.example-chip');
    
    // Result elements
    const resultPlaceholder = document.getElementById('result-placeholder');
    const resultContent = document.getElementById('result-content');
    const sentimentEmojiBox = document.getElementById('sentiment-emoji-box');
    const sentimentEmoji = document.getElementById('sentiment-emoji');
    const predictedSentiment = document.getElementById('predicted-sentiment');
    const cleanedTextPreview = document.getElementById('cleaned-text-preview');
    
    // Progress bar fills
    const barPositive = document.getElementById('bar-positive');
    const barNeutral = document.getElementById('bar-neutral');
    const barNegative = document.getElementById('bar-negative');
    
    // Progress bar value labels
    const valPositive = document.getElementById('val-positive');
    const valNeutral = document.getElementById('val-neutral');
    const valNegative = document.getElementById('val-negative');
    
    // Tab elements
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');
    
    // Metrics elements
    const metricAccuracy = document.getElementById('metric-accuracy');
    const metricF1Neg = document.getElementById('metric-f1-neg');
    const metricF1Neu = document.getElementById('metric-f1-neu');
    const metricF1Pos = document.getElementById('metric-f1-pos');
    const reportTableBody = document.getElementById('report-table-body');

    // --- Character Counter ---
    reviewInput.addEventListener('input', () => {
        const len = reviewInput.value.length;
        charsUsed.textContent = len;
    });

    // --- Tab Switching Logic ---
    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const targetTab = btn.getAttribute('data-tab');
            
            tabBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.classList.remove('active'));
            
            btn.classList.add('active');
            document.getElementById(targetTab).classList.add('active');
        });
    });

    // --- Load Model Metrics ---
    async function loadMetrics() {
        try {
            const response = await fetch('/metrics');
            if (!response.ok) throw new Error('Metrics not available');
            
            const metrics = await response.json();
            if (metrics) {
                // Populate metrics cards
                metricAccuracy.textContent = (metrics.accuracy * 100).toFixed(1) + '%';
                
                const report = metrics.classification_report;
                metricF1Neg.textContent = report['Negative']['f1-score'].toFixed(2);
                metricF1Neu.textContent = report['Neutral']['f1-score'].toFixed(2);
                metricF1Pos.textContent = report['Positive']['f1-score'].toFixed(2);
                
                // Populate classification report table
                reportTableBody.innerHTML = '';
                const classes = ['Negative', 'Neutral', 'Positive'];
                
                classes.forEach(cls => {
                    const rowData = report[cls];
                    const tr = document.createElement('tr');
                    
                    let classColorClass = 'text-neutral';
                    if (cls === 'Positive') classColorClass = 'text-positive';
                    if (cls === 'Negative') classColorClass = 'text-negative';
                    
                    tr.innerHTML = `
                        <td class="${classColorClass}" style="font-weight: 600;">${cls}</td>
                        <td>${rowData.precision.toFixed(3)}</td>
                        <td>${rowData.recall.toFixed(3)}</td>
                        <td>${rowData['f1-score'].toFixed(3)}</td>
                        <td>${rowData.support.toLocaleString()}</td>
                    `;
                    reportTableBody.appendChild(tr);
                });
                
                // Add macro & weighted averages
                const averages = ['macro avg', 'weighted avg'];
                averages.forEach(avg => {
                    const rowData = report[avg];
                    const tr = document.createElement('tr');
                    tr.style.borderTop = '1px solid rgba(255, 255, 255, 0.1)';
                    tr.style.background = 'rgba(255, 255, 255, 0.01)';
                    tr.innerHTML = `
                        <td style="font-weight: 500; font-style: italic;">${avg === 'macro avg' ? 'Macro Average' : 'Weighted Average'}</td>
                        <td>${rowData.precision.toFixed(3)}</td>
                        <td>${rowData.recall.toFixed(3)}</td>
                        <td>${rowData['f1-score'].toFixed(3)}</td>
                        <td>${rowData.support.toLocaleString()}</td>
                    `;
                    reportTableBody.appendChild(tr);
                });
            }
        } catch (error) {
            console.error('Failed to load metrics:', error);
            reportTableBody.innerHTML = `<tr><td colspan="5" style="text-align: center; color: var(--text-muted);">Could not fetch performance metrics. Make sure the model has been trained.</td></tr>`;
        }
    }

    // --- Clean and Clear Input/Output ---
    function resetResults() {
        resultContent.classList.add('hidden');
        resultPlaceholder.classList.remove('hidden');
        
        // Reset bars
        barPositive.style.width = '0%';
        barNeutral.style.width = '0%';
        barNegative.style.width = '0%';
        
        valPositive.textContent = '0%';
        valNeutral.textContent = '0%';
        valNegative.textContent = '0%';
    }

    clearBtn.addEventListener('click', () => {
        reviewInput.value = '';
        charsUsed.textContent = '0';
        resetResults();
    });

    // --- Analyze Sentiment Fetch ---
    async function analyzeSentiment(text) {
        if (!text.trim()) return;

        // Show loading state
        analyzeBtn.disabled = true;
        btnText.textContent = 'Analyzing...';
        loader.classList.remove('hidden');
        
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ text })
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.detail || 'Analysis failed');
            }

            const data = await response.json();
            displayResult(data);
        } catch (error) {
            console.error('Prediction error:', error);
            alert(error.message || 'Error communicating with server.');
            resetResults();
        } finally {
            // Restore button state
            analyzeBtn.disabled = false;
            btnText.textContent = 'Analyze Sentiment';
            loader.classList.add('hidden');
        }
    }

    // Display Results in UI
    function displayResult(data) {
        resultPlaceholder.classList.add('hidden');
        resultContent.classList.remove('hidden');
        
        // Set prediction text and clean text preview
        predictedSentiment.textContent = data.prediction;
        cleanedTextPreview.textContent = data.cleaned_text || '(Text was simplified to empty string)';
        
        // Reset classes
        sentimentEmojiBox.className = 'emoji-container';
        predictedSentiment.className = '';
        
        // Set class and icon based on prediction
        let emojiIconClass = 'fa-face-meh';
        let sentimentClass = 'neutral';
        
        if (data.prediction === 'Positive') {
            emojiIconClass = 'fa-face-smile';
            sentimentClass = 'positive';
            predictedSentiment.classList.add('text-positive');
        } else if (data.prediction === 'Negative') {
            emojiIconClass = 'fa-face-frown';
            sentimentClass = 'negative';
            predictedSentiment.classList.add('text-negative');
        } else {
            predictedSentiment.classList.add('text-neutral');
        }
        
        sentimentEmojiBox.classList.add(sentimentClass);
        sentimentEmoji.className = `fa-solid ${emojiIconClass}`;

        // Extract probabilities
        const probs = data.probabilities;
        const posProb = (probs.Positive * 100).toFixed(0);
        const neuProb = (probs.Neutral * 100).toFixed(0);
        const negProb = (probs.Negative * 100).toFixed(0);
        
        // Update bar widths (CSS transition handles animation)
        setTimeout(() => {
            barPositive.style.width = `${posProb}%`;
            barNeutral.style.width = `${neuProb}%`;
            barNegative.style.width = `${negProb}%`;
            
            valPositive.textContent = `${posProb}%`;
            valNeutral.textContent = `${neuProb}%`;
            valNegative.textContent = `${negProb}%`;
        }, 50);
    }

    // Trigger analysis
    analyzeBtn.addEventListener('click', () => {
        const text = reviewInput.value;
        if (!text.trim()) {
            alert('Please enter some text to analyze.');
            return;
        }
        analyzeSentiment(text);
    });

    // --- Handle Example Chip Click ---
    exampleChips.forEach(chip => {
        chip.addEventListener('click', () => {
            const exampleText = chip.getAttribute('data-text');
            reviewInput.value = exampleText;
            charsUsed.textContent = exampleText.length;
            analyzeSentiment(exampleText);
        });
    });

    // Initialize metrics loading
    loadMetrics();
});
