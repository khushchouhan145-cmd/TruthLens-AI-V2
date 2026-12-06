/**
 * TruthLens AI - Frontend Application
 * Handles claim submission, API communication, and result rendering
 */

document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const claimInput = document.getElementById('claim-input');
    const verifyBtn = document.getElementById('verify-btn');
    const btnText = verifyBtn.querySelector('.btn-text');
    const btnLoader = verifyBtn.querySelector('.btn-loader');
    const resultsSection = document.getElementById('results-section');
    const errorSection = document.getElementById('error-section');
    const statusBanner = document.getElementById('status-banner');
    const mockWarning = document.getElementById('mock-warning');
    const verdictBadge = document.getElementById('verdict-badge');
    const confidenceDisplay = document.getElementById('confidence-display');
    const confidenceValue = document.getElementById('confidence-value');
    const explanationSection = document.getElementById('explanation-section');
    const explanationText = document.getElementById('explanation-text');
    const limitationsSection = document.getElementById('limitations-section');
    const limitationsText = document.getElementById('limitations-text');
    const evidenceSections = document.getElementById('evidence-sections');
    const noEvidenceMessage = document.getElementById('no-evidence-message');
    const supportingEvidence = document.getElementById('supporting-evidence');
    const contradictingEvidence = document.getElementById('contradicting-evidence');
    const relatedEvidence = document.getElementById('related-evidence');
    const errorSectionEl = document.getElementById('error-section');
    const errorMessage = document.getElementById('error-message');
    const retryBtn = document.getElementById('retry-btn');

    // State
    let lastClaim = '';

    // Initialize event listeners
    function init() {
        verifyBtn.addEventListener('click', handleVerify);
        retryBtn.addEventListener('click', handleRetry);
        claimInput.addEventListener('keydown', handleInputKeydown);

        // Toggle evidence categories
        document.querySelectorAll('.category-header').forEach(header => {
            header.addEventListener('click', () => {
                const list = header.nextElementSibling;
                const isOpen = list.classList.toggle('open');
                header.setAttribute('aria-expanded', isOpen);
            });
        });

        // Focus input on load
        claimInput.focus();
    }

    function handleInputKeydown(e) {
        // Submit on Ctrl+Enter or Cmd+Enter
        if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
            e.preventDefault();
            handleVerify();
        }
    }

    async function handleVerify() {
        const claim = claimInput.value.trim();

        if (!claim) {
            showError('Please enter a claim to verify');
            claimInput.focus();
            return;
        }

        lastClaim = claim;
        setLoading(true);
        hideAllSections();

        try {
            const response = await fetch('/api/verify/', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'X-CSRFToken': getCsrfToken()
                },
                body: JSON.stringify({
                    claim: claim,
                    k: 5,
                    threshold: 0.7
                })
            });

            const data = await response.json();

            if (!response.ok) {
                throw new Error(data.error || `HTTP ${response.status}`);
            }

            renderResults(data);

        } catch (error) {
            console.error('Verification error:', error);
            showError(error.message || 'Verification failed. Please try again.');
        } finally {
            setLoading(false);
        }
    }

    function handleRetry() {
        hideAllSections();
        claimInput.value = lastClaim;
        claimInput.focus();
    }

    function setLoading(isLoading) {
        verifyBtn.disabled = isLoading;
        btnText.classList.toggle('hidden', isLoading);
        btnLoader.classList.toggle('hidden', !isLoading);
    }

    function hideAllSections() {
        resultsSection.classList.add('hidden');
        errorSectionEl.classList.add('hidden');
        statusBanner.classList.add('hidden');
        statusBanner.classList.remove('error', 'success');
        mockWarning.classList.add('hidden');
        noEvidenceMessage.classList.add('hidden');
        evidenceSections.classList.add('hidden');
        explanationSection.classList.add('hidden');
        limitationsSection.classList.add('hidden');
        confidenceDisplay.classList.add('hidden');
        errorSectionEl.classList.add('hidden');
    }

    function renderResults(data) {
        // Show results section
        resultsSection.classList.remove('hidden');

        // Mock mode warning
        if (data.mock_mode) {
            mockWarning.classList.remove('hidden');
        }

        // Verdict
        verdictBadge.textContent = data.verdict;
        verdictBadge.className = 'verdict-badge ' + data.verdict.toLowerCase();

        // Confidence
        if (data.confidence !== null && data.confidence !== undefined) {
            confidenceValue.textContent = (data.confidence * 100).toFixed(1) + '%';
            confidenceDisplay.classList.remove('hidden');
        } else {
            confidenceDisplay.classList.add('hidden');
        }

        // Explanation
        if (data.explanation) {
            explanationText.textContent = data.explanation;
            explanationSection.classList.remove('hidden');
        }

        // Limitations
        if (data.limitations) {
            limitationsText.textContent = data.limitations;
            limitationsSection.classList.remove('hidden');
        }

        // Evidence
        const hasSupporting = data.supporting_evidence && data.supporting_evidence.length > 0;
        const hasContradicting = data.contradicting_evidence && data.contradicting_evidence.length > 0;
        const hasRelated = data.related_evidence && data.related_evidence.length > 0;
        const hasAnyEvidence = hasSupporting || hasContradicting || (data.related_evidence && data.related_evidence.length > 0);

        if (hasAnyEvidence) {
            evidenceSections.classList.remove('hidden');

            if (hasSupporting) {
                renderEvidenceList(supportingEvidence, data.supporting_evidence, 'supporting');
            } else {
                supportingEvidence.parentElement.style.display = 'none';
            }

            if (hasContradicting) {
                renderEvidenceList(contradictingEvidence, data.contradicting_evidence, 'contradicting');
            } else {
                contradictingEvidence.parentElement.style.display = 'none';
            }

            if (hasRelated) {
                renderEvidenceList(relatedEvidence, data.related_evidence, 'related');
            } else {
                relatedEvidence.parentElement.style.display = 'none';
            }
        } else {
            noEvidenceMessage.classList.remove('hidden');
        }
    }

    function renderEvidenceList(container, evidenceList, category) {
        container.innerHTML = evidenceList.map((item, index) => {
            const ev = item.evidence || item;
            const reasoning = item.reasoning || '';
            const similarity = ev.similarity_score ? (ev.similarity_score * 100).toFixed(1) + '%' : 'N/A';

            return `
                <div class="evidence-item" data-index="${index}">
                    <div class="evidence-header">
                        <span class="evidence-title">${escapeHtml(ev.title)}</span>
                        <div class="evidence-meta">
                            <span class="similarity-badge">Relevance: ${similarity}</span>
                            <span>${formatDate(ev.published_at)}</span>
                        </div>
                    </div>
                    ${ev.description ? `<div class="evidence-summary">${escapeHtml(ev.description)}</div>` : ''}
                    ${reasoning ? `<div class="evidence-reasoning"><strong>Analysis:</strong> ${escapeHtml(reasoning)}</div>` : ''}
                    <a href="${escapeHtml(ev.url)}" target="_blank" rel="noopener noreferrer" class="evidence-link">
                        View on BBC News →
                    </a>
                </div>
            `;
        }).join('');

        // Show the category section
        container.parentElement.style.display = 'block';
    }

    function showError(message) {
        errorMessage.textContent = message;
        errorSectionEl.classList.remove('hidden');
        statusBanner.textContent = message;
        statusBanner.classList.add('error');
        statusBanner.classList.remove('hidden');
    }

    function getCsrfToken() {
        const name = 'csrftoken';
        let cookieValue = null;
        if (document.cookie && document.cookie !== '') {
            const cookies = document.cookie.split(';');
            for (let i = 0; i < cookies.length; i++) {
                const cookie = cookies[i].trim();
                if (cookie.substring(0, name.length + 1) === (name + '=')) {
                    cookieValue = decodeURIComponent(cookie.substring(name.length + 1));
                    break;
                }
            }
        }
        return cookieValue;
    }

    function escapeHtml(text) {
        if (!text) return '';
        const div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    function formatDate(dateString) {
        if (!dateString) return 'Unknown date';
        try {
            const date = new Date(dateString);
            return date.toLocaleDateString('en-GB', {
                day: 'numeric',
                month: 'short',
                year: 'numeric'
            });
        } catch {
            return dateString;
        }
    }

    // Start the app
    init();
});