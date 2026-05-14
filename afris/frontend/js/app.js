// AFRIS Frontend Application Logic
'use strict';

const API_BASE = '/api/v1';

// ─── Bootstrap ────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    setupForm();
    setupDragAndDrop();
    setupFilters();

    document.getElementById('refresh-btn').addEventListener('click', () => loadTransactions(true));

    loadTransactions();
    setInterval(loadTransactions, 6000);
});

// ─── Toast Notifications ──────────────────────────────────────────────────────
function showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;

    const icons = { success: 'check-circle', error: 'exclamation-circle', info: 'info-circle' };
    toast.innerHTML = `<i class="fas fa-${icons[type] || 'info-circle'}" style="flex-shrink:0"></i><span>${message}</span>`;
    container.appendChild(toast);

    setTimeout(() => toast.classList.add('show'), 10);
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => toast.remove(), 350);
    }, 4000);
}

// ─── Single Transaction Form ───────────────────────────────────────────────────
function setupForm() {
    document.getElementById('single-tx-form').addEventListener('submit', async (e) => {
        e.preventDefault();
        const btn = document.getElementById('submit-single-btn');
        const originalHtml = btn.innerHTML;
        btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Submitting...';
        btn.disabled = true;

        const fd = new FormData(e.target);
        const tx = {
            id: 'tx-' + Date.now().toString(36) + Math.random().toString(36).slice(2, 5),
            sender_name: fd.get('sender_name').trim(),
            receiver_name: fd.get('receiver_name').trim(),
            amount: parseFloat(fd.get('amount')),
            currency: fd.get('currency'),
            description: fd.get('description').trim(),
            timestamp: new Date().toISOString(),
        };

        try {
            const res = await fetch(`${API_BASE}/transactions/analyze`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ transaction: tx }),
            });

            if (!res.ok) {
                const err = await res.json().catch(() => ({}));
                throw new Error(err.detail || `HTTP ${res.status}`);
            }

            const data = await res.json();
            showToast('Transaction queued for analysis', 'success');
            e.target.reset();
            connectWebSocket(data.job_id);
            loadTransactions(true);
        } catch (err) {
            showToast('Failed to submit: ' + err.message, 'error');
        } finally {
            btn.innerHTML = originalHtml;
            btn.disabled = false;
        }
    });
}

// ─── Drag-and-Drop Upload ─────────────────────────────────────────────────────
function setupDragAndDrop() {
    const zone = document.getElementById('drop-zone');
    const input = document.getElementById('file-input');

    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(ev =>
        zone.addEventListener(ev, e => { e.preventDefault(); e.stopPropagation(); }, false)
    );

    ['dragenter', 'dragover'].forEach(ev =>
        zone.addEventListener(ev, () => zone.classList.add('dragover'))
    );
    ['dragleave', 'drop'].forEach(ev =>
        zone.addEventListener(ev, () => zone.classList.remove('dragover'))
    );

    zone.addEventListener('drop', e => handleFiles(e.dataTransfer.files));
    input.addEventListener('change', function () { handleFiles(this.files); });
}

async function handleFiles(files) {
    if (!files.length) return;
    const file = files[0];

    if (!file.name.endsWith('.csv') && !file.name.endsWith('.xlsx')) {
        showToast('Only .csv and .xlsx files are supported', 'error');
        return;
    }

    const progressDiv = document.getElementById('upload-progress');
    const bar = document.getElementById('upload-bar');
    const pct = document.getElementById('upload-pct');
    const statusText = document.getElementById('upload-status-text');

    progressDiv.style.display = 'block';
    bar.style.width = '15%';
    pct.textContent = '15%';
    statusText.textContent = `Uploading ${file.name}...`;

    const fd = new FormData();
    fd.append('file', file);

    try {
        const res = await fetch(`${API_BASE}/transactions/upload`, { method: 'POST', body: fd });

        bar.style.width = '90%';
        pct.textContent = '90%';

        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            throw new Error(err.detail || 'Upload failed');
        }

        const data = await res.json();
        bar.style.width = '100%';
        pct.textContent = '100%';
        statusText.textContent = `Done! ${data.submitted} transactions queued.`;

        showToast(`Queued ${data.submitted} transactions for analysis`, 'success');
        setTimeout(() => { progressDiv.style.display = 'none'; }, 2000);
        loadTransactions(true);
    } catch (err) {
        showToast('Upload error: ' + err.message, 'error');
        progressDiv.style.display = 'none';
    }
}

// ─── Status Filter ─────────────────────────────────────────────────────────────
function setupFilters() {
    document.getElementById('status-filter').addEventListener('change', () => loadTransactions(true));
}

// ─── Load Transactions ────────────────────────────────────────────────────────
let jobCache = {};  // { [txId]: { status, progress_pct, current_stage, report_id, risk_score, risk_level } }

async function loadTransactions(force = false) {
    try {
        const res = await fetch(`${API_BASE}/transactions?limit=20`);
        if (!res.ok) return;
        const data = await res.json();
        const txs = data.transactions || [];

        // Update stats
        updateStats(txs);

        // Apply filter
        const filter = document.getElementById('status-filter').value;

        // Fetch status for non-completed transactions, or if we need report data
        await Promise.all(
            txs
                .filter(t => {
                    const cached = jobCache[t.id];
                    // Always fetch if force is true or if we don't have a cached entry
                    if (force || !cached) return true;
                    // Always fetch for non-completed statuses
                    if (cached.status !== 'completed' && cached.status !== 'completed_with_warnings' && cached.status !== 'failed') return true;
                    // For completed transactions, re-fetch if we don't have a report_id yet
                    if (!cached.report_id && cached.status !== 'failed') return true;
                    return false;
                })
                .map(t => fetchJobStatus(t.id))
        );

        // Render
        const filtered = filter ? txs.filter(t => (jobCache[t.id]?.status || 'queued') === filter) : txs;
        renderTable(filtered);
    } catch (err) {
        console.error('Failed to load transactions', err);
    }
}

async function fetchJobStatus(txId) {
    try {
        const res = await fetch(`${API_BASE}/transactions/${txId}/status`);
        if (res.ok) {
            const s = await res.json();
            jobCache[txId] = {
                status: s.status,
                progress_pct: s.progress_pct || 0,
                current_stage: s.current_stage || '',
                report_id: s.report_id || null,
                risk_score: null,
                risk_level: null,
            };
            // If completed and has report, try to get risk info from report
            if (s.report_id && !jobCache[txId].risk_score) {
                fetchReportMeta(txId, s.report_id);
            }
        }
    } catch (_) {}
}

async function fetchReportMeta(txId, reportId) {
    try {
        const res = await fetch(`${API_BASE}/reports/${reportId}`);
        if (res.ok) {
            const r = await res.json();
            if (jobCache[txId]) {
                jobCache[txId].risk_score = r.risk_score;
                jobCache[txId].risk_level = r.risk_level;
            }
        }
    } catch (_) {}
}

function updateStats(txs) {
    let completed = 0, processing = 0, failed = 0, highRisk = 0;

    for (const t of txs) {
        const c = jobCache[t.id];
        const st = c?.status || 'queued';
        if (st === 'completed' || st === 'completed_with_warnings') completed++;
        else if (st === 'processing' || st === 'queued') processing++;
        else if (st === 'failed') failed++;

        const level = c?.risk_level;
        if (level === 'HIGH' || level === 'CRITICAL') highRisk++;
    }

    document.getElementById('stat-total').textContent = txs.length;
    document.getElementById('stat-completed').textContent = completed;
    document.getElementById('stat-processing').textContent = processing;
    document.getElementById('stat-failed').textContent = failed;
    document.getElementById('stat-high-risk').textContent = highRisk;
}

function renderTable(txs) {
    const tbody = document.getElementById('transactions-body');

    if (!txs.length) {
        tbody.innerHTML = '<tr><td colspan="8" class="table-empty"><i class="fas fa-inbox"></i> No transactions found.</td></tr>';
        return;
    }

    tbody.innerHTML = txs.map(t => {
        const c = jobCache[t.id] || {};
        const st = c.status || 'queued';
        const pct = c.progress_pct || 0;
        const reportId = c.report_id;
        const rScore = c.risk_score;
        const rLevel = c.risk_level;

        const isActive = st === 'processing' || st === 'queued';
        const isDone = st === 'completed' || st === 'completed_with_warnings';

        const riskCell = rScore != null
            ? `<div class="risk-score-cell">
                <span class="risk-${rLevel}" style="font-weight:600;font-variant-numeric:tabular-nums">${rScore}</span>
                <div class="risk-mini-bar"><div class="risk-mini-fill risk-fill-${rLevel}" style="width:${rScore}%"></div></div>
               </div>`
            : `<span style="color:var(--text-secondary);font-size:0.8rem">${isDone ? '—' : 'Pending'}</span>`;

        const statusCell = `
            <div class="status-badge status-${st}">${st.replace(/_/g, ' ')}</div>
            ${isActive ? `
                <div class="progress-container"><div class="progress-bar" style="width:${pct}%"></div></div>
                <div class="stage-label">${c.current_stage || 'waiting…'}</div>` : ''}`;

        const actionsCell = isDone && reportId
            ? `<div class="actions">
                <button class="btn-icon" title="View Report" onclick="viewReport('${reportId}')">
                    <i class="fas fa-file-contract" style="color:var(--accent-primary)"></i>
                </button>
                <button class="btn-icon" title="Download" onclick="downloadReport('${reportId}')">
                    <i class="fas fa-download"></i>
                </button>
               </div>`
            : `<span style="color:var(--text-secondary);font-size:0.78rem">${st === 'failed' ? 'Failed' : 'Pending…'}</span>`;

        return `<tr>
            <td style="font-family:'JetBrains Mono',monospace;color:var(--text-secondary);font-size:0.8rem">${t.id.substring(0,10)}…</td>
            <td style="white-space:nowrap;font-size:0.85rem">${new Date(t.created_at).toLocaleString()}</td>
            <td style="max-width:130px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${t.sender_name}">${t.sender_name}</td>
            <td style="max-width:130px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="${t.receiver_name}">${t.receiver_name}</td>
            <td class="amount">${t.currency} ${parseFloat(t.amount).toLocaleString(undefined, {minimumFractionDigits:2,maximumFractionDigits:2})}</td>
            <td>${riskCell}</td>
            <td>${statusCell}</td>
            <td>${actionsCell}</td>
        </tr>`;
    }).join('');
}

// ─── Report Modal ─────────────────────────────────────────────────────────────
async function viewReport(reportId) {
    const modal = document.getElementById('report-modal');
    const content = document.getElementById('report-content');
    const summary = document.getElementById('report-summary');
    const dlBtn = document.getElementById('download-report-btn');

    // Reset
    summary.style.display = 'none';
    content.innerHTML = '<div class="loading-report"><i class="fas fa-spinner fa-spin"></i> Loading report…</div>';
    modal.classList.add('active');

    try {
        const res = await fetch(`${API_BASE}/reports/${reportId}`);
        if (!res.ok) throw new Error('Report not found');
        const data = await res.json();

        // Populate summary bar
        const score = data.risk_score ?? null;
        const level = data.risk_level ?? 'UNKNOWN';

        if (score != null) {
            document.getElementById('summary-score').textContent = score;
            document.getElementById('summary-risk-level').textContent = level;
            document.getElementById('summary-risk-level').className = 'risk-level-label risk-' + level;

            // Animate ring
            const circle = document.getElementById('score-circle');
            const offset = 100 - score;
            circle.style.strokeDashoffset = offset;
            const colours = { LOW: '#3fb950', MEDIUM: '#d29922', HIGH: '#f85149', CRITICAL: '#ff6b6b' };
            circle.style.stroke = colours[level] || '#58a6ff';

            document.getElementById('summary-executive').textContent = data.executive_summary || '';
            summary.style.display = 'flex';
        }

        // Build rich markdown content
        const sections = [];
        if (data.entity_analysis) sections.push(`## Entity Analysis\n${data.entity_analysis}`);

        if (data.risk_factors?.length) {
            sections.push(`## Risk Factors\n${data.risk_factors.map(f => `- ${f}`).join('\n')}`);
        }
        if (data.regulatory_references?.length) {
            sections.push(`## Regulatory References\n${data.regulatory_references.map(r => `- ${r}`).join('\n')}`);
        }
        if (data.recommended_actions?.length) {
            sections.push(`## Recommended Actions\n${data.recommended_actions.map(a => `- ${a}`).join('\n')}`);
        }
        if (data.full_report_text) {
            sections.push(`## Full Report\n${data.full_report_text}`);
        }

        const md = sections.join('\n\n') || '_No report content available._';
        content.innerHTML = `<div class="report-markdown">${marked.parse(md)}</div>`;

        dlBtn.onclick = () => downloadReport(reportId);
    } catch (err) {
        content.innerHTML = `<div class="loading-report" style="color:var(--danger-color)"><i class="fas fa-exclamation-triangle"></i> ${err.message}</div>`;
    }
}

function closeModal() {
    document.getElementById('report-modal').classList.remove('active');
}

// Close modal on overlay click
document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('report-modal').addEventListener('click', (e) => {
        if (e.target.id === 'report-modal') closeModal();
    });
    // Close on Escape
    document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeModal(); });
});

function downloadReport(reportId) {
    window.open(`${API_BASE}/reports/${reportId}/download`, '_blank');
}

// ─── WebSocket Progress Stream ────────────────────────────────────────────────
function connectWebSocket(jobId) {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${window.location.host}${API_BASE}/transactions/${jobId}/progress`);

    ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === 'progress') {
            if (!jobCache[jobId]) jobCache[jobId] = {};
            jobCache[jobId].status = 'processing';
            jobCache[jobId].current_stage = msg.stage;
            jobCache[jobId].progress_pct = msg.progress_pct;

            if (msg.progress_pct >= 100) {
                ws.close();
                // Re-fetch final status and report info
                setTimeout(() => fetchJobStatus(jobId).then(() => loadTransactions(true)), 1000);
            } else {
                renderTableIfMounted();
            }
        }
    };

    ws.onerror = () => console.warn('WebSocket error for job', jobId);
}

function renderTableIfMounted() {
    const tbody = document.getElementById('transactions-body');
    if (tbody) {
        fetch(`${API_BASE}/transactions?limit=20`)
            .then(r => r.json())
            .then(data => renderTable(data.transactions || []))
            .catch(() => {});
    }
}
