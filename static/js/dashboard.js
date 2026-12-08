// Global variables for Chart.js instances to allow destruction and rebuilding
let mainStockChart = null;
let shapChart = null;
let portfolioChart = null;

// Keep track of current history data to switch indicators without re-fetching
let currentHistoryData = [];
let currentCurrency = '₹';
let nifty50StocksList = [];

document.addEventListener('DOMContentLoaded', () => {
    // 1. Initial data load (Default Ticker: RELIANCE / Real NIFTY 50)
    loadTickerData('RELIANCE');
    loadModelMetrics();
    loadAuditHistory();
    initNifty50Directory();

    // 2. Register search form submission
    const searchForm = document.getElementById('ticker-search-form');
    const tickerInput = document.getElementById('ticker-input');
    const autocompleteList = document.getElementById('autocomplete-list');

    searchForm.addEventListener('submit', (e) => {
        e.preventDefault();
        hideAutocomplete();
        const ticker = tickerInput.value.trim().toUpperCase();
        if (ticker) {
            loadTickerData(ticker);
        }
    });

    // 3. Autocomplete search input listener
    tickerInput.addEventListener('input', () => {
        const query = tickerInput.value.trim().toUpperCase();
        renderAutocomplete(query);
    });

    tickerInput.addEventListener('focus', () => {
        const query = tickerInput.value.trim().toUpperCase();
        renderAutocomplete(query);
    });

    // Close autocomplete on click outside
    document.addEventListener('click', (e) => {
        if (!searchForm.contains(e.target)) {
            hideAutocomplete();
        }
    });

    // 4. Quick-switch chips listener
    const quickContainer = document.getElementById('quick-chips-container');
    if (quickContainer) {
        quickContainer.addEventListener('click', (e) => {
            const btn = e.target.closest('.btn-nifty-chip');
            if (btn) {
                const ticker = btn.dataset.ticker;
                tickerInput.value = ticker;
                updateActiveChip(ticker);
                loadTickerData(ticker);
            }
        });
    }

    // 5. Register interactive indicator toggle buttons
    const priceBtn = document.getElementById('btn-chart-price');
    const rsiBtn = document.getElementById('btn-chart-rsi');
    const macdBtn = document.getElementById('btn-chart-macd');
    const stochBtn = document.getElementById('btn-chart-stoch');
    const btns = [priceBtn, rsiBtn, macdBtn, stochBtn];

    function clearActiveButtons() {
        btns.forEach(btn => btn.classList.remove('active'));
    }

    priceBtn.addEventListener('click', () => {
        clearActiveButtons();
        priceBtn.classList.add('active');
        renderPriceChart(currentHistoryData);
    });

    rsiBtn.addEventListener('click', () => {
        clearActiveButtons();
        rsiBtn.classList.add('active');
        renderRSIChart(currentHistoryData);
    });

    macdBtn.addEventListener('click', () => {
        clearActiveButtons();
        macdBtn.classList.add('active');
        renderMACDChart(currentHistoryData);
    });

    stochBtn.addEventListener('click', () => {
        clearActiveButtons();
        stochBtn.classList.add('active');
        renderStochasticChart(currentHistoryData);
    });

    // 6. Portfolio Optimizer Buttons
    document.getElementById('btn-build-portfolio').addEventListener('click', () => {
        optimizePortfolio();
    });

    const presetBtn = document.getElementById('btn-preset-nifty');
    if (presetBtn) {
        presetBtn.addEventListener('click', () => {
            document.getElementById('portfolio-input').value = 'RELIANCE, TCS, HDFCBANK, INFY, ICICIBANK, ITC, LT, BHARTIARTL';
            optimizePortfolio();
        });
    }

    // 7. Model view toggles
    const metricsBtn = document.getElementById('btn-show-table');
    const cmBtn = document.getElementById('btn-show-cm');
    const rocBtn = document.getElementById('btn-show-roc');
    
    metricsBtn.addEventListener('click', () => {
        metricsBtn.classList.add('active');
        cmBtn.classList.remove('active');
        rocBtn.classList.remove('active');
        
        document.getElementById('model-comparison-table-view').classList.remove('d-none');
        document.getElementById('model-cm-view').classList.add('d-none');
        document.getElementById('model-roc-view').classList.add('d-none');
    });

    cmBtn.addEventListener('click', () => {
        metricsBtn.classList.remove('active');
        cmBtn.classList.add('active');
        rocBtn.classList.remove('active');
        
        document.getElementById('model-comparison-table-view').classList.add('d-none');
        document.getElementById('model-cm-view').classList.remove('d-none');
        document.getElementById('model-roc-view').classList.add('d-none');
    });

    rocBtn.addEventListener('click', () => {
        metricsBtn.classList.remove('active');
        cmBtn.classList.remove('active');
        rocBtn.classList.add('active');
        
        document.getElementById('model-comparison-table-view').classList.add('d-none');
        document.getElementById('model-cm-view').classList.add('d-none');
        document.getElementById('model-roc-view').classList.remove('d-none');
    });
});

/**
 * Update active state on the quick NIFTY 50 pills
 */
function updateActiveChip(ticker) {
    const chips = document.querySelectorAll('.btn-nifty-chip');
    chips.forEach(chip => {
        const chipTicker = chip.dataset.ticker.toUpperCase();
        const cleanTarget = ticker.toUpperCase().replace('.NS', '');
        if (chipTicker === ticker.toUpperCase() || chipTicker === cleanTarget) {
            chip.classList.add('active');
        } else {
            chip.classList.remove('active');
        }
    });
}

/**
 * Fetch and initialize NIFTY 50 directory from API
 */
function initNifty50Directory() {
    fetch('/api/stocks/nifty50')
        .then(res => res.json())
        .then(result => {
            if (result.status === 'success') {
                nifty50StocksList = result.data;
                renderModalStocksGrid(nifty50StocksList);
                setupModalFilters();
            }
        })
        .catch(err => {
            console.error("Failed to load NIFTY 50 directory:", err);
        });
}

/**
 * Render stocks in the Explorer Modal Grid
 */
function renderModalStocksGrid(stocks) {
    const grid = document.getElementById('nifty-stocks-grid');
    if (!grid) return;
    
    if (stocks.length === 0) {
        grid.innerHTML = `<div class="col-12 text-center text-muted py-4 font-inter">No stocks match your filter criteria.</div>`;
        return;
    }

    grid.innerHTML = stocks.map(stock => `
        <div class="col-md-4 col-sm-6">
            <div class="stock-grid-card h-100 d-flex flex-column justify-content-between" onclick="selectStockFromModal('${stock.ticker}')">
                <div>
                    <div class="d-flex justify-content-between align-items-center mb-1">
                        <span class="font-outfit fw-bold text-white fs-6">${stock.ticker}</span>
                        <span class="badge badge-sector">${stock.sector}</span>
                    </div>
                    <div class="text-white-50 fs-8 font-inter text-truncate" title="${stock.name}">${stock.name}</div>
                </div>
                <div class="mt-2 pt-2 border-top border-dark d-flex justify-content-between align-items-center">
                    <span class="text-info fs-9 font-inter"><i class="fa-solid fa-chart-line me-1"></i>${stock.symbol}</span>
                    <span class="badge bg-violet-subtle text-violet fs-9">Analyze &rarr;</span>
                </div>
            </div>
        </div>
    `).join('');
}

/**
 * Setup modal live search and sector filtering
 */
function setupModalFilters() {
    const filterInput = document.getElementById('modal-stock-filter');
    const sectorButtons = document.querySelectorAll('.btn-sector-filter');
    let currentSector = 'ALL';

    function applyFilters() {
        const query = filterInput ? filterInput.value.trim().toUpperCase() : '';
        const filtered = nifty50StocksList.filter(s => {
            const matchSector = (currentSector === 'ALL') || (s.sector.toLowerCase().includes(currentSector.toLowerCase()));
            const matchQuery = (!query) || 
                (s.ticker.toUpperCase().includes(query)) || 
                (s.name.toUpperCase().includes(query)) || 
                (s.symbol.toUpperCase().includes(query));
            return matchSector && matchQuery;
        });
        renderModalStocksGrid(filtered);
    }

    if (filterInput) {
        filterInput.addEventListener('input', applyFilters);
    }

    sectorButtons.forEach(btn => {
        btn.addEventListener('click', () => {
            sectorButtons.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            currentSector = btn.dataset.sector;
            applyFilters();
        });
    });
}

/**
 * Handle stock selection from Modal
 */
window.selectStockFromModal = function(ticker) {
    document.getElementById('ticker-input').value = ticker;
    updateActiveChip(ticker);
    loadTickerData(ticker);
    
    // Close Bootstrap Modal
    const modalEl = document.getElementById('nifty50Modal');
    const modalInstance = bootstrap.Modal.getInstance(modalEl);
    if (modalInstance) {
        modalInstance.hide();
    }
};

/**
 * Render instant autocomplete suggestions under search bar
 */
function renderAutocomplete(query) {
    const listEl = document.getElementById('autocomplete-list');
    if (!listEl) return;

    if (!query) {
        hideAutocomplete();
        return;
    }

    const matches = nifty50StocksList.filter(s => 
        s.ticker.toUpperCase().includes(query) || 
        s.name.toUpperCase().includes(query) ||
        s.symbol.toUpperCase().includes(query)
    ).slice(0, 8);

    if (matches.length === 0) {
        hideAutocomplete();
        return;
    }

    listEl.innerHTML = matches.map(s => `
        <div class="autocomplete-item d-flex justify-content-between align-items-center" onclick="selectAutocomplete('${s.ticker}')">
            <div>
                <span class="text-white font-outfit fw-bold fs-7">${s.ticker}</span>
                <span class="text-white-50 font-inter fs-8 ms-2">${s.name}</span>
            </div>
            <span class="badge badge-sector">${s.sector}</span>
        </div>
    `).join('');

    listEl.classList.remove('d-none');
}

function hideAutocomplete() {
    const listEl = document.getElementById('autocomplete-list');
    if (listEl) listEl.classList.add('d-none');
}

window.selectAutocomplete = function(ticker) {
    document.getElementById('ticker-input').value = ticker;
    hideAutocomplete();
    updateActiveChip(ticker);
    loadTickerData(ticker);
};

/**
 * Fetch and update UI with ticker prediction, indicators, history, and SHAP.
 */
function loadTickerData(ticker) {
    document.getElementById('error-alert').classList.add('d-none');
    updateActiveChip(ticker);
    
    // 1. Fetch prediction details
    fetch(`/api/predict?ticker=${encodeURIComponent(ticker)}`)
        .then(response => {
            if (!response.ok) {
                return response.json().then(errData => {
                    throw new Error(errData.message || `Ticker not found or service error.`);
                }).catch(() => {
                    throw new Error(`Ticker not found or service error.`);
                });
            }
            return response.json();
        })
        .then(res => {
            if (res.status === 'success') {
                currentCurrency = res.data.currency || '₹';
                updateQuoteUI(res.data);
                renderSHAPChart(res.data.shap_values);
                loadAuditHistory(); // Reload logs after a successful prediction
            } else {
                showError(res.message);
            }
        })
        .catch(err => {
            showError(err.message);
        });

    // 2. Fetch history for charting
    fetch(`/api/history?ticker=${encodeURIComponent(ticker)}`)
        .then(response => {
            if (!response.ok) throw new Error(`History data unavailable.`);
            return response.json();
        })
        .then(res => {
            if (res.status === 'success') {
                currentHistoryData = res.data;
                currentCurrency = res.currency || currentCurrency;
                // Render initial Price tab
                document.getElementById('btn-chart-price').click();
            }
        })
        .catch(err => {
            console.error("Error loading historical chart:", err);
        });
}

/**
 * Update the quote card and technical indicators checklist
 */
function updateQuoteUI(data) {
    currentCurrency = data.currency || '₹';
    
    document.getElementById('display-ticker').textContent = data.ticker;
    
    const symbolEl = document.getElementById('display-symbol');
    if (symbolEl) {
        symbolEl.textContent = data.symbol || data.ticker;
    }

    const companyNameEl = document.getElementById('display-company-name');
    if (companyNameEl) {
        companyNameEl.textContent = data.company_name || data.ticker;
    }

    const sectorEl = document.getElementById('display-sector');
    if (sectorEl) {
        sectorEl.textContent = `${data.sector || 'Equities'} • Model: ${data.model_used}`;
    }
    
    // Price formatted with Indian Rupee / local currency
    const priceText = `${currentCurrency} ${data.current_price.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
    document.getElementById('display-price').textContent = priceText;
    
    const changeSign = data.change >= 0 ? '+' : '';
    const changeAbs = Math.abs(data.change).toFixed(2);
    const changeText = `${changeSign}${currentCurrency} ${changeAbs} (${changeSign}${data.change_pct.toFixed(2)}%)`;
    const changeEl = document.getElementById('display-change');
    changeEl.textContent = changeText;
    
    if (data.change >= 0) {
        changeEl.className = 'stock-change font-inter text-success';
    } else {
        changeEl.className = 'stock-change font-inter text-danger';
    }
    
    // Signal Badge
    const signalBadge = document.getElementById('display-signal');
    signalBadge.textContent = data.recommendation;
    signalBadge.className = 'badge signal-badge';
    if (data.recommendation === 'BUY') {
        signalBadge.classList.add('badge-buy');
    } else if (data.recommendation === 'SELL') {
        signalBadge.classList.add('badge-sell');
    } else {
        signalBadge.classList.add('badge-hold');
    }
    
    // Confidence ring
    const confidenceVal = Math.round(data.confidence);
    const confidenceText = `${confidenceVal}%`;
    const confEl = document.getElementById('display-confidence');
    confEl.textContent = confidenceText;
    
    // Redraw conic gradient progress ring
    const parentCircle = confEl.parentElement;
    parentCircle.style.background = `radial-gradient(var(--bg-dark) 55%, transparent 60%), conic-gradient(var(--violet) ${confidenceVal * 3.6}deg, rgba(255, 255, 255, 0.05) 0deg)`;
    
    // Risk Score
    const riskEl = document.getElementById('display-risk');
    riskEl.textContent = `${data.risk_score} / 10`;
    
    const riskCatEl = document.getElementById('display-risk-cat');
    riskCatEl.textContent = data.risk_category;
    riskCatEl.className = 'badge risk-badge mt-1';
    
    if (data.risk_category === 'Low Risk') {
        riskCatEl.classList.add('risk-low');
        riskEl.className = 'metric-value font-outfit text-success fs-3 mt-1';
    } else if (data.risk_category === 'High Risk') {
        riskCatEl.classList.add('risk-high');
        riskEl.className = 'metric-value font-outfit text-danger fs-3 mt-1';
    } else {
        riskCatEl.classList.add('risk-medium');
        riskEl.className = 'metric-value font-outfit text-warning fs-3 mt-1';
    }
    
    // Technical table values
    updateTechnicalTable(data.features);
}

/**
 * Updates the UI indicators values & colors
 */
function updateTechnicalTable(features) {
    if (!features) return;
    
    // RSI
    const rsi = features.RSI_14;
    const rsiValEl = document.getElementById('val-rsi');
    const rsiSigEl = document.getElementById('sig-rsi');
    rsiValEl.textContent = rsi.toFixed(1);
    if (rsi > 70) {
        rsiSigEl.textContent = 'Overbought';
        rsiSigEl.className = 'text-danger fw-bold';
    } else if (rsi < 30) {
        rsiSigEl.textContent = 'Oversold';
        rsiSigEl.className = 'text-success fw-bold';
    } else {
        rsiSigEl.textContent = 'Neutral';
        rsiSigEl.className = 'text-muted';
    }
    
    // MACD
    const macdHist = features.MACD_Hist_scaled;
    const macdValEl = document.getElementById('val-macd');
    const macdSigEl = document.getElementById('sig-macd');
    macdValEl.textContent = macdHist > 0 ? 'Bullish Cross' : 'Bearish Cross';
    if (macdHist > 0) {
        macdSigEl.textContent = 'Bullish';
        macdSigEl.className = 'text-success fw-bold';
    } else {
        macdSigEl.textContent = 'Bearish';
        macdSigEl.className = 'text-danger fw-bold';
    }
    
    // BB Position
    const bbPos = features.BB_Position;
    const bbValEl = document.getElementById('val-bb');
    const bbSigEl = document.getElementById('sig-bb');
    bbValEl.textContent = `${Math.round(bbPos * 100)}% range`;
    if (bbPos > 0.9) {
        bbSigEl.textContent = 'Overextended (High)';
        bbSigEl.className = 'text-danger fw-bold';
    } else if (bbPos < 0.1) {
        bbSigEl.textContent = 'Overextended (Low)';
        bbSigEl.className = 'text-success fw-bold';
    } else {
        bbSigEl.textContent = 'Normal';
        bbSigEl.className = 'text-muted';
    }
    
    // Stochastic Oscillator
    const stochK = features.Stoch_K;
    const stochValEl = document.getElementById('val-stoch');
    const stochSigEl = document.getElementById('sig-stoch');
    stochValEl.textContent = `%K: ${stochK.toFixed(1)}`;
    if (stochK > 80) {
        stochSigEl.textContent = 'Bearish';
        stochSigEl.className = 'text-danger fw-bold';
    } else if (stochK < 20) {
        stochSigEl.textContent = 'Bullish';
        stochSigEl.className = 'text-success fw-bold';
    } else {
        stochSigEl.textContent = 'Neutral';
        stochSigEl.className = 'text-muted';
    }
    
    // ATR
    const atr = features.ATR_scaled;
    document.getElementById('val-atr').textContent = `${(atr * 100).toFixed(2)}% daily range`;
}

/**
 * Render primary Chart.js line graph of Price overlays with currency
 */
function renderPriceChart(data) {
    if (mainStockChart) mainStockChart.destroy();
    
    const dates = data.map(d => d.date);
    const closes = data.map(d => d.close);
    const sma20 = data.map(d => d.sma20);
    const sma50 = data.map(d => d.sma50);
    const bbUpper = data.map(d => d.bb_upper);
    const bbLower = data.map(d => d.bb_lower);
    
    const ctx = document.getElementById('mainStockChart').getContext('2d');
    mainStockChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: dates,
            datasets: [
                {
                    label: `Close (${currentCurrency})`,
                    data: closes,
                    borderColor: '#00d2ff',
                    borderWidth: 2,
                    pointRadius: 0,
                    tension: 0.1,
                    zIndex: 10
                },
                {
                    label: 'SMA 20',
                    data: sma20,
                    borderColor: 'rgba(140, 62, 255, 0.7)',
                    borderWidth: 1.2,
                    borderDash: [3, 3],
                    pointRadius: 0
                },
                {
                    label: 'SMA 50',
                    data: sma50,
                    borderColor: 'rgba(245, 158, 11, 0.7)',
                    borderWidth: 1.2,
                    borderDash: [5, 5],
                    pointRadius: 0
                },
                {
                    label: 'BB Upper',
                    data: bbUpper,
                    borderColor: 'rgba(255, 255, 255, 0.15)',
                    borderWidth: 1,
                    pointRadius: 0,
                    fill: '+1',
                    backgroundColor: 'rgba(255, 255, 255, 0.01)'
                },
                {
                    label: 'BB Lower',
                    data: bbLower,
                    borderColor: 'rgba(255, 255, 255, 0.15)',
                    borderWidth: 1,
                    pointRadius: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: '#9ca3af', font: { family: 'Inter', size: 10 } } },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return `${context.dataset.label}: ${currentCurrency} ${Number(context.parsed.y).toFixed(2)}`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { color: '#9ca3af', font: { family: 'Inter', size: 10 }, maxTicksLimit: 8 }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.03)' },
                    ticks: { 
                        color: '#9ca3af', 
                        font: { family: 'Inter', size: 10 },
                        callback: function(val) { return `${currentCurrency} ${Number(val).toLocaleString()}`; }
                    }
                }
            }
        }
    });
}

function renderRSIChart(data) {
    if (mainStockChart) mainStockChart.destroy();
    
    const dates = data.map(d => d.date);
    const rsi = data.map(d => d.rsi14);
    
    const ctx = document.getElementById('mainStockChart').getContext('2d');
    mainStockChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: dates,
            datasets: [{
                label: 'RSI (14)',
                data: rsi,
                borderColor: '#8c3eff',
                borderWidth: 1.5,
                pointRadius: 0,
                tension: 0.1
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: '#9ca3af' } }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { color: '#9ca3af', maxTicksLimit: 8 }
                },
                y: {
                    min: 0,
                    max: 100,
                    grid: { color: 'rgba(255, 255, 255, 0.03)' },
                    ticks: { color: '#9ca3af' }
                }
            }
        }
    });
}

function renderMACDChart(data) {
    if (mainStockChart) mainStockChart.destroy();
    
    const dates = data.map(d => d.date);
    const macd = data.map(d => d.macd);
    const signal = data.map(d => d.macd_signal);
    const hist = data.map(d => d.macd_hist);
    
    const ctx = document.getElementById('mainStockChart').getContext('2d');
    mainStockChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: dates,
            datasets: [
                {
                    type: 'line',
                    label: 'MACD',
                    data: macd,
                    borderColor: '#00d2ff',
                    borderWidth: 1.2,
                    pointRadius: 0
                },
                {
                    type: 'line',
                    label: 'Signal Line',
                    data: signal,
                    borderColor: '#f59e0b',
                    borderWidth: 1.2,
                    pointRadius: 0
                },
                {
                    type: 'bar',
                    label: 'Histogram',
                    data: hist,
                    backgroundColor: hist.map(h => h >= 0 ? 'rgba(16, 185, 129, 0.5)' : 'rgba(239, 68, 68, 0.5)'),
                    borderWidth: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: '#9ca3af' } }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { color: '#9ca3af', maxTicksLimit: 8 }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.03)' },
                    ticks: { color: '#9ca3af' }
                }
            }
        }
    });
}

function renderStochasticChart(data) {
    if (mainStockChart) mainStockChart.destroy();
    
    const dates = data.map(d => d.date);
    const k = data.map(d => d.stoch_k);
    const d = data.map(d => d.stoch_d);
    
    const ctx = document.getElementById('mainStockChart').getContext('2d');
    mainStockChart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: dates,
            datasets: [
                {
                    label: '%K',
                    data: k,
                    borderColor: '#00d2ff',
                    borderWidth: 1.2,
                    pointRadius: 0
                },
                {
                    label: '%D',
                    data: d,
                    borderColor: '#8c3eff',
                    borderWidth: 1.2,
                    borderDash: [3, 3],
                    pointRadius: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: '#9ca3af' } }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { color: '#9ca3af', maxTicksLimit: 8 }
                },
                y: {
                    min: 0,
                    max: 100,
                    grid: { color: 'rgba(255, 255, 255, 0.03)' },
                    ticks: { color: '#9ca3af' }
                }
            }
        }
    });
}

/**
 * Render SHAP features horizontal bar chart
 */
function renderSHAPChart(shapData) {
    if (shapChart) shapChart.destroy();
    
    if (!shapData || Object.keys(shapData).length === 0 || shapData.error) {
        console.warn("No SHAP values available.");
        return;
    }
    
    // Sort and limit to top 8 factors
    const sorted = Object.entries(shapData).slice(0, 8);
    const labels = sorted.map(x => x[0].replace(/_/g, ' '));
    const values = sorted.map(x => x[1]);
    
    const backgroundColors = values.map(v => v >= 0 ? 'rgba(16, 185, 129, 0.7)' : 'rgba(239, 68, 68, 0.7)');
    const borderColors = values.map(v => v >= 0 ? '#10b981' : '#ef4444');
    
    const ctx = document.getElementById('shapChart').getContext('2d');
    shapChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                data: values,
                backgroundColor: backgroundColors,
                borderColor: borderColors,
                borderWidth: 1,
                borderRadius: 4
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.02)' },
                    ticks: { color: '#9ca3af', font: { size: 9 } }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: '#f3f4f6', font: { size: 9 } }
                }
            }
        }
    });
}

/**
 * Request portfolio builder and render diversification suggestion
 */
function optimizePortfolio() {
    const rawTickers = document.getElementById('portfolio-input').value;
    const tickers = rawTickers.split(',').map(t => t.trim().toUpperCase()).filter(t => t !== '');
    
    if (tickers.length === 0) return;
    
    const btn = document.getElementById('btn-build-portfolio');
    btn.innerHTML = `<span class="spinner-border spinner-border-sm" role="status" aria-hidden="true"></span>`;
    btn.disabled = true;
    
    fetch('/api/recommend', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tickers: tickers })
    })
    .then(response => response.json())
    .then(res => {
        btn.textContent = 'Optimize';
        btn.disabled = false;
        
        if (res.status === 'success') {
            renderPortfolioDiversification(res.data.portfolio);
            loadAuditHistory(); // Refresh logs to show new batch predictions
        } else {
            alert(res.message);
        }
    })
    .catch(err => {
        btn.textContent = 'Optimize';
        btn.disabled = false;
        console.error("Portfolio building failed:", err);
    });
}

/**
 * Render suggested portfolio asset and sector weightings
 */
function renderPortfolioDiversification(data) {
    if (portfolioChart) portfolioChart.destroy();
    
    const listWrapper = document.getElementById('portfolio-list');
    listWrapper.innerHTML = '';
    
    const portfolio = data.portfolio.portfolio;
    const sectors = data.portfolio.sector_breakdown;
    
    if (!portfolio || portfolio.length === 0) {
        listWrapper.innerHTML = `<span class="text-warning fs-8">${data.portfolio.message}</span>`;
        return;
    }
    
    // Draw sector allocations in doughnut chart
    const sectorNames = Object.keys(sectors);
    const sectorWeights = Object.values(sectors);
    
    const colors = [
        '#8c3eff', '#00d2ff', '#10b981', '#f59e0b', 
        '#ef4444', '#ec4899', '#3b82f6', '#14b8a6'
    ];
    
    const ctx = document.getElementById('portfolioChart').getContext('2d');
    portfolioChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: sectorNames,
            datasets: [{
                data: sectorWeights,
                backgroundColor: colors.slice(0, sectorNames.length),
                borderWidth: 1,
                borderColor: '#0a0b0d'
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            cutout: '65%'
        }
    });
    
    // Populate portfolio suggestions list
    portfolio.forEach(item => {
        const itemEl = document.createElement('div');
        itemEl.className = 'portfolio-item p-2 mb-2 d-flex justify-content-between align-items-center text-white font-inter fs-8';
        
        const signalClass = item.signal === 'BUY' ? 'text-success' : 'text-warning';
        
        itemEl.innerHTML = `
            <div>
                <span class="fw-bold">${item.ticker}</span> 
                <span class="text-muted ms-1 fs-9">(${item.sector})</span>
            </div>
            <div class="text-end">
                <span class="${signalClass} fw-bold me-2">${item.signal}</span>
                <span class="badge bg-secondary">${item.weight}%</span>
            </div>
        `;
        listWrapper.appendChild(itemEl);
    });
}

/**
 * Loads comparative model training performance metrics JSON
 */
function loadModelMetrics() {
    fetch('/static/model_metrics.json')
        .then(response => {
            if (!response.ok) throw new Error("Metrics not trained yet.");
            return response.json();
        })
        .then(metrics => {
            const tbody = document.getElementById('metrics-tbody');
            tbody.innerHTML = '';
            
            // Render rows
            Object.entries(metrics).forEach(([modelName, m]) => {
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td class="text-start font-outfit fw-bold">${modelName}</td>
                    <td>${(m.Accuracy * 100).toFixed(1)}%</td>
                    <td>${(m.Precision * 100).toFixed(1)}%</td>
                    <td>${(m.Recall * 100).toFixed(1)}%</td>
                    <td class="text-violet font-outfit fw-bold">${(m.F1 * 100).toFixed(1)}%</td>
                `;
                tbody.appendChild(tr);
            });
        })
        .catch(err => {
            console.log("Comparative metrics logs:", err.message);
        });
}

/**
 * Loads recent prediction request logs from SQLite
 */
function loadAuditHistory() {
    fetch('/api/history')
        .then(response => response.json())
        .then(res => {
            if (res.status === 'success' && res.type === 'database_logs') {
                const tbody = document.getElementById('audit-tbody');
                tbody.innerHTML = '';
                
                if (res.data.length === 0) {
                    tbody.innerHTML = `<tr><td colspan="6" class="text-muted text-center">No logs generated.</td></tr>`;
                    return;
                }
                
                res.data.forEach(log => {
                    const tr = document.createElement('tr');
                    const sigClass = log.recommendation === 'BUY' ? 'text-success' : log.recommendation === 'SELL' ? 'text-danger' : 'text-warning';
                    
                    // Format currency: Indian if ends with .NS or ^NSE
                    const isIndian = log.ticker.includes('.NS') || log.ticker.includes('^NSE') || !log.ticker.includes('.');
                    const curr = isIndian ? '₹' : '$';

                    tr.innerHTML = `
                        <td class="text-muted">${log.timestamp}</td>
                        <td class="fw-bold">${log.ticker}</td>
                        <td>${curr} ${log.price.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}</td>
                        <td class="${sigClass} fw-bold">${log.recommendation}</td>
                        <td>${log.confidence.toFixed(1)}%</td>
                        <td><span class="badge ${log.risk_category === 'Low Risk' ? 'bg-success' : log.risk_category === 'High Risk' ? 'bg-danger' : 'bg-warning'}">${log.risk_score}</span></td>
                    `;
                    tbody.appendChild(tr);
                });
            }
        })
        .catch(err => {
            console.error("Failed to load audit history logs:", err);
        });
}

function showError(msg) {
    const alertEl = document.getElementById('error-alert');
    document.getElementById('error-message').textContent = msg;
    alertEl.classList.remove('d-none');
}
