// ─────────────────────────────────────────────────────────────
//  script.js  —  NLP Chat Filter  |  Final (All Steps)
// ─────────────────────────────────────────────────────────────

const API = "http://127.0.0.1:8000";

const USERS = [
  { id:'alice', name:'Alice', color:'#f472b6', bg:'#f472b615' },
  { id:'bob',   name:'Bob',   color:'#60a5fa', bg:'#60a5fa15' },
  { id:'carol', name:'Carol', color:'#fb923c', bg:'#fb923c15' },
  { id:'dave',  name:'Dave',  color:'#a78bfa', bg:'#a78bfa15' },
];

let activeUser       = USERS[0];
let capturedMessages = [];   // in-memory for current session
let messageIdCounter = 0;
let apiOnline        = false;
let historyPage      = 0;
const PAGE_SIZE      = 20;

// Chart instances (Step 4)
let chartTimeline, chartKeywords, chartTopics, chartLabels, chartUsers;


// ═══════════════════════════════════════════════════════
//  TAB SWITCHING
// ═══════════════════════════════════════════════════════
function switchTab(name) {
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(`tab-${name}`).classList.add('active');
  document.querySelector(`.tab-btn[onclick="switchTab('${name}')"]`).classList.add('active');

  if (name === 'history')   loadHistory();
  if (name === 'dashboard') loadDashboard();
}


// ═══════════════════════════════════════════════════════
//  API HEALTH CHECK
// ═══════════════════════════════════════════════════════
async function checkAPIHealth() {
  const dot  = document.getElementById('apiDot');
  const text = document.getElementById('apiStatus');
  try {
    const data = await apiFetch('/health');
    apiOnline = data.status === 'healthy';
    const spacy = data.spacy_ready    ? 'spaCy ✓' : 'spaCy ✗';
    const zs    = data.zero_shot_ready ? 'ZS ✓'   : 'ZS ✗';
    dot.style.background = apiOnline ? 'var(--accent)' : '#ef4444';
    text.textContent     = apiOnline ? `Online — ${spacy} · ${zs}` : 'Offline';
    text.style.color     = apiOnline ? 'var(--accent)'  : '#ef4444';
  } catch {
    apiOnline = false;
    dot.style.background = '#ef4444';
    text.textContent     = 'API Offline — run: uvicorn main:app --reload';
    text.style.color     = '#ef4444';
  }
}


// ═══════════════════════════════════════════════════════
//  HTTP HELPERS
// ═══════════════════════════════════════════════════════
async function apiFetch(path, opts = {}) {
  const res = await fetch(`${API}${path}`, opts);
  if (!res.ok) throw new Error(`${res.status}`);
  return res.json();
}

async function callAnalyze(text, user) {
  return apiFetch('/analyze', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, user: user.name, room: 'general' })
  });
}


// ─── Local fallback ────────────────────────────────────
const LOCAL_KW = ['nlp','tokenization','stemming','lemmatization','sentiment',
  'ner','bert','gpt','transformer','embedding','corpus','spacy','nltk',
  'huggingface','attention','text classification','language model','llm'];

function localMatch(text) {
  const lower = text.toLowerCase();
  const matched = LOCAL_KW.filter(kw => lower.includes(kw));
  return {
    is_nlp_related: matched.length > 0, matched_keywords: matched,
    confidence: Math.min(matched.length * 0.33, 1.0),
    entities:[], matched_topics:[], score_breakdown:{},
    zero_shot:{}, spacy_analysis:{},
    message: matched.length > 0 ? `Local: ${matched.join(', ')}` : 'No NLP content.'
  };
}


// ═══════════════════════════════════════════════════════
//  CHAT — USER SELECTOR
// ═══════════════════════════════════════════════════════
function buildUserSelect() {
  document.getElementById('userSelect').innerHTML = USERS.map(u => `
    <button class="user-btn ${u.id === activeUser.id ? 'active':''}" onclick="setUser('${u.id}')">
      <span class="u-dot" style="background:${u.color}"></span>${u.name}
    </button>`).join('');
}
function setUser(id) { activeUser = USERS.find(u=>u.id===id); buildUserSelect(); }


// ═══════════════════════════════════════════════════════
//  CHAT — SEND MESSAGE
// ═══════════════════════════════════════════════════════
async function sendMessage(text, user) {
  if (!text.trim()) return;
  const id      = ++messageIdCounter;
  const now     = new Date();
  const timeStr = now.toLocaleTimeString([], {hour:'2-digit',minute:'2-digit',second:'2-digit'});

  const msgEl = buildMsgEl(id, user, text, timeStr);
  const area  = document.getElementById('messagesArea');
  area.appendChild(msgEl);
  area.scrollTop = area.scrollHeight;

  let result;
  try {
    result = apiOnline ? await callAnalyze(text, user) : localMatch(text);
  } catch { result = localMatch(text); }

  // Show raw API JSON in viewer
  document.getElementById('apiResponse').textContent = JSON.stringify(result, null, 2);

  patchMsgEl(msgEl, result);

  if (result.is_nlp_related) {
    capturedMessages.push({
      id, user: user.name, text,
      keywords:   result.matched_keywords,
      entities:   result.entities   || [],
      topics:     result.matched_topics || [],
      confidence: result.confidence,
      breakdown:  result.score_breakdown || {},
      zero_shot:  result.zero_shot  || {},
      spacy:      result.spacy_analysis || {},
      time: timeStr, timestamp: now.toISOString(), db_id: result.db_id
    });
    renderCaptured();
    updateCounts();
  }
}

function buildMsgEl(id, user, text, timeStr) {
  const el = document.createElement('div');
  el.className = 'message'; el.dataset.id = id;
  el.innerHTML = `
    <div class="avatar" style="background:${user.bg};color:${user.color}">${user.name[0]}</div>
    <div class="msg-body">
      <div class="msg-meta">
        <span class="msg-author" style="color:${user.color}">${user.name}</span>
        <span class="msg-time">${timeStr}</span>
        <span class="analyzing-badge">analyzing...</span>
      </div>
      <div class="msg-text">${text}</div>
      <div class="captured-badge">✓ NLP Captured</div>
    </div>`;
  return el;
}

function patchMsgEl(el, result) {
  el.querySelector('.analyzing-badge')?.remove();
  if (!result.is_nlp_related) return;
  el.classList.add('captured');
  const meta = el.querySelector('.msg-meta');
  (result.matched_keywords || []).slice(0,3).forEach(kw => {
    const t = document.createElement('span');
    t.className = 'keyword-tag'; t.textContent = kw; meta.appendChild(t);
  });
  const textEl = el.querySelector('.msg-text');
  let html = textEl.textContent;
  (result.matched_keywords || []).forEach(kw => {
    html = html.replace(new RegExp(`(${kw})`,'gi'),'<span class="highlight">$1</span>');
  });
  textEl.innerHTML = html;
}


// ═══════════════════════════════════════════════════════
//  CHAT — RENDER CAPTURED PANEL
// ═══════════════════════════════════════════════════════
function renderCaptured() {
  const list = document.getElementById('capturedList');
  if (!capturedMessages.length) {
    list.innerHTML = `<div class="empty-state"><span class="empty-icon">🔍</span><span>Waiting for NLP messages...</span></div>`;
    return;
  }
  list.innerHTML = [...capturedMessages].reverse().map(m => {
    const pct = Math.round(m.confidence * 100);
    const bd  = m.breakdown || {};
    const zs  = m.zero_shot || {};
    const sp  = m.spacy    || {};

    const breakdownHTML = Object.keys(bd).length ? `
      <div class="score-breakdown">
        ${scoreBar('Keywords', bd.keyword_contribution   || 0, 0.25)}
        ${scoreBar('Entities', bd.entity_contribution    || 0, 0.20)}
        ${scoreBar('ZeroShot', bd.zero_shot_contribution || 0, 0.60)}
        ${bd.verb_bonus ? scoreBar('Verbs', bd.verb_bonus, 0.10) : ''}
      </div>` : '';

    const zsHTML = zs.top_label ? `
      <div class="zs-row">
        <span class="zs-tag">${zs.top_label}</span>
        <span class="zs-score">${Math.round((zs.top_score||0)*100)}%</span>
      </div>` : '';

    const chunksHTML = (sp.noun_chunks || []).length ? `
      <div class="noun-chunks">
        ${sp.noun_chunks.slice(0,4).map(c=>`<span class="nc-chip">${c}</span>`).join('')}
      </div>` : '';

    return `
      <div class="captured-item">
        <div class="ci-meta">
          <span class="ci-author">${m.user}</span>
          <span class="ci-time">${m.time}</span>
          <span class="ci-conf">${pct}%</span>
        </div>
        <div class="conf-bar-wrap"><div class="conf-bar" style="width:${pct}%"></div></div>
        <div class="ci-text">${m.text}</div>
        ${zsHTML}${breakdownHTML}${chunksHTML}
        <div class="ci-tags">
          ${m.keywords.map(k=>`<span class="ci-kw">#${k}</span>`).join('')}
          ${m.entities.map(e=>`<span class="ci-entity">${e.name}<em>${e.type}</em></span>`).join('')}
          ${m.topics.map(t=>`<span class="ci-topic">${t}</span>`).join('')}
        </div>
      </div>`;
  }).join('');
}

function scoreBar(label, value, max) {
  const pct = max > 0 ? Math.round((value/max)*100) : 0;
  return `
    <div class="sb-row">
      <span class="sb-label">${label}</span>
      <div class="sb-track"><div class="sb-fill" style="width:${pct}%"></div></div>
      <span class="sb-val">${value.toFixed(2)}</span>
    </div>`;
}

function updateCounts() {
  const n = capturedMessages.length;
  document.getElementById('capturedCount').textContent = n;
  document.getElementById('headerCount').textContent   = n;
}

function clearCaptures() {
  capturedMessages = [];
  renderCaptured();
  updateCounts();
  document.querySelectorAll('.message.captured').forEach(el => el.classList.remove('captured'));
}


// ═══════════════════════════════════════════════════════
//  HISTORY TAB (Step 3 — DB)
// ═══════════════════════════════════════════════════════
async function loadHistory() {
  const user = document.getElementById('filterUser').value;
  const conf = document.getElementById('filterConf').value;

  let url = `/history?limit=${PAGE_SIZE}&offset=${historyPage * PAGE_SIZE}`;
  if (user) url += `&user=${encodeURIComponent(user)}`;
  if (conf) url += `&min_confidence=${conf}`;

  try {
    const data = await apiFetch(url);
    renderHistory(data.items, data.total);
  } catch (e) {
    document.getElementById('historyList').innerHTML =
      `<div class="empty-state"><span>Failed to load history: ${e.message}</span></div>`;
  }
}

function renderHistory(items, total) {
  const list = document.getElementById('historyList');
  if (!items.length) {
    list.innerHTML = `<div class="empty-state"><span class="empty-icon">📭</span><span>No captured messages yet</span></div>`;
  } else {
    list.innerHTML = items.map(m => {
      const date = new Date(m.created_at).toLocaleString();
      const kws  = (m.matched_keywords||[]).slice(0,4);
      const ents = (m.entities||[]).slice(0,3);
      return `
        <div class="history-item nlp">
          <div class="hi-meta">
            <span class="hi-user">${m.user}</span>
            <span class="hi-date">${date}</span>
            <span class="hi-conf">${Math.round(m.confidence*100)}%</span>
            <button class="hi-delete" onclick="deleteMessage(${m.id})" title="Delete">✕</button>
          </div>
          <div class="hi-text">${m.text}</div>
          <div class="hi-tags">
            ${kws.map(k=>`<span class="ci-kw">#${k}</span>`).join('')}
            ${ents.map(e=>`<span class="ci-entity">${e.name}</span>`).join('')}
            ${m.zero_shot_label ? `<span class="ci-topic">${m.zero_shot_label}</span>` : ''}
          </div>
        </div>`;
    }).join('');
  }

  const totalPages = Math.ceil(total / PAGE_SIZE);
  document.getElementById('pageInfo').textContent =
    `Page ${historyPage+1} of ${Math.max(totalPages,1)} (${total} total)`;
  document.getElementById('prevBtn').disabled = historyPage === 0;
  document.getElementById('nextBtn').disabled = (historyPage+1) * PAGE_SIZE >= total;
}

function changePage(dir) {
  historyPage = Math.max(0, historyPage + dir);
  loadHistory();
}

async function searchHistory() {
  const q = document.getElementById('searchInput').value.trim();
  if (!q) { loadHistory(); return; }
  try {
    const data = await apiFetch(`/history/search?q=${encodeURIComponent(q)}`);
    renderHistory(data.results, data.results.length);
  } catch (e) {
    document.getElementById('historyList').innerHTML =
      `<div class="empty-state"><span>Search failed: ${e.message}</span></div>`;
  }
}

async function deleteMessage(id) {
  try {
    await apiFetch(`/history/${id}`, { method: 'DELETE' });
    loadHistory();
  } catch (e) { alert(`Delete failed: ${e.message}`); }
}

async function clearAllHistory() {
  if (!confirm('Delete all captured messages from the database?')) return;
  try {
    const r = await apiFetch('/history', { method: 'DELETE' });
    alert(`Deleted ${r.deleted} messages.`);
    capturedMessages = [];
    renderCaptured();
    updateCounts();
    loadHistory();
  } catch (e) { alert(`Failed: ${e.message}`); }
}


// ═══════════════════════════════════════════════════════
//  DASHBOARD TAB — STEP 4
// ═══════════════════════════════════════════════════════
async function loadDashboard() {
  try {
    const [stats, timeline] = await Promise.all([
      apiFetch('/dashboard/stats'),
      apiFetch('/dashboard/timeline?days=7')
    ]);
    renderStats(stats);
    renderCharts(stats, timeline);
  } catch (e) {
    console.error('Dashboard load failed:', e);
  }
}

function renderStats(s) {
  const ov = s.overview;
  document.getElementById('s-total').textContent    = ov.total_messages;
  document.getElementById('s-captured').textContent = ov.total_captured;
  document.getElementById('s-rate').textContent     = `${ov.capture_rate_pct}%`;
  document.getElementById('s-conf').textContent     = `${Math.round(ov.avg_confidence*100)}%`;
  document.getElementById('s-24h').textContent      = ov.last_24h_captured;
}

function renderCharts(stats, timeline) {
  const ACCENT  = '#00d4aa';
  const PURPLE  = '#7c3aed';
  const CYAN    = '#0891b2';
  const MUTED   = '#64748b';
  const WARN    = '#f59e0b';
  const GRID    = '#1e2d42';
  const TEXT    = '#64748b';

  const baseOpts = {
    responsive: true,
    plugins: { legend: { display: false } },
    scales: {
      x: { grid: { color: GRID }, ticks: { color: TEXT, font: { family: 'JetBrains Mono', size: 10 } } },
      y: { grid: { color: GRID }, ticks: { color: TEXT, font: { family: 'JetBrains Mono', size: 10 } } }
    }
  };

  // ── Timeline chart ──────────────────────────────────
  const tl = timeline.timeline;
  if (chartTimeline) chartTimeline.destroy();
  chartTimeline = new Chart(document.getElementById('timelineChart'), {
    type: 'line',
    data: {
      labels: tl.map(d=>d.date),
      datasets: [
        {
          label: 'Total', data: tl.map(d=>d.total),
          borderColor: MUTED, backgroundColor: MUTED + '22',
          tension: 0.4, fill: true, pointRadius: 3,
        },
        {
          label: 'NLP Captured', data: tl.map(d=>d.captured),
          borderColor: ACCENT, backgroundColor: ACCENT + '22',
          tension: 0.4, fill: true, pointRadius: 3,
        }
      ]
    },
    options: {
      ...baseOpts,
      plugins: {
        legend: {
          display: true,
          labels: { color: TEXT, font: { family: 'JetBrains Mono', size: 11 }, boxWidth: 12 }
        }
      }
    }
  });

  // ── Keywords bar chart ──────────────────────────────
  const kws = stats.top_keywords.slice(0, 8);
  if (chartKeywords) chartKeywords.destroy();
  chartKeywords = new Chart(document.getElementById('keywordsChart'), {
    type: 'bar',
    data: {
      labels: kws.map(k=>k.keyword),
      datasets: [{ data: kws.map(k=>k.count), backgroundColor: ACCENT+'99', borderColor: ACCENT, borderWidth: 1 }]
    },
    options: { ...baseOpts, indexAxis: 'y' }
  });

  // ── Topic doughnut ──────────────────────────────────
  const topics = stats.topic_distribution;
  const COLORS = [ACCENT, PURPLE, CYAN, WARN, '#f472b6', '#fb923c'];
  if (chartTopics) chartTopics.destroy();
  chartTopics = new Chart(document.getElementById('topicsChart'), {
    type: 'doughnut',
    data: {
      labels: topics.map(t=>t.topic),
      datasets: [{ data: topics.map(t=>t.count), backgroundColor: COLORS, borderWidth: 0 }]
    },
    options: {
      responsive: true,
      plugins: {
        legend: { position: 'right', labels: { color: TEXT, font: { size:11, family:'JetBrains Mono' }, boxWidth:10 } }
      }
    }
  });

  // ── Labels bar chart ────────────────────────────────
  const labels = stats.top_labels;
  if (chartLabels) chartLabels.destroy();
  chartLabels = new Chart(document.getElementById('labelsChart'), {
    type: 'bar',
    data: {
      labels: labels.map(l=>l.label.length > 20 ? l.label.substring(0,20)+'…' : l.label),
      datasets: [{ data: labels.map(l=>l.count), backgroundColor: PURPLE+'99', borderColor: PURPLE, borderWidth: 1 }]
    },
    options: { ...baseOpts, indexAxis: 'y' }
  });

  // ── Users bar chart ─────────────────────────────────
  const users = stats.top_users;
  if (chartUsers) chartUsers.destroy();
  chartUsers = new Chart(document.getElementById('usersChart'), {
    type: 'bar',
    data: {
      labels: users.map(u=>u.user),
      datasets: [{ data: users.map(u=>u.count), backgroundColor: CYAN+'99', borderColor: CYAN, borderWidth: 1 }]
    },
    options: { ...baseOpts }
  });
}


// ═══════════════════════════════════════════════════════
//  EXPORT
// ═══════════════════════════════════════════════════════
function exportJSON() {
  const a = Object.assign(document.createElement('a'), {
    href: URL.createObjectURL(new Blob([JSON.stringify(capturedMessages, null, 2)], {type:'application/json'})),
    download: `nlp_captured_${Date.now()}.json`
  });
  a.click();
}
function exportCSV() {
  const rows = [['ID','User','Time','Text','Keywords','Confidence','ZeroShot','Timestamp']];
  capturedMessages.forEach(m => rows.push([
    m.id, m.user, m.time, `"${m.text}"`,
    m.keywords.join(';'), m.confidence,
    m.zero_shot?.top_label||'', m.timestamp
  ]));
  const a = Object.assign(document.createElement('a'), {
    href: URL.createObjectURL(new Blob([rows.map(r=>r.join(',')).join('\n')], {type:'text/csv'})),
    download: `nlp_captured_${Date.now()}.csv`
  });
  a.click();
}


// ═══════════════════════════════════════════════════════
//  DEMO MESSAGES
// ═══════════════════════════════════════════════════════
const DEMO = [
  {user:'bob',   text:"Working on text classification with transformers today."},
  {user:'carol', text:"Fine-tuning BERT or training from scratch?"},
  {user:'bob',   text:"Fine-tuning BERT for named entity recognition on medical data."},
  {user:'alice', text:"Did you run tokenization and lemmatization preprocessing?"},
  {user:'dave',  text:"I'll join standup in 5 mins."},
  {user:'carol', text:"We need stemming and lemmatization for the corpus."},
  {user:'alice', text:"spaCy's NLP pipeline handles POS tagging really well!"},
  {user:'dave',  text:"Lunch at 1pm?"},
  {user:'bob',   text:"The attention mechanism is the key idea behind transformers."},
  {user:'carol', text:"Sentiment analysis on user reviews is next sprint."},
  {user:'alice', text:"Also evaluating zero-shot classification with HuggingFace."},
  {user:'dave',  text:"Can someone review my PR?"},
];
let demoIdx = 0;
function demoTick() {
  if (demoIdx < DEMO.length) {
    const d = DEMO[demoIdx++];
    sendMessage(d.text, USERS.find(u=>u.id===d.user));
  }
  if (demoIdx < DEMO.length) setTimeout(demoTick, 1600 + Math.random() * 900);
}


// ═══════════════════════════════════════════════════════
//  INPUT HANDLERS
// ═══════════════════════════════════════════════════════
document.getElementById('sendBtn').addEventListener('click', () => {
  const inp = document.getElementById('chatInput');
  sendMessage(inp.value, activeUser);
  inp.value = ''; inp.style.height = 'auto';
});
document.getElementById('chatInput').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); document.getElementById('sendBtn').click(); }
});
document.getElementById('chatInput').addEventListener('input', function() {
  this.style.height = 'auto';
  this.style.height = Math.min(this.scrollHeight, 120) + 'px';
});
document.getElementById('searchInput').addEventListener('keydown', e => {
  if (e.key === 'Enter') searchHistory();
});


// ═══════════════════════════════════════════════════════
//  INIT
// ═══════════════════════════════════════════════════════
buildUserSelect();
checkAPIHealth();
setTimeout(demoTick, 900);
