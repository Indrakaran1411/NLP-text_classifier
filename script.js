// ─────────────────────────────────────────────────────────────
//  script.js  —  NLP Chat Filter  |  Final
// ─────────────────────────────────────────────────────────────

const API_BASE = "http://127.0.0.1:8000";

const USERS = [
  { id: 'alice', name: 'Alice', color: '#f472b6', bg: '#f472b615' },
  { id: 'bob',   name: 'Bob',   color: '#60a5fa', bg: '#60a5fa15' },
  { id: 'carol', name: 'Carol', color: '#fb923c', bg: '#fb923c15' },
  { id: 'dave',  name: 'Dave',  color: '#a78bfa', bg: '#a78bfa15' },
];

let activeUser       = USERS[0];
let capturedMessages = [];
let msgCounter       = 0;
let apiOnline        = false;
let historyPage      = 0;
const PAGE_SIZE      = 20;
const BAR_COLORS     = ['#00d4aa','#7c3aed','#f59e0b','#60a5fa','#f472b6','#fb923c','#a78bfa','#67e8f9'];


// ── Tab switching ─────────────────────────────────────────────
function switchTab(name) {
  document.querySelectorAll('.tab-btn').forEach(b =>
    b.classList.toggle('active', b.textContent.toLowerCase().includes(name))
  );
  document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
  document.getElementById('tab-' + name).classList.add('active');
  if (name === 'dashboard') loadDashboard();
  if (name === 'history')   { historyPage = 0; loadHistory(); }
}


// ── Fetch helpers ─────────────────────────────────────────────
async function apiFetch(path, opts = {}) {
  const r = await fetch(API_BASE + path, opts);
  if (!r.ok) throw new Error('HTTP ' + r.status + ' ' + path);
  return r.json();
}
async function apiPost(path, body) {
  return apiFetch(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}


// ── Health check ──────────────────────────────────────────────
// API returns: { status, spacy_ready, zero_shot_ready, db_total_captured }
async function checkAPIHealth() {
  const dot  = document.getElementById('apiDot');
  const text = document.getElementById('apiStatus');
  try {
    const d   = await apiFetch('/health');
    apiOnline = d.status === 'healthy';
    const spacy = d.spacy_ready     ? 'spaCy ✓' : 'spaCy ✗';
    const zs    = d.zero_shot_ready ? 'ZeroShot ✓' : 'ZeroShot ✗';
    const db    = 'DB: ' + (d.db_total_captured || 0) + ' saved';
    dot.style.background = 'var(--accent)';
    text.textContent     = 'Online — ' + spacy + ' · ' + zs + ' · ' + db;
    text.style.color     = 'var(--accent)';
  } catch (e) {
    apiOnline = false;
    dot.style.background = '#ef4444';
    text.textContent     = 'API Offline — run: python -m uvicorn main:app --reload';
    text.style.color     = '#ef4444';
  }
}


// ── Local keyword fallback (when API offline) ─────────────────
const LOCAL_KW = [
  'nlp','tokenization','stemming','lemmatization','sentiment','ner',
  'bert','gpt','transformer','embedding','corpus','spacy','nltk',
  'huggingface','attention','text classification','language model',
  'word2vec','fine-tuning','zero-shot','pos tagging','named entity',
];
function localMatch(text) {
  const lower   = text.toLowerCase();
  const matched = LOCAL_KW.filter(kw => lower.includes(kw));
  return {
    is_nlp_related:   matched.length > 0,
    matched_keywords: matched,
    confidence:       Math.min(matched.length * 0.33, 1.0),
    entities: [], matched_topics: [],
    score_breakdown: {}, zero_shot: {}, spacy_analysis: {},
    message: matched.length ? 'Local: ' + matched.join(', ') : 'No NLP content.',
    db_id: null,
  };
}


// ── User selector ─────────────────────────────────────────────
function buildUserSelect() {
  document.getElementById('userSelect').innerHTML = USERS.map(u =>
    '<button class="user-btn ' + (u.id === activeUser.id ? 'active' : '') + '" onclick="setUser(\'' + u.id + '\')">' +
    '<span class="u-dot" style="background:' + u.color + '"></span>' + u.name + '</button>'
  ).join('');
}
function setUser(id) { activeUser = USERS.find(u => u.id === id); buildUserSelect(); }


// ── Send message ──────────────────────────────────────────────
async function sendMessage(text, user) {
  if (!text.trim()) return;
  const id      = ++msgCounter;
  const now     = new Date();
  const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });

  const msgEl = createMsgEl(id, user, text, timeStr);
  const area  = document.getElementById('messagesArea');
  area.appendChild(msgEl);
  area.scrollTop = area.scrollHeight;

  let result;
  try {
    result = apiOnline
      ? await apiPost('/analyze', { text, user: user.name, room: 'general' })
      : localMatch(text);
  } catch (err) {
    console.error('Analyze failed:', err);
    result = localMatch(text);
  }

  updateMsgEl(msgEl, result);

  const viewer = document.getElementById('apiResponse');
  if (viewer) viewer.textContent = JSON.stringify(result, null, 2);

  if (result.is_nlp_related) {
    capturedMessages.push({
      id,
      user:       user.name,
      text,
      keywords:   result.matched_keywords  || [],
      entities:   result.entities          || [],
      topics:     result.matched_topics    || [],
      confidence: result.confidence        || 0,
      breakdown:  result.score_breakdown   || {},
      zero_shot:  result.zero_shot         || {},
      spacy:      result.spacy_analysis    || {},
      db_id:      result.db_id             || null,
      time:       timeStr,
      timestamp:  now.toISOString(),
    });
    renderCaptured();
    updateCounts();
    checkAPIHealth(); // refresh DB count in header
  }
}

function escapeHtml(t) {
  return t.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function createMsgEl(id, user, text, timeStr) {
  const el      = document.createElement('div');
  el.className  = 'message';
  el.dataset.id = id;
  el.innerHTML  =
    '<div class="avatar" style="background:' + user.bg + ';color:' + user.color + '">' + user.name[0] + '</div>' +
    '<div class="msg-body">' +
      '<div class="msg-meta">' +
        '<span class="msg-author" style="color:' + user.color + '">' + user.name + '</span>' +
        '<span class="msg-time">' + timeStr + '</span>' +
        '<span class="analyzing-badge">analyzing...</span>' +
      '</div>' +
      '<div class="msg-text">' + escapeHtml(text) + '</div>' +
      '<div class="captured-badge">✓ NLP Captured</div>' +
    '</div>';
  return el;
}

function updateMsgEl(el, result) {
  el.querySelector('.analyzing-badge')?.remove();
  if (!result.is_nlp_related) return;
  el.classList.add('captured');
  const meta = el.querySelector('.msg-meta');
  (result.matched_keywords || []).slice(0, 3).forEach(kw => {
    const t = document.createElement('span');
    t.className   = 'keyword-tag';
    t.textContent = kw;
    meta.appendChild(t);
  });
  const textEl = el.querySelector('.msg-text');
  let html = textEl.textContent;
  (result.matched_keywords || []).forEach(kw => {
    const safe = kw.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    html = html.replace(new RegExp('(' + safe + ')', 'gi'), '<span class="highlight">$1</span>');
  });
  textEl.innerHTML = html;
}


// ── Captured panel ────────────────────────────────────────────
function renderCaptured() {
  const list = document.getElementById('capturedList');
  if (!capturedMessages.length) {
    list.innerHTML = '<div class="empty-state"><div class="empty-icon">🔍</div><div>Waiting for NLP messages...</div></div>';
    return;
  }
  list.innerHTML = [...capturedMessages].reverse().map(m => {
    const pct = Math.round(m.confidence * 100);
    const bd  = m.breakdown || {};
    const zs  = m.zero_shot  || {};

    const breakdown = Object.keys(bd).length ? '<div class="score-breakdown">' +
      sbar('Keywords', bd.keyword_contribution   || 0, 0.25) +
      sbar('Entities', bd.entity_contribution    || 0, 0.20) +
      sbar('ZeroShot', bd.zero_shot_contribution || 0, 0.60) +
      (bd.verb_bonus ? sbar('Verbs', bd.verb_bonus, 0.10) : '') +
      '</div>' : '';

    const zsHtml = zs.top_label
      ? '<div class="zs-label"><span class="zs-tag">' + zs.top_label + '</span><span class="zs-score">' + Math.round((zs.top_score||0)*100) + '%</span></div>'
      : '';

    const chunks = ((m.spacy||{}).noun_chunks||[]).length
      ? '<div class="noun-chunks">' + m.spacy.noun_chunks.slice(0,4).map(c => '<span class="nc-chip">' + c + '</span>').join('') + '</div>'
      : '';

    const dbBadge = m.db_id
      ? '<span class="ci-db">DB #' + m.db_id + '</span>'
      : '';

    return '<div class="captured-item">' +
      '<div class="ci-meta">' +
        '<span class="ci-author">' + m.user + '</span>' +
        '<span class="ci-time">' + m.time + '</span>' +
        '<span class="ci-conf">' + pct + '%</span>' + dbBadge +
      '</div>' +
      '<div class="conf-bar-wrap"><div class="conf-bar" style="width:' + pct + '%"></div></div>' +
      '<div class="ci-text">' + m.text + '</div>' +
      zsHtml + breakdown + chunks +
      '<div class="ci-keywords">' +
        m.keywords.map(k => '<span class="ci-kw">#' + k + '</span>').join('') +
        m.entities.map(e => '<span class="ci-entity">' + e.name + '<em>' + e.type + '</em></span>').join('') +
        m.topics.map(t => '<span class="ci-topic">' + t + '</span>').join('') +
      '</div>' +
    '</div>';
  }).join('');
}

function sbar(label, val, max) {
  const pct = Math.round(Math.min((val/max)*100, 100));
  return '<div class="sb-row"><span class="sb-label">' + label + '</span><div class="sb-track"><div class="sb-fill" style="width:' + pct + '%"></div></div><span class="sb-val">' + val.toFixed(2) + '</span></div>';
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


// ════════════════════════════════════════════════════════════
//  DASHBOARD
//  API: { total_captured, avg_confidence, top_keywords,
//         top_topics, top_entities, top_users,
//         zero_shot_labels, daily_counts, confidence_distribution }
// ════════════════════════════════════════════════════════════
async function loadDashboard() {
  try {
    const s = await apiFetch('/stats');

    document.getElementById('kpi-total').textContent = s.total_captured || 0;
    document.getElementById('kpi-users').textContent = (s.top_users || []).length;
    document.getElementById('kpi-conf').textContent  =
      s.total_captured ? Math.round((s.avg_confidence||0)*100) + '%' : '—';

    const todayStr   = new Date().toISOString().slice(0,10);
    const todayEntry = (s.daily_counts || []).find(d => d.date === todayStr);
    document.getElementById('kpi-today').textContent = todayEntry ? todayEntry.captured : 0;

    // Timeline — daily_counts: [{ date, captured }]
    renderTimeline(s.daily_counts || []);

    // Bar charts
    renderBar('topKeywords', s.top_keywords  || [], 'keyword', 'count');
    renderBar('topicDist',   s.top_topics    || [], 'topic',   'count');
    renderBar('topUsers',    s.top_users     || [], 'user',    'count');
    renderBar('topEntities', s.top_entities  || [], 'entity',  'count');

    // Confidence distribution — confidence_distribution: [{ range, count }]
    renderBar('confBuckets',
      (s.confidence_distribution || []).map(d => ({ bucket: d.range, count: d.count })),
      'bucket', 'count'
    );

  } catch (e) {
    console.error('Dashboard failed:', e);
    document.getElementById('kpi-total').textContent = 'ERR';
  }
}

function renderTimeline(data) {
  const el = document.getElementById('timelineChart');
  if (!data.length) {
    el.innerHTML = '<span style="color:var(--muted);font-size:12px">No data yet — send some messages first!</span>';
    return;
  }
  const max = Math.max(...data.map(d => d.captured || 0), 1);
  el.innerHTML = data.map((d, i) => {
    const pct = Math.round(((d.captured||0) / max) * 100);
    const day = d.date.slice(5); // MM-DD
    return '<div class="tl-bar-wrap">' +
      '<div class="tl-count">' + (d.captured || '') + '</div>' +
      '<div class="tl-bar" style="height:' + Math.max(pct,4) + '%;background:' + BAR_COLORS[i%BAR_COLORS.length] + '"></div>' +
      '<div class="tl-label">' + day + '</div>' +
    '</div>';
  }).join('');
}

function renderBar(containerId, data, nameKey, countKey) {
  const el = document.getElementById(containerId);
  if (!el) return;
  if (!data.length) {
    el.innerHTML = '<span style="color:var(--muted);font-size:11px">No data yet</span>';
    return;
  }
  const max = Math.max(...data.map(d => d[countKey]||0), 1);
  el.innerHTML = data.slice(0,8).map((d,i) => {
    const pct = Math.round(((d[countKey]||0)/max)*100);
    return '<div class="bar-row">' +
      '<span class="bar-name" title="' + d[nameKey] + '">' + d[nameKey] + '</span>' +
      '<div class="bar-track"><div class="bar-fill" style="width:' + pct + '%;background:' + BAR_COLORS[i%BAR_COLORS.length] + '"></div></div>' +
      '<span class="bar-count">' + d[countKey] + '</span>' +
    '</div>';
  }).join('');
}


// ════════════════════════════════════════════════════════════
//  HISTORY
//  API GET /history: { total, skip, limit, items: [...] }
//  Each item: { id, user, text, matched_keywords, confidence,
//               zero_shot_label, zero_shot_score, created_at }
// ════════════════════════════════════════════════════════════
async function loadHistory() {
  const user    = document.getElementById('fUser').value.trim();
  const keyword = document.getElementById('fKeyword').value.trim();
  const topic   = document.getElementById('fTopic').value;

  const p = new URLSearchParams({ limit: PAGE_SIZE, skip: historyPage * PAGE_SIZE });
  if (user)  p.set('user', user);
  if (topic) p.set('topic', topic);

  try {
    const d    = await apiFetch('/history?' + p.toString());
    let   rows = d.items || [];

    // Client-side keyword filter
    if (keyword) {
      const kl = keyword.toLowerCase();
      rows = rows.filter(r =>
        (r.matched_keywords||[]).some(k => k.toLowerCase().includes(kl)) ||
        r.text.toLowerCase().includes(kl)
      );
    }

    renderHistoryTable(rows, d.total || 0);
    renderPagination(d.total || 0);
  } catch (e) {
    console.error('History failed:', e);
    document.getElementById('historyBody').innerHTML =
      '<tr><td colspan="8" style="color:var(--muted);padding:20px;text-align:center">Failed to load — ' + e.message + '</td></tr>';
    document.getElementById('historyMeta').textContent = 'Error loading history';
  }
}

function renderHistoryTable(rows, total) {
  document.getElementById('historyMeta').textContent =
    total + ' captured message' + (total !== 1 ? 's' : '') + ' in database';

  const tbody = document.getElementById('historyBody');
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="8" style="color:var(--muted);padding:20px;text-align:center">No messages found</td></tr>';
    return;
  }

  tbody.innerHTML = rows.map(r => {
    const kws  = (r.matched_keywords||[]).slice(0,4).map(k => '<span class="ht-kw">' + k + '</span>').join('');
    const conf = Math.round((r.confidence||0)*100) + '%';
    const zs   = r.zero_shot_label
      ? r.zero_shot_label + ' (' + Math.round((r.zero_shot_score||0)*100) + '%)'
      : '—';
    const t = r.created_at ? new Date(r.created_at).toLocaleString() : '—';
    return '<tr>' +
      '<td style="color:var(--muted)">'  + r.id   + '</td>' +
      '<td class="ht-user">'             + r.user  + '</td>' +
      '<td class="ht-text">'             + escapeHtml(r.text) + '</td>' +
      '<td><div class="ht-kws">'         + kws    + '</div></td>' +
      '<td class="ht-conf">'             + conf   + '</td>' +
      '<td class="ht-zs">'               + zs     + '</td>' +
      '<td class="ht-time">'             + t      + '</td>' +
      '<td><button class="ht-del" onclick="deleteMsg(' + r.id + ')">✕</button></td>' +
    '</tr>';
  }).join('');
}

function renderPagination(total) {
  const pages = Math.ceil(total / PAGE_SIZE);
  const pg    = document.getElementById('pagination');
  if (pages <= 1) { pg.innerHTML = ''; return; }
  let html = '';
  if (historyPage > 0)
    html += '<button class="page-btn" onclick="goPage(' + (historyPage-1) + ')">← Prev</button>';
  for (let i = 0; i < Math.min(pages, 7); i++)
    html += '<button class="page-btn ' + (i===historyPage?'active':'') + '" onclick="goPage(' + i + ')">' + (i+1) + '</button>';
  if (historyPage < pages-1)
    html += '<button class="page-btn" onclick="goPage(' + (historyPage+1) + ')">Next →</button>';
  html += '<span class="page-info">Page ' + (historyPage+1) + ' of ' + pages + '</span>';
  pg.innerHTML = html;
}

function goPage(n) { historyPage = n; loadHistory(); }

async function deleteMsg(id) {
  if (!confirm('Delete message #' + id + '?')) return;
  try {
    await apiFetch('/history/' + id, { method: 'DELETE' });
    loadHistory();
    checkAPIHealth();
  } catch (e) { alert('Delete failed: ' + e.message); }
}

async function clearAllHistory() {
  if (!confirm('Delete ALL captured messages from the database?')) return;
  try {
    const r = await apiFetch('/history', { method: 'DELETE' });
    alert('Deleted ' + (r.deleted||0) + ' messages.');
    capturedMessages = [];
    renderCaptured();
    updateCounts();
    loadHistory();
    checkAPIHealth();
  } catch (e) { alert('Failed: ' + e.message); }
}


// ── Export ────────────────────────────────────────────────────
function exportJSON() {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(
    [JSON.stringify(capturedMessages, null, 2)],
    { type: 'application/json' }
  ));
  a.download = 'nlp_captured_' + Date.now() + '.json';
  a.click();
}
function exportCSV() {
  const rows = [['ID','User','Time','Text','Keywords','Confidence','ZeroShot','DB_ID']];
  capturedMessages.forEach(m => rows.push([
    m.id, m.user, m.time,
    '"' + m.text + '"',
    m.keywords.join(';'),
    m.confidence,
    (m.zero_shot||{}).top_label || '',
    m.db_id || ''
  ]));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob(
    [rows.map(r => r.join(',')).join('\n')],
    { type: 'text/csv' }
  ));
  a.download = 'nlp_captured_' + Date.now() + '.csv';
  a.click();
}


// ── Input handlers ────────────────────────────────────────────
document.getElementById('sendBtn').addEventListener('click', () => {
  const inp = document.getElementById('chatInput');
  sendMessage(inp.value, activeUser);
  inp.value = '';
  inp.style.height = 'auto';
});
document.getElementById('chatInput').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    document.getElementById('sendBtn').click();
  }
});
document.getElementById('chatInput').addEventListener('input', function() {
  this.style.height = 'auto';
  this.style.height = Math.min(this.scrollHeight, 120) + 'px';
});


// ── Demo messages ─────────────────────────────────────────────
const DEMO = [
  { user: 'bob',   text: "Working on text classification with transformers today." },
  { user: 'carol', text: "Nice! Fine-tuning BERT or training from scratch?" },
  { user: 'bob',   text: "Fine-tuning BERT for named entity recognition on medical records." },
  { user: 'alice', text: "Did you do tokenization and lemmatization preprocessing first?" },
  { user: 'dave',  text: "I'll join the standup in 5 minutes." },
  { user: 'carol', text: "We should also do stemming for the corpus before training." },
  { user: 'alice', text: "spaCy's pipeline handles POS tagging and NER really well." },
  { user: 'dave',  text: "Lunch at 1pm today?" },
  { user: 'bob',   text: "The attention mechanism is the key insight behind transformers." },
  { user: 'carol', text: "Sentiment analysis on user reviews is next sprint goal." },
  { user: 'alice', text: "HuggingFace has great zero-shot models for text classification." },
  { user: 'dave',  text: "Can you review my pull request?" },
];
let demoIdx = 0;
function demoTick() {
  if (demoIdx < DEMO.length) {
    const dm = DEMO[demoIdx++];
    sendMessage(dm.text, USERS.find(u => u.id === dm.user));
  }
  if (demoIdx < DEMO.length) setTimeout(demoTick, 1800 + Math.random() * 800);
}


// ── Init ──────────────────────────────────────────────────────
buildUserSelect();
checkAPIHealth();
setTimeout(demoTick, 1200);
setInterval(checkAPIHealth, 30000);