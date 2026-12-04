/* GridironML — data-driven renderers for the four screens.
 * Prefer the live FastAPI endpoints; fall back to exported JSON under data/
 * so the same files still work on GitHub Pages or python -m http.server.
 */

const API_PREDICTIONS_URL = 'api/predictions';
const API_METRICS_URL = 'api/metrics';
const API_RESULTS_URL = 'api/results';
const API_STATUS_URL = 'api/status';
const API_LIVE_SCORES_URL = 'api/live-scores';
const DATA_URL = 'data/predictions.json';
const METRICS_URL = 'data/model-metrics.json';
const RESULTS_URL = 'data/pick-results.json';
const LIVE_SCORES_URL = 'data/live-scores.json';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const TEAM_COLORS = {
  ARI: '#97233F', ATL: '#A71930', BAL: '#241773', BUF: '#00338D',
  CAR: '#0085CA', CHI: '#0B162A', CIN: '#FB4F14', CLE: '#311D00',
  DAL: '#041E42', DEN: '#FB4F14', DET: '#0076B6', GB: '#203731',
  HOU: '#03202F', IND: '#002C5F', JAX: '#006778', KC: '#E31837',
  LA: '#003594', LAC: '#0080C6', LV: '#000000', MIA: '#008E97',
  MIN: '#4F2683', NE: '#002244', NO: '#D3BC8D', NYG: '#0B2265',
  NYJ: '#125740', PHI: '#004C54', PIT: '#FFB612', SF: '#AA0000',
  SEA: '#002244', TB: '#D50A0A', TEN: '#0C2340', WAS: '#5A1414',
};
const DARK_TEXT_TEAMS = new Set(['PIT', 'NO', 'CAR', 'CIN', 'DEN', 'LAC', 'MIA']);

const TIER = {
  high: { label: 'High Conf', cls: 'bg-primary-fixed text-on-primary-fixed', icon: 'check_circle', bar: 'bg-primary', dot: 'bg-primary' },
  moderate: { label: 'Moderate', cls: 'bg-secondary-fixed text-on-secondary-fixed', icon: 'bolt', bar: 'bg-secondary', dot: 'bg-secondary' },
  low: { label: 'Low Conf', cls: 'bg-tertiary-fixed text-on-tertiary-fixed', icon: 'balance', bar: 'bg-tertiary', dot: 'bg-tertiary' },
};

const pickSide = (g) => (g.home.abbr === g.predicted_winner ? 'home' : 'away');
const pickTeam = (g) => g[pickSide(g)];
const shortName = (name) => name.split(' ').pop();
const pct = (p) => `${Math.round(p * 100)}%`;
const signed = (n, digits = 1) => (n === null || n === undefined || Number.isNaN(Number(n)) ? '—' : `${n > 0 ? '+' : ''}${Number(n).toFixed(digits)}`);
const num = (v, digits = 1) => (v === null || v === undefined || Number.isNaN(Number(v)) ? '—' : Number(v).toFixed(digits));
const winCount = (record) => parseInt(record, 10) || 0;

function playerFeatureLabel(feature) {
  const name = String(feature || '')
    .replace(/^(home|away)_player_/, '')
    .replace(/^diff_player_/, '');
  const labels = {
    qb_rating: 'QB rating',
    qb_ypa: 'QB yards/attempt',
    rb_ypc: 'Lead RB yards/carry',
    wr_ypr: 'Lead receiver yards/reception',
    top3_rec_yards: 'Top-3 receiving yards',
  };
  const base = labels[name] || name.replace(/_/g, ' ');
  if (String(feature || '').startsWith('diff_player_')) return `${base} (home − away)`;
  if (String(feature || '').startsWith('home_player_')) return `${base} (home)`;
  if (String(feature || '').startsWith('away_player_')) return `${base} (away)`;
  return base;
}

function weeklyFeatureLabel(feature) {
  const name = String(feature || '')
    .replace(/^(home|away)_weekly_/, '')
    .replace(/^diff_weekly_/, '');
  const labels = {
    qb_ypa: 'Weekly QB yards/attempt',
    qb_epa_att: 'Weekly QB EPA/attempt',
    rb_ypc: 'Weekly lead RB yards/carry',
    wr_ypr: 'Weekly lead receiver yards/reception',
    top3_rec_yards: 'Weekly top-3 receiving yards',
  };
  const base = labels[name] || name.replace(/_/g, ' ');
  if (String(feature || '').startsWith('diff_weekly_')) return `${base} (home − away)`;
  if (String(feature || '').startsWith('home_weekly_')) return `${base} (home)`;
  if (String(feature || '').startsWith('away_weekly_')) return `${base} (away)`;
  return base;
}

function kickoff(g) {
  const [h, m] = g.gametime.split(':').map(Number);
  const ap = h >= 12 ? 'PM' : 'AM';
  const hh = h % 12 || 12;
  const wd = { Thursday: 'Thu', Sunday: 'Sun', Monday: 'Mon' }[g.weekday] || g.weekday.slice(0, 3);
  return `${wd} ${hh}:${String(m).padStart(2, '0')} ${ap} ET`;
}

function logo(abbr, size = 'w-8 h-8', textSize = 'text-headline-sm') {
  const bg = TEAM_COLORS[abbr] || '#283044';
  const fg = DARK_TEXT_TEAMS.has(abbr) ? 'text-[#0a0e12]' : 'text-white';
  return `<div class="${size} rounded-lg ${fg} ${textSize} flex items-center justify-center font-bold shadow-sm flex-shrink-0" style="background-color:${bg}">${abbr}</div>`;
}

function tierBadge(tier, extra = '') {
  const t = TIER[tier] || TIER.low;
  return `<span class="font-label-sm text-label-sm ${t.cls} ${extra} font-bold px-space-xs py-0.5 rounded-full flex items-center gap-1"><span class="material-symbols-outlined text-[12px]">${t.icon}</span>${t.label}</span>`;
}

function probabilityBar(g, thick = false) {
  const hw = Math.round(g.home.win_prob * 100);
  const aw = 100 - hw;
  const bar = (TIER[g.confidence] || TIER.low).bar;
  const h = thick ? 'h-3' : 'h-2';
  return `<div class="flex flex-col gap-1">
    <div class="flex justify-between font-label-sm text-label-sm">
      <span class="font-bold ${g.home.win_prob >= g.away.win_prob ? 'text-primary' : 'text-on-surface-variant'}">${g.home.abbr} ${hw}%</span>
      <span class="font-semibold ${g.away.win_prob > g.home.win_prob ? 'text-primary' : 'text-on-surface-variant'}">${g.away.abbr} ${aw}%</span>
    </div>
    <div class="w-full ${h} rounded-full bg-surface-container overflow-hidden flex">
      <div class="h-full ${bar} rounded-l-full" style="width:${hw}%"></div>
      <div class="h-full bg-surface-variant rounded-r-full" style="width:${aw}%"></div>
    </div>
  </div>`;
}

function teamRow(team, side, isPick) {
  const color = isPick ? 'text-primary' : 'text-on-surface-variant';
  return `<div class="flex items-center justify-between">
    <div class="flex items-center gap-space-xs">
      ${logo(team.abbr)}
      <div>
        <div class="flex items-center gap-1">
          <span class="font-label-lg text-label-lg font-bold text-on-surface">${shortName(team.name)}</span>
          ${isPick ? '<span class="material-symbols-outlined text-primary text-[16px]" title="Model pick">verified</span>' : ''}
        </div>
        <span class="font-body-sm text-body-sm text-outline">${team.record} • ${side}</span>
      </div>
    </div>
    <span class="font-data-display-mobile text-data-display-mobile font-bold ${color}">${pct(team.win_prob)}</span>
  </div>`;
}

function isPrimetime(g) {
  const [h] = g.gametime.split(':').map(Number);
  return h >= 20 || g.weekday === 'Thursday';
}

function isUpset(g) {
  const loser = g[pickSide(g) === 'home' ? 'away' : 'home'];
  return winCount(pickTeam(g).record) < winCount(loser.record);
}

function isTossUp(g) {
  return g.edge_pp < 10;
}

function setText(selector, value) {
  const el = $(selector);
  if (el && value !== undefined && value !== null) el.textContent = value;
}

function setUrlParam(key, value) {
  try {
    const url = new URL(location.href);
    if (value === null || value === undefined || value === '') url.searchParams.delete(key);
    else url.searchParams.set(key, value);
    history.replaceState(null, '', url);
  } catch (err) {
    console.warn('Could not update the address bar:', err);
  }
}

/* ---------------- Weekly board ---------------- */

function renderBoard(data, metrics) {
  const games = data.games;
  const high = games.filter((g) => g.confidence === 'high').length;
  const avgEdge = games.reduce((s, g) => s + g.edge_pp, 0) / games.length;

  setText('#stat-games', games.length);
  setText('#stat-locks', high);
  setText('#stat-edge', `+${avgEdge.toFixed(1)} pp`);
  setText('#model-name', 'Logistic Reg.');
  setText('#model-sub', `${data.model.seasons.length} seasons • ${data.model.features} features`);
  setText('#count-all', `All Games (${games.length})`);
  setText('#count-high', `High Confidence (${high})`);
  setText('#count-primetime', `Primetime (${games.filter(isPrimetime).length})`);
  setText('#count-upset', `Upset Alerts (${games.filter(isUpset).length})`);
  setText('#count-toss-up', `Toss-ups (${games.filter(isTossUp).length})`);
  setText('#schedule-title', `${kickoff(games.find((g) => g.weekday === 'Sunday') || games[0]).split(' ')[0]} & Monday Schedule`);
  setText('#schedule-subtitle', `Model win probabilities from ${data.model.training_games.toLocaleString()} games; no betting line available for ${data.season}.`);

  renderFeatured(games.reduce((best, g) => (g.edge_pp > best.edge_pp ? g : best), games[0]));
  const grid = $('#matchup-grid');
  if (grid) grid.innerHTML = games.map(boardCard).join('');

  const filters = {
    all: () => true,
    high: (g) => g.confidence === 'high',
    primetime: isPrimetime,
    upset: isUpset,
    'toss-up': isTossUp,
  };
  const requestedFilter = new URLSearchParams(location.search).get('filter');
  const initialFilter = filters[requestedFilter] ? requestedFilter : 'all';

  const applyFilter = (name, updateUrl = true) => {
    const key = filters[name] ? name : 'all';
    const fn = filters[key];
    let visible = 0;
    $$('#matchup-grid article').forEach((card) => {
      const game = games.find((g) => g.game_id === card.dataset.gameId);
      const show = game ? fn(game) : true;
      card.classList.toggle('hidden', !show);
      if (show) visible += 1;
    });
    $$('#filter-container .filter-btn').forEach((btn) => {
      btn.setAttribute('aria-pressed', String(btn.dataset.filter === key));
    });
    const empty = $('#filter-empty');
    if (empty) empty.classList.toggle('hidden', visible > 0);
    if (updateUrl) setUrlParam('filter', key === 'all' ? null : key);
  };

  $$('#filter-container .filter-btn').forEach((btn) => {
    btn.addEventListener('click', () => applyFilter(btn.dataset.filter));
  });
  $('#filter-reset')?.addEventListener('click', () => applyFilter('all'));
  applyFilter(initialFilter, false);
}

function boardCard(g) {
  const t = TIER[g.confidence] || TIER.low;
  const pick = pickTeam(g);
  return `<article data-game-id="${g.game_id}" class="bg-surface-container-lowest rounded-xl p-space-md flex flex-col justify-between gap-space-md">
    <div class="flex items-center justify-between gap-1">
      <span class="font-label-sm text-label-sm font-semibold text-outline truncate" title="${esc(kickoff(g))} · ${esc(g.stadium)}">${kickoff(g)} • ${g.stadium}</span>
      ${tierBadge(g.confidence)}
    </div>
    <div class="flex flex-col gap-2">
      ${teamRow(g.away, 'Away', g.away.abbr === g.predicted_winner)}
      ${teamRow(g.home, 'Home', g.home.abbr === g.predicted_winner)}
    </div>
    ${probabilityBar(g)}
    <div class="pt-space-xs flex items-center justify-between bg-surface-container-low p-space-xs rounded-lg">
      <div class="flex items-center gap-space-xs min-w-0">
        <span class="font-label-sm text-label-sm bg-surface-container-lowest px-1.5 py-0.5 rounded font-bold ${t.dot.replace('bg-', 'text-')} truncate">Model edge: ${pick.abbr} +${g.edge_pp} pp</span>
        <span class="font-body-sm text-body-sm text-outline hidden sm:inline">No market line</span>
      </div>
      <a href="game-insights.html?game=${encodeURIComponent(g.game_id)}" aria-label="Inspect ${g.away.abbr} at ${g.home.abbr}" class="inline-flex min-h-[32px] items-center px-1 text-primary hover:text-primary-container font-label-md text-label-md font-bold gap-0.5 flex-shrink-0">Inspect <span aria-hidden="true" class="material-symbols-outlined text-[16px]">chevron_right</span></a>
    </div>
  </article>`;
}

function renderFeatured(g) {
  const host = $('#featured-game');
  if (!host || !g) return;
  const awayPick = g.away.abbr === g.predicted_winner;
  const hf = g.home.features, af = g.away.features;
  const rows = [
    ['speed', 'Rolling OFF EPA', signed(hf.off_epa - af.off_epa)],
    ['shield', 'EPA allowed diff', signed(hf.def_epa - af.def_epa)],
    ['pace', 'Pace diff', signed(hf.pace - af.pace)],
    ['event', 'Rest-day diff', signed(hf.rest_days - af.rest_days, 0)],
  ];
  const hw = Math.round(g.home.win_prob * 100);
  host.innerHTML = `<section class="bg-surface-container-lowest rounded-xl p-space-lg" aria-labelledby="featured-title">
    <div class="flex flex-col lg:flex-row items-stretch lg:items-center justify-between gap-space-lg">
      <div class="flex flex-col gap-space-md flex-1 min-w-0">
        <div class="flex items-center gap-space-sm flex-wrap">
          <span class="font-label-sm text-label-sm bg-primary text-on-primary px-space-sm py-1 rounded-full font-bold flex items-center gap-1" id="featured-title"><span aria-hidden="true" class="material-symbols-outlined text-[14px]">trending_up</span> Top model edge</span>
          <span class="font-label-md text-label-md text-on-surface-variant">${kickoff(g)} • ${g.stadium}</span>
          ${tierBadge(g.confidence)}
        </div>
        <div class="flex flex-col sm:flex-row sm:items-center gap-space-md">
          <div class="flex items-center gap-space-sm flex-1 min-w-0">
            ${logo(g.away.abbr, 'w-14 h-14', 'text-headline-md')}
            <div class="min-w-0">
              <div class="flex items-center gap-1"><span class="font-headline-md text-headline-md text-on-surface font-bold truncate">${shortName(g.away.name)}</span>${awayPick ? '<span class="material-symbols-outlined text-primary text-[18px]" title="Model pick">verified</span>' : ''}</div>
              <span class="font-label-sm text-label-sm text-outline font-semibold">${g.away.record} • Road</span>
            </div>
          </div>
          <div class="flex sm:flex-col items-center justify-center gap-1 px-space-sm">
            <span class="font-label-sm text-label-sm font-semibold text-outline">at</span>
            <span class="font-label-sm text-label-sm text-on-surface-variant">${kickoff(g).split(' ').slice(1, 3).join(' ')}</span>
          </div>
          <div class="flex items-center gap-space-sm flex-1 min-w-0 sm:justify-end sm:text-right">
            <div class="min-w-0">
              <div class="flex items-center sm:justify-end gap-1"><span class="font-headline-md text-headline-md text-on-surface font-bold truncate">${shortName(g.home.name)}</span>${awayPick ? '' : '<span class="material-symbols-outlined text-primary text-[18px]" title="Model pick">verified</span>'}</div>
              <span class="font-label-sm text-label-sm text-outline font-semibold">${g.home.record} • Home</span>
            </div>
            ${logo(g.home.abbr, 'w-14 h-14', 'text-headline-md')}
          </div>
        </div>
        <div class="flex flex-col gap-1.5">
          <div class="flex items-center justify-between font-label-md text-label-md">
            <span class="font-bold text-primary">${g.away.abbr} ${pct(g.away.win_prob)}</span>
            <span class="font-semibold text-secondary">${g.home.abbr} ${pct(g.home.win_prob)}</span>
          </div>
          <div class="w-full h-3 rounded-full bg-surface-container overflow-hidden flex p-0.5">
            <div class="h-full bg-primary rounded-l-full" style="width:${100 - hw}%"></div>
            <div class="h-full bg-secondary rounded-r-full" style="width:${hw}%"></div>
          </div>
        </div>
      </div>
      <div class="flex flex-col justify-between gap-space-md lg:w-80 bg-surface-container-low p-space-md rounded-xl">
        <div class="flex items-center justify-between">
          <span class="font-label-sm text-label-sm text-outline font-bold">Model inputs</span>
          <span class="font-label-sm text-label-sm px-space-xs py-0.5 rounded bg-primary-fixed text-on-primary-fixed font-bold">${g.edge_pp.toFixed(1)} pp edge</span>
        </div>
        <div class="flex flex-col gap-1">
          ${rows.map(([icon, label, value]) => `<div class="flex items-center justify-between text-on-surface bg-surface-container-lowest px-space-sm py-1 rounded font-body-sm text-body-sm"><span class="flex items-center gap-1 text-on-surface-variant"><span aria-hidden="true" class="material-symbols-outlined text-[15px] text-primary">${icon}</span>${label}</span><span class="font-semibold text-primary">${value}</span></div>`).join('')}
        </div>
        <div class="bg-primary text-on-primary px-space-sm py-2 rounded-lg flex items-center justify-between gap-space-sm">
          <div class="flex flex-col min-w-0"><span class="font-label-sm text-label-sm opacity-80">Model pick</span><span class="font-label-lg text-label-lg font-bold">${g.predicted_winner} to win (${pct(pickTeam(g).win_prob)})</span></div>
          <a href="game-insights.html?game=${encodeURIComponent(g.game_id)}" aria-label="View full breakdown for ${g.away.abbr} at ${g.home.abbr}" class="w-9 h-9 rounded-lg bg-primary-container hover:bg-surface-tint flex items-center justify-center text-on-primary transition-colors flex-shrink-0"><span aria-hidden="true" class="material-symbols-outlined text-[18px]">arrow_forward</span></a>
        </div>
      </div>
    </div>
  </section>`;
}

/* ---------------- Pick simulator ---------------- */

const simState = { data: null, picks: {} };
const SIM_STORAGE_PREFIX = 'gridironml.slate';

function simStorageKey() {
  const data = simState.data;
  return data ? `${SIM_STORAGE_PREFIX}.${data.season}.${data.week}` : null;
}

function readSavedSlate() {
  const key = simStorageKey();
  if (!key) return null;
  try {
    const raw = localStorage.getItem(key);
    if (!raw) return null;
    const saved = JSON.parse(raw);
    return saved && saved.picks ? saved : null;
  } catch (err) {
    console.warn('Saved slate could not be read:', err);
    return null;
  }
}

function setSaveStatus(message) {
  const status = $('#save-status');
  if (status) status.textContent = message;
}

function renderSimulator(data) {
  simState.data = data;
  data.games.forEach((g) => { simState.picks[g.game_id] = g.predicted_winner; });

  const saved = readSavedSlate();
  if (saved) {
    Object.entries(saved.picks).forEach(([gameId, team]) => {
      const game = data.games.find((g) => g.game_id === gameId);
      if (game && (game.away.abbr === team || game.home.abbr === team)) simState.picks[gameId] = team;
    });
    const when = new Date(saved.savedAt);
    setSaveStatus(Number.isNaN(when.getTime())
      ? 'Loaded your saved slate from this device.'
      : `Loaded your saved slate from ${when.toLocaleString()}.`);
  }

  setText('#sim-title', `My Week ${data.week} Slate Simulator`);
  const grid = $('#sim-grid');
  if (grid) grid.innerHTML = data.games.map(simCard).join('');
  recalcSim();
}

function simCard(g) {
  const option = (team) => `<button type="button" role="radio" aria-checked="false" tabindex="-1" data-team="${team.abbr}" aria-label="Pick ${team.abbr}, ${shortName(team.name)} (${pct(team.win_prob)})" class="team-option flex-1 min-w-0 flex items-center gap-space-xs p-space-xs rounded-lg border border-transparent text-left">
      ${logo(team.abbr)}
      <div class="flex-1 min-w-0">
        <div class="font-label-lg text-label-lg font-bold text-on-surface truncate">${shortName(team.name)}</div>
        <div class="font-body-sm text-body-sm text-outline">${team.record} • ${pct(team.win_prob)}</div>
      </div>
      <span aria-hidden="true" class="material-symbols-outlined pick-radio text-[18px] text-outline">radio_button_unchecked</span>
    </button>`;
  return `<div class="game-card bg-surface-container-lowest rounded-xl p-space-md" data-game-id="${g.game_id}" data-ml-pick="${g.predicted_winner}">
    <div class="flex items-center justify-between gap-1 mb-space-sm">
      <span class="font-label-sm text-label-sm font-semibold text-outline truncate" title="${esc(kickoff(g))} • ${esc(g.stadium)}">${kickoff(g)} • ${g.stadium}</span>
      ${tierBadge(g.confidence)}
    </div>
    <div class="flex flex-col sm:flex-row items-stretch sm:items-center gap-space-xs" role="radiogroup" aria-label="Pick a winner: ${g.away.abbr} at ${g.home.abbr}">${option(g.away)}${option(g.home)}</div>
    <div class="mt-space-sm flex items-center justify-between font-label-sm text-label-sm text-on-surface-variant">
      <span>Model pick: <span class="font-bold text-primary">${g.predicted_winner}</span></span>
      <span>Edge ${g.edge_pp.toFixed(1)} pp</span>
    </div>
  </div>`;
}

function recalcSim() {
  const games = simState.data?.games || [];
  if (!games.length) return;
  const picks = simState.picks;
  const made = games.filter((g) => picks[g.game_id]).length;
  const agree = games.filter((g) => picks[g.game_id] === g.predicted_winner).length;
  setText('#stat-picks-count', `${made} / ${games.length}`);
  setText('#stat-agreement-pct', `${Math.round((agree / games.length) * 100)}%`);
  setText('#stat-proj-score', String(games.length - agree));

  $$('.game-card').forEach((card) => {
    const g = games.find((x) => x.game_id === card.dataset.gameId);
    if (!g) return;
    const chosen = picks[g.game_id];
    $$('.team-option', card).forEach((btn) => {
      const selected = btn.dataset.team === chosen;
      btn.setAttribute('aria-checked', String(selected));
      btn.tabIndex = selected ? 0 : -1;
      const radio = $('.pick-radio', btn);
      if (radio) {
        radio.textContent = selected ? 'radio_button_checked' : 'radio_button_unchecked';
        radio.classList.toggle('text-primary', selected);
        radio.classList.toggle('text-outline', !selected);
      }
    });
  });
}

function csvCell(value) {
  const text = String(value ?? '');
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

function exportSlateCsv() {
  const data = simState.data;
  if (!data) return;
  const header = ['game_id', 'week', 'away', 'home', 'your_pick', 'model_pick', 'your_pick_win_probability', 'model_edge_pp'];
  const rows = data.games.map((g) => {
    const team = g.away.abbr === simState.picks[g.game_id] ? g.away : g.home;
    return [
      g.game_id,
      data.week,
      g.away.abbr,
      g.home.abbr,
      simState.picks[g.game_id] || '',
      g.predicted_winner,
      Number(team.win_prob).toFixed(3),
      Number(g.edge_pp).toFixed(1),
    ];
  });
  const csv = [header, ...rows].map((row) => row.map(csvCell).join(',')).join('\r\n');
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `gridironml-week-${data.week}-slate.csv`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
  setSaveStatus(`Exported ${data.games.length} picks as a CSV file.`);
}

function initSimulatorInteractions() {
  $('#sim-grid')?.addEventListener('click', (e) => {
    const btn = e.target.closest('.team-option');
    if (!btn) return;
    const card = btn.closest('.game-card');
    if (card) simState.picks[card.dataset.gameId] = btn.dataset.team;
    recalcSim();
  });
  $('#sim-grid')?.addEventListener('keydown', (e) => {
    if (!['ArrowRight', 'ArrowLeft', 'ArrowDown', 'ArrowUp'].includes(e.key)) return;
    const btn = e.target.closest('.team-option');
    if (!btn) return;
    const group = btn.closest('[role="radiogroup"]');
    const options = group ? $$('.team-option', group) : [];
    if (options.length < 2) return;
    e.preventDefault();
    const step = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : -1;
    const next = options[(options.indexOf(btn) + step + options.length) % options.length];
    const card = next.closest('.game-card');
    if (card) simState.picks[card.dataset.gameId] = next.dataset.team;
    recalcSim();
    next.focus();
  });
  $('#auto-sync-btn')?.addEventListener('click', () => {
    (simState.data?.games || []).forEach((g) => { simState.picks[g.game_id] = g.predicted_winner; });
    recalcSim();
  });
  $('#save-slate-btn')?.addEventListener('click', () => {
    const data = simState.data;
    const key = simStorageKey();
    if (!data || !key) return;
    const savedAt = new Date().toISOString();
    try {
      localStorage.setItem(key, JSON.stringify({ season: data.season, week: data.week, savedAt, picks: simState.picks }));
      setSaveStatus(`Slate saved on this device at ${new Date(savedAt).toLocaleTimeString()}.`);
    } catch (err) {
      console.warn('Slate could not be saved:', err);
      setSaveStatus('This browser could not save the slate. Export it as a CSV instead.');
    }
  });
  $('#export-btn')?.addEventListener('click', exportSlateCsv);
}

/* ---------------- Model metrics ---------------- */

function renderMetrics(metrics, data, results) {
  const wf = metrics.walk_forward;
  const last = metrics.recent_average;
  setText('#kpi-accuracy', pct(last.accuracy));
  setText('#kpi-auc', last.roc_auc.toFixed(3));
  setText('#kpi-brier', last.brier.toFixed(3));
  setText('#kpi-logloss', metrics.in_sample.log_loss.toFixed(3));
  setText('#acc-badge', `${pct(last.accuracy)} Acc`);
  setText('#week-badge', `Week ${data.week}`);
  setText('#metrics-note', `Nested walk-forward validation on ${wf.reduce((s, r) => s + r.games, 0)} held-out games (${wf[0].season}-${wf[wf.length - 1].season}).`);
  const tuning = metrics.tuned ? 'C tuned by inner walk-forward' : 'fixed L2 strength';
  setText('#meta-summary', `${metrics.training_games.toLocaleString()} games • ${metrics.seasons[0]}-${metrics.seasons[metrics.seasons.length - 1]} • ${metrics.features} features • ${metrics.num_teams} team codes • ${tuning} (C ${metrics.C}) • temperature ${Number(metrics.temperature).toFixed(2)}`);

  const bars = $('#season-bars');
  if (bars) bars.innerHTML = wf.map((r) => `<div class="flex items-center gap-space-sm">
      <span class="font-label-md text-label-md text-on-surface-variant w-10">${r.season}</span>
      <div class="flex-1 h-2 rounded-full bg-surface-container overflow-hidden"><div class="h-full bg-primary rounded-full" style="width:${r.accuracy * 100}%"></div></div>
      <span class="font-label-md text-label-md font-bold text-on-surface w-10 text-right">${pct(r.accuracy)}</span>
      <span class="font-label-sm text-label-sm text-outline w-12 text-right">AUC ${r.roc_auc.toFixed(2)}</span>
    </div>`).join('');

  renderCalibration(metrics.calibration);
  renderTuning(metrics);
  renderPlayerStats(metrics);
  renderWeeklyStats(metrics);

  const base = $('#baseline-bars');
  if (base) {
    const rows = [
      ['Model (last 3 seasons)', last.accuracy, 'bg-primary'],
      ['Always home', metrics.baselines.always_home, 'bg-secondary'],
      ['Closing market favorite', metrics.baselines.market_favorite, 'bg-tertiary'],
    ];
    base.innerHTML = rows.map(([label, value, color]) => `<div class="flex flex-wrap sm:flex-nowrap items-center gap-x-space-sm gap-y-1">
        <span class="font-label-md text-label-md text-on-surface-variant w-full sm:w-48 sm:flex-shrink-0">${label}</span>
        <div class="flex-1 min-w-[6rem] h-2 rounded-full bg-surface-container overflow-hidden"><div class="h-full ${color} rounded-full" style="width:${value * 100}%"></div></div>
        <span class="font-label-md text-label-md font-bold text-on-surface w-10 text-right tabular-nums">${pct(value)}</span>
      </div>`).join('');
  }

  renderPickTracker(results);
}

function renderPickTracker(results) {
  const cards = $('#pick-tracker');
  if (!cards) return;
  const note = $('#pick-tracker-note');
  const detail = $('#pick-tracker-detail');
  const summary = results?.summary;

  if (!summary || !summary.graded) {
    if (note) note.textContent = 'No published picks have been graded yet.';
    cards.innerHTML = '<p class="col-span-full font-body-sm text-body-sm text-outline">No picks have been graded yet. Check back after this week\'s games finish.</p>';
    if (detail) detail.textContent = '';
    return;
  }

  if (note) {
    note.textContent = `Published picks from ${results.season} Week ${results.week}, graded against final nflverse scores. ${summary.pending} game${summary.pending === 1 ? '' : 's'} still pending.`;
  }
  const entries = [
    ['Graded', summary.graded],
    ['Correct', summary.correct],
    ['Hit rate', pct(summary.accuracy ?? 0)],
    ['Pending', summary.pending],
  ];
  cards.innerHTML = entries.map(([label, value]) => `<div class="bg-surface-container-low rounded-lg p-space-sm">
      <span class="font-label-sm text-label-sm text-outline block">${label}</span>
      <span class="font-data-display text-data-display font-bold text-on-surface">${value}</span>
    </div>`).join('');

  if (detail) {
    const recent = results.games.slice(-4).reverse().map((g) => {
      const mark = g.correct ? 'W' : 'L';
      return `${mark} ${g.matchup} ${g.predicted_winner} ${g.away_score}-${g.home_score}`;
    });
    detail.textContent = recent.join('  •  ');
  }
}

function renderLiveScores(feed) {
  const grid = $('#live-scores-grid');
  if (!grid) return;
  const note = $('#live-scores-note');
  const stamp = $('#live-scores-updated');

  if (!feed?.games?.length) {
    if (note) note.textContent = 'Live scores are not available yet.';
    if (stamp) stamp.textContent = '—';
    grid.innerHTML = '<p class="font-body-sm text-body-sm text-outline">The server will poll ESPN for live scores.</p>';
    return;
  }

  const liveCount = feed.games.filter((g) => g.state === 'in').length;
  const finalCount = feed.games.filter((g) => g.state === 'post').length;
  if (note) {
    note.textContent = liveCount
      ? `${liveCount} game${liveCount === 1 ? '' : 's'} in progress • ${finalCount} final • ${feed.source}`
      : `No games in progress right now • ${finalCount} final • ${feed.source}`;
  }
  if (stamp && feed.generated_at) {
    stamp.textContent = `Updated ${new Date(feed.generated_at).toLocaleTimeString()}`;
  }

  grid.innerHTML = feed.games.map((g) => {
    const pre = g.state === 'pre';
    const inProgress = g.state === 'in';
    const homeWon = g.state === 'post' && g.winner_abbr === g.home.abbr;
    const awayWon = g.state === 'post' && g.winner_abbr === g.away.abbr;
    const accent = inProgress ? 'ring-2 ring-primary live-now' : (g.state === 'post' ? 'live-final' : '');
    const awayScore = pre ? '—' : (g.away.score ?? '—');
    const homeScore = pre ? '—' : (g.home.score ?? '—');
    return `<div class="live-score-card bg-surface-container-low rounded-lg p-space-sm ${accent}">
      <div class="flex items-center justify-between gap-1">
        <span class="font-label-sm text-label-sm text-outline">${g.status}</span>
        <span class="font-label-sm text-label-sm text-outline">Wk ${g.game_id.split('_')[1] || '—'}</span>
      </div>
      <div class="flex items-center justify-between font-label-md text-label-md mt-1">
        <span class="${awayWon ? 'font-bold text-on-surface' : 'text-on-surface-variant'}">${g.away.abbr}</span>
        <span class="font-data-display text-data-display font-bold text-on-surface">${awayScore}</span>
      </div>
      <div class="flex items-center justify-between font-label-md text-label-md">
        <span class="${homeWon ? 'font-bold text-on-surface' : 'text-on-surface-variant'}">${g.home.abbr}</span>
        <span class="font-data-display text-data-display font-bold text-on-surface">${homeScore}</span>
      </div>
    </div>`;
  }).join('');
}

function renderTuning(metrics) {
  const note = $('#tuning-note');
  if (note) {
    const cGrid = (metrics.c_grid || []).join(', ');
    const tGrid = (metrics.temperature_grid || []).join(', ');
    note.textContent = `L2 strength was chosen by an inner walk-forward search over C = [${cGrid}]; probabilities were then softened with a temperature fitted only on earlier out-of-fold games (T grid = [${tGrid}]).`;
  }
  const cards = $('#tuning-cards');
  if (!cards) return;
  const oofGames = (metrics.walk_forward || []).reduce((sum, row) => sum + row.games, 0);
  const entries = [
    ['Selected C', Number(metrics.C).toFixed(2)],
    ['Temperature', Number(metrics.temperature).toFixed(2)],
    ['Tuned', metrics.tuned ? 'Yes · nested' : 'No · fixed'],
    ['OOF games', oofGames.toLocaleString()],
  ];
  cards.innerHTML = entries.map(([label, value]) => `<div class="bg-surface-container-low rounded-lg p-space-sm">
      <span class="font-label-sm text-label-sm text-outline block">${label}</span>
      <span class="font-data-display text-data-display font-bold text-on-surface">${value}</span>
    </div>`).join('');
}

function renderWeeklyStats(metrics) {
  setText(
    '#weekly-source-note',
    metrics.weekly_player_source
      ? `${metrics.weekly_player_source} • ${metrics.weekly_window || '—'}-game rolling window • current game excluded`
      : 'Current-season weekly player form was not available in this model artifact.'
  );
  const coverage = $('#weekly-coverage');
  if (coverage) {
    const cards = [
      ['Rolling window', `${metrics.weekly_window || '—'} games`],
      ['Model inputs', metrics.weekly_player_feature_count != null ? metrics.weekly_player_feature_count : '—'],
      ['Available inputs', metrics.weekly_player_available_count != null ? metrics.weekly_player_available_count : '—'],
      ['Timing', 'Prior games only'],
    ];
    coverage.innerHTML = cards.map(([label, value]) => `<div class="bg-surface-container-low rounded-lg p-space-sm">
        <span class="font-label-sm text-label-sm text-outline block">${label}</span>
        <span class="font-data-display text-data-display font-bold text-on-surface">${value}</span>
      </div>`).join('');
  }

  const impact = $('#weekly-impact');
  if (!impact) return;
  const items = metrics.weekly_feature_importance || [];
  if (!items.length) {
    impact.innerHTML = '<p class="font-body-sm text-body-sm text-outline">No weekly-form coefficients were exported.</p>';
    return;
  }
  const max = Math.max(...items.map((item) => Math.abs(item.magnitude || 0))) || 1;
  impact.innerHTML = items.map((item) => {
    const positive = item.coefficient >= 0;
    const width = Math.max(4, (Math.abs(item.magnitude || 0) / max) * 100);
    return `<div class="flex flex-wrap sm:flex-nowrap items-center gap-x-space-sm gap-y-1">
        <span class="font-label-sm text-label-sm text-on-surface-variant w-full sm:w-56 sm:flex-shrink-0 truncate" title="${esc(weeklyFeatureLabel(item.feature))}">${weeklyFeatureLabel(item.feature)}</span>
        <span class="flex-1 min-w-[6rem] h-2 rounded-full bg-surface-container overflow-hidden">
          <span class="block h-full ${positive ? 'bg-primary' : 'bg-secondary'} rounded-full" style="width:${width}%"></span>
        </span>
        <span class="font-label-sm text-label-sm font-bold ${positive ? 'text-primary' : 'text-secondary'} w-14 text-right tabular-nums">${signed(item.coefficient, 3)}</span>
      </div>`;
  }).join('');
}

function renderCalibration(cal) {
  const chart = $('#calibration-chart');
  if (chart) {
    const W = 560, H = 300, pad = 34;
    const x = (p) => pad + p * (W - pad * 2);
    const y = (p) => H - pad - p * (H - pad * 2);
    const pts = cal.map((b) => ({ x: b.mean_pred, y: b.actual, n: b.count })).filter((p) => p.n > 0);
    const path = pts.map((p, i) => `${i ? 'L' : 'M'}${x(p.x).toFixed(1)},${y(p.y).toFixed(1)}`).join(' ');
    chart.innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="w-full h-auto" role="img" aria-label="Reliability curve">
      <line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="#bccac0" stroke-dasharray="5 5" />
      <line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(0)}" stroke="#bccac0" />
      <line x1="${x(0)}" y1="${y(0)}" x2="${x(0)}" y2="${y(1)}" stroke="#bccac0" />
      <path d="${path}" fill="none" stroke="#006948" stroke-width="2.5" />
      ${pts.map((p) => `<circle cx="${x(p.x).toFixed(1)}" cy="${y(p.y).toFixed(1)}" r="${Math.min(7, 3 + Math.sqrt(p.n) / 2).toFixed(1)}" fill="#fd761a" stroke="#ffffff" stroke-width="1.5"><title>${p.n} games · predicted ${pct(p.x)} · actual ${pct(p.y)}</title></circle>`).join('')}
      <text x="${W / 2}" y="${H - 6}" text-anchor="middle" font-size="12" fill="#5f6b63">Predicted win probability</text>
      <text x="12" y="${H / 2}" transform="rotate(-90 12 ${H / 2})" text-anchor="middle" font-size="12" fill="#5f6b63">Actual win rate</text>
      <text x="${x(1) - 4}" y="${y(0) + 16}" text-anchor="end" font-size="12" fill="#5f6b63">100%</text>
      <text x="${x(0) + 4}" y="${y(1) + 12}" font-size="12" fill="#5f6b63">100%</text>
    </svg>`;
  }
  const table = $('#calibration-table');
  if (table) table.innerHTML = `<table class="w-full text-left font-body-sm text-body-sm">
      <thead><tr class="text-outline font-label-sm text-label-sm"><th class="py-1">Bucket</th><th>Pred</th><th>Actual</th><th>Games</th></tr></thead>
      <tbody>${cal.map((b) => `<tr class="border-t border-surface-container"><td class="py-1 font-semibold">${b.bin}</td><td>${pct(b.mean_pred)}</td><td class="${b.actual >= b.mean_pred ? 'text-primary' : 'text-secondary'} font-semibold">${pct(b.actual)}</td><td>${b.count}</td></tr>`).join('')}</tbody>
    </table>`;
}

function renderPlayerStats(metrics) {
  const src = metrics.player_stats || {};
  const seasons = src.seasons || [];
  setText(
    '#player-source-note',
    src.dataset
      ? `${src.dataset} • ${src.file} • ${seasons.join('–')} • prior-season leaders only`
      : 'Prior-season player data was not available in this model artifact.'
  );

  const coverage = $('#player-coverage');
  if (coverage) {
    const cards = [
      ['Source seasons', seasons.length ? `${seasons[0]}–${seasons[seasons.length - 1]}` : '—'],
      ['Team-seasons', src.team_seasons != null ? src.team_seasons.toLocaleString() : '—'],
      ['Teams', src.teams != null ? src.teams : '—'],
      ['Model inputs', metrics.player_feature_count != null ? metrics.player_feature_count : '—'],
    ];
    coverage.innerHTML = cards.map(([label, value]) => `<div class="bg-surface-container-low rounded-lg p-space-sm">
        <span class="font-label-sm text-label-sm text-outline block">${label}</span>
        <span class="font-data-display text-data-display font-bold text-on-surface">${value}</span>
      </div>`).join('');
  }

  const impact = $('#player-impact');
  if (!impact) return;
  const items = metrics.player_feature_importance || [];
  if (!items.length) {
    impact.innerHTML = '<p class="font-body-sm text-body-sm text-outline">No player-feature coefficients were exported.</p>';
    return;
  }
  const max = Math.max(...items.map((item) => Math.abs(item.magnitude || 0))) || 1;
  impact.innerHTML = items.map((item) => {
    const positive = item.coefficient >= 0;
    const width = Math.max(4, (Math.abs(item.magnitude || 0) / max) * 100);
    return `<div class="flex flex-wrap sm:flex-nowrap items-center gap-x-space-sm gap-y-1">
        <span class="font-label-sm text-label-sm text-on-surface-variant w-full sm:w-52 sm:flex-shrink-0 truncate" title="${esc(playerFeatureLabel(item.feature))}">${playerFeatureLabel(item.feature)}</span>
        <span class="flex-1 min-w-[6rem] h-2 rounded-full bg-surface-container overflow-hidden">
          <span class="block h-full ${positive ? 'bg-primary' : 'bg-secondary'} rounded-full" style="width:${width}%"></span>
        </span>
        <span class="font-label-sm text-label-sm font-bold ${positive ? 'text-primary' : 'text-secondary'} w-14 text-right tabular-nums">${signed(item.coefficient, 3)}</span>
      </div>`;
  }).join('');
}

/* ---------------- Game insights ---------------- */

const insightState = { data: null, index: 0 };

function renderInsights(data) {
  insightState.data = data;
  const requested = new URLSearchParams(location.search).get('game');
  const found = data.games.findIndex((g) => g.game_id === requested);
  insightState.index = found >= 0 ? found : 0;

  const chips = $('#game-chips');
  if (chips) chips.innerHTML = data.games.map((g, i) => `<button type="button" aria-pressed="false" data-index="${i}" class="game-chip font-label-sm text-label-sm px-2 py-1 rounded-full border border-surface-container text-on-surface-variant hover:bg-surface-container transition-colors">${g.away.abbr} @ ${g.home.abbr}</button>`).join('');

  const slider = $('#game-slider');
  if (slider) {
    slider.max = String(data.games.length - 1);
    slider.value = String(insightState.index);
  }

  const slate = $('#slate-bars');
  if (slate) slate.innerHTML = data.games.map((g, i) => `<button type="button" aria-pressed="false" data-index="${i}" class="slate-bar w-full min-h-[32px] flex items-center gap-space-xs py-1.5 px-1 text-left">
      <span class="font-label-sm text-label-sm text-on-surface-variant w-20 flex-shrink-0 truncate">${g.away.abbr}@${g.home.abbr}</span>
      <span class="flex-1 h-2 rounded-full bg-surface-container overflow-hidden"><span class="block h-full ${(TIER[g.confidence] || TIER.low).bar} rounded-full" style="width:${g.edge_pp * 2}%"></span></span>
      <span class="font-label-sm text-label-sm font-bold text-on-surface w-8 text-right tabular-nums">${Math.round(pickTeam(g).win_prob * 100)}%</span>
    </button>`).join('');

  renderSelectedGame();

  chips?.addEventListener('click', (e) => {
    const btn = e.target.closest('.game-chip');
    if (btn) selectGame(Number(btn.dataset.index));
  });
  slate?.addEventListener('click', (e) => {
    const btn = e.target.closest('.slate-bar');
    if (btn) selectGame(Number(btn.dataset.index));
  });
  slider?.addEventListener('input', (e) => selectGame(Number(e.target.value)));
}

function selectGame(index) {
  const games = insightState.data?.games || [];
  if (!games.length) return;
  const next = Math.min(Math.max(Number(index) || 0, 0), games.length - 1);
  insightState.index = next;
  const slider = $('#game-slider');
  if (slider) slider.value = String(next);
  renderSelectedGame();
  setUrlParam('game', games[next].game_id);
}

const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (char) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
}[char]));

function playerCard(g, side) {
  const team = g[side];
  const players = team.players || {};
  const features = team.features || {};
  const season = players.prior_season || '—';
  const person = (label, name, metrics) => `<div class="bg-surface-container-lowest rounded-lg p-space-sm min-w-0">
      <span class="font-label-sm text-label-sm text-outline block">${label}</span>
      <div class="font-label-md text-label-md font-bold text-on-surface truncate" title="${esc(name || '')}">${esc(name || '—')}</div>
      <div class="font-body-sm text-body-sm text-on-surface-variant">${metrics}</div>
    </div>`;
  return `<div class="bg-surface-container-low rounded-xl p-space-md">
    <div class="flex items-center gap-space-xs">
      ${logo(team.abbr, 'w-8 h-8', 'text-label-md')}
      <div>
        <div class="font-label-lg text-label-lg font-bold text-on-surface">${team.abbr} — ${season} leaders</div>
        <div class="font-body-sm text-body-sm text-outline">Real prior-season inputs used by the model</div>
      </div>
    </div>
    <div class="grid grid-cols-1 sm:grid-cols-3 gap-space-xs mt-space-sm">
      ${person('Quarterback', players.qb, `${num(features.qb_rating)} rating · ${num(features.qb_ypa)} YPA`)}
      ${person('Lead rusher', players.rb, `${num(features.rb_ypc)} YPC`)}
      ${person('Lead receiver', players.wr, `${num(features.wr_ypr)} YPR`)}
    </div>
    <div class="mt-space-xs bg-surface-container-lowest rounded-lg px-space-sm py-1.5 flex items-center justify-between font-body-sm text-body-sm">
      <span class="text-on-surface-variant">Top-3 receiving yards (team)</span>
      <span class="font-bold text-primary">${num(features.top3_rec_yards, 0)}</span>
    </div>
  </div>`;
}

function weeklyPlayerCard(g, side) {
  const team = g[side];
  const weekly = team.players?.weekly || {};
  const features = team.features || {};
  const person = (label, name, metrics) => `<div class="bg-surface-container-lowest rounded-lg p-space-sm min-w-0">
      <span class="font-label-sm text-label-sm text-outline block">${label}</span>
      <div class="font-label-md text-label-md font-bold text-on-surface truncate" title="${esc(name || '')}">${esc(name || '—')}</div>
      <div class="font-body-sm text-body-sm text-on-surface-variant">${metrics}</div>
    </div>`;
  return `<div class="bg-surface-container-low rounded-xl p-space-md">
    <div class="flex items-center gap-space-xs">
      ${logo(team.abbr, 'w-8 h-8', 'text-label-md')}
      <div>
        <div class="font-label-lg text-label-lg font-bold text-on-surface">${team.abbr} — entering week ${weekly.week || '—'}</div>
        <div class="font-body-sm text-body-sm text-outline">Rolling production from prior ${insightState.data?.model?.weekly_player_window || '—'} games</div>
      </div>
    </div>
    <div class="grid grid-cols-1 sm:grid-cols-3 gap-space-xs mt-space-sm">
      ${person('Quarterback', weekly.qb, `${num(features.weekly_qb_ypa, 2)} YPA · ${num(features.weekly_qb_epa_att, 3)} EPA/att`)}
      ${person('Lead rusher', weekly.rb, `${num(features.weekly_rb_ypc, 2)} YPC`)}
      ${person('Lead receiver', weekly.wr, `${num(features.weekly_wr_ypr, 2)} YPR`)}
    </div>
    <div class="mt-space-xs bg-surface-container-lowest rounded-lg px-space-sm py-1.5 flex items-center justify-between font-body-sm text-body-sm">
      <span class="text-on-surface-variant">Top-3 receiving yards (rolling)</span>
      <span class="font-bold text-primary">${num(features.weekly_top3_rec_yards, 0)}</span>
    </div>
    <p class="font-label-sm text-label-sm text-outline mt-space-xs">QB EPA/attempt is shown for context; only the other four rates are model inputs.</p>
  </div>`;
}

function renderSelectedGame() {
  const g = insightState.data?.games[insightState.index];
  if (!g) return;
  const awayPick = g.away.abbr === g.predicted_winner;
  const pick = pickTeam(g);
  const hf = g.home.features, af = g.away.features;

  setText('#slider-label', `Game ${insightState.index + 1} of ${insightState.data.games.length}: ${g.away.abbr} @ ${g.home.abbr} — ${pick.abbr} ${pct(pick.win_prob)}`);
  const slider = $('#game-slider');
  if (slider) slider.setAttribute('aria-valuetext', `${g.away.abbr} at ${g.home.abbr}: ${pick.abbr} ${pct(pick.win_prob)}`);
  setText('#insight-summary', `${kickoff(g)} • ${g.stadium} • ${g.home.record} home / ${g.away.record} away`);

  const header = $('#insight-header');
  if (header) header.innerHTML = `<div class="flex flex-col sm:flex-row items-center justify-around gap-space-md">
      <div class="flex items-center gap-space-sm">
        ${logo(g.away.abbr, 'w-14 h-14', 'text-headline-md')}
        <div><div class="font-headline-sm text-headline-sm font-bold text-on-surface">${g.away.name}</div><div class="font-label-sm text-label-sm text-outline">${g.away.record} • Away • ${pct(g.away.win_prob)}</div></div>
      </div>
      <div class="flex flex-col items-center gap-1">
        <span class="font-label-sm text-label-sm text-outline font-bold">Model pick</span>
        <span class="font-headline-xl text-headline-xl font-extrabold text-primary">${pick.abbr}</span>
        ${tierBadge(g.confidence)}
      </div>
      <div class="flex items-center gap-space-sm">
        <div class="text-right"><div class="font-headline-sm text-headline-sm font-bold text-on-surface">${g.home.name}</div><div class="font-label-sm text-label-sm text-outline">${g.home.record} • Home • ${pct(g.home.win_prob)}</div></div>
        ${logo(g.home.abbr, 'w-14 h-14', 'text-headline-md')}
      </div>
    </div>`;

  const prob = $('#insight-prob');
  if (prob) prob.innerHTML = probabilityBar(g, true);

  const features = $('#insight-features');
  if (features) {
    const rows = [
      ['Rolling OFF EPA', hf.off_epa, af.off_epa, 2, 'Higher is better'],
      ['EPA allowed (DEF)', hf.def_epa, af.def_epa, 2, 'Lower is better'],
      ['OFF EPA / play', hf.off_epa_per_play, af.off_epa_per_play, 3, 'Per-play efficiency'],
      ['DEF EPA / play allowed', hf.def_epa_per_play, af.def_epa_per_play, 3, 'Lower is better'],
      ['Success rate', hf.success_rate, af.success_rate, 3, 'Successful play share'],
      ['Adj OFF EPA', hf.adj_off_epa, af.adj_off_epa, 3, 'Own OFF + opp DEF'],
      ['Adj DEF EPA allowed', hf.adj_def_epa, af.adj_def_epa, 3, 'Lower is better'],
      ['Pace (plays/game)', hf.pace, af.pace, 1, 'Offensive tempo'],
      ['Rest days', hf.rest_days, af.rest_days, 0, 'Days since last game'],
      ['Bye proxy', hf.bye ? 1 : 0, af.bye ? 1 : 0, 0, 'Rest ≥ 12 days'],
    ];
    features.innerHTML = rows.map(([label, h, a, digits, hint]) => {
      const valid = Number.isFinite(Number(h)) && Number.isFinite(Number(a));
      const diff = valid ? Number(h) - Number(a) : NaN;
      const better = label.includes('allowed') ? diff < 0 : diff > 0;
      const color = !valid || diff === 0 ? 'text-outline' : better ? 'text-primary' : 'text-secondary';
      const fmt = (v) => (v === null || v === undefined || Number.isNaN(Number(v)) ? '—' : digits === 0 ? String(v) : Number(v).toFixed(digits));
      return `<div class="bg-surface-container-lowest rounded-lg p-space-sm">
        <div class="flex items-center justify-between font-label-md text-label-md">
          <span class="font-bold text-on-surface">${label}</span>
          <span class="${color} font-bold">${signed(diff, digits)}</span>
        </div>
        <div class="flex items-center justify-between font-body-sm text-body-sm text-outline mt-1">
          <span>${g.home.abbr} ${fmt(h)}</span><span>${hint}</span><span>${fmt(a)} ${g.away.abbr}</span>
        </div>
      </div>`;
    }).join('');
  }

  const model = insightState.data?.model || {};
  const playerSeasons = model.player_seasons || [];
  setText(
    '#player-source-note',
    model.player_source
      ? `${model.player_source} • ${playerSeasons.join('–')} season leaders • ${model.player_features || 0} player inputs in the model`
      : 'Prior-season player data was not available in this prediction export.'
  );
  const players = $('#insight-players');
  if (players) players.innerHTML = playerCard(g, 'away') + playerCard(g, 'home');

  const weeklyModel = insightState.data?.model || {};
  setText(
    '#weekly-player-source-note',
    weeklyModel.weekly_player_source
      ? `${weeklyModel.weekly_player_source} • ${weeklyModel.weekly_player_window || '—'}-game rolling window • ${weeklyModel.weekly_player_features || 0} model inputs • current game excluded`
      : 'Current-season weekly player data was not available in this prediction export.'
  );
  const weeklyPlayers = $('#insight-weekly-players');
  if (weeklyPlayers) weeklyPlayers.innerHTML = weeklyPlayerCard(g, 'away') + weeklyPlayerCard(g, 'home');

  $$('.game-chip').forEach((btn) => {
    btn.setAttribute('aria-pressed', String(Number(btn.dataset.index) === insightState.index));
  });
  $$('.slate-bar').forEach((btn) => {
    btn.setAttribute('aria-pressed', String(Number(btn.dataset.index) === insightState.index));
  });
}

/* ---------------- Bootstrap ---------------- */

async function fetchJson(urls) {
  const list = Array.isArray(urls) ? urls : [urls];
  let lastError = null;
  for (const url of list) {
    try {
      const res = await fetch(url, { cache: 'no-store' });
      if (!res.ok) {
        lastError = new Error(`${url} returned ${res.status}`);
        continue;
      }
      return await res.json();
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError || new Error('No data source available');
}

let liveReloadTimer = null;

function scheduleLiveReload(status) {
  if (liveReloadTimer || !status || status.mode !== 'live') return;
  const seconds = Math.max(60, Number(status.results_interval_seconds) || 300);
  liveReloadTimer = window.setTimeout(() => window.location.reload(), seconds * 1000);
}

let liveScoresTimer = null;

async function refreshLiveScores() {
  try {
    const feed = await fetchJson([API_LIVE_SCORES_URL, LIVE_SCORES_URL]);
    renderLiveScores(feed);
  } catch (err) {
    console.warn('Live score refresh failed:', err);
  }
}

function scheduleLiveScoresRefresh(status) {
  if (liveScoresTimer || !status || status.mode !== 'live') return;
  const seconds = Math.max(15, Number(status.live_scores_interval_seconds) || 30);
  liveScoresTimer = window.setInterval(refreshLiveScores, seconds * 1000);
}

function commonBindings(data, metrics, status) {
  setText('#week-badge', `Week ${data.week}`);
  setText('#hero-week', `Week ${data.week} · Model dashboard`);
  setText('#acc-badge', `${pct(metrics.recent_average.accuracy)} Acc`);
  const updated = data.generated_at
    ? ` • updated ${new Date(data.generated_at).toLocaleString()}`
    : '';
  const live = status?.mode === 'live' ? ' • live' : '';
  setText('#footer-sync', `${data.season} Week ${data.week}${updated}${live} • ${data.games.length} games`);
  setText('#game-week-label', `Week ${data.week} slate`);
  scheduleLiveReload(status);
  scheduleLiveScoresRefresh(status);
}

async function boot() {
  const page = document.body.dataset.page;
  try {
    const [data, metrics, results, status, liveScores] = await Promise.all([
      fetchJson([API_PREDICTIONS_URL, DATA_URL]),
      fetchJson([API_METRICS_URL, METRICS_URL]),
      fetchJson([API_RESULTS_URL, RESULTS_URL]).catch(() => null),
      fetchJson([API_STATUS_URL]).catch(() => null),
      fetchJson([API_LIVE_SCORES_URL, LIVE_SCORES_URL]).catch(() => null),
    ]);
    commonBindings(data, metrics, status);
    renderLiveScores(liveScores);
    if (page === 'board') renderBoard(data, metrics);
    if (page === 'simulator') { renderSimulator(data); initSimulatorInteractions(); }
    if (page === 'metrics') renderMetrics(metrics, data, results);
    if (page === 'insights') renderInsights(data);
  } catch (err) {
    console.error('GridironML data load failed:', err);
    const targets = $$('[data-page-content]');
    targets.forEach((el) => {
      el.innerHTML = `<div class="flex flex-col items-center gap-space-sm rounded-xl border border-surface-container bg-surface-container-lowest p-space-lg text-center">
        <span aria-hidden="true" class="material-symbols-outlined text-outline text-[32px]">cloud_off</span>
        <p class="font-headline-sm text-headline-sm font-bold text-on-surface">We couldn't load the latest predictions</p>
        <p class="font-body-md text-body-md text-on-surface-variant max-w-[48ch]">Check your connection and try again. The model needs its prediction and metrics data to render this page.</p>
        <button type="button" data-retry class="min-h-[40px] rounded-lg bg-primary px-space-md py-1.5 font-label-md text-label-md font-bold text-on-primary transition-colors hover:bg-primary-container">Try again</button>
      </div>`;
    });
    $$('[data-retry]').forEach((btn) => btn.addEventListener('click', () => window.location.reload()));
  }
}

document.addEventListener('DOMContentLoaded', boot);
