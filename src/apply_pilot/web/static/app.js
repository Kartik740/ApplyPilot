/* ApplyPilot Local Web UI — Zero-Build Vanilla JS Client */
(function () {
  "use strict";

  const VIEW_META = {
    live: { title: "Live Run", breadcrumb: "Execution console" },
    applications: { title: "Applications", breadcrumb: "Tracked history & telemetry" },
    queue: { title: "Batch Queue", breadcrumb: "Sequential URL queue" },
    qa: { title: "Q&A Memory", breadcrumb: "Reusable learned answers" },
    system: { title: "Profile & System", breadcrumb: "Routing, keys, sessions & profile" },
  };

  const state = {
    activeView: "live",
    theme: document.documentElement.getAttribute("data-theme") || "dark",
    sidebarCollapsed: false,
    run: {
      state: "idle",
      busy: false,
      active_url: "",
      active_provider: "",
      active_model: "",
      active_resume_label: "",
      started_at: null,
      step_count: 0,
      rotations: 0,
      retry_count: 0,
      vision_fallback: false,
      pending_prompt: null,
      pending_qa_learn: null,
      pending_review: null,
      last_event_id: 0,
      events: [],
    },
    overview: null,
    stats: null,
    applications: [],
    appsStatusFilter: "",
    appsSearch: "",
    queue: [],
    qaEntries: [],
    qaScopeFilter: "all",
    qaSearch: "",
    drawerAppId: null,
    drawerAppDetail: null,
    drawerTab: "overview",
    qaEditing: false,
    autoScroll: true,
    logFilter: "",
    elapsedTimer: null,
    sse: null,
    qaLearnChoices: {},
    paletteOpen: false,
    paletteItems: [],
    paletteIndex: 0,
    lastPromptShownKey: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(value) {
    if (value === null || value === undefined) return "";
    return String(value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function safeUrl(raw) {
    try {
      const u = new URL(String(raw || ""));
      if (u.protocol === "http:" || u.protocol === "https:") return u.href;
    } catch (_) {}
    return "#";
  }

  function shortTime(iso) {
    if (!iso) return "--:--:--";
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return String(iso).slice(11, 19) || "--:--:--";
    return d.toLocaleTimeString([], { hour12: false, hour: "2-digit", minute: "2-digit", second: "2-digit" });
  }

  function shortDate(iso) {
    if (!iso) return "-";
    const s = String(iso);
    return s.length >= 10 ? s.slice(0, 10) : s;
  }

  function formatCost(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "n/a";
    return "$" + Number(val).toFixed(4);
  }

  function formatNumber(val) {
    if (val === null || val === undefined) return "-";
    return Number(val).toLocaleString();
  }

  function toast(message, kind = "ok") {
    const stack = $("toast-stack");
    const el = document.createElement("div");
    el.className = "toast " + (kind === "error" ? "error" : "ok");
    el.textContent = message;
    stack.appendChild(el);
    window.setTimeout(() => {
      el.remove();
    }, kind === "error" ? 4200 : 2400);
  }

  async function api(path, options = {}) {
    const opts = {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    };
    const res = await fetch(path, opts);
    const contentType = res.headers.get("content-type") || "";
    const data = contentType.includes("application/json") ? await res.json() : await res.text();
    if (!res.ok) {
      const msg = (data && typeof data === "object" && data.detail) ? data.detail : `HTTP ${res.status}`;
      const err = new Error(String(msg));
      err.status = res.status;
      throw err;
    }
    return data;
  }

  function statusBadge(status, labelOverride = null) {
    const s = String(status || "unknown");
    const safeLabel = escapeHtml(labelOverride !== null ? labelOverride : s);
    const cls = "status-" + s.replace(/[^a-z0-9_]/gi, "");
    return `<span class="status-badge ${cls}"><span class="status-dot"></span><span>${safeLabel}</span></span>`;
  }

  async function copyText(text, label = "Copied") {
    try {
      await navigator.clipboard.writeText(String(text || ""));
      toast(label, "ok");
    } catch (_) {
      const ta = document.createElement("textarea");
      ta.value = String(text || "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      try {
        document.execCommand("copy");
        toast(label, "ok");
      } catch (e) {
        toast("Clipboard unavailable", "error");
      }
      ta.remove();
    }
  }

  // -------------------------------------------------------------------------
  // Theme & Sidebar Persistence
  // -------------------------------------------------------------------------

  function applyTheme(theme) {
    const next = theme === "light" ? "light" : "dark";
    state.theme = next;
    document.documentElement.setAttribute("data-theme", next);
    try {
      localStorage.setItem("applypilot.theme", next);
    } catch (_) {}
    const isDark = next === "dark";
    $("theme-icon-moon").classList.toggle("hidden", !isDark);
    $("theme-icon-sun").classList.toggle("hidden", isDark);
    $("theme-label").textContent = isDark ? "Light mode" : "Dark mode";
  }

  function toggleTheme() {
    applyTheme(state.theme === "dark" ? "light" : "dark");
  }

  function applySidebarCollapsed(collapsed) {
    state.sidebarCollapsed = Boolean(collapsed);
    $("app-shell").classList.toggle("sidebar-collapsed", state.sidebarCollapsed);
    try {
      localStorage.setItem("applypilot.sidebarCollapsed", state.sidebarCollapsed ? "1" : "0");
    } catch (_) {}
  }

  function switchView(viewName) {
    if (!VIEW_META[viewName]) return;
    state.activeView = viewName;
    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === viewName);
    });
    document.querySelectorAll(".view-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `view-${viewName}`);
    });
    $("view-title").textContent = VIEW_META[viewName].title;
    $("header-breadcrumb").textContent = VIEW_META[viewName].breadcrumb;

    if (viewName === "applications") {
      loadStats();
      loadApplications();
    } else if (viewName === "queue") {
      loadQueue();
    } else if (viewName === "qa") {
      loadQA();
    } else if (viewName === "system") {
      loadOverview();
    }
  }

  function updateDocumentTitle() {
    if (state.run.state === "waiting_human") {
      document.title = "[Action Needed] ApplyPilot";
    } else if (state.run.state === "waiting_qa_learn") {
      document.title = "[Save Q&A] ApplyPilot";
    } else if (state.run.state === "waiting_review") {
      document.title = "[Review Ready] ApplyPilot";
    } else if (state.run.state === "running") {
      document.title = `Step ${state.run.step_count || 0} - ApplyPilot`;
    } else {
      document.title = "ApplyPilot";
    }
  }

  // -------------------------------------------------------------------------
  // Data Loading
  // -------------------------------------------------------------------------

  async function loadOverview() {
    try {
      const data = await api("/api/overview");
      state.overview = data;
      renderOverview(data);
      populateLaunchOptions(data);
      updateNavCounts(data.counts);
    } catch (err) {
      toast("Failed to load overview: " + err.message, "error");
    }
  }

  async function loadStats() {
    try {
      const data = await api("/api/stats");
      state.stats = data;
      renderStats(data);
      updateNavCounts({
        applications: data.total_applications,
        pending_queue: data.pending_queue,
        qa_entries: data.qa_entries,
      });
    } catch (_) {}
  }

  async function loadApplications() {
    const params = new URLSearchParams();
    params.set("limit", "100");
    if (state.appsStatusFilter) params.set("status", state.appsStatusFilter);
    if (state.appsSearch.trim()) params.set("search", state.appsSearch.trim());
    try {
      const data = await api("/api/applications?" + params.toString());
      state.applications = data.items || [];
      renderApplicationsTable();
    } catch (err) {
      toast("Failed to load applications: " + err.message, "error");
    }
  }

  async function loadQueue() {
    try {
      const data = await api("/api/queue");
      state.queue = data.items || [];
      renderQueueTable();
      const pending = state.queue.filter((i) => i.status === "pending");
      $("nav-count-queue").textContent = String(pending.length);
      $("idle-run-queue-btn").classList.toggle("hidden", pending.length === 0);
      if (pending.length > 0) {
        $("idle-run-queue-btn").textContent = `Run Next Queued Job (#${pending[0].id})`;
      }
    } catch (err) {
      toast("Failed to load queue: " + err.message, "error");
    }
  }

  async function loadQA() {
    const params = new URLSearchParams();
    if (state.qaScopeFilter && state.qaScopeFilter !== "all") params.set("scope", state.qaScopeFilter);
    if (state.qaSearch.trim()) params.set("search", state.qaSearch.trim());
    try {
      const data = await api("/api/qa?" + params.toString());
      state.qaEntries = data.items || [];
      renderQATable();
    } catch (err) {
      toast("Failed to load Q&A bank: " + err.message, "error");
    }
  }

  function updateNavCounts(counts) {
    if (!counts) return;
    if (counts.applications !== undefined) $("nav-count-apps").textContent = String(counts.applications);
    if (counts.pending_queue !== undefined) $("nav-count-queue").textContent = String(counts.pending_queue);
    if (counts.qa_entries !== undefined) $("nav-count-qa").textContent = String(counts.qa_entries);
  }

  function populateLaunchOptions(data) {
    if (!data) return;
    const resumeSel = $("launch-resume");
    const prevResume = resumeSel.value;
    resumeSel.innerHTML = `<option value="">Auto-route resume</option>`;
    for (const r of data.resumes || []) {
      const opt = document.createElement("option");
      opt.value = r.label;
      opt.textContent = r.default ? `${r.label} (default)` : r.label;
      resumeSel.appendChild(opt);
    }
    if (prevResume) resumeSel.value = prevResume;

    const provSel = $("adv-provider");
    const prevProv = provSel.value;
    provSel.innerHTML = `<option value="">Default (.env)</option>`;
    for (const p of (data.llm && data.llm.providers) || []) {
      const opt = document.createElement("option");
      opt.value = p;
      opt.textContent = p;
      provSel.appendChild(opt);
    }
    if (prevProv) provSel.value = prevProv;

    if (data.llm) {
      const modelLine = `${data.llm.provider} / ${data.llm.model}`;
      $("sidebar-model-line").textContent = modelLine;
      $("sidebar-model-line").title = modelLine;
      const fb = (data.llm.fallback_chain || []).map((f) => `${f.provider}/${f.model}`).join(" -> ");
      $("idle-model-summary").textContent = fb
        ? `Active: ${modelLine}  |  Fallback: ${fb}`
        : `Active: ${modelLine}`;
    }
  }

  // -------------------------------------------------------------------------
  // Live Run State & SSE
  // -------------------------------------------------------------------------

  async function loadRunState() {
    try {
      const data = await api("/api/run/state");
      state.run = {
        ...state.run,
        ...data,
        events: Array.isArray(data.events) ? data.events : [],
      };
      renderRunChrome();
      renderLogStream();
      connectSSE();
    } catch (err) {
      toast("Failed to fetch run state: " + err.message, "error");
    }
  }

  function connectSSE() {
    if (state.sse) {
      state.sse.close();
      state.sse = null;
    }
    const qs = state.run.last_event_id ? `?last_event_id=${encodeURIComponent(state.run.last_event_id)}` : "";
    const es = new EventSource("/api/run/stream" + qs);
    state.sse = es;

    const eventTypes = [
      "log",
      "step",
      "rate_limit",
      "prompt_required",
      "prompt_resolved",
      "review_ready",
      "qa_learn_required",
      "run_started",
      "run_finished",
      "error",
    ];
    for (const type of eventTypes) {
      es.addEventListener(type, (msg) => {
        try {
          const ev = JSON.parse(msg.data);
          handleIncomingEvent(ev);
        } catch (_) {}
      });
    }
  }

  function handleIncomingEvent(ev) {
    if (!ev || typeof ev.id !== "number") return;
    if (ev.id <= (state.run.last_event_id || 0)) return;
    state.run.last_event_id = ev.id;
    state.run.events.push(ev);
    if (state.run.events.length > 1000) {
      state.run.events = state.run.events.slice(-1000);
    }

    const p = ev.payload || {};
    if (ev.type === "run_started") {
      state.run.state = "running";
      state.run.busy = true;
      state.run.active_url = p.url || state.run.active_url;
      state.run.active_provider = p.provider || state.run.active_provider;
      state.run.active_model = p.model || state.run.active_model;
      state.run.active_resume_label = p.resume_label || state.run.active_resume_label;
      state.run.started_at = ev.timestamp;
      state.run.step_count = 0;
      state.run.rotations = 0;
      state.run.retry_count = 0;
      state.run.vision_fallback = false;
      state.run.pending_prompt = null;
      state.run.pending_qa_learn = null;
      state.run.pending_review = null;
      state.lastPromptShownKey = null;
      state.qaLearnChoices = {};
    } else if (ev.type === "step") {
      if (typeof p.step === "number" && p.step > state.run.step_count) {
        state.run.step_count = p.step;
      }
    } else if (ev.type === "rate_limit") {
      const kind = String(p.kind || "");
      if (kind.includes("rotation")) {
        state.run.rotations += 1;
        if (p.to_provider) state.run.active_provider = p.to_provider;
        if (p.to_model) state.run.active_model = p.to_model;
      } else if (kind.includes("retry")) {
        state.run.retry_count += 1;
      } else if (kind === "vision_fallback") {
        state.run.vision_fallback = true;
      }
    } else if (ev.type === "prompt_required") {
      state.run.state = "waiting_human";
      state.run.pending_prompt = p;
      switchView("live");
    } else if (ev.type === "prompt_resolved") {
      state.run.pending_prompt = null;
      if (state.run.busy) state.run.state = "running";
    } else if (ev.type === "qa_learn_required") {
      state.run.state = "waiting_qa_learn";
      state.run.pending_qa_learn = p;
      state.qaLearnChoices = {};
      for (const c of p.candidates || []) {
        state.qaLearnChoices[c.field_key] = "skip";
      }
      switchView("live");
    } else if (ev.type === "review_ready") {
      state.run.state = "waiting_review";
      state.run.pending_qa_learn = null;
      state.run.pending_review = p;
      switchView("live");
    } else if (ev.type === "run_finished") {
      state.run.state = "idle";
      state.run.busy = false;
      state.run.pending_prompt = null;
      state.run.pending_qa_learn = null;
      state.run.pending_review = null;
      if (p.meta) {
        if (p.meta.provider) state.run.active_provider = p.meta.provider;
        if (p.meta.model) state.run.active_model = p.meta.model;
        if (typeof p.meta.steps === "number") state.run.step_count = Math.max(state.run.step_count, p.meta.steps);
        if (typeof p.meta.retry_count === "number") state.run.retry_count = Math.max(state.run.retry_count, p.meta.retry_count);
        if (p.meta.vision_fallback_used) state.run.vision_fallback = true;
      }
      loadStats();
      loadApplications();
      loadQueue();
      loadQA();
    }

    renderRunChrome();
    appendLogRowIfVisible(ev);
  }

  function renderRunChrome() {
    const r = state.run;
    const pill = $("global-run-pill");
    const pillText = $("global-run-pill-text");
    pill.className = `run-pill state-${r.state}`;

    let label = "Idle";
    if (r.state === "running") label = r.step_count > 0 ? `Running · Step ${r.step_count}` : "Running";
    else if (r.state === "waiting_human") label = "Action Needed";
    else if (r.state === "waiting_qa_learn") label = "Save Q&A";
    else if (r.state === "waiting_review") label = "Review Ready";
    pillText.textContent = label;

    const liveDot = $("nav-live-dot");
    liveDot.classList.toggle("hidden", r.state === "idle");
    liveDot.classList.toggle("warn", r.state === "waiting_human" || r.state === "waiting_qa_learn");

    const busy = Boolean(r.busy || r.state !== "idle");
    $("launch-submit-btn").classList.toggle("hidden", busy);
    $("launch-abort-btn").classList.toggle("hidden", !busy);
    $("launch-url").disabled = busy;
    $("launch-resume").disabled = busy;

    // Docked action-needed banner
    const banner = $("action-banner");
    if (r.pending_prompt) {
      banner.classList.remove("hidden");
      $("action-category").textContent = r.pending_prompt.category || "other";
      const fld = $("action-field");
      if (r.pending_prompt.field_name) {
        fld.textContent = r.pending_prompt.field_name;
        fld.classList.remove("hidden");
      } else {
        fld.classList.add("hidden");
      }
      $("action-question").textContent = r.pending_prompt.question || "";
      const key = `${r.pending_prompt.created_at}|${r.pending_prompt.question}`;
      if (state.lastPromptShownKey !== key) {
        state.lastPromptShownKey = key;
        const inp = $("action-input");
        inp.value = "";
        setTimeout(() => inp.focus(), 40);
      }
    } else {
      banner.classList.add("hidden");
      state.lastPromptShownKey = null;
    }

    // Inspector metadata
    $("ins-state").textContent = r.state;
    $("ins-url").textContent = r.active_url || "-";
    $("ins-model").textContent = r.active_provider && r.active_model
      ? `${r.active_provider} / ${r.active_model}`
      : "-";
    $("ins-resume").textContent = r.active_resume_label || "-";
    $("ins-steps").textContent = String(r.step_count || 0);
    $("ins-retries").textContent = `${r.retry_count || 0} / ${r.rotations || 0}`;
    $("ins-vision").textContent = r.vision_fallback ? "text-only (fallback)" : "multimodal";

    // Elapsed timer
    if (busy && r.started_at) {
      if (!state.elapsedTimer) {
        state.elapsedTimer = window.setInterval(updateElapsed, 1000);
      }
      updateElapsed();
    } else if (state.elapsedTimer) {
      clearInterval(state.elapsedTimer);
      state.elapsedTimer = null;
      if (!busy) $("inspector-elapsed").textContent = "";
    }

    renderReviewOrLearnPanel();
    updateDocumentTitle();
  }

  function updateElapsed() {
    if (!state.run.started_at) {
      $("inspector-elapsed").textContent = "";
      return;
    }
    const sec = Math.max(0, Math.floor((Date.now() - new Date(state.run.started_at).getTime()) / 1000));
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    $("inspector-elapsed").textContent = `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  }

  function renderReviewOrLearnPanel() {
    const insBody = $("inspector-body");
    const revBody = $("review-panel-body");
    const title = $("inspector-title");
    const r = state.run;

    if (r.pending_qa_learn) {
      title.textContent = "Save Answers to Q&A Memory";
      insBody.classList.add("hidden");
      revBody.classList.remove("hidden");
      const p = r.pending_qa_learn;
      const co = p.detected_company || "";
      const rows = (p.candidates || []).map((c, idx) => {
        const chosen = state.qaLearnChoices[c.field_key] || "skip";
        return `
          <div class="qa-learn-row" data-idx="${idx}">
            <div style="display:flex; justify-content:space-between; gap:8px;">
              <span class="mono" style="color:var(--text-primary); font-size:12px;">${escapeHtml(c.field_key)}</span>
              <span class="mono muted" style="font-size:12px;">${escapeHtml(c.answer)}</span>
            </div>
            <div class="tertiary" style="font-size:11.5px;">${escapeHtml(c.question)}</div>
            <div class="qa-learn-scopes">
              <button type="button" class="scope-btn ${chosen === "global" ? "selected" : ""}" data-key="${escapeHtml(c.field_key)}" data-scope="global">Global</button>
              <button type="button" class="scope-btn ${chosen === "company" ? "selected" : ""}" data-key="${escapeHtml(c.field_key)}" data-scope="company">Company${co ? " (" + escapeHtml(co) + ")" : ""}</button>
              <button type="button" class="scope-btn ${chosen === "skip" ? "selected" : ""}" data-key="${escapeHtml(c.field_key)}" data-scope="skip">Skip</button>
            </div>
          </div>`;
      }).join("");

      revBody.innerHTML = `
        <div class="muted" style="padding: 8px 0 4px; font-size:12px;">
          Choose which answers to persist in <span class="mono">${escapeHtml(p.qa_bank_path || "qa_bank.json")}</span>.
        </div>
        ${rows}
        <div style="display:flex; justify-content:flex-end; gap:8px; margin-top:12px;">
          <button id="qa-learn-skip-all" class="btn btn-ghost btn-sm" type="button">Skip All</button>
          <button id="qa-learn-submit-btn" class="btn btn-primary btn-sm" type="button">Continue to Review</button>
        </div>
      `;

      revBody.querySelectorAll(".scope-btn").forEach((btn) => {
        btn.addEventListener("click", () => {
          state.qaLearnChoices[btn.dataset.key] = btn.dataset.scope;
          renderReviewOrLearnPanel();
        });
      });
      $("qa-learn-skip-all").addEventListener("click", () => submitQALearn(true));
      $("qa-learn-submit-btn").addEventListener("click", () => submitQALearn(false));
      return;
    }

    if (r.pending_review) {
      title.textContent = "Review & Sign-Off";
      insBody.classList.add("hidden");
      revBody.classList.remove("hidden");
      const rev = r.pending_review;
      const rep = rev.report || {};
      const isIncomplete = rep.status === "incomplete";
      const remaining = Array.isArray(rep.remaining_stages) ? rep.remaining_stages : [];
      const filledCount = Array.isArray(rep.filled_fields) ? rep.filled_fields.length : 0;
      const flaggedCount = Array.isArray(rep.flagged_fields) ? rep.flagged_fields.length : 0;
      const shotUrl = rev.app_id && rev.has_screenshot
        ? `/api/applications/${encodeURIComponent(rev.app_id)}/screenshot?t=${Date.now()}`
        : "";

      revBody.innerHTML = `
        ${isIncomplete ? `
          <div class="warn-callout">
            <strong>Incomplete Application</strong> — stopped at stage
            <span class="mono">${escapeHtml(rep.current_stage || "unknown")}</span>.
            ${remaining.length ? `<div style="margin-top:4px;">Remaining: ${escapeHtml(remaining.join(", "))}</div>` : ""}
          </div>` : ""}
        <div class="kv-list">
          <div class="kv-row"><span class="kv-key">Report Status</span><span class="kv-val">${statusBadge(rep.status)}</span></div>
          <div class="kv-row"><span class="kv-key">Stopped Before Submit</span><span class="kv-val mono">${rep.stopped_before_submit ? "yes" : "NO"}</span></div>
          <div class="kv-row"><span class="kv-key">Filled / Flagged</span><span class="kv-val mono">${filledCount} / ${flaggedCount}</span></div>
          <div class="kv-row"><span class="kv-key">Resume</span><span class="kv-val mono">${escapeHtml(rep.selected_resume_label || "default")}</span></div>
        </div>
        ${shotUrl ? `
          <div class="review-thumb-wrap">
            <img id="review-thumb-img" class="review-thumb" src="${escapeHtml(shotUrl)}" alt="Final review screenshot">
          </div>` : ""}
        <div class="field-group" style="margin-top:8px;">
          <label for="review-notes-input">Notes (optional)</label>
          <input id="review-notes-input" class="input" type="text" placeholder="e.g. Submitted manually after checking GPA">
        </div>
        <div class="eyebrow" style="margin-top:12px;">Close Chrome &amp; Mark Status</div>
        <div class="review-actions-grid">
          <button class="btn btn-primary btn-sm" data-rstatus="submitted" type="button">Mark Submitted</button>
          <button class="btn btn-sm" data-rstatus="ready_for_review" type="button">Ready for Review</button>
          <button class="btn btn-warn-outline btn-sm" data-rstatus="incomplete" type="button">Incomplete</button>
          <button class="btn btn-sm" data-rstatus="skipped" type="button">Skipped</button>
          <button class="btn btn-danger-outline btn-sm" data-rstatus="failed" type="button" style="grid-column: 1 / -1;">Failed</button>
        </div>
      `;

      const thumb = $("review-thumb-img");
      if (thumb) {
        thumb.addEventListener("click", () => openLightbox(shotUrl));
      }
      revBody.querySelectorAll("[data-rstatus]").forEach((btn) => {
        btn.addEventListener("click", () => submitReview(btn.dataset.rstatus));
      });
      return;
    }

    title.textContent = "Run Context";
    insBody.classList.remove("hidden");
    revBody.classList.add("hidden");
  }

  function formatEventRow(ev) {
    const p = ev.payload || {};
    let tag = "INFO";
    let lvlClass = "lvl-info";
    let text = "";

    if (ev.type === "log") {
      const lv = String(p.level || "info").toLowerCase();
      if (p.kind === "tool") {
        tag = "TOOL";
        lvlClass = "lvl-tool";
      } else if (lv === "error" || lv === "critical") {
        tag = "ERR";
        lvlClass = "lvl-error";
      } else if (lv === "warning" || lv === "warn") {
        tag = "WARN";
        lvlClass = "lvl-warning";
      } else {
        tag = "LOG";
      }
      text = p.message || "";
    } else if (ev.type === "step") {
      tag = `S${String(p.step || "").padStart(2, "0")}`;
      lvlClass = "lvl-step";
      text = p.message || `Step ${p.step}`;
    } else if (ev.type === "rate_limit") {
      tag = "LIMIT";
      lvlClass = "lvl-rate_limit";
      text = p.message || p.kind || "Rate-limit event";
    } else if (ev.type === "prompt_required") {
      tag = "ASK";
      lvlClass = "lvl-warning";
      text = `[${p.category || "input"}] ${p.field_name ? p.field_name + ": " : ""}${p.question || ""}`;
    } else if (ev.type === "prompt_resolved") {
      tag = "REPLY";
      lvlClass = "lvl-tool";
      text = `Operator response: ${p.response || ""}`;
    } else if (ev.type === "qa_learn_required") {
      tag = "QA";
      lvlClass = "lvl-warning";
      text = `Opt-in Q&A learning ready (${(p.candidates || []).length} candidate(s))`;
    } else if (ev.type === "review_ready") {
      tag = "REV";
      lvlClass = "lvl-step";
      const st = (p.report && p.report.status) || "";
      text = `Review ready (app #${p.app_id || "-"}, status=${st})`;
    } else if (ev.type === "run_started") {
      tag = "START";
      lvlClass = "lvl-step";
      text = `Run started -> ${p.url || ""} (${p.provider || ""}/${p.model || ""})`;
    } else if (ev.type === "run_finished") {
      tag = "DONE";
      lvlClass = p.status === "failed" ? "lvl-error" : "lvl-step";
      text = `Run finished: status=${p.status || ""}${p.stop_reason ? " (" + p.stop_reason + ")" : ""}`;
    } else if (ev.type === "error") {
      tag = "ERR";
      lvlClass = "lvl-error";
      text = p.message || "Error";
    }

    return { tag, lvlClass, text, time: shortTime(ev.timestamp) };
  }

  function eventMatchesFilter(ev) {
    const q = state.logFilter.trim().toLowerCase();
    if (!q) return true;
    const f = formatEventRow(ev);
    return f.text.toLowerCase().includes(q) || f.tag.toLowerCase().includes(q);
  }

  function createLogRowEl(ev) {
    const f = formatEventRow(ev);
    const row = document.createElement("div");
    row.className = `log-row ${f.lvlClass}`;
    row.innerHTML = `<span class="log-time">${escapeHtml(f.time)}</span><span class="log-tag">${escapeHtml(f.tag)}</span><span class="log-msg">${escapeHtml(f.text)}</span>`;
    return row;
  }

  function renderLogStream() {
    const stream = $("log-stream");
    const idleEl = $("idle-empty");
    const events = state.run.events.filter(eventMatchesFilter);

    Array.from(stream.querySelectorAll(".log-row")).forEach((n) => n.remove());
    if (state.run.events.length === 0) {
      idleEl.classList.remove("hidden");
      return;
    }
    idleEl.classList.add("hidden");
    const frag = document.createDocumentFragment();
    for (const ev of events) frag.appendChild(createLogRowEl(ev));
    stream.appendChild(frag);
    if (state.autoScroll) {
      stream.scrollTop = stream.scrollHeight;
    }
  }

  function appendLogRowIfVisible(ev) {
    const stream = $("log-stream");
    $("idle-empty").classList.add("hidden");
    if (!eventMatchesFilter(ev)) return;
    stream.appendChild(createLogRowEl(ev));
    if (state.autoScroll) {
      stream.scrollTop = stream.scrollHeight;
    }
  }

  // -------------------------------------------------------------------------
  // Live Run Actions
  // -------------------------------------------------------------------------

  async function startRun(payload) {
    try {
      const data = await api("/api/run/start", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      state.run = {
        ...state.run,
        ...data,
        events: Array.isArray(data.events) ? data.events : [],
      };
      $("advanced-popover").classList.add("hidden");
      $("advanced-toggle").setAttribute("aria-expanded", "false");
      switchView("live");
      renderRunChrome();
      renderLogStream();
      connectSSE();
      toast("Run started", "ok");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function sendPromptResponse(value) {
    try {
      await api("/api/run/respond", {
        method: "POST",
        body: JSON.stringify({ response: value }),
      });
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function submitQALearn(skipAll = false) {
    const p = state.run.pending_qa_learn;
    if (!p) return;
    const decisions = (p.candidates || []).map((c) => ({
      field_key: c.field_key,
      question: c.question,
      answer: c.answer,
      scope: skipAll ? "skip" : (state.qaLearnChoices[c.field_key] || "skip"),
      company: p.detected_company || null,
    }));
    try {
      await api("/api/run/qa-learn", {
        method: "POST",
        body: JSON.stringify({ decisions }),
      });
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function submitReview(status) {
    const notesEl = $("review-notes-input");
    const notes = notesEl && notesEl.value.trim() ? notesEl.value.trim() : null;
    try {
      await api("/api/run/review", {
        method: "POST",
        body: JSON.stringify({ status, notes }),
      });
      toast(`Closed review as ${status}`, "ok");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  async function abortActiveRun() {
    try {
      await api("/api/run/abort", { method: "POST" });
      toast("Abort requested", "ok");
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // -------------------------------------------------------------------------
  // View 2: Applications + Slide-Over Drawer
  // -------------------------------------------------------------------------

  function renderStats(stats) {
    if (!stats) return;
    const sc = stats.status_counts || {};
    $("kpi-total").textContent = formatNumber(stats.total_applications);
    $("kpi-total-sub").textContent = `${formatNumber(stats.total_steps)} steps total`;

    $("kpi-submitted").textContent = formatNumber(sc.submitted || 0);
    $("kpi-submitted-sub").textContent = `${formatNumber(sc.interview || 0)} interviews`;

    const needsReview = (sc.ready_for_review || 0) + (sc.incomplete || 0);
    $("kpi-review").textContent = formatNumber(needsReview);
    $("kpi-review-sub").textContent = `${formatNumber(sc.failed || 0)} failed`;

    $("kpi-cost").textContent = "$" + Number(stats.total_cost_usd || 0).toFixed(4);
    $("kpi-cost-sub").textContent = `${formatNumber(stats.total_input_tokens)} in / ${formatNumber(stats.total_output_tokens)} out`;
  }

  function renderApplicationsTable() {
    const tbody = $("apps-tbody");
    if (!state.applications.length) {
      tbody.innerHTML = `<tr><td colspan="8" class="table-empty">No applications match the current filters.</td></tr>`;
      return;
    }
    tbody.innerHTML = state.applications.map((rec) => {
      const selected = state.drawerAppId === rec.id ? "selected" : "";
      const role = rec.role_title || "-";
      const model = rec.model || rec.provider || "-";
      return `
        <tr class="clickable ${selected}" data-app-id="${rec.id}">
          <td class="mono tabular muted">#${rec.id}</td>
          <td>${statusBadge(rec.status)}</td>
          <td title="${escapeHtml(rec.company || "")}">${escapeHtml(rec.company || "-")}</td>
          <td title="${escapeHtml(role)}">${escapeHtml(role)}</td>
          <td><span class="pill pill-mono">${escapeHtml(rec.resume_label || "default")}</span></td>
          <td class="mono muted" title="${escapeHtml(model)}">${escapeHtml(model)}</td>
          <td class="num">${escapeHtml(formatCost(rec.cost_usd))}</td>
          <td class="num muted">${escapeHtml(shortDate(rec.updated_at))}</td>
        </tr>`;
    }).join("");

    tbody.querySelectorAll("tr[data-app-id]").forEach((tr) => {
      tr.addEventListener("click", () => openDrawer(Number(tr.dataset.appId)));
    });
  }

  async function openDrawer(appId) {
    state.drawerAppId = appId;
    state.drawerTab = "overview";
    $("drawer-scrim").classList.add("open");
    $("app-drawer").classList.add("open");
    $("app-drawer").setAttribute("aria-hidden", "false");
    $("drawer-body").innerHTML = `<div class="muted" style="padding:12px 0;">Loading application #${appId}...</div>`;
    document.querySelectorAll(".drawer-tab").forEach((t) => t.classList.toggle("active", t.dataset.dtab === "overview"));
    renderApplicationsTable();

    try {
      const detail = await api(`/api/applications/${encodeURIComponent(appId)}`);
      state.drawerAppDetail = detail;
      renderDrawerHeader(detail);
      renderDrawerTabContent();
    } catch (err) {
      $("drawer-body").innerHTML = `<div class="muted">Failed to load: ${escapeHtml(err.message)}</div>`;
    }
  }

  function closeDrawer() {
    state.drawerAppId = null;
    state.drawerAppDetail = null;
    $("drawer-scrim").classList.remove("open");
    $("app-drawer").classList.remove("open");
    $("app-drawer").setAttribute("aria-hidden", "true");
    renderApplicationsTable();
  }

  function renderDrawerHeader(d) {
    const title = [d.company, d.role_title].filter(Boolean).join(" — ") || `Application #${d.id}`;
    $("drawer-title").textContent = title;
    const urlEl = $("drawer-url");
    urlEl.href = safeUrl(d.canonical_url || d.raw_url);
    urlEl.textContent = d.canonical_url || d.raw_url || "-";
    $("drawer-status-select").value = d.status || "ready_for_review";
    $("drawer-notes-input").value = d.notes || "";
  }

  function renderDrawerTabContent() {
    const d = state.drawerAppDetail;
    const body = $("drawer-body");
    if (!d) return;

    if (state.drawerTab === "overview") {
      const ctx = d.job_context || {};
      const reqs = Array.isArray(ctx.key_requirements) ? ctx.key_requirements : [];
      const hits = Array.isArray(d.qa_memory_hits) ? d.qa_memory_hits : [];
      const flagged = Array.isArray(d.flagged_fields) ? d.flagged_fields : [];
      const remaining = Array.isArray(d.remaining_stages) ? d.remaining_stages : [];

      body.innerHTML = `
        ${d.status === "incomplete" ? `
          <div class="warn-callout" style="margin-top:0;">
            <strong>Incomplete</strong> — stage <span class="mono">${escapeHtml(d.current_stage || "unknown")}</span>
            ${remaining.length ? `<div>Remaining: ${escapeHtml(remaining.join(", "))}</div>` : ""}
          </div>` : ""}
        <div class="drawer-section">
          <div class="eyebrow drawer-section-title">Job Context</div>
          <div style="color:var(--text-primary); font-size:13px;">${escapeHtml(d.job_summary || ctx.summary || "No summary captured.")}</div>
          ${d.location ? `<div class="muted" style="margin-top:4px; font-size:12px;">Location: ${escapeHtml(d.location)}</div>` : ""}
          ${reqs.length ? `<div class="chip-row">${reqs.map((r) => `<span class="pill">${escapeHtml(r)}</span>`).join("")}</div>` : ""}
        </div>

        <div class="drawer-section">
          <div class="eyebrow drawer-section-title">Telemetry</div>
          <div class="telemetry-grid">
            <div><div class="telemetry-item-label">Steps</div><div class="telemetry-item-value">${d.steps ?? "-"}</div></div>
            <div><div class="telemetry-item-label">Duration</div><div class="telemetry-item-value">${d.duration_seconds != null ? Number(d.duration_seconds).toFixed(1) + "s" : "-"}</div></div>
            <div><div class="telemetry-item-label">Cost</div><div class="telemetry-item-value">${escapeHtml(formatCost(d.cost_usd))}</div></div>
            <div><div class="telemetry-item-label">Input Tokens</div><div class="telemetry-item-value">${formatNumber(d.input_tokens)}</div></div>
            <div><div class="telemetry-item-label">Output Tokens</div><div class="telemetry-item-value">${formatNumber(d.output_tokens)}</div></div>
            <div><div class="telemetry-item-label">Cache Read</div><div class="telemetry-item-value">${formatNumber(d.cache_read_tokens)}</div></div>
            <div><div class="telemetry-item-label">Resume</div><div class="telemetry-item-value">${escapeHtml(d.resume_label || "default")}</div></div>
            <div><div class="telemetry-item-label">Retries / Fallback</div><div class="telemetry-item-value">${d.retry_count || 0} / ${d.fallback_used ? "yes" : "no"}</div></div>
            <div><div class="telemetry-item-label">Stopped Before Submit</div><div class="telemetry-item-value">${d.stopped_before_submit ? "yes" : "NO"}</div></div>
          </div>
        </div>

        <div class="drawer-section">
          <div class="eyebrow drawer-section-title">Q&amp;A Memory Hits (${hits.length})</div>
          ${hits.length ? `<div class="chip-row">${hits.map((h) => `<span class="pill pill-mono">${escapeHtml(h)}</span>`).join("")}</div>` : `<div class="tertiary">None</div>`}
        </div>

        <div class="drawer-section">
          <div class="eyebrow drawer-section-title">Flagged Fields (${flagged.length})</div>
          ${flagged.length ? flagged.map((f) => `
            <div class="kv-row">
              <span class="mono" style="color:var(--status-warn); font-size:12px;">${escapeHtml(f.field_name || "-")}</span>
              <span class="muted" style="font-size:12px; text-align:right;">${escapeHtml(f.reason || "")}</span>
            </div>`).join("") : `<div class="tertiary">No flagged fields.</div>`}
        </div>
      `;
      return;
    }

    if (state.drawerTab === "tailored") {
      const tailored = Array.isArray(d.tailored_responses) ? d.tailored_responses : [];
      const filled = Array.isArray(d.filled_fields) ? d.filled_fields : [];

      body.innerHTML = `
        <div class="drawer-section">
          <div class="eyebrow drawer-section-title">Tailored Responses (${tailored.length})</div>
          ${tailored.length ? tailored.map((t, idx) => `
            <div class="tailored-item">
              <div class="tailored-head">
                <span class="mono" style="font-size:12px; color:var(--text-primary);">${escapeHtml(t.field_name || "-")}</span>
                <button class="btn btn-ghost btn-sm" type="button" data-copy-idx="${idx}">Copy</button>
              </div>
              <div class="muted" style="font-size:12px;">${escapeHtml(t.question || "")}</div>
              <div class="tailored-answer">${escapeHtml(t.answer || "")}</div>
              ${(t.grounded_sources || []).length ? `<div class="chip-row">${t.grounded_sources.map((s) => `<span class="pill pill-mono">${escapeHtml(s)}</span>`).join("")}</div>` : ""}
            </div>`).join("") : `<div class="tertiary">No tailored open-ended responses recorded.</div>`}
        </div>

        <div class="drawer-section">
          <div class="eyebrow drawer-section-title">Filled Fields (${filled.length})</div>
          ${filled.length ? filled.map((f) => `
            <div class="kv-row">
              <span class="mono" style="font-size:12px; color:var(--text-secondary);">${escapeHtml(f.field_name || "-")}</span>
              <span class="kv-val">${escapeHtml(f.value_used || "")}</span>
            </div>`).join("") : `<div class="tertiary">No filled field log found in report.json.</div>`}
        </div>
      `;

      body.querySelectorAll("[data-copy-idx]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const item = tailored[Number(btn.dataset.copyIdx)];
          if (item) copyText(item.answer || "", "Answer copied");
        });
      });
      return;
    }

    if (state.drawerTab === "screenshot") {
      if (!d.has_screenshot) {
        body.innerHTML = `<div class="table-empty">No pre-submit screenshot archived for this run.</div>`;
        return;
      }
      const src = `/api/applications/${encodeURIComponent(d.id)}/screenshot?t=${Date.now()}`;
      body.innerHTML = `
        <div class="muted" style="font-size:12px; margin-bottom:10px;">Click screenshot to enlarge.</div>
        <img id="drawer-screenshot-img" class="full-screenshot" src="${escapeHtml(src)}" alt="Pre-submit review screenshot">
      `;
      $("drawer-screenshot-img").addEventListener("click", () => openLightbox(src));
    }
  }

  async function saveDrawerUpdate() {
    if (!state.drawerAppId) return;
    const status = $("drawer-status-select").value;
    const notes = $("drawer-notes-input").value;
    try {
      const updated = await api(`/api/applications/${encodeURIComponent(state.drawerAppId)}`, {
        method: "PATCH",
        body: JSON.stringify({ status, notes }),
      });
      state.drawerAppDetail = { ...state.drawerAppDetail, ...updated };
      toast(`Saved application #${state.drawerAppId}`, "ok");
      loadApplications();
      loadStats();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // -------------------------------------------------------------------------
  // View 3: Batch Queue
  // -------------------------------------------------------------------------

  function renderQueueTable() {
    const tbody = $("queue-tbody");
    const pendingCount = state.queue.filter((q) => q.status === "pending").length;
    $("queue-summary").textContent = `${pendingCount} pending · ${state.queue.length} total`;

    if (!state.queue.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="table-empty">No queued URLs. Click "Add URLs" to enqueue jobs.</td></tr>`;
      return;
    }
    tbody.innerHTML = state.queue.map((item) => `
      <tr>
        <td class="mono tabular muted">#${item.id}</td>
        <td>${statusBadge(item.status)}</td>
        <td class="mono" title="${escapeHtml(item.canonical_url)}">${escapeHtml(item.canonical_url)}</td>
        <td class="muted" title="${escapeHtml(item.note || "")}">${escapeHtml(item.note || "-")}</td>
        <td class="num muted">${escapeHtml(shortDate(item.created_at))}</td>
        <td style="text-align:right; white-space:nowrap;">
          <button class="btn btn-sm" type="button" data-qrun="${item.id}" ${state.run.busy ? "disabled" : ""}>Run Now</button>
          <button class="btn btn-ghost btn-sm" type="button" data-qdel="${item.id}">Remove</button>
        </td>
      </tr>`).join("");

    tbody.querySelectorAll("[data-qrun]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const item = state.queue.find((q) => q.id === Number(btn.dataset.qrun));
        if (!item) return;
        $("launch-url").value = item.raw_url;
        startRun({
          url: item.raw_url,
          resume_label: $("launch-resume").value || null,
          queue_item_id: item.id,
          force: true,
        });
      });
    });

    tbody.querySelectorAll("[data-qdel]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        try {
          await api(`/api/queue/${encodeURIComponent(btn.dataset.qdel)}`, { method: "DELETE" });
          toast("Removed from queue", "ok");
          loadQueue();
        } catch (err) {
          toast(err.message, "error");
        }
      });
    });
  }

  async function enqueueUrls() {
    const raw = $("queue-urls-input").value;
    const urls = raw.split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#"));
    if (!urls.length) {
      toast("Paste at least one URL", "error");
      return;
    }
    const note = $("queue-note-input").value.trim();
    const force = $("queue-force-input").checked;
    try {
      const res = await api("/api/queue", {
        method: "POST",
        body: JSON.stringify({ urls, note, force }),
      });
      const fb = $("queue-add-feedback");
      fb.classList.remove("hidden");
      fb.textContent = `Added: ${(res.added || []).length}  |  Skipped: ${(res.skipped || []).length}  |  Invalid: ${(res.invalid || []).length}`;
      if ((res.added || []).length > 0) {
        $("queue-urls-input").value = "";
        $("queue-note-input").value = "";
      }
      loadQueue();
      loadStats();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // -------------------------------------------------------------------------
  // View 4: Q&A Memory Bank
  // -------------------------------------------------------------------------

  function renderQATable() {
    const tbody = $("qa-tbody");
    if (!state.qaEntries.length) {
      tbody.innerHTML = `<tr><td colspan="6" class="table-empty">No Q&amp;A entries found.</td></tr>`;
      return;
    }
    tbody.innerHTML = state.qaEntries.map((entry) => {
      const scopeLabel = entry.scope === "company" ? `company:${entry.company || ""}` : "global";
      const qText = (entry.question_patterns || []).join(" | ") || "-";
      return `
        <tr>
          <td class="mono" title="${escapeHtml(entry.field_key)}">${escapeHtml(entry.field_key)}</td>
          <td><span class="pill pill-mono">${escapeHtml(scopeLabel)}</span></td>
          <td class="muted" title="${escapeHtml(qText)}">${escapeHtml(qText)}</td>
          <td title="${escapeHtml(entry.answer)}">${escapeHtml(entry.answer)}</td>
          <td class="num muted">${escapeHtml(shortDate(entry.updated_at))}</td>
          <td style="text-align:right; white-space:nowrap;">
            <button class="btn btn-ghost btn-sm" type="button" data-qaedit="${escapeHtml(entry.id)}">Edit</button>
            <button class="btn btn-ghost btn-sm" type="button" data-qadel="${escapeHtml(entry.id)}">Delete</button>
          </td>
        </tr>`;
    }).join("");

    tbody.querySelectorAll("[data-qaedit]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const entry = state.qaEntries.find((e) => e.id === btn.dataset.qaedit);
        if (!entry) return;
        $("qa-form-title").textContent = `Edit ${entry.field_key}`;
        $("qa-field-key").value = entry.field_key;
        $("qa-scope").value = entry.scope;
        $("qa-company").value = entry.company || "";
        $("qa-question").value = (entry.question_patterns && entry.question_patterns[0]) || "";
        $("qa-answer").value = entry.answer;
        $("qa-form-panel").classList.remove("hidden");
        $("qa-answer").focus();
      });
    });

    tbody.querySelectorAll("[data-qadel]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.qadel;
        if (!window.confirm(`Delete Q&A entry "${id}"?`)) return;
        try {
          await api(`/api/qa/${encodeURIComponent(id)}`, { method: "DELETE" });
          toast("Deleted Q&A entry", "ok");
          loadQA();
          loadStats();
        } catch (err) {
          toast(err.message, "error");
        }
      });
    });
  }

  async function saveQAEntry() {
    const field_key = $("qa-field-key").value.trim();
    const scope = $("qa-scope").value;
    const company = $("qa-company").value.trim() || null;
    const question = $("qa-question").value.trim();
    const answer = $("qa-answer").value.trim();
    if (!field_key || !answer) {
      toast("Field key and answer are required", "error");
      return;
    }
    try {
      await api("/api/qa", {
        method: "POST",
        body: JSON.stringify({ field_key, scope, company, question, answer }),
      });
      $("qa-form-panel").classList.add("hidden");
      toast("Saved Q&A entry", "ok");
      loadQA();
      loadStats();
    } catch (err) {
      toast(err.message, "error");
    }
  }

  // -------------------------------------------------------------------------
  // View 5: Profile & System (Redacted)
  // -------------------------------------------------------------------------

  function renderOverview(data) {
    const llm = data.llm || {};
    $("sys-telemetry-badge").textContent = llm.telemetry_disabled ? "telemetry: off" : "telemetry: on";

    const fb = llm.fallback_chain || [];
    const keys = llm.api_keys || {};
    $("sys-llm-body").innerHTML = `
      <div class="kv-list">
        <div class="kv-row"><span class="kv-key">Active Provider / Model</span><span class="kv-val mono">${escapeHtml(llm.provider)} / ${escapeHtml(llm.model)}</span></div>
        ${llm.base_url ? `<div class="kv-row"><span class="kv-key">Base URL</span><span class="kv-val mono">${escapeHtml(llm.base_url)}</span></div>` : ""}
        <div class="kv-row"><span class="kv-key">Browser Mode</span><span class="kv-val mono">${escapeHtml(llm.browser_mode)} (headless=${llm.headless ? "true" : "false"})</span></div>
        <div class="kv-row"><span class="kv-key">Auto-Pace / Interval</span><span class="kv-val mono">${llm.auto_pace ? "on" : "off"} (${escapeHtml(llm.effective_pace_sec)}s)</span></div>
        <div class="kv-row"><span class="kv-key">Max Context / Steps</span><span class="kv-val mono">${formatNumber(llm.max_context_chars)} / ${llm.max_steps}</span></div>
        <div class="kv-row"><span class="kv-key">Retries / Fast Failover</span><span class="kv-val mono">${llm.max_retries} / ${llm.fast_failover_wait_sec}s</span></div>
      </div>
      <div style="margin-top:12px;">
        <div class="eyebrow" style="margin-bottom:6px;">Fallback Chain</div>
        <div class="chip-row">
          ${fb.length ? fb.map((f) => `<span class="pill pill-mono">${escapeHtml(f.provider)}/${escapeHtml(f.model)}</span>`).join("") : `<span class="tertiary">None configured</span>`}
        </div>
      </div>
      <div style="margin-top:12px;">
        <div class="eyebrow" style="margin-bottom:6px;">API Key Status (Boolean Only)</div>
        <div class="chip-row">
          ${Object.entries(keys).map(([k, ok]) => statusBadge(ok ? "ok" : "skipped", `${k}: ${ok ? "configured" : "missing"}`)).join("")}
        </div>
      </div>
    `;

    // Sessions
    const sess = data.sessions || {};
    const doms = sess.domains || [];
    $("clear-all-sessions-btn").disabled = !sess.enabled || !doms.length;
    if (!sess.enabled) {
      $("sys-sessions-body").innerHTML = `
        <div class="kv-list">
          <div class="kv-row"><span class="kv-key">Browser Profile</span><span class="kv-val mono">${escapeHtml(sess.browser_profile_dir || "-")}</span></div>
          <div class="kv-row"><span class="kv-key">Profile Exists</span><span class="kv-val">${sess.browser_profile_exists ? "yes" : "no"}</span></div>
        </div>
        <div class="tertiary" style="margin-top:8px;">${escapeHtml(sess.note || "Session store unavailable.")}</div>`;
    } else {
      $("sys-sessions-body").innerHTML = `
        <div class="kv-list">
          <div class="kv-row"><span class="kv-key">Cookies Saved</span><span class="kv-val mono">${sess.total_cookies} (sso=${sess.session_cookies}, persist=${sess.persistent_cookies})</span></div>
          <div class="kv-row"><span class="kv-key">Retention Policy</span><span class="kv-val mono">ttl=${sess.session_cookie_ttl_hours}h · idle=${sess.session_idle_prune_days}d</span></div>
          <div class="kv-row"><span class="kv-key">Last Updated</span><span class="kv-val mono">${escapeHtml(sess.updated_at || "-")}</span></div>
        </div>
        ${doms.length ? `
          <table class="spec-table" style="margin-top:10px;">
            <thead><tr><th>Domain</th><th style="text-align:right;">SSO</th><th style="text-align:right;">Persist</th><th style="text-align:right;">Action</th></tr></thead>
            <tbody>
              ${doms.map((d) => `
                <tr>
                  <td class="mono">${escapeHtml(d.domain)}</td>
                  <td class="mono tabular" style="text-align:right;">${d.session}</td>
                  <td class="mono tabular" style="text-align:right;">${d.persistent}</td>
                  <td style="text-align:right;"><button class="btn btn-ghost btn-sm" type="button" data-cleardom="${escapeHtml(d.domain)}">Clear</button></td>
                </tr>`).join("")}
            </tbody>
          </table>` : `<div class="tertiary" style="margin-top:10px;">No saved portal cookies yet.</div>`}
      `;
      $("sys-sessions-body").querySelectorAll("[data-cleardom]").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const dom = btn.dataset.cleardom;
          if (!window.confirm(`Clear saved cookies matching "${dom}"?`)) return;
          try {
            const res = await api(`/api/sessions?domain=${encodeURIComponent(dom)}`, { method: "DELETE" });
            toast(`Removed ${res.removed || 0} cookie(s)`, "ok");
            loadOverview();
          } catch (err) {
            toast(err.message, "error");
          }
        });
      });
    }

    // Resume Variants
    const resumes = data.resumes || [];
    $("sys-resumes-body").innerHTML = resumes.length ? `
      <table class="spec-table">
        <thead><tr><th>Label</th><th>Tags</th><th>Path</th><th>Status</th></tr></thead>
        <tbody>
          ${resumes.map((r) => `
            <tr>
              <td class="mono">${escapeHtml(r.label)}${r.default ? ` <span class="pill">default</span>` : ""}</td>
              <td>${(r.tags || []).length ? r.tags.map((t) => `<span class="pill">${escapeHtml(t)}</span>`).join(" ") : `<span class="tertiary">-</span>`}</td>
              <td class="mono muted" style="word-break:break-all;">${escapeHtml(r.path)}</td>
              <td>${statusBadge(r.exists ? "ok" : "failed", r.exists ? "exists" : "missing")}</td>
            </tr>`).join("")}
        </tbody>
      </table>` : `<div class="tertiary" style="padding:12px 0;">No resumes configured.</div>`;

    // Candidate Profile Inspector
    const prof = data.profile;
    const pBody = $("sys-profile-body");
    if (!prof) {
      $("sys-profile-path").textContent = "";
      pBody.innerHTML = `<div class="muted" style="padding:14px;">${escapeHtml(data.profile_error || "Profile unavailable.")}</div>`;
      return;
    }
    $("sys-profile-path").textContent = prof.path || "";
    const p = prof.personal || {};
    const wa = prof.work_authorization || {};
    const edu = prof.education || [];
    const exp = prof.experience || [];
    const proj = prof.projects || [];
    const skills = prof.skills || [];
    const cqa = prof.custom_qa || {};

    pBody.innerHTML = `
      <details class="profile-section" open>
        <summary><span>Personal</span><span class="mono tertiary">${escapeHtml(p.email || "")}</span></summary>
        <div class="profile-section-body kv-list">
          <div class="kv-row"><span class="kv-key">Full Name</span><span class="kv-val">${escapeHtml(p.full_name)}</span></div>
          <div class="kv-row"><span class="kv-key">Email / Phone</span><span class="kv-val mono">${escapeHtml(p.email)} · ${escapeHtml(p.phone)}</span></div>
          <div class="kv-row"><span class="kv-key">Location</span><span class="kv-val">${escapeHtml([p.city, p.state, p.country].filter(Boolean).join(", "))}</span></div>
          <div class="kv-row"><span class="kv-key">Links</span><span class="kv-val mono">${escapeHtml([p.github_url, p.linkedin_url, p.portfolio_url].filter(Boolean).join(" | ") || "-")}</span></div>
          <div class="kv-row"><span class="kv-key">Work Auth</span><span class="kv-val">${escapeHtml(wa.authorized_country || "-")} · Sponsorship: ${wa.requires_sponsorship ? "yes" : "no"} · Relocate: ${wa.willing_to_relocate ? "yes" : "no"} · Avail: ${escapeHtml(wa.availability || "-")}</span></div>
        </div>
      </details>

      <details class="profile-section">
        <summary><span>Education</span><span class="mono tertiary">${edu.length}</span></summary>
        <div class="profile-section-body">
          ${edu.map((e) => `<div class="profile-entry"><strong>${escapeHtml(e.institution)}</strong> — ${escapeHtml(e.degree)} in ${escapeHtml(e.major)} (${e.start_year}–${e.graduation_year})${e.gpa != null ? ` · GPA ${e.gpa}/${e.gpa_scale || ""}` : ""}</div>`).join("") || "None"}
        </div>
      </details>

      <details class="profile-section">
        <summary><span>Experience</span><span class="mono tertiary">${exp.length}</span></summary>
        <div class="profile-section-body">
          ${exp.map((x) => `<div class="profile-entry"><strong>${escapeHtml(x.role)}</strong> · ${escapeHtml(x.company)} <span class="mono tertiary">(${escapeHtml(x.start_date)} – ${escapeHtml(x.end_date)})</span>${(x.highlights || []).length ? `<div style="margin-top:4px;">${x.highlights.map((h) => `• ${escapeHtml(h)}`).join("<br>")}</div>` : ""}</div>`).join("") || "None"}
        </div>
      </details>

      <details class="profile-section">
        <summary><span>Projects</span><span class="mono tertiary">${proj.length}</span></summary>
        <div class="profile-section-body">
          ${proj.map((pr) => `<div class="profile-entry"><strong>${escapeHtml(pr.name)}</strong> ${(pr.tech_stack || []).map((t) => `<span class="pill pill-mono">${escapeHtml(t)}</span>`).join(" ")}<div style="margin-top:4px;">${escapeHtml(pr.summary)}</div></div>`).join("") || "None"}
        </div>
      </details>

      <details class="profile-section">
        <summary><span>Skills</span><span class="mono tertiary">${skills.length}</span></summary>
        <div class="profile-section-body"><div class="chip-row">${skills.map((s) => `<span class="pill">${escapeHtml(s)}</span>`).join("") || "None"}</div></div>
      </details>

      <details class="profile-section">
        <summary><span>Custom Q&amp;A</span><span class="mono tertiary">${Object.keys(cqa).length}</span></summary>
        <div class="profile-section-body kv-list">
          ${Object.entries(cqa).map(([k, v]) => `<div class="kv-row"><span class="kv-key mono">${escapeHtml(k)}</span><span class="kv-val">${escapeHtml(v)}</span></div>`).join("") || `<div class="tertiary">None</div>`}
        </div>
      </details>
    `;
  }

  // -------------------------------------------------------------------------
  // Ctrl+K Command Palette & Lightbox
  // -------------------------------------------------------------------------

  function buildPaletteItems(query) {
    const q = String(query || "").trim().toLowerCase();
    const base = [
      { group: "Views", label: "Go to Live Run", sub: "Execution console", action: () => switchView("live") },
      { group: "Views", label: "Go to Applications", sub: "Tracked history", action: () => switchView("applications") },
      { group: "Views", label: "Go to Queue", sub: "Batch URLs", action: () => switchView("queue") },
      { group: "Views", label: "Go to Q&A Memory", sub: "Learned answers", action: () => switchView("qa") },
      { group: "Views", label: "Go to Profile & System", sub: "Routing & sessions", action: () => switchView("system") },
      { group: "Actions", label: "New Application (focus URL bar)", sub: "Shortcut: N", action: focusLaunchUrl },
      { group: "Actions", label: `Switch to ${state.theme === "dark" ? "Light" : "Dark"} Theme`, sub: "Appearance", action: toggleTheme },
      { group: "Actions", label: "Export Applications CSV", sub: "Download file", action: () => { window.location.href = "/api/applications/export.csv"; } },
    ];
    for (const app of (state.applications || []).slice(0, 12)) {
      const title = [app.company, app.role_title].filter(Boolean).join(" — ") || `Application #${app.id}`;
      base.push({
        group: "Recent Applications",
        label: title,
        sub: `#${app.id} · ${app.status}`,
        action: () => {
          switchView("applications");
          openDrawer(app.id);
        },
      });
    }
    if (!q) return base;
    return base.filter((it) => it.label.toLowerCase().includes(q) || it.sub.toLowerCase().includes(q));
  }

  function renderPalette() {
    const list = $("palette-list");
    const items = buildPaletteItems($("palette-input").value);
    state.paletteItems = items;
    if (state.paletteIndex >= items.length) state.paletteIndex = 0;

    if (!items.length) {
      list.innerHTML = `<div class="table-empty" style="padding:20px;">No matching commands.</div>`;
      return;
    }

    let html = "";
    let lastGroup = "";
    items.forEach((it, idx) => {
      if (it.group !== lastGroup) {
        lastGroup = it.group;
        html += `<div class="palette-group-label">${escapeHtml(lastGroup)}</div>`;
      }
      html += `
        <button type="button" class="palette-item ${idx === state.paletteIndex ? "active" : ""}" data-pidx="${idx}">
          <span class="palette-item-left">${escapeHtml(it.label)}</span>
          <span class="palette-item-sub mono">${escapeHtml(it.sub)}</span>
        </button>`;
    });
    list.innerHTML = html;
    list.querySelectorAll("[data-pidx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const picked = state.paletteItems[Number(btn.dataset.pidx)];
        closePalette();
        if (picked) picked.action();
      });
    });
  }

  function openPalette() {
    state.paletteOpen = true;
    state.paletteIndex = 0;
    $("palette-input").value = "";
    $("palette-scrim").classList.remove("hidden");
    renderPalette();
    setTimeout(() => $("palette-input").focus(), 10);
  }

  function closePalette() {
    state.paletteOpen = false;
    $("palette-scrim").classList.add("hidden");
  }

  function focusLaunchUrl() {
    switchView("live");
    setTimeout(() => $("launch-url").focus(), 20);
  }

  function openLightbox(src) {
    $("lightbox-img").src = src;
    $("lightbox-scrim").classList.remove("hidden");
  }

  function closeLightbox() {
    $("lightbox-scrim").classList.add("hidden");
    $("lightbox-img").src = "";
  }

  // -------------------------------------------------------------------------
  // Event Listeners & Boot
  // -------------------------------------------------------------------------

  function bindEvents() {
    $("theme-toggle").addEventListener("click", toggleTheme);
    $("sidebar-toggle").addEventListener("click", () => applySidebarCollapsed(!state.sidebarCollapsed));
    $("palette-trigger").addEventListener("click", openPalette);
    $("global-run-pill").addEventListener("click", () => switchView("live"));
    $("new-app-btn").addEventListener("click", focusLaunchUrl);

    document.querySelectorAll(".nav-item").forEach((btn) => {
      btn.addEventListener("click", () => switchView(btn.dataset.view));
    });

    // Launch strip & Advanced popover
    $("advanced-toggle").addEventListener("click", () => {
      const pop = $("advanced-popover");
      const open = pop.classList.toggle("hidden");
      $("advanced-toggle").setAttribute("aria-expanded", String(!open));
    });
    document.addEventListener("click", (e) => {
      const pop = $("advanced-popover");
      const tog = $("advanced-toggle");
      if (!pop.classList.contains("hidden") && !pop.contains(e.target) && !tog.contains(e.target)) {
        pop.classList.add("hidden");
        tog.setAttribute("aria-expanded", "false");
      }
    });

    $("launch-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const url = $("launch-url").value.trim();
      if (!url) return;
      const maxStepsRaw = $("adv-max-steps").value.trim();
      startRun({
        url,
        resume_label: $("launch-resume").value || null,
        provider: $("adv-provider").value || null,
        model: $("adv-model").value.trim() || null,
        max_steps: maxStepsRaw ? Number(maxStepsRaw) : null,
        force: $("adv-force").checked,
      });
    });

    $("launch-abort-btn").addEventListener("click", abortActiveRun);

    // Action banner
    $("action-send-btn").addEventListener("click", () => {
      const val = $("action-input").value;
      sendPromptResponse(val.trim() === "" ? "done" : val.trim());
    });
    $("action-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        const val = $("action-input").value;
        sendPromptResponse(val.trim() === "" ? "done" : val.trim());
      }
    });
    $("action-done-btn").addEventListener("click", () => sendPromptResponse("done"));
    $("action-skip-btn").addEventListener("click", () => sendPromptResponse("skip"));
    $("action-abort-btn").addEventListener("click", () => sendPromptResponse("abort"));

    // Log utilities
    $("log-filter").addEventListener("input", (e) => {
      state.logFilter = e.target.value;
      renderLogStream();
    });
    $("autoscroll-btn").addEventListener("click", () => {
      state.autoScroll = !state.autoScroll;
      $("autoscroll-btn").textContent = `Auto-scroll: ${state.autoScroll ? "On" : "Off"}`;
    });
    $("copy-logs-btn").addEventListener("click", () => {
      const text = state.run.events.map((ev) => {
        const f = formatEventRow(ev);
        return `[${f.time}] ${f.tag} ${f.text}`;
      }).join("\n");
      copyText(text, "Logs copied");
    });
    $("clear-logs-btn").addEventListener("click", () => {
      state.run.events = [];
      renderLogStream();
    });
    $("idle-paste-btn").addEventListener("click", focusLaunchUrl);
    $("idle-run-queue-btn").addEventListener("click", () => {
      const next = state.queue.find((q) => q.status === "pending");
      if (!next) return;
      $("launch-url").value = next.raw_url;
      startRun({
        url: next.raw_url,
        resume_label: $("launch-resume").value || null,
        queue_item_id: next.id,
        force: true,
      });
    });

    // Applications filters
    let searchTimer = null;
    $("apps-search").addEventListener("input", (e) => {
      state.appsSearch = e.target.value;
      clearTimeout(searchTimer);
      searchTimer = setTimeout(loadApplications, 160);
    });
    $("apps-status-filter").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.appsStatusFilter = btn.dataset.status || "";
        $("apps-status-filter").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        loadApplications();
      });
    });

    // Drawer
    $("drawer-scrim").addEventListener("click", closeDrawer);
    $("drawer-close-btn").addEventListener("click", closeDrawer);
    $("drawer-save-btn").addEventListener("click", saveDrawerUpdate);
    document.querySelectorAll(".drawer-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        state.drawerTab = tab.dataset.dtab;
        document.querySelectorAll(".drawer-tab").forEach((t) => t.classList.toggle("active", t === tab));
        renderDrawerTabContent();
      });
    });

    // Queue
    $("queue-toggle-add").addEventListener("click", () => {
      $("queue-add-panel").classList.toggle("hidden");
      if (!$("queue-add-panel").classList.contains("hidden")) $("queue-urls-input").focus();
    });
    $("queue-add-submit").addEventListener("click", enqueueUrls);
    $("queue-clear-done-btn").addEventListener("click", async () => {
      try {
        const res = await api("/api/queue/clear", {
          method: "POST",
          body: JSON.stringify({ only_done: true }),
        });
        toast(`Cleared ${res.removed || 0} finished item(s)`, "ok");
        loadQueue();
      } catch (err) {
        toast(err.message, "error");
      }
    });

    // Q&A
    let qaTimer = null;
    $("qa-search").addEventListener("input", (e) => {
      state.qaSearch = e.target.value;
      clearTimeout(qaTimer);
      qaTimer = setTimeout(loadQA, 160);
    });
    $("qa-scope-filter").querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.qaScopeFilter = btn.dataset.scope || "all";
        $("qa-scope-filter").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
        loadQA();
      });
    });
    $("qa-toggle-add").addEventListener("click", () => {
      $("qa-form-title").textContent = "Add Q&A Memory Entry";
      $("qa-field-key").value = "";
      $("qa-scope").value = "global";
      $("qa-company").value = "";
      $("qa-question").value = "";
      $("qa-answer").value = "";
      $("qa-form-panel").classList.remove("hidden");
      $("qa-field-key").focus();
    });
    $("qa-cancel-btn").addEventListener("click", () => $("qa-form-panel").classList.add("hidden"));
    $("qa-save-btn").addEventListener("click", saveQAEntry);

    // Clear all sessions
    $("clear-all-sessions-btn").addEventListener("click", async () => {
      if (!window.confirm("Clear ALL saved browser session cookies?")) return;
      try {
        const res = await api("/api/sessions", { method: "DELETE" });
        toast(`Cleared ${res.removed || 0} cookie(s)`, "ok");
        loadOverview();
      } catch (err) {
        toast(err.message, "error");
      }
    });

    // Palette
    $("palette-scrim").addEventListener("click", (e) => {
      if (e.target === $("palette-scrim")) closePalette();
    });
    $("palette-input").addEventListener("input", () => {
      state.paletteIndex = 0;
      renderPalette();
    });
    $("palette-input").addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        state.paletteIndex = Math.min(state.paletteItems.length - 1, state.paletteIndex + 1);
        renderPalette();
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        state.paletteIndex = Math.max(0, state.paletteIndex - 1);
        renderPalette();
      } else if (e.key === "Enter") {
        e.preventDefault();
        const picked = state.paletteItems[state.paletteIndex];
        closePalette();
        if (picked) picked.action();
      }
    });

    // Lightbox
    $("lightbox-scrim").addEventListener("click", (e) => {
      if (e.target === $("lightbox-scrim")) closeLightbox();
    });

    // Global keyboard shortcuts
    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        if (state.paletteOpen) closePalette();
        else openPalette();
        return;
      }
      if (e.key === "Escape") {
        if (!$("lightbox-scrim").classList.contains("hidden")) closeLightbox();
        else if (state.paletteOpen) closePalette();
        else if (state.drawerAppId !== null) closeDrawer();
        else if (!$("advanced-popover").classList.contains("hidden")) {
          $("advanced-popover").classList.add("hidden");
        }
        return;
      }
      const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : "";
      const isTyping = tag === "input" || tag === "textarea" || tag === "select" || (e.target && e.target.isContentEditable);
      if (!isTyping && !e.ctrlKey && !e.metaKey && !e.altKey && e.key.toLowerCase() === "n") {
        e.preventDefault();
        focusLaunchUrl();
      }
    });
  }

  function boot() {
    applyTheme(state.theme);
    try {
      applySidebarCollapsed(localStorage.getItem("applypilot.sidebarCollapsed") === "1");
    } catch (_) {}
    bindEvents();
    loadOverview();
    loadStats();
    loadApplications();
    loadQueue();
    loadRunState();
  }

  boot();
})();
