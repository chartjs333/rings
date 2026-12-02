(() => {
  const TOKEN = window.__RINGS_TOKEN__ || "";
  let lastLogSeq = 0;
  let configLoaded = false;
  let allPatients = [];
  let activeFilter = "all";
  let lastCohortKey = "";
  let currentPreset = "balanced";
  let latestImportReport = null;

  const $ = (id) => document.getElementById(id);

  function showAlert(msg, kind = "info") {
    const box = $("alertBox");
    if (!msg) {
      box.classList.add("hidden");
      return;
    }
    box.className = `alert alert-${kind}`;
    box.textContent = msg;
    box.classList.remove("hidden");
  }

  async function apiGet(url) {
    const res = await fetch(url, { cache: "no-store" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function apiPost(url, body = {}) {
    const res = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Rings-Token": TOKEN,
      },
      body: JSON.stringify(body),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  function populateConfigForm(cfg) {
    $("cfgManifest").value = cfg.manifest || "";
    $("cfgGraph").value = cfg.graph || "";
    $("cfgCoords").value = cfg.coordinates || "";
    $("cfgOutDir").value = cfg.out_dir || "";
    $("cfgTempDir").value = cfg.temp_dir || "";
    $("cfgAnalysisDir").value = cfg.analysis_dir || "";
    $("cfgImportSrc").value = cfg.import_src_dir || "";
    $("cfgMode").value = cfg.mode || "batch_fused";
    $("cfgThreads").value = cfg.threads ?? 16;
    $("cfgBatchSize").value = cfg.batch_size ?? 4;
    $("cfgFuseK").value = String(cfg.fuse_k ?? 2);
    $("cfgWaveSize").value = cfg.wave_size ?? 8;
    $("cfgXmx").value = cfg.xmx || "6g";
    $("cfgCkptSec").value = cfg.checkpoint_every_sec ?? 120;
    $("cfgProgSec").value = cfg.progress_every_sec ?? 5;
    $("cfgCoolPats").value = cfg.cooldown_every_patients ?? 4;
    $("cfgCoolMins").value = cfg.cooldown_every_minutes ?? 0;
    $("cfgCoolSec").value = cfg.cooldown_seconds ?? 180;
    $("cfgLimit").value = cfg.limit ?? 0;
    $("cfgCollectMetrics").checked = !!cfg.collect_metrics;
    $("cfgSaveCandIds").checked = !!cfg.save_candidate_ids;
    $("cfgLiveViz").checked = !!cfg.enable_live_viz;
    $("cfgLivePort").value = cfg.live_port ?? 8765;
    $("cfgAllowMissing").checked = !!cfg.allow_missing_metrics;
    highlightPreset(cfg.preset || "balanced");
  }

  function readConfigForm() {
    return {
      preset: currentPreset,
      manifest: $("cfgManifest").value.trim(),
      graph: $("cfgGraph").value.trim(),
      coordinates: $("cfgCoords").value.trim(),
      out_dir: $("cfgOutDir").value.trim(),
      temp_dir: $("cfgTempDir").value.trim(),
      analysis_dir: $("cfgAnalysisDir").value.trim(),
      import_src_dir: $("cfgImportSrc").value.trim(),
      mode: $("cfgMode").value,
      threads: Number($("cfgThreads").value || 16),
      batch_size: Number($("cfgBatchSize").value || 4),
      fuse_k: Number($("cfgFuseK").value || 2),
      wave_size: Number($("cfgWaveSize").value || 8),
      xmx: $("cfgXmx").value.trim() || "6g",
      checkpoint_every_sec: Number($("cfgCkptSec").value || 0),
      progress_every_sec: Number($("cfgProgSec").value || 5),
      cooldown_every_patients: Number($("cfgCoolPats").value || 0),
      cooldown_every_minutes: Number($("cfgCoolMins").value || 0),
      cooldown_seconds: Number($("cfgCoolSec").value || 0),
      limit: Number($("cfgLimit").value || 0),
      collect_metrics: $("cfgCollectMetrics").checked,
      save_candidate_ids: $("cfgSaveCandIds").checked,
      enable_live_viz: $("cfgLiveViz").checked,
      live_port: Number($("cfgLivePort").value || 8765),
      allow_missing_metrics: $("cfgAllowMissing").checked,
    };
  }

  function highlightPreset(name) {
    currentPreset = name;
    document.querySelectorAll(".preset-card").forEach((el) => {
      el.classList.toggle("active", el.dataset.preset === name);
    });
  }

  function formatStatusPill(st) {
    const map = {
      idle: ["Готов к запуску", "pill-idle"],
      starting: ["Запуск JVM и графа...", "pill-running"],
      running: ["Идёт расчёт", "pill-running"],
      pausing: ["Сохранение чекпоинта...", "pill-paused"],
      paused: ["На паузе (0% CPU)", "pill-paused"],
      cooldown: ["Охлаждение (0% CPU)", "pill-cooldown"],
      stopping: ["Безопасная остановка...", "pill-stopping"],
      finished: ["Расчёт завершён", "pill-finished"],
      error: ["Ошибка (см. журнал)", "pill-error"],
    };
    const [text, cls] = map[st] || [st, "pill-idle"];
    const pill = $("statusPill");
    pill.textContent = text;
    pill.className = `pill ${cls}`;
  }

  function renderDisks(disks) {
    const wrap = $("diskBadges");
    wrap.innerHTML = "";
    const seen = new Set();
    for (const [label, info] of [
      ["Результаты", disks.out],
      ["Система", disks.system],
    ]) {
      if (!info || seen.has(info.drive)) continue;
      seen.add(info.drive);
      const chip = document.createElement("span");
      chip.className = "disk-chip" + (info.free_gb < 1.0 ? " low" : "");
      chip.textContent = `${label} (${info.drive}): свободно ${info.free_gb} ГБ`;
      wrap.appendChild(chip);
    }
  }

  function renderStatus(data) {
    if (!configLoaded) {
      populateConfigForm(data.config);
      configLoaded = true;
    }
    $("psPreview").textContent = data.powershell_preview || "";
    renderDisks(data.disks || {});
    formatStatusPill(data.run_state);

    // Path checks
    const pc = data.paths_check || {};
    $("chkManifest").textContent = pc.manifest ? "✓ найден" : "✕ не найден";
    $("chkManifest").className = "chk " + (pc.manifest ? "chk-ok" : "chk-bad");
    $("chkGraph").textContent = pc.graph ? "✓ найден" : "✕ не найден";
    $("chkGraph").className = "chk " + (pc.graph ? "chk-ok" : "chk-bad");
    $("chkCoords").textContent = pc.coordinates ? "✓ найден" : "✕ не найден";
    $("chkCoords").className = "chk " + (pc.coordinates ? "chk-ok" : "chk-bad");

    const pathsOk = pc.manifest && pc.graph && !!data.config.out_dir;
    const pb = $("pathsStatusBadge");
    pb.textContent = pathsOk ? "Пути готовы ✓" : "Нужно указать пути";
    pb.className = "badge " + (pathsOk ? "badge-ok" : "badge-warn");

    // Cohort summary
    const coh = data.cohort || { total: 0, done_total: 0, with_checkpoint: 0, pending: 0, groups: {} };
    const pct = coh.total > 0 ? ((100 * coh.done_total) / coh.total).toFixed(1) : "0.0";
    $("cohortHeadline").textContent = `Прогресс когорты: ${coh.done_total} / ${coh.total} пациентов (${pct}%)`;
    const subParts = [];
    if (coh.with_checkpoint > 0) subParts.push(`в работе с чекпоинтом: ${coh.with_checkpoint}`);
    if (coh.done_maps_only > 0) subParts.push(`только карты (без метрик): ${coh.done_maps_only}`);
    if (data.cohort_eta && data.running) subParts.push(`оценка до завершения когорты: ${data.cohort_eta}`);
    if (!subParts.length) {
      subParts.push(coh.total > 0 ? "Автоматическое сохранение каждого пациента и авто-восстановление включены" : "Укажите manifest.json в настройках");
    }
    $("cohortSub").textContent = subParts.join(" · ");
    $("cohortBar").style.width = `${Math.min(100, Number(pct))}%`;

    const gp = $("groupPills");
    gp.innerHTML = "";
    for (const [grp, st] of Object.entries(coh.groups || {})) {
      const el = document.createElement("span");
      el.className = "gpill";
      el.textContent = `${grp}: ${st.done}/${st.total}`;
      gp.appendChild(el);
    }

    // Active live progress box
    const lp = data.live_progress;
    const showLive = data.running || data.run_state === "paused" || data.run_state === "cooldown";
    $("liveBox").classList.toggle("hidden", !showLive);
    if (showLive) {
      $("liveTag").textContent = data.run_state === "paused" ? "ПАУЗА 0% CPU" : (data.run_state === "cooldown" ? "ОХЛАЖДЕНИЕ" : "РАСЧЁТ");
      $("liveLabel").textContent = (lp && lp.label) || data.active_label || "Подготовка графа FlyWire и EEG...";
      if (lp) {
        $("liveMs").textContent = `${Math.round(lp.avg_ms)} / ${lp.total_ms} ms (${lp.pct.toFixed(1)}%, min=${lp.min_ms}, max=${lp.max_ms})`;
        $("liveSpeed").textContent = `${lp.speed.toFixed(4)} pat-s/s`;
        $("liveEta").textContent = `ETA: ${lp.eta}`;
        $("liveHeap").textContent = `Heap: ${Math.round(lp.heap_mb)} МБ`;
        $("liveBar").style.width = `${Math.min(100, lp.pct)}%`;
        $("liveChannels").textContent = `Активные каналы: ${lp.active_ch}/${lp.total_ch}`;
      } else {
        $("liveMs").textContent = "Инициализация...";
        $("liveBar").style.width = "0%";
      }
      $("liveCkpt").textContent = data.last_checkpoint ? `Чекпоинт: ${data.last_checkpoint}` : "Чекпоинт: ожидается";
      $("liveSaved").textContent = data.last_saved ? `Сохранён: ${data.last_saved}` : "";
    }

    // Cooldown box
    const inCool = data.run_state === "cooldown" && !!data.cooldown_info;
    $("cooldownBox").classList.toggle("hidden", !inCool);
    if (inCool) $("cooldownText").textContent = data.cooldown_info;

    // Buttons visibility
    const isRunning = !!data.running;
    const isPaused = isRunning && (data.run_state === "paused" || data.run_state === "pausing" || data.pause_file_exists);
    $("btnStart").classList.toggle("hidden", isRunning);
    $("btnStart").disabled = !pathsOk;
    $("btnStart").textContent = (coh.done_total > 0 || coh.with_checkpoint > 0)
      ? "▶ Продолжить расчёт (авто-резюм)"
      : "▶ Запустить расчёт";

    $("btnPause").classList.toggle("hidden", !isRunning || isPaused || data.run_state === "stopping");
    $("btnResume").classList.toggle("hidden", !isRunning || !isPaused || data.run_state === "stopping");
    $("btnStop").classList.toggle("hidden", !isRunning);
    $("btnStop").disabled = data.run_state === "stopping";
    $("btnPlayer").classList.toggle("hidden", !data.live_viz_url);

    // Disable preset cards while running
    document.querySelectorAll(".preset-card").forEach((el) => { el.disabled = isRunning; });

    if (data.last_error && data.run_state === "error") {
      showAlert(`Ошибка расчёта: ${data.last_error}`, "err");
    }

    // Append new logs
    if (Array.isArray(data.logs) && data.logs.length > 0) {
      const logEl = $("logView");
      const frag = data.logs.map((x) => `[${x.ts}] ${x.line}`).join("\n") + "\n";
      logEl.textContent += frag;
      if (logEl.textContent.length > 250000) {
        logEl.textContent = logEl.textContent.slice(-200000);
      }
      if ($("chkAutoScroll").checked) {
        logEl.scrollTop = logEl.scrollHeight;
      }
      lastLogSeq = data.log_seq;
    }

    // Render group analysis summary if updated
    if (data.analysis_busy) {
      $("analysisBadge").textContent = "Выполняется...";
      $("analysisBadge").className = "badge badge-warn";
      $("btnAnalyze").disabled = true;
    } else {
      $("btnAnalyze").disabled = false;
      if (data.analysis_error) {
        $("analysisBadge").textContent = "Ошибка";
        $("analysisBadge").className = "badge badge-err";
        $("analysisResultBox").classList.remove("hidden");
        $("analysisResultBox").innerHTML = `<div class="alert alert-err">${escapeHtml(data.analysis_error)}</div>`;
      } else if (data.analysis_summary) {
        $("analysisBadge").textContent = "Готов ✓";
        $("analysisBadge").className = "badge badge-ok";
        renderAnalysisSummary(data.analysis_summary);
      }
    }

    // Refresh patient table when cohort counters change
    const cKey = `${coh.total}:${coh.done_full}:${coh.done_maps_only}:${coh.with_checkpoint}`;
    if (cKey !== lastCohortKey) {
      lastCohortKey = cKey;
      refreshPatients();
    }
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderPatientsTable() {
    const q = ($("patientSearch").value || "").trim().toLowerCase();
    const tbody = $("patientsBody");
    const filtered = allPatients.filter((p) => {
      if (q && !p.patient_id.toLowerCase().includes(q) && !p.group.toLowerCase().includes(q)) return false;
      if (activeFilter === "done") return p.status === "done_full" || p.status === "done_maps_only";
      if (activeFilter === "checkpoint") return p.status === "checkpoint";
      if (activeFilter === "pending") return p.status === "pending";
      if (activeFilter === "Wildtype" || activeFilter === "Heterozygous") return p.group === activeFilter;
      return true;
    });
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="7" class="muted center">Нет пациентов по выбранному фильтру</td></tr>`;
      return;
    }
    tbody.innerHTML = filtered.map((p) => {
      let stHtml = `<span class="st-pend">⏳ В очереди</span>`;
      if (p.status === "done_full") {
        stHtml = `<span class="st-done">✓ Готов (полный${p.imported ? ", импорт" : ""})</span>`;
      } else if (p.status === "done_maps_only") {
        stHtml = `<span class="st-maps">✓ Карта готова (без метрик)</span>`;
      } else if (p.status === "checkpoint") {
        stHtml = `<span class="st-ckpt">💾 Чекпоинт: ${p.ckpt_pct}% (${p.ckpt_avg_ms}/${p.steps} мс)</span>`;
      }
      return `<tr>
        <td>${p.index}</td>
        <td><code>${escapeHtml(p.patient_id)}</code></td>
        <td>${escapeHtml(p.group)}</td>
        <td>${stHtml}</td>
        <td>${p.responders !== null ? p.responders : "—"}</td>
        <td>${p.candidates !== null ? p.candidates : "—"}</td>
        <td>${p.compute_seconds !== null ? `${p.compute_seconds} с` : "—"}</td>
      </tr>`;
    }).join("");
  }

  async function refreshPatients() {
    try {
      const data = await apiGet("/api/patients");
      allPatients = data.patients || [];
      renderPatientsTable();
    } catch (_) {}
  }

  function renderImportReport(rep) {
    latestImportReport = rep;
    const box = $("importResultBox");
    box.classList.remove("hidden");
    const badge = $("importBadge");
    badge.textContent = `Найдено: ${rep.found_in_source}, перенесено: ${rep.imported_count}`;
    badge.className = "badge " + (rep.found_in_source > 0 ? "badge-ok" : "badge-warn");

    if (!rep.patients || !rep.patients.length) {
      $("importTableWrap").innerHTML = `<p class="muted">В указанной папке не найдено подходящих результатов из manifest.json.</p>`;
      return;
    }
    const rows = rep.patients.map((p) => {
      const sha = p.drive_sha256_verified ? "✓ SHA-256" : "✕";
      const miss = (p.missing_optional || []).join("; ") || (p.reasons || []).join("; ") || "Все поля на месте";
      return `<tr>
        <td><code>${escapeHtml(p.patient_id)}</code></td>
        <td>${escapeHtml(p.group)}</td>
        <td><strong>${escapeHtml(p.status)}</strong></td>
        <td>${sha}</td>
        <td>${p.responders ?? "—"}</td>
        <td>${escapeHtml(miss)}</td>
        <td>${p.copied ? "✓ Скопировано" : "—"}</td>
      </tr>`;
    }).join("");
    $("importTableWrap").innerHTML = `
      <table class="data-table">
        <thead><tr><th>ID</th><th>Группа</th><th>Статус</th><th>ЭЭГ SHA-256</th><th>Откликов</th><th>Примечание</th><th>Действие</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  function renderAnalysisSummary(s) {
    const box = $("analysisResultBox");
    box.classList.remove("hidden");
    const topRows = (s.top10_pairs || []).map((r) => `
      <tr>
        <td>${escapeHtml(r.channel)}</td>
        <td><code>${escapeHtml(r.flywire_id)}</code></td>
        <td>${r.wt_responders}/${s.n_wt}</td>
        <td>${r.het_responders}/${s.n_het}</td>
        <td>${Number(r.fisher_p).toExponential(2)}</td>
        <td>${Number(r.fdr_q_active).toFixed(4)}</td>
      </tr>`).join("");
    box.innerHTML = `
      <div class="stats-grid">
        <div class="stat-tile"><div class="k">Wildtype</div><div class="v">${s.n_wt}</div></div>
        <div class="stat-tile"><div class="k">Heterozygous</div><div class="v">${s.n_het}</div></div>
        <div class="stat-tile"><div class="k">Активных пар</div><div class="v">${s.active_pairs_tested}</div></div>
        <div class="stat-tile"><div class="k">Fisher p &lt; 0.05</div><div class="v">${s.pairs_fisher_p_lt_0_05}</div></div>
        <div class="stat-tile"><div class="k">FDR q &lt; 0.05</div><div class="v">${s.pairs_fdr_active_q_lt_0_05}</div></div>
        <div class="stat-tile"><div class="k">Мин. p</div><div class="v">${s.min_fisher_p != null ? Number(s.min_fisher_p).toExponential(2) : "—"}</div></div>
      </div>
      ${topRows ? `<table class="data-table"><thead><tr><th>Канал</th><th>FlyWire ID</th><th>WT</th><th>Het</th><th>Fisher p</th><th>FDR q</th></tr></thead><tbody>${topRows}</tbody></table>` : ""}
    `;
  }

  async function poll() {
    try {
      const data = await apiGet(`/api/status?since_log=${lastLogSeq}`);
      renderStatus(data);
    } catch (err) {
      $("statusPill").textContent = "Нет связи с сервером";
      $("statusPill").className = "pill pill-error";
    }
  }

  // Event bindings
  document.querySelectorAll(".preset-card").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const preset = btn.dataset.preset;
      highlightPreset(preset);
      try {
        const res = await apiPost("/api/config", { ...readConfigForm(), preset, apply_preset: true });
        populateConfigForm(res.config);
        $("psPreview").textContent = res.powershell_preview;
        showAlert(`Применён режим: ${btn.querySelector(".preset-title").textContent}`, "ok");
      } catch (err) {
        showAlert(err.message, "err");
      }
    });
  });

  $("btnSaveConfig").addEventListener("click", async () => {
    try {
      const res = await apiPost("/api/config", readConfigForm());
      populateConfigForm(res.config);
      $("psPreview").textContent = res.powershell_preview;
      $("saveHint").textContent = "Сохранено ✓";
      setTimeout(() => { $("saveHint").textContent = ""; }, 2500);
      lastCohortKey = "";
      poll();
    } catch (err) {
      showAlert(err.message, "err");
    }
  });

  $("btnStart").addEventListener("click", async () => {
    try {
      showAlert("Запуск расчёта...", "info");
      await apiPost("/api/start", readConfigForm());
      showAlert("Расчёт запущен. Все завершённые пациенты и чекпоинты сохраняются автоматически.", "ok");
      poll();
    } catch (err) {
      showAlert(err.message, "err");
    }
  });

  $("btnPause").addEventListener("click", async () => {
    try {
      await apiPost("/api/pause");
      showAlert("Пауза запрошена: текущий шаг завершится за <1 с, запишется чекпоинт и CPU перейдёт в 0%.", "info");
      poll();
    } catch (err) {
      showAlert(err.message, "err");
    }
  });

  $("btnResume").addEventListener("click", async () => {
    try {
      await apiPost("/api/resume");
      showAlert("Пауза снята — расчёт продолжается из оперативной памяти.", "ok");
      poll();
    } catch (err) {
      showAlert(err.message, "err");
    }
  });

  $("btnStop").addEventListener("click", async () => {
    if (!confirm("Безопасно остановить расчёт? Текущий шаг завершится, точный чекпоинт сохранится на диск, и позже вы сможете продолжить с того же места.")) {
      return;
    }
    try {
      await apiPost("/api/stop");
      showAlert("Безопасная остановка запрошена — дождитесь записи чекпоинта (~1–2 с).", "info");
      poll();
    } catch (err) {
      showAlert(err.message, "err");
    }
  });

  $("btnPlayer").addEventListener("click", async () => {
    try {
      const res = await apiPost("/api/player/start");
      window.open(res.url, "_blank", "noopener");
    } catch (err) {
      showAlert(err.message, "err");
    }
  });

  $("btnOpenOut").addEventListener("click", async () => {
    try { await apiPost("/api/open-folder", { which: "out" }); }
    catch (err) { showAlert(err.message, "err"); }
  });

  $("btnOpenAnalysis").addEventListener("click", async () => {
    try { await apiPost("/api/open-folder", { which: "analysis" }); }
    catch (err) { showAlert(err.message, "err"); }
  });

  $("btnImportAudit").addEventListener("click", async () => {
    const src = $("cfgImportSrc").value.trim();
    if (!src) { showAlert("Укажите путь к исходной папке (например, live_demo)", "err"); return; }
    $("btnImportAudit").disabled = true;
    try {
      showAlert("Проверка совместимости и пересчёт SHA-256 по исходным ЭЭГ...", "info");
      const rep = await apiPost("/api/import/audit", { src_dir: src });
      renderImportReport(rep);
      showAlert(`Проверка завершена: найдено ${rep.found_in_source} пациент(ов).`, "ok");
    } catch (err) {
      showAlert(err.message, "err");
    } finally {
      $("btnImportAudit").disabled = false;
    }
  });

  $("btnImportStrict").addEventListener("click", async () => {
    try {
      const rep = await apiPost("/api/import/apply", { src_dir: $("cfgImportSrc").value.trim(), allow_missing_metrics: false });
      renderImportReport(rep);
      lastCohortKey = "";
      poll();
      showAlert(`Перенесено полных результатов: ${rep.imported_count}`, rep.imported_count > 0 ? "ok" : "info");
    } catch (err) {
      showAlert(err.message, "err");
    }
  });

  $("btnImportMapsOnly").addEventListener("click", async () => {
    if (!confirm("Перенести карты отклика (RINGSEGR) без расширенных метрик (first_ms, episodes, max_amp)? Чтобы основной прогон не пересчитывал этих пациентов, включите также галочку «Засчитывать перенесённые карты без расширенных метрик».")) {
      return;
    }
    try {
      const rep = await apiPost("/api/import/apply", { src_dir: $("cfgImportSrc").value.trim(), allow_missing_metrics: true });
      renderImportReport(rep);
      lastCohortKey = "";
      poll();
      showAlert(`Перенесено результатов (включая карты без метрик): ${rep.imported_count}`, "ok");
    } catch (err) {
      showAlert(err.message, "err");
    }
  });

  $("btnAnalyze").addEventListener("click", async () => {
    try {
      await apiPost("/api/analyze");
      showAlert("Групповой статистический анализ запущен...", "info");
      poll();
    } catch (err) {
      showAlert(err.message, "err");
    }
  });

  $("btnCopyPs").addEventListener("click", () => {
    navigator.clipboard?.writeText($("psPreview").textContent || "");
    showAlert("Команда PowerShell скопирована в буфер обмена.", "ok");
  });
  $("btnCopyLog").addEventListener("click", () => {
    navigator.clipboard?.writeText($("logView").textContent || "");
    showAlert("Журнал скопирован в буфер обмена.", "ok");
  });
  $("btnClearLog").addEventListener("click", () => {
    $("logView").textContent = "";
  });

  document.querySelectorAll(".chip").forEach((c) => {
    c.addEventListener("click", () => {
      document.querySelectorAll(".chip").forEach((x) => x.classList.remove("active"));
      c.classList.add("active");
      activeFilter = c.dataset.filter;
      renderPatientsTable();
    });
  });
  $("patientSearch").addEventListener("input", renderPatientsTable);

  poll();
  setInterval(poll, 1500);
})();
