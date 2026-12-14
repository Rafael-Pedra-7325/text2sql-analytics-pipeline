/* SQLPulse Frontend Controller — Text-to-SQL Studio, AutoChart, Benchmark & SQL Guard */

const state = {
  lastResult: null,
  benchmarkLoaded: false,
};

const SANDBOX_PRESETS = {
  cte: `WITH regional_perf AS (
    SELECT
        c.region AS regiao,
        COUNT(o.order_id) AS total_pedidos,
        ROUND(SUM(o.total_amount), 2) AS receita_total,
        ROUND(AVG(o.total_amount), 2) AS ticket_medio
    FROM orders o
    JOIN customers c ON o.customer_id = c.customer_id
    WHERE o.status = 'Concluído'
    GROUP BY c.region
)
SELECT regiao, receita_total, ticket_medio, total_pedidos
FROM regional_perf
ORDER BY receita_total DESC;`,
  drop: `DROP TABLE orders;`,
  inject: `SELECT order_id, total_amount FROM orders LIMIT 5; DELETE FROM customers;`,
  badcol: `SELECT coluna_fantasma, SUM(total_amount) FROM orders GROUP BY coluna_fantasma;`,
};

document.addEventListener("DOMContentLoaded", async () => {
  setupTabs();
  setupStudioEvents();
  setupBenchmarkEvents();
  setupSandboxEvents();

  await loadSchemaAndPrompts();
  const defaultQuery = "Receita e lucro mensal em 2026";
  document.getElementById("nl-query-input").value = defaultQuery;
  await runNaturalQuery(defaultQuery);
});

function setupTabs() {
  const tabs = document.querySelectorAll(".nav-tab");
  tabs.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      tabs.forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });
      if (target === "benchmark" && !state.benchmarkLoaded) {
        runBenchmarkSuite();
      }
    });
  });
}

async function loadSchemaAndPrompts() {
  try {
    const resp = await fetch("/api/schema");
    const data = await resp.json();

    const providerTxt = data.llm_provider
      ? `Motor Híbrido (${data.llm_provider.toUpperCase()} + AST)`
      : "Motor Semântico AST • Zero-Latency";
    document.getElementById("engine-status-text").textContent = `${providerTxt} • Guard Ativo`;

    if (data.overview) {
      const revM = (Number(data.overview.net_revenue || 0) / 1_000_000).toFixed(2);
      document.getElementById("db-mini-stats").innerHTML = `
        <div class="mini-stat">Pedidos: <strong>${data.overview.total_orders}</strong></div>
        <div class="mini-stat">Receita Base: <strong>R$ ${revM}M</strong></div>
        <div class="mini-stat">Janela: <strong>2025–2026</strong></div>
      `;
    }

    const chipsBox = document.getElementById("sample-chips");
    chipsBox.innerHTML = "";
    (data.sample_prompts || []).forEach((item) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip";
      btn.innerHTML = `${escapeHtml(item.label)} <span class="chip-tag">${escapeHtml(item.tag)}</span>`;
      btn.addEventListener("click", () => {
        document.getElementById("nl-query-input").value = item.query;
        document.getElementById("chart-type-select").value = "auto";
        runNaturalQuery(item.query);
      });
      chipsBox.appendChild(btn);
    });

    const schemaGrid = document.getElementById("schema-tables-grid");
    schemaGrid.innerHTML = (data.tables || [])
      .map(
        (t) => `
        <div class="schema-table-box">
          <div class="schema-table-head">
            <strong>${escapeHtml(t.table)}</strong>
            <span class="badge badge-cyan">${t.row_count} rows</span>
          </div>
          <ul class="schema-cols">
            ${t.columns
              .map(
                (c) => `
              <li>
                <span>${c.pk ? "🔑 " : ""}${escapeHtml(c.name)}</span>
                <span class="col-type">${escapeHtml(c.type)}</span>
              </li>`
              )
              .join("")}
          </ul>
        </div>`
      )
      .join("");

    document.getElementById("direct-sql-textarea").value = SANDBOX_PRESETS.cte;
  } catch (err) {
    console.error("Failed loading schema:", err);
  }
}

function setupStudioEvents() {
  const form = document.getElementById("nl-query-form");
  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = document.getElementById("nl-query-input").value.trim();
    if (q) await runNaturalQuery(q);
  });

  document.getElementById("chart-type-select").addEventListener("change", async () => {
    const q = document.getElementById("nl-query-input").value.trim();
    if (q) await runNaturalQuery(q);
  });

  document.getElementById("copy-sql-btn").addEventListener("click", async () => {
    if (!state.lastResult?.sql) return;
    await navigator.clipboard.writeText(state.lastResult.sql);
    const btn = document.getElementById("copy-sql-btn");
    btn.textContent = "✓ Copiado!";
    setTimeout(() => (btn.textContent = "Copiar SQL"), 1400);
  });

  document.getElementById("open-in-sandbox-btn").addEventListener("click", () => {
    if (!state.lastResult?.sql) return;
    document.getElementById("direct-sql-textarea").value = state.lastResult.sql;
    document.querySelector('.nav-tab[data-tab="sandbox"]').click();
  });

  document.getElementById("download-chart-btn").addEventListener("click", () => {
    if (!state.lastResult?.chart_base64) return;
    const link = document.createElement("a");
    link.href = `data:image/png;base64,${state.lastResult.chart_base64}`;
    link.download = `sqlpulse_chart_${Date.now()}.png`;
    link.click();
  });

  document.getElementById("export-csv-btn").addEventListener("click", () => {
    exportCurrentRecordsToCSV();
  });
}

async function runNaturalQuery(queryText) {
  const btn = document.getElementById("run-query-btn");
  const chartType = document.getElementById("chart-type-select").value;
  const errBanner = document.getElementById("studio-error-banner");
  errBanner.classList.add("hidden");

  btn.disabled = true;
  btn.innerHTML = "<span>Processando...</span>";

  try {
    const resp = await fetch("/api/query", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: queryText, mode: "auto", chart_type: chartType }),
    });
    const result = await resp.json();
    renderPipelineOutput(result);
  } catch (err) {
    errBanner.textContent = `Falha de comunicação com a API: ${err.message}`;
    errBanner.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.innerHTML = "<span>Executar Pipeline</span>";
  }
}

function renderPipelineOutput(res) {
  state.lastResult = res;
  const errBanner = document.getElementById("studio-error-banner");

  if (!res.success) {
    errBanner.innerHTML = `<strong>🛡️ Execução Bloqueada / Erro de Validação:</strong> ${escapeHtml(res.error || "Consulta inválida")}`;
    errBanner.classList.remove("hidden");
    document.getElementById("generated-sql-code").textContent = res.sql || "--";
    const badge = document.getElementById("validation-badge");
    badge.textContent = "BLOQUEADO";
    badge.className = "badge badge-rose";
    document.getElementById("query-plan-list").innerHTML = (res.validation?.errors || [res.error])
      .map((e) => `<li style="border-left-color: var(--rose)">${escapeHtml(e)}</li>`)
      .join("");
    return;
  }

  const tm = res.timings_ms || {};
  document.getElementById("telemetry-strip").classList.remove("hidden");
  document.getElementById("t-translate").textContent = `${(tm.translation_ms ?? 0).toFixed(2)} ms`;
  document.getElementById("t-validate").textContent = `${(tm.validation_ms ?? 0).toFixed(2)} ms`;
  document.getElementById("t-execute").textContent = `${(tm.execution_ms ?? 0).toFixed(2)} ms`;
  document.getElementById("t-transform").textContent = `${(tm.transform_ms ?? 0).toFixed(2)} ms`;
  document.getElementById("t-chart").textContent = `${(tm.chart_ms ?? 0).toFixed(2)} ms`;
  document.getElementById("t-total").textContent = `${(tm.total_ms ?? 0).toFixed(1)} ms`;

  const kpiGrid = document.getElementById("kpi-grid");
  kpiGrid.innerHTML = (res.kpis || [])
    .map(
      (k) => `
      <div class="kpi-card">
        <div class="kpi-label">${escapeHtml(k.label)}</div>
        <div class="kpi-value">${escapeHtml(k.value)}</div>
      </div>`
    )
    .join("");

  document.getElementById("chart-card-title").textContent = res.natural_query;
  document.getElementById("chart-type-badge").textContent = `matplotlib • ${res.chart_type}`;
  const viewport = document.getElementById("chart-viewport");
  if (res.chart_base64) {
    viewport.innerHTML = `<img src="data:image/png;base64,${res.chart_base64}" alt="Gráfico Analítico Matplotlib" />`;
  } else {
    viewport.innerHTML = `<div class="empty-placeholder">Resultado escalar / tabular exibido nos KPIs e tabela abaixo.</div>`;
  }

  const insightsBox = document.getElementById("insights-box");
  const insightsList = document.getElementById("insights-list");
  if (res.insights && res.insights.length > 0) {
    insightsList.innerHTML = res.insights.map((i) => `<li>• ${escapeHtml(i)}</li>`).join("");
    insightsBox.classList.remove("hidden");
  } else {
    insightsBox.classList.add("hidden");
  }

  document.getElementById("generated-sql-code").textContent = res.sql;
  const tables = res.validation?.referenced_tables || [];
  document.getElementById("sql-meta-pills").innerHTML = `
    <span class="badge badge-violet">engine: ${escapeHtml(res.engine_used)}</span>
    ${tables.map((t) => `<span class="badge badge-cyan">table: ${escapeHtml(t)}</span>`).join("")}
  `;

  const valBadge = document.getElementById("validation-badge");
  valBadge.textContent = "READ-ONLY VALIDADO";
  valBadge.className = "badge badge-emerald";

  const planSteps = res.validation?.query_plan || [];
  document.getElementById("query-plan-list").innerHTML = planSteps.length
    ? planSteps.map((p) => `<li>PLAN ▸ ${escapeHtml(p)}</li>`).join("")
    : `<li>PLAN ▸ Execução direta validada sem varredura complexa.</li>`;

  renderDataTable(res.columns || [], res.records || []);
}

function renderDataTable(columns, records) {
  document.getElementById("table-row-count").textContent = `${records.length} linhas`;
  const thead = document.querySelector("#results-table thead");
  const tbody = document.querySelector("#results-table tbody");

  if (!columns.length) {
    thead.innerHTML = "";
    tbody.innerHTML = `<tr><td class="empty-placeholder">Sem registros</td></tr>`;
    return;
  }

  thead.innerHTML = `<tr>${columns.map((c) => `<th>${escapeHtml(c)}</th>`).join("")}</tr>`;
  tbody.innerHTML = records
    .slice(0, 150)
    .map(
      (row) =>
        `<tr>${columns
          .map((col) => {
            const val = row[col];
            const isNum = typeof val === "number";
            return `<td class="${isNum ? "num-cell" : ""}">${formatCellValue(val, col)}</td>`;
          })
          .join("")}</tr>`
    )
    .join("");
}

function setupBenchmarkEvents() {
  document.getElementById("run-benchmark-btn").addEventListener("click", () => {
    runBenchmarkSuite();
  });
}

async function runBenchmarkSuite() {
  const btn = document.getElementById("run-benchmark-btn");
  const iterations = Number(document.getElementById("bench-iterations").value || 5);
  btn.disabled = true;
  btn.innerHTML = "<span>Executando Suite...</span>";

  try {
    const resp = await fetch("/api/benchmark", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ iterations, mode: "semantic" }),
    });
    const data = await resp.json();
    state.benchmarkLoaded = true;
    renderBenchmarkReport(data);
  } catch (err) {
    console.error("Benchmark failed:", err);
  } finally {
    btn.disabled = false;
    btn.innerHTML = "<span>▶ Executar Benchmark</span>";
  }
}

function renderBenchmarkReport(data) {
  const s = data.summary;
  document.getElementById("bench-results-area").classList.remove("hidden");

  document.getElementById("bench-kpi-grid").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Acurácia de Execução (EX)</div>
      <div class="kpi-value">${s.execution_accuracy_pct}%</div>
      <div class="kpi-sub">${s.total_cases} casos Gold-SQL</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Taxa de SQL Válido</div>
      <div class="kpi-value">${s.valid_sql_rate_pct}%</div>
      <div class="kpi-sub">100% aprovado no EXPLAIN PLAN</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Consistência Determinística</div>
      <div class="kpi-value">${s.consistency_pct}%</div>
      <div class="kpi-sub">${s.total_executions} execuções SHA-256</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Latência SQL+Pandas (p50)</div>
      <div class="kpi-value">${s.latency_p50_ms} ms</div>
      <div class="kpi-sub">Média: ${s.latency_mean_ms} ms</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Latência de Cauda (p95)</div>
      <div class="kpi-value">${s.latency_p95_ms} ms</div>
      <div class="kpi-sub">Min: ${s.latency_min_ms}ms • Max: ${s.latency_max_ms}ms</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Render AutoChart (p50)</div>
      <div class="kpi-value">${s.chart_render_p50_ms} ms</div>
      <div class="kpi-sub">Matplotlib 150 DPI Headless</div>
    </div>
  `;

  if (data.telemetry_chart_base64) {
    document.getElementById("bench-chart-viewport").innerHTML = `<img src="data:image/png;base64,${data.telemetry_chart_base64}" alt="Benchmark Telemetry Chart" />`;
  }

  document.getElementById("bench-tiers-container").innerHTML = (data.tiers || [])
    .map(
      (t) => `
      <div class="tier-row">
        <div class="tier-row-top">
          <strong>Camada ${escapeHtml(t.tier)}</strong>
          <span class="badge badge-emerald">${t.cases} casos • EX ${t.accuracy_pct}%</span>
        </div>
        <div class="tier-metrics">
          <span>Consistência: <strong>${t.consistency_pct}%</strong></span>
          <span>p50: <strong>${t.p50_ms} ms</strong></span>
          <span>p95: <strong>${t.p95_ms} ms</strong></span>
        </div>
      </div>`
    )
    .join("");

  const tbody = document.querySelector("#bench-cases-table tbody");
  tbody.innerHTML = (data.cases || [])
    .map(
      (c) => `
      <tr>
        <td class="num-cell"><strong>${escapeHtml(c.case_id)}</strong></td>
        <td><span class="badge badge-violet">${escapeHtml(c.tier)}</span></td>
        <td>${escapeHtml(c.natural_query)}</td>
        <td><span class="badge ${c.valid_sql ? "badge-emerald" : "badge-rose"}">${c.valid_sql ? "VÁLIDO" : "ERRO"}</span></td>
        <td><span class="badge ${c.execution_match ? "badge-emerald" : "badge-rose"}">${c.execution_match ? "PASS (100%)" : "DIFF"}</span></td>
        <td class="num-cell">${c.consistency_pct}%</td>
        <td class="num-cell">${c.p50_ms} ms</td>
        <td class="num-cell">${c.p95_ms} ms</td>
        <td class="num-cell"><code>${escapeHtml(c.result_hash)}</code></td>
        <td>
          <button type="button" class="btn-ghost inspect-case-btn" data-query="${escapeHtml(c.natural_query)}">
            Testar ↗
          </button>
        </td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll(".inspect-case-btn").forEach((b) => {
    b.addEventListener("click", () => {
      const q = b.dataset.query;
      document.getElementById("nl-query-input").value = q;
      document.querySelector('.nav-tab[data-tab="studio"]').click();
      runNaturalQuery(q);
    });
  });
}

function setupSandboxEvents() {
  document.querySelectorAll("[data-sql-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.dataset.sqlPreset;
      document.getElementById("direct-sql-textarea").value = SANDBOX_PRESETS[key] || "";
      runDirectSandboxSQL();
    });
  });

  document.getElementById("run-direct-sql-btn").addEventListener("click", () => {
    runDirectSandboxSQL();
  });
}

async function runDirectSandboxSQL() {
  const sql = document.getElementById("direct-sql-textarea").value.trim();
  const fb = document.getElementById("sandbox-feedback");
  if (!sql) return;

  const btn = document.getElementById("run-direct-sql-btn");
  btn.disabled = true;

  try {
    const resp = await fetch("/api/sql", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sql, chart_type: "auto" }),
    });
    const res = await resp.json();
    fb.classList.remove("hidden");

    if (!res.success) {
      fb.className = "sandbox-feedback feedback-error";
      fb.innerHTML = `<strong>🛡️ GUARDIÃO SQL BLOQUEOU A OPERAÇÃO:</strong><br/>${escapeHtml(res.error)}`;
    } else {
      fb.className = "sandbox-feedback feedback-ok";
      fb.innerHTML = `<strong>✓ Consulta Validada &amp; Executada (${res.row_count} linhas em ${res.timings_ms.total_ms} ms)</strong> — Renderizada no Estúdio Principal!`;
      renderPipelineOutput(res);
      setTimeout(() => {
        document.querySelector('.nav-tab[data-tab="studio"]').click();
      }, 650);
    }
  } catch (err) {
    fb.className = "sandbox-feedback feedback-error";
    fb.textContent = `Erro: ${err.message}`;
    fb.classList.remove("hidden");
  } finally {
    btn.disabled = false;
  }
}

function formatCellValue(val, colName) {
  if (val === null || val === undefined) return "-";
  if (typeof val === "number") {
    const low = colName.toLowerCase();
    if (low.includes("pct") || low.includes("margem") || low.includes("participacao") || low.includes("variacao")) {
      return `${val.toFixed(2)}%`;
    }
    if (low.includes("receita") || low.includes("lucro") || low.includes("valor") || low.includes("ticket")) {
      return val.toLocaleString("pt-BR", { style: "currency", currency: "BRL" });
    }
    return Number.isInteger(val) ? val.toLocaleString("pt-BR") : val.toFixed(2);
  }
  return escapeHtml(String(val));
}

function exportCurrentRecordsToCSV() {
  const res = state.lastResult;
  if (!res || !res.records || !res.records.length) return;
  const cols = res.columns;
  const lines = [cols.join(",")];
  res.records.forEach((r) => {
    const row = cols.map((c) => {
      const v = r[c] ?? "";
      const str = String(v).replace(/"/g, '""');
      return `"${str}"`;
    });
    lines.push(row.join(","));
  });
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `sqlpulse_dataset_${Date.now()}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}
