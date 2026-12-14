const state = { conversationId: null, conversationProfile: null };

function selectedProfile() {
  return {
    grade: document.getElementById("grade").value,
    city: document.getElementById("city").value.trim(),
    pipeline: document.getElementById("pipeline").value,
  };
}

function sameProfile(left, right) {
  return left && right &&
    left.grade === right.grade &&
    left.city === right.city &&
    left.pipeline === right.pipeline;
}

function formatValue(value) {
  if (value === null || value === undefined) return "not measured";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toFixed(4);
  return String(value);
}

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

async function health() {
  const response = await fetch("/health");
  const data = await response.json();
  document.getElementById("health").innerHTML =
    `<strong>${escapeHtml(data.status)}</strong><br>` +
    `${data.chunk_count} policy chunks`;
}

async function newConversation() {
  const profile = selectedProfile();
  const response = await fetch("/api/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(profile)
  });
  if (!response.ok) throw new Error(await response.text());
  const data = await response.json();
  state.conversationId = data.id;
  state.conversationProfile = profile;
  document.getElementById("profile-note").hidden = true;
  document.getElementById("messages").innerHTML =
    '<article class="message assistant"><p>Conversation ready. Ask a reimbursement question.</p></article>';
  document.getElementById("turn-status").textContent = "Conversation ready";
  document.getElementById("cost").innerHTML = "";
  document.getElementById("stages").innerHTML = "";
  document.getElementById("citations").textContent = "None";
}

function addMessage(role, text, extraClass = "") {
  const article = document.createElement("article");
  article.className = `message ${role} ${extraClass}`.trim();
  const paragraph = document.createElement("p");
  paragraph.textContent = text;
  article.appendChild(paragraph);
  document.getElementById("messages").appendChild(article);
  article.scrollIntoView({ block: "nearest" });
}

function renderCost(cost, stages) {
  const usage = cost.api_usage || {};
  const simulation = cost.simulation;
  const measuredLocalMs = [
    stages.embedding_ms,
    stages.vector_search_ms,
    stages.rerank_ms,
    stages.semantic_cache_lookup_ms,
    stages.semantic_cache_write_ms,
    stages.history_processing_ms,
    stages.context_processing_ms,
  ].reduce((total, value) => total + (Number(value) || 0), 0);
  const fields = [
    ["LLM input tokens", formatValue(usage.input_tokens)],
    ["LLM output tokens", formatValue(usage.output_tokens)],
    ...(simulation ? [
      ["Baseline API estimate", `$${Number(simulation.baseline_api_cost_usd).toFixed(6)}`],
      ["Optimized API estimate", `$${Number(simulation.optimized_api_cost_usd).toFixed(6)}`],
      ["Baseline full estimate", `$${Number(simulation.baseline_full_cost_usd).toFixed(6)}`],
      ["Optimized full estimate", `$${Number(simulation.optimized_full_cost_usd).toFixed(6)}`],
    ] : []),
    ["Measured local processing", `${measuredLocalMs.toFixed(2)} ms`],
  ];
  document.getElementById("cost").innerHTML = fields.map(([name, value]) =>
    `<div class="metric"><span>${escapeHtml(name)}</span><strong>${escapeHtml(value)}</strong></div>`
  ).join("");
}

function renderStages(stages) {
  const entries = [
    ["Embedding", stages.embedding_ms],
    ["Vector / hybrid search", stages.vector_search_ms],
    ["Rerank", stages.rerank_ms],
    ["Cache lookup", stages.semantic_cache_lookup_ms],
    ["History", stages.history_processing_ms],
    ["Context", stages.context_processing_ms],
    ["LLM", stages.llm_ms],
    ["Total", stages.total_ms],
  ].filter(([, value]) => value !== undefined);
  const maximum = Math.max(...entries.map(([, value]) => Number(value) || 0), 1);
  document.getElementById("stages").innerHTML = entries.map(([name, value]) =>
    `<div class="stage">
      <div class="stage-name"><span>${escapeHtml(name)}</span><strong>${Number(value).toFixed(2)} ms</strong></div>
      <div class="bar"><span style="width:${Math.max(2, Number(value) / maximum * 100)}%"></span></div>
    </div>`
  ).join("");
}

async function sendMessage(event) {
  event.preventDefault();
  if (!sameProfile(state.conversationProfile, selectedProfile())) {
    await newConversation();
  }
  const input = document.getElementById("message");
  const message = input.value.trim();
  if (!message) return;
  input.value = "";
  addMessage("user", message);
  document.getElementById("turn-status").textContent = "Processing...";
  try {
    const response = await fetch(`/api/conversations/${state.conversationId}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message })
    });
    const body = await response.json();
    if (!response.ok) {
      addMessage("assistant", body.detail || "The request failed.", "error");
      document.getElementById("turn-status").textContent = "Turn failed";
      return;
    }
    addMessage("assistant", body.answer);
    document.getElementById("turn-status").textContent =
      `${body.pipeline} pipeline · ${body.cache_hit ? "cache hit" : "cache miss"} · ${body.standalone_query}`;
    renderCost(body.cost, body.stages);
    renderStages(body.stages);
    document.getElementById("citations").innerHTML = body.citations.length
      ? body.citations.map((citation) =>
          `<span class="citation">[${escapeHtml(citation.policy_id)} — ${escapeHtml(citation.section)}]</span>`
        ).join("")
      : '<span class="muted">No policy citations</span>';
  } catch (error) {
    addMessage("assistant", error.message, "error");
    document.getElementById("turn-status").textContent = "Turn failed";
  }
}

async function loadDashboard() {
  const response = await fetch("/api/dashboard");
  const report = await response.json();
  const comparison = report.demo_comparison;

  const expected = [
    ["Baseline", report.pipelines?.baseline?.metrics],
    ["Optimized", report.pipelines?.all_combined?.metrics],
  ];
  document.getElementById("expected-comparison-table").innerHTML = expected.map(([name, metrics]) => `
    <tr>
      <td>${name}</td>
      <td>${formatValue(metrics?.input_tokens_per_conversation)}</td>
      <td>${formatValue(metrics?.output_tokens_per_conversation)}</td>
      <td>$${Number(metrics?.cost_per_conversation_api_usd || 0).toFixed(5)}</td>
      <td>${formatValue(metrics?.p95_latency_ms)} ms</td>
    </tr>`).join("");

  const optimizations = Object.entries(comparison?.optimizations || {});
  const enabledOptimizations = optimizations.filter(([, feature]) => feature.enabled).length;
  document.getElementById("optimization-note").textContent = optimizations.length
    ? `${enabledOptimizations} of ${optimizations.length} options enabled for the optimized pipeline.`
    : "Optimization configuration is unavailable.";
  document.getElementById("optimization-table").innerHTML = optimizations.map(([name, feature]) =>
    `<tr><td>${escapeHtml(name.replaceAll("_", " "))}</td>` +
    `<td>${escapeHtml(feature.description)}</td>` +
    `<td>${feature.enabled ? "Enabled" : "Available · disabled"}</td></tr>`
  ).join("");

  const pipelines = Object.entries(report.pipelines || {});
  document.getElementById("benchmark-note").textContent =
    `${formatValue(report.test_conversations)} expected test conversations · configured API token rates`;
  const baselineMetrics = report.pipelines?.baseline?.metrics || {};
  const combinedMetrics = report.pipelines?.all_combined?.metrics || {};
  const savingsPerConversation =
    Number(baselineMetrics.cost_per_conversation_api_usd) -
    Number(combinedMetrics.cost_per_conversation_api_usd);
  const savingsTotal = savingsPerConversation * Number(report.test_conversations || 0);
  document.getElementById("benchmark-summary").innerHTML =
    `<div class="card"><span>Expected baseline API cost / conversation</span><strong>$${Number(baselineMetrics.cost_per_conversation_api_usd).toFixed(5)}</strong></div>` +
    `<div class="card"><span>Expected optimized API cost / conversation</span><strong>$${Number(combinedMetrics.cost_per_conversation_api_usd).toFixed(5)}</strong></div>` +
    `<div class="card"><span>Expected total API savings</span><strong>$${savingsTotal.toFixed(5)}</strong></div>`;
  document.getElementById("benchmark-table").innerHTML = pipelines.map(([name, value]) => {
    const metrics = value.metrics || {};
    return `<tr>
      <td>${escapeHtml(name.replaceAll("_", " "))}</td>
      <td>${formatValue(metrics.input_tokens_per_conversation)}</td>
      <td>${formatValue(metrics.output_tokens_per_conversation)}</td>
      <td>$${Number(metrics.cost_per_conversation_api_usd).toFixed(5)}</td>
      <td>$${Number(metrics.full_cost_per_conversation_usd).toFixed(5)}</td>
      <td>${(Number(metrics.exact_fact_accuracy) * 100).toFixed(1)}%</td>
      <td>${(Number(metrics.groundedness) * 100).toFixed(1)}%</td>
      <td>${formatValue(metrics.p95_latency_ms)} ms</td>
      <td>${(Number(metrics.cache_hit_rate) * 100).toFixed(1)}%</td>
      <td>${formatValue(metrics.false_cache_hits)}</td>
      <td>$${Number(metrics.judge_cost_usd).toFixed(5)}</td>
    </tr>`;
  }).join("");

  const baselineProjections = report.pipelines?.baseline?.cost_projections || {};
  const combinedProjections = report.pipelines?.all_combined?.cost_projections || {};
  document.getElementById("projection-table").innerHTML = Object.keys(combinedProjections)
    .map((volume) => {
      const baseline = baselineProjections[volume] || {};
      const optimized = combinedProjections[volume] || {};
      const apiSavings = Number(baseline.api_cost_usd) - Number(optimized.api_cost_usd);
      return `<tr>
        <td>${formatValue(volume)}</td>
        <td>$${Number(baseline.api_cost_usd).toFixed(2)}</td>
        <td>$${Number(optimized.api_cost_usd).toFixed(2)}</td>
        <td>$${apiSavings.toFixed(2)}</td>
        <td>$${Number(baseline.full_cost_usd).toFixed(2)}</td>
        <td>$${Number(optimized.full_cost_usd).toFixed(2)}</td>
      </tr>`;
    }).join("");
}

document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((item) => item.classList.remove("active"));
  tab.classList.add("active");
  document.querySelectorAll(".view").forEach((view) => view.classList.remove("active"));
  const view = document.getElementById(`${tab.dataset.view}-view`);
  view.classList.add("active");
  if (tab.dataset.view === "dashboard") loadDashboard();
}));

document.getElementById("new-chat").addEventListener("click", () => newConversation().catch((error) => alert(error.message)));
document.getElementById("chat-form").addEventListener("submit", sendMessage);
for (const fieldId of ["grade", "city", "pipeline"]) {
  document.getElementById(fieldId).addEventListener("change", () => {
    if (state.conversationId && !sameProfile(state.conversationProfile, selectedProfile())) {
      document.getElementById("profile-note").textContent =
        "Profile changed; your next question will start a new conversation with these settings.";
      document.getElementById("profile-note").hidden = false;
    }
  });
}
document.getElementById("grade").addEventListener("change", () => {
  document.getElementById("message").placeholder =
    `What is my ${document.getElementById("grade").value} hotel limit?`;
});
health();
