/* TAMYIZ Multi-Agent Intelligence SaaS Dashboard Client */

const state = {
  token: localStorage.getItem("tamyiz_token") || "",
  user: null,
  tenant: null,
  permissions: [],
  activeTaskId: null,
  selectedKbId: "",
  tasksCache: [],
};

async function apiFetch(path, options = {}) {
  const headers = Object.assign({}, options.headers || {});
  if (state.token) {
    headers["Authorization"] = `Bearer ${state.token}`;
  }
  if (!(options.body instanceof FormData) && !headers["Content-Type"]) {
    headers["Content-Type"] = "application/json";
  }
  const resp = await fetch(path, Object.assign({}, options, { headers }));
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `HTTP ${resp.status}`);
  }
  return data;
}

function showToast(msg, isError = false) {
  const el = document.getElementById("global-toast");
  el.textContent = msg;
  el.className = `alert ${isError ? "alert-error" : "alert-info"}`;
  el.classList.remove("hidden");
  setTimeout(() => el.classList.add("hidden"), 5000);
}

function switchAuthTab(tab) {
  const isLogin = tab === "login";
  document.getElementById("tab-login-btn").classList.toggle("active", isLogin);
  document.getElementById("tab-register-btn").classList.toggle("active", !isLogin);
  document.getElementById("login-form").classList.toggle("hidden", !isLogin);
  document.getElementById("register-form").classList.toggle("hidden", isLogin);
  document.getElementById("auth-error").classList.add("hidden");
}

function fillDemoCredentials(email, password) {
  switchAuthTab("login");
  document.getElementById("login-email").value = email;
  document.getElementById("login-password").value = password;
}

async function handleLogin(e) {
  e.preventDefault();
  const errEl = document.getElementById("auth-error");
  errEl.classList.add("hidden");
  try {
    const email = document.getElementById("login-email").value.trim();
    const password = document.getElementById("login-password").value;
    const tenant_slug = document.getElementById("login-tenant-slug").value.trim() || null;
    const res = await apiFetch("/api/auth/login", {
      method: "POST",
      body: JSON.stringify({ email, password, tenant_slug }),
    });
    setSession(res.access_token);
    await bootstrapDashboard();
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  }
}

async function handleRegisterTenant(e) {
  e.preventDefault();
  const errEl = document.getElementById("auth-error");
  errEl.classList.add("hidden");
  try {
    const payload = {
      tenant_name: document.getElementById("reg-tenant-name").value.trim(),
      tenant_slug: document.getElementById("reg-tenant-slug").value.trim(),
      admin_name: document.getElementById("reg-admin-name").value.trim(),
      admin_email: document.getElementById("reg-admin-email").value.trim(),
      admin_password: document.getElementById("reg-admin-password").value,
      monthly_budget_usd: parseFloat(document.getElementById("reg-budget").value) || 250,
    };
    const res = await apiFetch("/api/auth/register-tenant", {
      method: "POST",
      body: JSON.stringify(payload),
    });
    setSession(res.access_token);
    await bootstrapDashboard();
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  }
}

function setSession(token) {
  state.token = token;
  localStorage.setItem("tamyiz_token", token);
}

function logout() {
  state.token = "";
  state.user = null;
  localStorage.removeItem("tamyiz_token");
  document.getElementById("app-shell").classList.add("hidden");
  document.getElementById("auth-screen").classList.remove("hidden");
}

async function bootstrapDashboard() {
  try {
    const [me, health] = await Promise.all([
      apiFetch("/api/auth/me"),
      apiFetch("/api/health"),
    ]);
    state.user = me.user;
    state.tenant = me.tenant;
    state.permissions = me.permissions || [];

    document.getElementById("auth-screen").classList.add("hidden");
    document.getElementById("app-shell").classList.remove("hidden");

    document.getElementById("sidebar-tenant-name").textContent =
      `${state.tenant.name} (${state.tenant.slug})`;
    document.getElementById("user-profile-summary").innerHTML =
      `<strong>${escapeHtml(state.user.full_name)}</strong><br/>${escapeHtml(state.user.email)}`;
    document.getElementById("role-badge-pill").textContent = state.user.role.toUpperCase();

    const enginePill = document.getElementById("engine-status-pill");
    enginePill.textContent = health.live_gemini_configured
      ? "ADK Live Gemini Active"
      : "ADK Offline Preview Ready";

    await refreshOverview();
    await loadConversationsAndKBsForWorkspace();
  } catch (_err) {
    logout();
  }
}

function switchView(viewName) {
  document.querySelectorAll(".view-section").forEach((el) => el.classList.add("hidden"));
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });
  const target = document.getElementById(`view-${viewName}`);
  if (target) target.classList.remove("hidden");

  const titles = {
    overview: "Executive Dashboard",
    workspace: "AI Chat & Live Multi-Agent Task Workspace",
    tasks: "Task Execution History & Downloadable Reports",
    agents: "Specialist Agents, Tool Permissions & Model Tiers",
    knowledge: "Tenant Knowledge Base & Vector RAG Manager",
    approvals: "Human-in-the-Loop Approval Center",
    integrations: "External Channel Integrations (Email, WhatsApp, Webhook)",
    analytics: "Token Metering & Multi-Currency Cost Analytics (USD / INR)",
    users: "Organization & Role-Based Access Control (RBAC)",
    admin: "Platform Administration & Immutable Security Audit Trail",
  };
  document.getElementById("view-title").textContent = titles[viewName] || "Dashboard";

  if (viewName === "overview") refreshOverview();
  if (viewName === "workspace") loadConversationsAndKBsForWorkspace();
  if (viewName === "tasks") loadTasks();
  if (viewName === "agents") loadAgentsAndTools();
  if (viewName === "knowledge") loadKnowledgeView();
  if (viewName === "approvals") loadApprovals();
  if (viewName === "integrations") loadIntegrations();
  if (viewName === "analytics") loadAnalytics();
  if (viewName === "users") loadUsers();
  if (viewName === "admin") loadAdminView();
}

async function refreshOverview() {
  try {
    const [tasksRes, approvalsRes, kbsRes] = await Promise.all([
      apiFetch("/api/tasks"),
      apiFetch("/api/approvals"),
      apiFetch("/api/knowledge-bases"),
    ]);
    const tasks = tasksRes.tasks || [];
    state.tasksCache = tasks;
    const approvals = approvalsRes.approvals || [];
    const pendingCount = approvals.filter((a) => a.status === "PENDING").length;
    document.getElementById("nav-approval-badge").textContent = pendingCount;
    document.getElementById("kpi-total-tasks").textContent = tasks.length;
    document.getElementById("kpi-pending-approvals").textContent = pendingCount;

    try {
      const usage = await apiFetch("/api/analytics/usage");
      const t = usage.totals || {};
      document.getElementById("kpi-total-tokens").textContent = (t.total_tokens || 0).toLocaleString();
      document.getElementById("kpi-token-breakdown").textContent =
        `In: ${(t.input_tokens || 0).toLocaleString()} · Out: ${(t.output_tokens || 0).toLocaleString()}`;
      document.getElementById("kpi-total-cost").textContent =
        `$${(t.cost_usd || 0).toFixed(4)} / ₹${(t.cost_inr || 0).toFixed(2)}`;
      document.getElementById("kpi-budget-status").textContent =
        `Budget: $${usage.monthly_budget_usd} (${usage.budget_utilization_pct}% used)`;

      const alertsEl = document.getElementById("overview-alerts");
      if (usage.alerts && usage.alerts.length) {
        alertsEl.innerHTML = usage.alerts
          .map((a) => `<div class="alert alert-error">${escapeHtml(a.message)}</div>`)
          .join("");
      } else {
        alertsEl.innerHTML = `<p class="text-muted">All tenant token budgets and safety guardrails are within healthy thresholds.</p>`;
      }
    } catch (_e) {
      document.getElementById("overview-alerts").innerHTML =
        `<p class="text-muted">Cost analytics restricted to Manager / Admin roles.</p>`;
    }

    const recentHtml = tasks.slice(0, 6).map((t) => `
      <tr>
        <td><code>${escapeHtml(t.id.slice(0, 10))}</code></td>
        <td>${escapeHtml(t.task_category || "General")}</td>
        <td><span class="status-pill">${escapeHtml(t.status)}</span></td>
        <td>${t.total_tokens || 0}</td>
        <td>$${(t.estimated_cost_usd || 0).toFixed(4)}</td>
      </tr>
    `).join("");
    document.getElementById("overview-recent-tasks").innerHTML = `
      <table>
        <thead><tr><th>ID</th><th>Category</th><th>Status</th><th>Tokens</th><th>USD</th></tr></thead>
        <tbody>${recentHtml || '<tr><td colspan="5">No tasks executed yet.</td></tr>'}</tbody>
      </table>
    `;

    const kbs = kbsRes.knowledge_bases || [];
    document.getElementById("overview-kbs").innerHTML = kbs.map((k) =>
      `<div class="routing-card"><strong>${escapeHtml(k.name)}</strong><br/><span class="text-muted">${escapeHtml(k.description)}</span></div>`
    ).join("");
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadConversationsAndKBsForWorkspace() {
  const [convRes, kbRes] = await Promise.all([
    apiFetch("/api/conversations"),
    apiFetch("/api/knowledge-bases"),
  ]);
  const convSelect = document.getElementById("task-conversation-select");
  const currentConv = convSelect.value;
  convSelect.innerHTML = `<option value="">Stateless Single-Turn Task</option>` +
    (convRes.conversations || []).map((c) =>
      `<option value="${c.id}">${escapeHtml(c.title)} (${c.memory_enabled ? "Memory ON" : "Memory OFF"})</option>`
    ).join("");
  if (currentConv) convSelect.value = currentConv;

  const kbSelect = document.getElementById("task-kb-select");
  kbSelect.innerHTML = `<option value="">Auto-detect from prompt keywords</option>` +
    (kbRes.knowledge_bases || []).map((k) =>
      `<option value="${k.id}">${escapeHtml(k.name)}</option>`
    ).join("");
}

async function promptNewConversation() {
  const title = prompt("Enter a title for the new conversation session:", "Q4 Strategy Session");
  if (!title) return;
  const res = await apiFetch("/api/conversations", {
    method: "POST",
    body: JSON.stringify({ title, memory_enabled: true, retention_days: 90 }),
  });
  await loadConversationsAndKBsForWorkspace();
  document.getElementById("task-conversation-select").value = res.conversation.id;
  showToast(`Created conversation session: ${title}`);
}

function setTaskPrompt(text) {
  document.getElementById("task-prompt-input").value = text;
}

async function submitIntelligenceTask(e) {
  e.preventDefault();
  const promptText = document.getElementById("task-prompt-input").value.trim();
  if (!promptText) return;
  const conversation_id = document.getElementById("task-conversation-select").value || null;
  const knowledge_base_id = document.getElementById("task-kb-select").value || null;
  const approve_consequential_actions = document.getElementById("task-approve-consequential").checked;

  const btn = document.getElementById("task-run-btn");
  btn.disabled = true;
  btn.textContent = "Routing & Executing...";
  document.getElementById("live-progress-bar").style.width = "20%";
  document.getElementById("live-stage-label").textContent = "Dispatching task to Coordinator & Task Router...";

  try {
    const res = await apiFetch("/api/tasks", {
      method: "POST",
      body: JSON.stringify({
        prompt: promptText,
        conversation_id,
        knowledge_base_id,
        approve_consequential_actions,
        run_in_background: false,
      }),
    });
    renderTaskTelemetry(res.task);
    await refreshOverview();
  } catch (err) {
    showToast(err.message, true);
  } finally {
    btn.disabled = false;
    btn.textContent = "Execute Multi-Agent Workflow";
  }
}

function renderTaskTelemetry(task) {
  state.activeTaskId = task.id;
  document.getElementById("live-progress-bar").style.width = `${task.progress_pct || 100}%`;
  document.getElementById("live-stage-label").textContent =
    `${task.status}: ${task.current_stage || "Completed"} (${task.duration_ms || 0} ms)`;
  document.getElementById("live-eta-label").textContent =
    `Remaining: ${(task.estimated_remaining_seconds || 0).toFixed(1)}s`;

  const rd = task.routing_decision || {};
  document.getElementById("live-routing-card").innerHTML = `
    <strong>Routing &amp; Execution Telemetry</strong><br/>
    Category: <code>${escapeHtml(task.task_category)}</code> ·
    Complexity: <code>${escapeHtml(task.complexity)}</code> ·
    Mode: <code>${escapeHtml(task.execution_mode)}</code><br/>
    Executed Agents: <code>${escapeHtml((task.executed_agents || []).join(" -> ") || "None")}</code><br/>
    Executed Tools: <code>${escapeHtml((task.executed_tools || []).join(", ") || "None")}</code><br/>
    Models Assigned: <code>${escapeHtml(JSON.stringify(rd.agent_models || {}))}</code><br/>
    Tokens: <strong>${task.total_tokens || 0}</strong> ·
    Cost: <strong>$${(task.estimated_cost_usd || 0).toFixed(5)} USD / ₹${(task.estimated_cost_inr || 0).toFixed(3)} INR</strong>
  `;
  document.getElementById("live-report-output").textContent =
    task.final_report || task.error_message || "No report output.";
}

async function cancelActiveTask() {
  if (!state.activeTaskId) return;
  const res = await apiFetch(`/api/tasks/${state.activeTaskId}/cancel`, { method: "POST" });
  renderTaskTelemetry(res.task);
}

async function loadTasks() {
  const res = await apiFetch("/api/tasks");
  const tasks = res.tasks || [];
  state.tasksCache = tasks;
  const rows = tasks.map((t) => `
    <tr>
      <td><code>${escapeHtml(t.id.slice(0, 10))}</code></td>
      <td>${escapeHtml(t.prompt.slice(0, 60))}...</td>
      <td>${escapeHtml(t.task_category)}</td>
      <td><span class="status-pill">${escapeHtml(t.status)}</span></td>
      <td>${t.total_tokens || 0}</td>
      <td>$${(t.estimated_cost_usd || 0).toFixed(4)} / ₹${(t.estimated_cost_inr || 0).toFixed(2)}</td>
      <td>
        <button class="btn btn-xs" onclick="inspectTask('${t.id}')">Inspect</button>
        <button class="btn btn-xs" onclick="downloadTaskReport('${t.id}')">Download .md</button>
      </td>
    </tr>
  `).join("");
  document.getElementById("tasks-history-table").innerHTML = `
    <table>
      <thead><tr><th>ID</th><th>Prompt</th><th>Category</th><th>Status</th><th>Tokens</th><th>Cost</th><th>Actions</th></tr></thead>
      <tbody>${rows || '<tr><td colspan="7">No tasks recorded.</td></tr>'}</tbody>
    </table>
  `;
}

function inspectTask(taskId) {
  const t = state.tasksCache.find((x) => x.id === taskId);
  if (!t) return;
  const box = document.getElementById("selected-task-inspector");
  box.classList.remove("hidden");
  box.innerHTML = `
    <h3>Task Inspector: <code>${escapeHtml(t.id)}</code></h3>
    <p class="text-muted">Executed Agents: ${escapeHtml((t.executed_agents || []).join(", "))} | Executed Tools: ${escapeHtml((t.executed_tools || []).join(", ") || "None")}</p>
    <div class="report-viewer mt-1">${escapeHtml(t.final_report || t.error_message || "")}</div>
  `;
}

function downloadTaskReport(taskId) {
  const t = state.tasksCache.find((x) => x.id === taskId);
  if (!t) return;
  const blob = new Blob([t.final_report || ""], { type: "text/markdown;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `tamyiz_report_${t.id.slice(0, 8)}.md`;
  a.click();
  URL.revokeObjectURL(url);
}

async function loadAgentsAndTools() {
  const res = await apiFetch("/api/agents-and-tools");
  const agents = [res.coordinator, ...(res.specialists || [])];
  document.getElementById("agents-list-container").innerHTML = agents
    .map((a) => `<div class="routing-card"><strong>${escapeHtml(a)}</strong> — Active Google ADK Agent</div>`)
    .join("");

  const pricingRows = (res.pricing || []).map((p) => `
    <tr>
      <td><code>${escapeHtml(p.model_name)}</code></td>
      <td>$${p.input_usd_per_1m.toFixed(2)}</td>
      <td>$${p.output_usd_per_1m.toFixed(2)}</td>
      <td>$${p.cached_input_usd_per_1m.toFixed(3)}</td>
    </tr>
  `).join("");
  document.getElementById("models-pricing-container").innerHTML = `
    <table>
      <thead><tr><th>Model</th><th>Input / 1M</th><th>Output / 1M</th><th>Cached / 1M</th></tr></thead>
      <tbody>${pricingRows}</tbody>
    </table>
  `;

  const toolRows = (res.tools || []).map((t) => `
    <tr>
      <td><code>${escapeHtml(t.tool_id)}</code></td>
      <td><code>${escapeHtml(t.name)}</code></td>
      <td>${escapeHtml(t.description)}</td>
      <td><span class="status-pill">${escapeHtml(t.permission_level)}</span></td>
      <td>${t.requires_approval ? "Yes (Mandatory)" : "No"}</td>
    </tr>
  `).join("");
  document.getElementById("tools-registry-table").innerHTML = `
    <table>
      <thead><tr><th>Tool ID</th><th>Function</th><th>Description</th><th>Permission</th><th>Human Approval</th></tr></thead>
      <tbody>${toolRows}</tbody>
    </table>
  `;
}

async function loadKnowledgeView() {
  const res = await apiFetch("/api/knowledge-bases");
  const kbs = res.knowledge_bases || [];
  if (kbs.length && !state.selectedKbId) {
    state.selectedKbId = kbs[0].id;
  }
  const selectEl = document.getElementById("upload-kb-select");
  selectEl.innerHTML = kbs.map((k) => `<option value="${k.id}">${escapeHtml(k.name)}</option>`).join("");
  if (state.selectedKbId) selectEl.value = state.selectedKbId;

  document.getElementById("kb-list-container").innerHTML = kbs.map((k) => `
    <div class="routing-card" style="cursor:pointer" onclick="selectKnowledgeBase('${k.id}')">
      <strong>${escapeHtml(k.name)}</strong> <code>${escapeHtml(k.id.slice(0, 8))}</code><br/>
      <span class="text-muted">${escapeHtml(k.description)}</span>
    </div>
  `).join("");

  if (state.selectedKbId) {
    await loadKbDocuments(state.selectedKbId);
  }
}

async function selectKnowledgeBase(kbId) {
  state.selectedKbId = kbId;
  document.getElementById("upload-kb-select").value = kbId;
  await loadKbDocuments(kbId);
}

async function loadKbDocuments(kbId) {
  const res = await apiFetch(`/api/knowledge-bases/${kbId}/documents`);
  const docs = res.documents || [];
  const rows = docs.map((d) => `
    <tr>
      <td><strong>${escapeHtml(d.filename)}</strong></td>
      <td>${d.size_bytes} B</td>
      <td>${d.chunk_count} chunks</td>
      <td><span class="status-pill">${escapeHtml(d.status)}</span></td>
      <td><button class="btn btn-xs btn-danger" onclick="deleteDocument('${d.id}')">Delete</button></td>
    </tr>
  `).join("");
  document.getElementById("kb-documents-list").innerHTML = `
    <table>
      <thead><tr><th>Filename</th><th>Size</th><th>Chunks</th><th>Status</th><th>Action</th></tr></thead>
      <tbody>${rows || '<tr><td colspan="5">No documents indexed in this KB.</td></tr>'}</tbody>
    </table>
  `;
}

async function createKnowledgeBase(e) {
  e.preventDefault();
  const name = document.getElementById("new-kb-name").value.trim();
  const description = document.getElementById("new-kb-desc").value.trim();
  const res = await apiFetch("/api/knowledge-bases", {
    method: "POST",
    body: JSON.stringify({ name, description }),
  });
  state.selectedKbId = res.knowledge_base.id;
  document.getElementById("new-kb-name").value = "";
  document.getElementById("new-kb-desc").value = "";
  showToast(`Created knowledge base: ${name}`);
  await loadKnowledgeView();
}

async function uploadFileToKB(e) {
  e.preventDefault();
  const kbId = document.getElementById("upload-kb-select").value;
  const fileInput = document.getElementById("upload-file-input");
  if (!kbId || !fileInput.files.length) return;
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  await apiFetch(`/api/knowledge-bases/${kbId}/documents/upload`, {
    method: "POST",
    body: formData,
  });
  fileInput.value = "";
  showToast("Document uploaded, chunked, and embedded into tenant vector store.");
  await loadKbDocuments(kbId);
}

async function ingestTextToKB(e) {
  e.preventDefault();
  const kbId = document.getElementById("upload-kb-select").value;
  const filename = document.getElementById("paste-doc-filename").value.trim();
  const content = document.getElementById("paste-doc-content").value.trim();
  await apiFetch(`/api/knowledge-bases/${kbId}/documents/text`, {
    method: "POST",
    body: JSON.stringify({ filename, content, mime_type: "text/plain" }),
  });
  document.getElementById("paste-doc-filename").value = "";
  document.getElementById("paste-doc-content").value = "";
  showToast(`Ingested and indexed ${filename}`);
  await loadKbDocuments(kbId);
}

async function deleteDocument(docId) {
  await apiFetch(`/api/documents/${docId}`, { method: "DELETE" });
  showToast("Deleted document and purged its vector chunks.");
  if (state.selectedKbId) await loadKbDocuments(state.selectedKbId);
}

async function testRagRetrieval(e) {
  e.preventDefault();
  const query = document.getElementById("rag-test-query").value.trim();
  const res = await apiFetch("/api/knowledge-bases/retrieve", {
    method: "POST",
    body: JSON.stringify({ query, knowledge_base_id: state.selectedKbId || null, top_k: 4 }),
  });
  const items = (res.results || []).map((r) => `
    <div class="routing-card">
      <strong>${escapeHtml(r.filename)}</strong> (Chunk #${r.chunk_index} · Cosine Similarity: <code>${r.similarity}</code>)
      ${r.injection_warning ? '<span class="badge">Injection Sanitized</span>' : ""}
      <div class="text-muted mt-1">${escapeHtml(r.content)}</div>
    </div>
  `).join("");
  document.getElementById("rag-test-results").innerHTML = items || "<p class='text-muted'>No matching chunks found.</p>";
}

async function loadApprovals() {
  const res = await apiFetch("/api/approvals");
  const list = res.approvals || [];
  document.getElementById("nav-approval-badge").textContent =
    list.filter((a) => a.status === "PENDING").length;
  const rows = list.map((a) => `
    <tr>
      <td><code>${escapeHtml(a.id.slice(0, 8))}</code></td>
      <td><code>${escapeHtml(a.action_type)}</code></td>
      <td>${escapeHtml(a.target)}</td>
      <td><span class="status-pill">${escapeHtml(a.status)}</span></td>
      <td>
        ${a.status === "PENDING" ? `
          <button class="btn btn-xs btn-primary" onclick="decideApproval('${a.id}', true)">Approve &amp; Execute</button>
          <button class="btn btn-xs btn-danger" onclick="decideApproval('${a.id}', false)">Reject</button>
        ` : `<span class="text-muted">${escapeHtml(a.execution_result?.reason || a.execution_result?.status || a.decision_note || "Processed")}</span>`}
      </td>
    </tr>
  `).join("");
  document.getElementById("approvals-table-container").innerHTML = `
    <table>
      <thead><tr><th>ID</th><th>Channel</th><th>Target</th><th>Status</th><th>Governance Decision</th></tr></thead>
      <tbody>${rows || '<tr><td colspan="5">No approval requests queued.</td></tr>'}</tbody>
    </table>
  `;
}

async function createApprovalRequestUI(e) {
  e.preventDefault();
  const action_type = document.getElementById("approval-action-type").value;
  const target = document.getElementById("approval-target").value.trim();
  const subject = document.getElementById("approval-subject").value.trim();
  const body = document.getElementById("approval-body").value.trim();
  await apiFetch("/api/approvals", {
    method: "POST",
    body: JSON.stringify({ action_type, target, payload: { subject, body } }),
  });
  showToast("Action queued in PENDING state awaiting Manager/Admin approval.");
  await loadApprovals();
}

async function decideApproval(approvalId, approve) {
  try {
    const res = await apiFetch(`/api/approvals/${approvalId}/decide`, {
      method: "POST",
      body: JSON.stringify({
        approve,
        note: approve ? "Approved via Governance Console" : "Rejected via Governance Console",
        auto_execute: approve,
      }),
    });
    showToast(`Approval ${res.approval.status}`);
    await loadApprovals();
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadIntegrations() {
  const res = await apiFetch("/api/integrations");
  const items = res.integrations || [];
  document.getElementById("integrations-status-list").innerHTML = items.length
    ? items.map((i) => `
        <div class="routing-card">
          <strong>Provider: ${escapeHtml(i.provider.toUpperCase())}</strong> ·
          Enabled: <code>${i.enabled}</code> ·
          Config: <code>${escapeHtml(JSON.stringify(i.config))}</code>
        </div>
      `).join("")
    : `<p class="text-muted">No external provider credentials saved yet. Adapters will honestly report <code>not_configured</code> until configured.</p>`;
}

async function saveIntegrationConfig(e, provider) {
  e.preventDefault();
  let config = {};
  if (provider === "email") {
    config = {
      smtp_host: document.getElementById("smtp-host").value.trim(),
      smtp_port: parseInt(document.getElementById("smtp-port").value, 10) || 587,
      from_email: document.getElementById("smtp-from").value.trim(),
    };
  } else if (provider === "whatsapp") {
    config = {
      phone_number_id: document.getElementById("wa-phone-id").value.trim(),
      access_token: document.getElementById("wa-token").value.trim(),
    };
  } else if (provider === "webhook") {
    config = {
      webhook_url: document.getElementById("webhook-url").value.trim(),
    };
  }
  try {
    await apiFetch("/api/integrations", {
      method: "POST",
      body: JSON.stringify({ provider, enabled: true, config }),
    });
    showToast(`Saved ${provider.toUpperCase()} integration settings.`);
    await loadIntegrations();
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadAnalytics() {
  try {
    const usage = await apiFetch("/api/analytics/usage");
    const t = usage.totals || {};
    document.getElementById("analytics-kpi-cards").innerHTML = `
      <div class="kpi-card"><span class="kpi-label">Input Tokens</span><strong class="kpi-value">${(t.input_tokens || 0).toLocaleString()}</strong></div>
      <div class="kpi-card"><span class="kpi-label">Output Tokens</span><strong class="kpi-value">${(t.output_tokens || 0).toLocaleString()}</strong></div>
      <div class="kpi-card"><span class="kpi-label">Total USD Cost</span><strong class="kpi-value">$${(t.cost_usd || 0).toFixed(5)}</strong></div>
      <div class="kpi-card"><span class="kpi-label">Total INR Cost</span><strong class="kpi-value">₹${(t.cost_inr || 0).toFixed(2)}</strong></div>
    `;
    const modelRows = (usage.by_model || []).map((m) => `
      <tr>
        <td><code>${escapeHtml(m.model_name)}</code></td>
        <td>${m.calls}</td>
        <td>${m.total_tokens}</td>
        <td>$${(m.cost_usd || 0).toFixed(5)}</td>
        <td>₹${(m.cost_inr || 0).toFixed(2)}</td>
      </tr>
    `).join("");
    document.getElementById("analytics-by-model").innerHTML = `
      <table>
        <thead><tr><th>Model</th><th>Calls</th><th>Total Tokens</th><th>USD</th><th>INR</th></tr></thead>
        <tbody>${modelRows || '<tr><td colspan="5">No model turns recorded yet.</td></tr>'}</tbody>
      </table>
    `;

    const agentRows = (usage.by_agent || []).map((a) => `
      <tr>
        <td><code>${escapeHtml(a.agent_name)}</code></td>
        <td>${a.calls}</td>
        <td>${a.total_tokens}</td>
        <td>$${(a.cost_usd || 0).toFixed(5)}</td>
        <td>₹${(a.cost_inr || 0).toFixed(2)}</td>
      </tr>
    `).join("");
    document.getElementById("analytics-by-agent").innerHTML = `
      <table>
        <thead><tr><th>Agent</th><th>Turns</th><th>Total Tokens</th><th>USD</th><th>INR</th></tr></thead>
        <tbody>${agentRows || '<tr><td colspan="5">No agent turns recorded yet.</td></tr>'}</tbody>
      </table>
    `;
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadUsers() {
  const res = await apiFetch("/api/users");
  const rows = (res.users || []).map((u) => `
    <tr>
      <td><strong>${escapeHtml(u.full_name)}</strong></td>
      <td>${escapeHtml(u.email)}</td>
      <td><span class="role-pill">${escapeHtml(u.role)}</span></td>
      <td>${escapeHtml(u.status)}</td>
    </tr>
  `).join("");
  document.getElementById("users-table-container").innerHTML = `
    <table>
      <thead><tr><th>Name</th><th>Email</th><th>Role</th><th>Status</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

async function createWorkspaceUser(e) {
  e.preventDefault();
  try {
    const payload = {
      full_name: document.getElementById("new-user-name").value.trim(),
      email: document.getElementById("new-user-email").value.trim(),
      password: document.getElementById("new-user-password").value,
      role: document.getElementById("new-user-role").value,
    };
    await apiFetch("/api/users", { method: "POST", body: JSON.stringify(payload) });
    document.getElementById("new-user-name").value = "";
    document.getElementById("new-user-email").value = "";
    document.getElementById("new-user-password").value = "";
    showToast("Created user in workspace.");
    await loadUsers();
  } catch (err) {
    showToast(err.message, true);
  }
}

async function loadAdminView() {
  try {
    const tenantsRes = await apiFetch("/api/tenants");
    const tRows = (tenantsRes.tenants || []).map((t) => `
      <tr>
        <td><strong>${escapeHtml(t.name)}</strong></td>
        <td><code>${escapeHtml(t.slug)}</code></td>
        <td>${escapeHtml(t.plan_tier)}</td>
        <td>$${t.monthly_budget_usd}</td>
      </tr>
    `).join("");
    document.getElementById("tenants-table-container").innerHTML = `
      <table>
        <thead><tr><th>Organization</th><th>Slug</th><th>Tier</th><th>Monthly Budget</th></tr></thead>
        <tbody>${tRows}</tbody>
      </table>
    `;
  } catch (err) {
    document.getElementById("tenants-table-container").innerHTML = `<p class="text-muted">${escapeHtml(err.message)}</p>`;
  }

  try {
    const auditRes = await apiFetch("/api/audit-events");
    const aRows = (auditRes.audit_events || []).slice(0, 25).map((a) => `
      <tr>
        <td><code>${escapeHtml(a.event_type)}</code></td>
        <td>${escapeHtml(a.resource_type)}</td>
        <td><code>${escapeHtml((a.actor_user_id || "system").slice(0, 8))}</code></td>
        <td>${escapeHtml(a.created_at)}</td>
      </tr>
    `).join("");
    document.getElementById("audit-events-container").innerHTML = `
      <table>
        <thead><tr><th>Event</th><th>Resource</th><th>Actor</th><th>Timestamp</th></tr></thead>
        <tbody>${aRows || '<tr><td colspan="4">No audit events recorded.</td></tr>'}</tbody>
      </table>
    `;
  } catch (err) {
    document.getElementById("audit-events-container").innerHTML =
      `<p class="text-muted">Audit logs require Manager or Admin role (${escapeHtml(err.message)}).</p>`;
  }
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

window.addEventListener("DOMContentLoaded", () => {
  if (state.token) {
    bootstrapDashboard();
  }
});


// Demo sign-in shortcuts exist only where the server actually created the demo accounts.
fetch("/api/health")
  .then((res) => res.json())
  .then((health) => {
    const box = document.getElementById("demo-roles-box");
    if (box && health.demo_accounts) box.style.display = "";
  })
  .catch(() => {});
