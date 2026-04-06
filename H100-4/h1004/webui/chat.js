const DEFAULT_NO_THINK_PROMPT =
  [
    "你是一个中文问答助手。",
    "只输出给用户看的最终答案。",
    "不要复述问题，不要把问题改写成“用户问……”或“用户要求……”，不要输出“助手回答：”“Assistant 思考：”“<think>”“</think>”或任何角色模板标记。",
    "如果用户打招呼，直接自然回应，例如：用户说“你好”，你就直接回答“你好，有什么我可以帮你的？”。",
    "如果用户问你是谁，直接回答“我是一个AI助手。”。",
    "如果是数学题，直接给结果，再用一句话说明，不要重复题目。",
    "如果用户要求写文章、摘要或列表，直接输出正文，不要先说明任务。",
    "默认使用中文，简洁、准确。",
  ].join("");

const DEFAULT_THINK_PROMPT =
  [
    "你是一个中文问答助手，可以先思考再回答。",
    "如果输出思考内容，请放在 <think>...</think> 中；在 </think> 之后只给最终中文答案。",
    "不要复述问题，不要写“用户问：”“用户要求：”“助手回答：”“Assistant 思考：”之类的角色模板。",
    "问候直接自然回应；数学题先给结论；写作任务直接给正文。",
  ].join("");

const DEFAULT_NO_THINK_STOP_STRINGS = [
  "用户：",
  "用户:",
  "assistant:",
  "Assistant:",
  "user:",
  "User:",
  "<think>",
  "</think>",
];

const DEFAULT_THINK_STOP_STRINGS = [
  "用户：",
  "用户:",
  "assistant:",
  "Assistant:",
  "user:",
  "User:",
];

const SETTINGS_KEY = "h1004-chat-ui-settings-v3";

const state = {
  controller: null,
  pendingAssistantCard: null,
};

function defaultApiUrl() {
  return new URL("v1/generate", window.location.href).toString();
}

function $(id) {
  return document.getElementById(id);
}

function nowLabel() {
  return new Date().toLocaleTimeString("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function parseStopTokenIds(text) {
  if (!text.trim()) {
    return [];
  }
  return text
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean)
    .map((part) => {
      const value = Number(part);
      if (!Number.isInteger(value)) {
        throw new Error(`stop token id 非法: ${part}`);
      }
      return value;
    });
}

function parseStopStrings(text) {
  if (!text.trim()) {
    return [];
  }
  return Array.from(
    new Set(
      text
        .split(/\n|,/)
        .map((part) => part.trim())
        .filter(Boolean),
    ),
  );
}

function defaultStopStrings(thinkEnabled) {
  return thinkEnabled ? [...DEFAULT_THINK_STOP_STRINGS] : [...DEFAULT_NO_THINK_STOP_STRINGS];
}

function effectiveStopStrings(settings) {
  return Array.from(new Set([...defaultStopStrings(settings.think), ...parseStopStrings(settings.stopStringsText)]));
}

function currentSystemPrompt() {
  const custom = $("system-prompt").value.trim();
  if (custom) {
    return custom;
  }
  return $("think-toggle").checked ? DEFAULT_THINK_PROMPT : DEFAULT_NO_THINK_PROMPT;
}

function currentSettings() {
  return {
    apiUrl: $("api-url").value.trim(),
    stream: $("stream-toggle").checked,
    think: $("think-toggle").checked,
    useChatTemplate: $("chat-template-toggle").checked,
    maxNewTokens: Number($("max-new-tokens").value || 256),
    stopTokenIdsText: $("stop-token-ids").value.trim(),
    stopStringsText: $("stop-strings").value.trim(),
    systemPrompt: $("system-prompt").value,
  };
}

function saveSettings() {
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(currentSettings()));
}

function loadSettings() {
  try {
    const raw = localStorage.getItem(SETTINGS_KEY);
    if (!raw) {
      $("api-url").value = defaultApiUrl();
      return;
    }
    const settings = JSON.parse(raw);
    $("api-url").value = settings.apiUrl || defaultApiUrl();
    if (typeof settings.stream === "boolean") $("stream-toggle").checked = settings.stream;
    if (typeof settings.think === "boolean") $("think-toggle").checked = settings.think;
    if (typeof settings.useChatTemplate === "boolean") $("chat-template-toggle").checked = settings.useChatTemplate;
    if (typeof settings.maxNewTokens === "number") $("max-new-tokens").value = String(settings.maxNewTokens);
    if (typeof settings.stopTokenIdsText === "string") $("stop-token-ids").value = settings.stopTokenIdsText;
    if (typeof settings.stopStringsText === "string") $("stop-strings").value = settings.stopStringsText;
    if (typeof settings.systemPrompt === "string") $("system-prompt").value = settings.systemPrompt;
  } catch (_error) {
    localStorage.removeItem(SETTINGS_KEY);
    $("api-url").value = defaultApiUrl();
  }
}

function scrollTranscriptToBottom() {
  const transcript = $("transcript");
  transcript.scrollTop = transcript.scrollHeight;
}

function createInfoCard(label, value, classNamePrefix = "request") {
  const card = document.createElement("div");
  card.className = "info-card";
  const labelEl = document.createElement("div");
  labelEl.className = `${classNamePrefix}-label`;
  labelEl.textContent = label;
  const valueEl = document.createElement("div");
  valueEl.className = `${classNamePrefix}-value`;
  valueEl.textContent = value;
  card.append(labelEl, valueEl);
  return card;
}

function buildMessageCard({ role, title, body, metaGrid = null, pill = null }) {
  const template = $("message-template");
  const node = template.content.firstElementChild.cloneNode(true);
  node.classList.add(role);

  const head = node.querySelector(".message-head");
  const titlebar = document.createElement("div");
  titlebar.className = "message-titlebar";

  const left = document.createElement("div");
  left.className = "message-role";
  left.textContent = title;

  const right = document.createElement("div");
  right.className = "message-time";
  right.textContent = nowLabel();
  titlebar.append(left, right);
  head.appendChild(titlebar);

  if (pill) {
    const pillEl = document.createElement("div");
    pillEl.className = "pill";
    pillEl.textContent = pill;
    head.appendChild(pillEl);
  }

  if (metaGrid) {
    head.appendChild(metaGrid);
  }

  const bodyEl = node.querySelector(".message-body");
  bodyEl.textContent = body;
  return node;
}

function appendUserTurn(promptText, params) {
  const meta = document.createElement("div");
  meta.className = "info-grid";
  meta.append(
    createInfoCard("Think", params.think ? "On" : "Off"),
    createInfoCard("Stream", params.stream ? "On" : "Off"),
    createInfoCard("Max New Tokens", String(params.maxNewTokens)),
    createInfoCard("Chat Template", params.useChatTemplate ? "On" : "Off"),
  );
  if (params.stopTokenIds.length > 0) {
    meta.append(createInfoCard("Stop IDs", params.stopTokenIds.join(", ")));
  }
  if (params.stopStrings.length > 0) {
    meta.append(createInfoCard("Stop Strings", params.stopStrings.join(" | ")));
  }
  if (params.systemPromptSource) {
    meta.append(createInfoCard("System Prompt", params.systemPromptSource));
  }

  const card = buildMessageCard({
    role: "user",
    title: "User Prompt",
    body: promptText,
    metaGrid: meta,
    pill: "Request Snapshot",
  });
  $("transcript").appendChild(card);
}

function createAssistantTurn(params) {
  const meta = document.createElement("div");
  meta.className = "info-grid";
  meta.append(
    createInfoCard("Think", params.think ? "On" : "Off"),
    createInfoCard("Stream", params.stream ? "On" : "Off"),
    createInfoCard("Max New Tokens", String(params.maxNewTokens)),
    createInfoCard("Chat Template", params.useChatTemplate ? "On" : "Off"),
    createInfoCard("Status", "Streaming"),
  );
  if (params.stopTokenIds.length > 0) {
    meta.append(createInfoCard("Stop IDs", params.stopTokenIds.join(", ")));
  }
  if (params.stopStrings.length > 0) {
    meta.append(createInfoCard("Stop Strings", params.stopStrings.join(" | ")));
  }

  const card = buildMessageCard({
    role: "assistant",
    title: "Assistant Output",
    body: "",
    metaGrid: meta,
    pill: "Run Parameters",
  });
  card.classList.add("streaming");
  $("transcript").appendChild(card);
  const bodyEl = card.querySelector(".message-body");
  return { card, bodyEl, meta };
}

function addMetricsToAssistant(card, result, params) {
  const meta = card.querySelector(".info-grid");
  meta.innerHTML = "";
  const metrics = result.metrics || {};
  const usage = result.usage || {};

  const topCards = [
    createInfoCard("Think", params.think ? "On" : "Off"),
    createInfoCard("Stream", params.stream ? "On" : "Off"),
    createInfoCard("Max New Tokens", String(params.maxNewTokens)),
    createInfoCard("Chat Template", params.useChatTemplate ? "On" : "Off"),
    createInfoCard("Finish", result.finish_reason || "unknown"),
    createInfoCard("Prompt Tokens", String(usage.prompt_tokens ?? "-"), "metric"),
    createInfoCard("Completion Tokens", String(usage.completion_tokens ?? "-"), "metric"),
    createInfoCard("TTFT", `${metrics.ttft_ms ?? "-"} ms`, "metric"),
    createInfoCard("Latency", `${metrics.service_latency_ms ?? "-"} ms`, "metric"),
    createInfoCard("Decode TPS", String(metrics.decode_tps ?? "-"), "metric"),
  ];

  const optionalCards = [
    ["Prefill", metrics.prefill_ms],
    ["Decode", metrics.decode_ms],
    ["Decode / Token", metrics.decode_ms_per_token],
    ["Expert Dispatch", metrics.expert_dispatch_ms],
    ["EP Comm", metrics.ep_comm_ms],
    ["Scheduler Cmd", metrics.scheduler_cmd_ms],
    ["Peak CUDA Mem", metrics.peak_cuda_mem_gb],
  ];

  for (const cardNode of topCards) {
    meta.appendChild(cardNode);
  }
  for (const [label, value] of optionalCards) {
    if (value !== undefined) {
      const suffix = label === "Peak CUDA Mem" ? " GB" : " ms";
      meta.appendChild(createInfoCard(label, `${value}${suffix}`, "metric"));
    }
  }
}

function removeEmptyState() {
  const empty = document.querySelector(".empty-state");
  if (empty) {
    empty.remove();
  }
}

async function refreshHealth() {
  const statusEl = $("service-status");
  const capacityEl = $("service-capacity");
  const baseUrl = $("api-url").value.trim().replace(/\/v1\/generate$/, "");
  if (!baseUrl) {
    statusEl.textContent = "No URL";
    statusEl.className = "status-pill status-offline";
    capacityEl.textContent = "请先填写服务地址";
    return;
  }
  try {
    const resp = await fetch(`${baseUrl}/healthz`);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    const health = await resp.json();
    statusEl.textContent = "Online";
    statusEl.className = "status-pill status-ok";
    capacityEl.textContent = `pending=${health.pending} active=${health.active} free_blocks=${health.num_free_blocks}`;
  } catch (error) {
    statusEl.textContent = "Offline";
    statusEl.className = "status-pill status-offline";
    capacityEl.textContent = `服务不可达: ${error.message}`;
  }
}

function parseSseChunk(buffer, onEvent) {
  let rest = buffer;
  let boundary = rest.indexOf("\n\n");
  while (boundary >= 0) {
    const rawEvent = rest.slice(0, boundary);
    rest = rest.slice(boundary + 2);
    const lines = rawEvent.split(/\r?\n/);
    let eventName = "";
    const dataLines = [];
    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (eventName || dataLines.length > 0) {
      const payloadText = dataLines.join("\n");
      const payload = payloadText ? JSON.parse(payloadText) : {};
      onEvent(eventName || "message", payload);
    }
    boundary = rest.indexOf("\n\n");
  }
  return rest;
}

async function handleStreamResponse(response, assistantCard, params) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalPayload = null;
  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    buffer = parseSseChunk(buffer, (eventName, payload) => {
      if (eventName === "token") {
        assistantCard.bodyEl.textContent += payload.text || "";
        scrollTranscriptToBottom();
      } else if (eventName === "done") {
        finalPayload = payload.data || payload;
      } else if (eventName === "error") {
        throw new Error(payload.message || "stream error");
      }
    });
  }
  if (buffer.trim()) {
    parseSseChunk(`${buffer}\n\n`, (eventName, payload) => {
      if (eventName === "done") {
        finalPayload = payload.data || payload;
      }
    });
  }
  if (finalPayload) {
    assistantCard.bodyEl.textContent = finalPayload.output_text || assistantCard.bodyEl.textContent;
    addMetricsToAssistant(assistantCard.card, finalPayload, params);
  }
}

async function submitPrompt(promptText) {
  const settings = currentSettings();
  const stopTokenIds = parseStopTokenIds(settings.stopTokenIdsText);
  const stopStrings = effectiveStopStrings(settings);
  const systemPrompt = currentSystemPrompt();
  const params = {
    think: settings.think,
    stream: settings.stream,
    useChatTemplate: settings.useChatTemplate,
    maxNewTokens: settings.maxNewTokens,
    stopTokenIds,
    stopStrings,
    systemPromptSource: $("system-prompt").value.trim() ? "Custom" : settings.think ? "Preset / Think On" : "Preset / Think Off",
  };

  removeEmptyState();
  appendUserTurn(promptText, params);
  const assistantCard = createAssistantTurn(params);
  state.pendingAssistantCard = assistantCard;
  scrollTranscriptToBottom();

  const payload = {
    prompt: promptText,
    system_prompt: systemPrompt,
    max_new_tokens: settings.maxNewTokens,
    stream: settings.stream,
    use_chat_template: settings.useChatTemplate,
    stop_token_ids: stopTokenIds,
    stop_strings: stopStrings,
    temperature: 0.0,
    top_p: 1.0,
    top_k: 0,
  };

  const controller = new AbortController();
  state.controller = controller;
  $("send-button").disabled = true;
  $("stop-button").disabled = false;
  $("request-hint").textContent = "请求进行中，正在流式接收输出";

  try {
    const response = await fetch(settings.apiUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (!response.ok) {
      const text = await response.text();
      throw new Error(text || `HTTP ${response.status}`);
    }

    if (settings.stream) {
      await handleStreamResponse(response, assistantCard, params);
    } else {
      const result = await response.json();
      assistantCard.bodyEl.textContent = result.output_text || "";
      addMetricsToAssistant(assistantCard.card, result, params);
    }
  } catch (error) {
    if (error.name === "AbortError") {
      assistantCard.bodyEl.textContent += "\n\n[请求已手动停止]";
    } else {
      assistantCard.bodyEl.textContent = `[ERROR] ${error.message}`;
      const meta = assistantCard.card.querySelector(".info-grid");
      meta.innerHTML = "";
      meta.appendChild(createInfoCard("Status", "Error", "metric"));
      meta.appendChild(createInfoCard("Detail", error.message, "metric"));
    }
  } finally {
    assistantCard.card.classList.remove("streaming");
    state.controller = null;
    state.pendingAssistantCard = null;
    $("send-button").disabled = false;
    $("stop-button").disabled = true;
    $("request-hint").textContent = "当前历史不会传给模型";
    scrollTranscriptToBottom();
  }
}

function installEventHandlers() {
  $("composer-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const prompt = $("prompt-input").value.trim();
    if (!prompt) {
      $("prompt-input").focus();
      return;
    }
    saveSettings();
    await submitPrompt(prompt);
    $("prompt-input").value = "";
  });

  $("prompt-input").addEventListener("keydown", async (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      $("composer-form").requestSubmit();
    }
  });

  $("clear-chat").addEventListener("click", () => {
    $("transcript").innerHTML = `
      <div class="empty-state">
        <div class="empty-mark">01</div>
        <div>
          <h3>准备就绪</h3>
          <p>在下方输入问题后，界面会流式展示输出，并把本轮请求参数与返回指标固定在消息卡片顶部。</p>
        </div>
      </div>
    `;
  });

  $("stop-button").addEventListener("click", () => {
    if (state.controller) {
      state.controller.abort();
    }
  });

  document.querySelectorAll(".quick-chip").forEach((button) => {
    button.addEventListener("click", () => {
      $("prompt-input").value = button.dataset.prompt || "";
      $("prompt-input").focus();
    });
  });

  for (const id of [
    "api-url",
    "stream-toggle",
    "think-toggle",
    "chat-template-toggle",
    "max-new-tokens",
    "stop-token-ids",
    "stop-strings",
    "system-prompt",
  ]) {
    $(id).addEventListener("change", saveSettings);
    $(id).addEventListener("input", saveSettings);
  }
}

function startHealthPolling() {
  refreshHealth();
  window.setInterval(refreshHealth, 10000);
}

window.addEventListener("DOMContentLoaded", () => {
  loadSettings();
  if (!$("api-url").value.trim()) {
    $("api-url").value = defaultApiUrl();
  }
  installEventHandlers();
  startHealthPolling();
});
