const byId = (id) => document.getElementById(id);
const formatNumber = new Intl.NumberFormat("en", { maximumFractionDigits: 3 });
const integer = new Intl.NumberFormat("en");
const percent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 2 });

const sampleConnections = [
  ["Homepage response", 0, 240, 1800],
  ["Catalog image", 0, 311, 6800],
  ["Large request body", 0, 54540, 8314],
  ["Health endpoint", 0, 190, 414],
  ["Catalog response", 0, 387, 12400],
  ["Empty response", 0, 204, 0],
  ["Search submission", 0, 2250, 1540],
  ["Request byte spike", 0, 61000, 9000],
  ["Static asset", 0, 260, 34000],
  ["Slow response", 1.2, 185, 9800],
  ["Payload outlier", 0, 42000, 8500],
  ["Session lookup", 0, 215, 1450],
].map(([profile, duration, src_bytes, dst_bytes]) => ({ profile, duration, src_bytes, dst_bytes }));

const state = {
  records: [],
  selected: null,
  filter: "all",
  nextManual: 1,
  replaying: false,
  metricsLoaded: false,
};
let feedbackTimer;

async function request(path, payload) {
  const response = await fetch(path, {
    signal: AbortSignal.timeout(15000),
    ...(payload && {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  });
  if (!response.ok) throw new Error("HTTP " + response.status);
  return response.json();
}

function showConnection(text, mode) {
  const status = byId("connection");
  status.className = "connection " + mode;
  status.lastChild.textContent = text;
}

function showFeedback(text, isError = false) {
  const feedback = byId("feedback");
  clearTimeout(feedbackTimer);
  feedback.textContent = text;
  feedback.classList.toggle("error", isError);
  feedback.hidden = false;
  feedbackTimer = setTimeout(() => { feedback.hidden = true; }, isError ? 7500 : 3200);
}

function visibleRecords() {
  const query = byId("search").value.trim().toLowerCase();
  return state.records.filter((record) => {
    if (state.filter === "flagged" && !record.is_intrusion) return false;
    if (state.filter === "clear" && record.is_intrusion) return false;
    return (record.id + " " + record.profile + " " + record.origin).toLowerCase().includes(query);
  });
}

function setVerdict(element, flagged) {
  element.className = flagged ? "verdict flagged" : "verdict";
  element.textContent = flagged ? "Flagged" : "Clear";
}

function renderDetails(record) {
  byId("detail-body").hidden = !record;
  byId("detail-empty").hidden = Boolean(record);
  byId("detail-source").textContent = record ? record.id + " · " + record.origin : "Select a connection";
  if (!record) return;
  byId("detail-name").textContent = record.profile;
  setVerdict(byId("detail-verdict"), record.is_intrusion);
  byId("detail-score").textContent = record.attack_probability.toFixed(2);
  byId("detail-meter").value = record.attack_probability;
  byId("feature-duration").textContent = formatNumber.format(record.features.duration) + " s";
  byId("feature-src").textContent = integer.format(record.features.src_bytes) + " B";
  byId("feature-dst").textContent = integer.format(record.features.dst_bytes) + " B";
  byId("detail-note").textContent = record.reason;
}

function selectRecord(record) {
  state.selected = record?.id ?? null;
  for (const button of byId("records").querySelectorAll("button")) {
    const selected = button.dataset.record === state.selected;
    button.setAttribute("aria-pressed", String(selected));
    button.closest("tr").classList.toggle("selected", selected);
  }
  renderDetails(record);
}

function renderQueue() {
  const visible = visibleRecords();
  const tbody = byId("records");
  const fragment = document.createDocumentFragment();
  for (const record of visible) {
    const row = document.createElement("tr");
    const button = document.createElement("button");
    const id = document.createElement("small");
    button.type = "button";
    button.className = "record-button";
    button.dataset.record = record.id;
    id.textContent = record.id;
    button.append(record.profile, id);
    button.addEventListener("click", () => {
      selectRecord(record);
      if (window.matchMedia("(max-width: 610px)").matches) {
        byId("detail-title").focus({ preventScroll: true });
        byId("detail-title").closest("section").scrollIntoView({ block: "nearest" });
      }
    });
    row.insertCell().append(button);
    const verdict = document.createElement("span");
    setVerdict(verdict, record.is_intrusion);
    row.insertCell().append(verdict);
    const score = row.insertCell();
    score.className = "score-cell";
    score.textContent = record.attack_probability.toFixed(2);
    fragment.append(row);
  }
  tbody.replaceChildren(fragment);
  selectRecord(visible.find((record) => record.id === state.selected) ?? visible[0]);
  byId("record-count").textContent = visible.length + " of " + state.records.length + " records in this tab";
  byId("export").disabled = visible.length === 0;
  const empty = byId("queue-empty");
  empty.hidden = visible.length > 0;
  empty.textContent = state.replaying
    ? "Scoring synthetic records…"
    : state.records.length > 0
      ? "No connections match these filters."
      : "Replay the demo or inspect a record to get started.";
}

function renderSummary() {
  const { records } = state;
  const sampleCount = records.filter((record) => record.origin === "Synthetic replay").length;
  const entryCount = records.length - sampleCount;
  const times = records.map((record) => record.inference_latency_ms).sort((a, b) => a - b);
  const middle = Math.floor(times.length / 2);
  const median = times.length % 2 ? times[middle] : (times[middle - 1] + times[middle]) / 2;
  byId("total-count").textContent = integer.format(records.length);
  byId("flagged-count").textContent = integer.format(records.filter((record) => record.is_intrusion).length);
  byId("latency").textContent = times.length ? formatNumber.format(median) + " ms" : "—";
  byId("source-count").textContent = sampleCount + " synthetic · " + entryCount + " manual";
}

function resetFilters() {
  state.filter = "all";
  byId("search").value = "";
  for (const button of document.querySelectorAll(".filter")) {
    button.setAttribute("aria-pressed", String(button.dataset.filter === "all"));
  }
}

async function replay(initial = false) {
  state.replaying = true;
  byId("run-demo").disabled = true;
  byId("open-manual").disabled = true;
  byId("demo-label").textContent = "Scoring…";
  renderQueue();
  try {
    const { results } = await request("/predict/batch", { packets: sampleConnections });
    const replayed = results.map((result, index) => ({
      ...result, id: "S-" + String(index + 1).padStart(3, "0"), origin: "Synthetic replay",
    }));
    state.records = state.records.filter((record) => record.origin === "Manual entry").concat(replayed);
    state.selected = (replayed.find((record) => record.is_intrusion) ?? replayed[0]).id;
    resetFilters();
    showConnection("Model online", "online");
    if (!initial) showFeedback("Scored " + results.length + " synthetic connections.");
  } catch {
    showConnection("Model unavailable", "offline");
    showFeedback("The replay could not reach the scoring service. Try Replay demo again.", true);
  } finally {
    state.replaying = false;
    byId("run-demo").disabled = false;
    byId("open-manual").disabled = false;
    byId("demo-label").textContent = "Replay demo";
    renderSummary();
    renderQueue();
  }
}

const dialog = byId("manual");
const form = byId("manual-form");
byId("open-manual").addEventListener("click", () => {
  byId("manual-error").hidden = true;
  dialog.showModal();
});
byId("close-manual").addEventListener("click", () => dialog.close());
form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const submit = byId("submit-manual");
  const close = byId("close-manual");
  const error = byId("manual-error");
  if (submit.disabled) return;
  error.hidden = true;
  submit.disabled = true;
  close.disabled = true;
  submit.textContent = "Scoring…";
  try {
    const fields = new FormData(form);
    const payload = Object.fromEntries([...fields].map(([name, value]) => [name, Number(value)]));
    const result = await request("/predict", payload);
    const id = "M-" + String(state.nextManual++).padStart(3, "0");
    state.records.unshift({ ...result, id, origin: "Manual entry" });
    state.selected = id;
    resetFilters();
    renderSummary();
    renderQueue();
    showConnection("Model online", "online");
    if (dialog.open) dialog.close();
    showFeedback("Connection " + id + " added to this tab.");
  } catch {
    if (dialog.open) {
      error.textContent = "The connection could not be scored. Try again in a moment.";
      error.hidden = false;
    }
    showConnection("Scoring unavailable", "offline");
  } finally {
    submit.disabled = false;
    close.disabled = false;
    submit.textContent = "Score connection";
  }
});

byId("run-demo").addEventListener("click", () => void replay());
byId("search").addEventListener("input", renderQueue);
for (const button of document.querySelectorAll(".filter")) {
  button.addEventListener("click", () => {
    state.filter = button.dataset.filter;
    for (const option of document.querySelectorAll(".filter")) {
      option.setAttribute("aria-pressed", String(option === button));
    }
    renderQueue();
  });
}

byId("export").addEventListener("click", () => {
  const documentBody = JSON.stringify({ exported_at: new Date().toISOString(), records: visibleRecords() }, null, 2);
  const url = URL.createObjectURL(new Blob([documentBody], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = "sentinelnet-review.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  showFeedback("Exported the current queue view.");
});

function renderBenchmark(target, data) {
  for (const [label, key] of [["Precision", "precision"], ["Recall", "recall"], ["F1 score", "f1_score"]]) {
    const wrapper = document.createElement("div");
    const name = document.createElement("dt");
    const value = document.createElement("dd");
    name.textContent = label;
    value.textContent = percent.format(data[key]);
    wrapper.append(name, value);
    byId(target).append(wrapper);
  }
}

async function loadEvaluation() {
  const status = byId("model-status");
  try {
    const data = await request("/metrics");
    const grouped = data.grouped_evaluation;
    const largest = grouped.folds.reduce((current, fold) =>
      fold.positive_samples > current.positive_samples ? fold : current);
    byId("row-description").textContent = integer.format(data.dataset_summary.test_samples) +
      " holdout rows. Repeated feature tuples can appear on both sides of the split.";
    byId("group-description").textContent = integer.format(grouped.feature_groups) +
      " distinct input tuples across " + grouped.folds.length + " folds. Each tuple is held out together.";
    renderBenchmark("row-stats", data.metrics);
    renderBenchmark("group-stats", grouped);
    for (const [key, value] of Object.entries(grouped.confusion_matrix)) {
      byId(key.replaceAll("_", "-")).textContent = integer.format(value);
    }
    const lowest = grouped.folds.reduce((current, fold) => fold.recall < current.recall ? fold : current);
    byId("fold-note").textContent = "One fold contains " + integer.format(largest.positive_samples) +
      " of " + integer.format(data.dataset_summary.attack_samples) + " intrusion rows. The lowest fold recall was " +
      percent.format(lowest.recall) + " across " + integer.format(lowest.positive_samples) + " intrusion rows.";
    status.hidden = true;
    byId("model-results").hidden = false;
  } catch {
    status.textContent = "Benchmark results could not load. ";
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "button outline";
    retry.textContent = "Retry";
    retry.addEventListener("click", () => {
      status.textContent = "Loading benchmark results…";
      void loadEvaluation();
    });
    status.append(retry);
  }
}

function navigate() {
  const viewingModel = location.hash === "#model";
  byId("review-page").hidden = viewingModel;
  byId("model-page").hidden = !viewingModel;
  byId("breadcrumb").textContent = viewingModel ? "Model evaluation" : "Traffic review";
  document.title = "SentinelNet · " + byId("breadcrumb").textContent;
  for (const link of document.querySelectorAll("[data-page]")) {
    const active = link.dataset.page === (viewingModel ? "model" : "review");
    if (active) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (viewingModel && !state.metricsLoaded) {
    state.metricsLoaded = true;
    void loadEvaluation();
  }
}

document.querySelector(".skip-link").addEventListener("click", (event) => {
  event.preventDefault();
  byId("main").focus();
});

window.addEventListener("hashchange", () => {
  navigate();
  if (location.hash === "#model" || location.hash === "#review") {
    window.scrollTo(0, 0);
    byId("main").focus({ preventScroll: true });
  }
});
navigate();
void replay(true);
