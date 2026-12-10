const invoke = window.__TAURI__?.core?.invoke;
const logEl = document.getElementById("log");
const runState = document.getElementById("run-state");
const sidecarPill = document.getElementById("sidecar");
let profiles = [];

function setPill(el, text, cls) {
  el.textContent = text;
  el.classList.remove("running", "error");
  if (cls) el.classList.add(cls);
}

function append(text, cls = "") {
  const line = document.createElement("div");
  if (cls) line.className = cls;
  line.textContent = text;
  logEl.appendChild(line);
  while (logEl.childNodes.length > 3000) logEl.removeChild(logEl.firstChild);
  logEl.scrollTop = logEl.scrollHeight;
}

// Hashes (Pearl: pool work) per second with an SI prefix.
function rate(h) {
  const units = ["H/s", "kH/s", "MH/s", "GH/s", "TH/s", "PH/s"];
  let i = 0;
  let x = Number(h) || 0;
  while (x >= 1000 && i < units.length - 1) { x /= 1000; i++; }
  return `${x.toFixed(2)} ${units[i]}`;
}

function eventText(v) {
  switch (v.event) {
    case "job":
      return `job ${v.job_id} clean=${v.clean}` +
        (v.height != null ? ` height=${v.height}` : "") +
        (v.difficulty != null ? ` difficulty=${v.difficulty}` : "");
    case "share":
      return v.accepted ? `share accepted ${v.detail || ""}` : `share REJECTED ${v.detail || ""}`;
    case "status":
      return `[${v.device}] ${rate(v.hashrate)}  A:${v.accepted} R:${v.rejected}` +
        (v.temp_c != null ? `  ${v.temp_c}°C` : "");
    case "device":
      if (v.api === "cuda") return `device ${v.index} (CUDA sm_${String(v.sm).replace(".", "")}, Pearl) ${v.name}`;
      return v.kind === "gpu"
        ? `device ${v.index} (${v.platform}:${v.device}) ${v.name}`
        : `device cpu (${v.threads} threads)`;
    case "kat":
      return `kat ${v.device}: ${v.detail}`;
    case "bench":
      return `bench ${v.device}: ${rate(v.hashrate)}`;
    case "autotune":
      return `autotune: --gpu-threads ${v.gpu_threads} --lookup-gap ${v.lookup_gap}`;
    case "stderr":
      return `stderr: ${v.msg}`;
    case "protocol":
      return `protocol: ${v.msg}`;
    default:
      return `${v.event || "event"}: ${JSON.stringify(v)}`;
  }
}

function appendEvent(v) {
  const bad = v.event === "error" || v.event === "stderr" || v.event === "protocol" ||
    (v.event === "share" && v.accepted === false);
  append(eventText(v), bad ? "tool-line" : "");
}

function profileFromForm() {
  const num = (id) => {
    const v = document.getElementById(id).value.trim();
    return v ? Number(v) : null;
  };
  const id = document.getElementById("profile-id").value ||
    `p-${Date.now().toString(36)}-${Math.floor(Math.random() * 1e6).toString(36)}`;
  return {
    schema: 1,
    id,
    name: document.getElementById("profile-name").value.trim(),
    algo: document.getElementById("profile-algo").value,
    pools: document.getElementById("profile-pools").value.split(/\s+/).filter(Boolean),
    user: document.getElementById("profile-user").value.trim(),
    cpu: document.getElementById("profile-cpu").checked,
    gpu: document.getElementById("profile-gpu").checked,
    threads: num("profile-threads"),
    devices: document.getElementById("profile-devices").value.split(",").map(s => s.trim()).filter(Boolean),
    max_temp: num("profile-max-temp"),
    lookup_gap: num("profile-lookup-gap"),
    gpu_threads: num("profile-gpu-threads"),
    gpu_batch: num("profile-gpu-batch"),
    ...pearlDims(),
  };
}

// pearl_dims only for Pearl profiles, and only when set.
function pearlDims() {
  const algo = document.getElementById("profile-algo").value;
  const d = document.getElementById("profile-pearl-dims").value.replace(/\s+/g, "");
  return algo === "pearlhash" && d ? { pearl_dims: d } : {};
}

function fillForm(p) {
  document.getElementById("profile-id").value = p?.id || "";
  document.getElementById("profile-name").value = p?.name || "";
  document.getElementById("profile-algo").value = p?.algo || "scrypt";
  document.getElementById("profile-pools").value = (p?.pools || []).join("\n");
  document.getElementById("profile-user").value = p?.user || "";
  document.getElementById("profile-cpu").checked = p ? p.cpu : true;
  document.getElementById("profile-gpu").checked = p ? p.gpu : false;
  document.getElementById("profile-threads").value = p?.threads ?? "";
  document.getElementById("profile-devices").value = (p?.devices || []).join(", ");
  document.getElementById("profile-max-temp").value = p?.max_temp ?? "";
  document.getElementById("profile-lookup-gap").value = p?.lookup_gap ?? "";
  document.getElementById("profile-gpu-threads").value = p?.gpu_threads ?? "";
  document.getElementById("profile-gpu-batch").value = p?.gpu_batch ?? "";
  document.getElementById("profile-pearl-dims").value = p?.pearl_dims ?? "";
  document.getElementById("form-title").textContent = p ? `Edit ${p.name}` : "New profile";
  renderProfiles(p?.id);
  updatePoolPresets();
}

function renderProfiles(activeId) {
  const box = document.getElementById("profiles");
  box.replaceChildren();
  for (const p of profiles) {
    const b = document.createElement("button");
    b.textContent = `${p.name} (${p.algo})`;
    if (p.id === activeId) b.classList.add("active");
    b.addEventListener("click", () => fillForm(p));
    box.appendChild(b);
  }
}

async function refreshProfiles(activeId) {
  profiles = await invoke("list_profiles");
  renderProfiles(activeId);
}

async function saveCurrent() {
  const p = profileFromForm();
  profiles = await invoke("save_profile", { profile: p });
  document.getElementById("profile-id").value = p.id;
  renderProfiles(p.id);
  append(`profile saved: ${p.name}`);
  return p;
}

async function poll() {
  if (!invoke) return;
  try {
    const events = await invoke("drain_events");
    for (const e of events) appendEvent(e);
    const st = await invoke("sidecar_status");
    if (st.running) {
      setPill(runState, `mining (pid ${st.pid})`, "running");
      setPill(sidecarPill, st.pinned ? "sidecar pinned" : "sidecar dev (unpinned)");
    } else {
      setPill(runState, "stopped");
      setPill(sidecarPill, st.binary ? "sidecar ready (stopped)" : "sidecar not found", st.binary ? "" : "error");
    }
  } catch (e) {
    setPill(sidecarPill, String(e), "error");
  }
}

document.getElementById("profile-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  try { await saveCurrent(); } catch (err) { append(`error: ${err}`, "tool-line"); }
});

document.getElementById("new-profile").addEventListener("click", () => fillForm(null));

const poolPresets = [...document.querySelectorAll("[data-pool]")];
function updatePoolPresets() {
  const algo = document.getElementById("profile-algo").value;
  for (const b of poolPresets) b.hidden = b.dataset.algo !== algo;
  document.getElementById("pearl-dims-label").hidden = algo !== "pearlhash";
}
document.getElementById("profile-algo").addEventListener("change", () => {
  // Pearl mines on NVIDIA GPUs only: switching to it turns the GPU on and
  // the CPU off (the profile check refuses anything else).
  if (document.getElementById("profile-algo").value === "pearlhash") {
    document.getElementById("profile-cpu").checked = false;
    document.getElementById("profile-gpu").checked = true;
  }
  updatePoolPresets();
});

for (const b of poolPresets) {
  b.addEventListener("click", () => {
    document.getElementById("profile-pools").value = b.dataset.pool;
  });
}
updatePoolPresets();

document.getElementById("start").addEventListener("click", async () => {
  try {
    const p = await saveCurrent();
    const pid = await invoke("start_miner", {
      profile: p,
      pass: document.getElementById("profile-pass").value,
    });
    append(`miner started (pid ${pid})`);
    await poll();
  } catch (err) { append(`start failed: ${err}`, "tool-line"); }
});

document.getElementById("stop").addEventListener("click", async () => {
  try {
    await invoke("stop_miner");
    append("miner stopped");
    await poll();
  } catch (err) { append(`stop failed: ${err}`, "tool-line"); }
});

document.getElementById("restart").addEventListener("click", async () => {
  try {
    const p = await saveCurrent();
    const pid = await invoke("restart_miner", {
      profile: p,
      pass: document.getElementById("profile-pass").value,
    });
    append(`miner restarted (pid ${pid})`);
    await poll();
  } catch (err) { append(`restart failed: ${err}`, "tool-line"); }
});

async function runTool(tool) {
  try {
    const p = profileFromForm();
    append(`running ${tool}…`, "tool-line");
    const out = await invoke("run_tool", { profile: p, tool });
    for (const e of out.events) appendEvent(e);
    if (out.stderr.trim()) append(out.stderr.trim(), "tool-line");
    if (out.status !== 0) append(`${tool} exited ${out.status}`, "tool-line");
  } catch (err) { append(`${tool} failed: ${err}`, "tool-line"); }
}

document.getElementById("devices").addEventListener("click", () => runTool("devices"));
document.getElementById("kat").addEventListener("click", () => runTool("kat"));
document.getElementById("bench").addEventListener("click", () => runTool("bench"));

document.getElementById("export").addEventListener("click", async () => {
  try {
    const path = await invoke("export_logs");
    document.getElementById("export-path").textContent = path;
    append(`log exported: ${path}`);
  } catch (err) { append(`export failed: ${err}`, "tool-line"); }
});

document.getElementById("update-check").addEventListener("click", async () => {
  const hint = document.getElementById("update-hint");
  const install = document.getElementById("update-install");
  install.hidden = true;
  hint.textContent = "checking…";
  try {
    const u = await invoke("check_updates");
    if (!u) {
      hint.textContent = "up to date";
      append("no newer version available");
      return;
    }
    hint.textContent = `available: ${u.version}`;
    install.hidden = false;
    append(`update available: ${u.version} (running ${u.current_version})`);
    if (u.notes) append(u.notes);
  } catch (err) {
    hint.textContent = "check unavailable";
    append(`update check failed: ${err}`, "tool-line");
  }
});

document.getElementById("update-install").addEventListener("click", async (e) => {
  const btn = e.currentTarget;
  const hint = document.getElementById("update-hint");
  btn.disabled = true;
  try {
    const version = await invoke("install_update");
    btn.hidden = true;
    hint.textContent = `installed ${version}; restart to use it`;
    append(`update ${version} installed. Restart the app to run it.`);
  } catch (err) {
    append(`update install failed: ${err}`, "tool-line");
  } finally {
    btn.disabled = false;
  }
});

if (!invoke) {
  append("This page must run inside the HashHard Miner desktop app.", "tool-line");
} else {
  refreshProfiles().catch((e) => append(`profiles: ${e}`, "tool-line"));
  setInterval(poll, 500);
  poll();
}
