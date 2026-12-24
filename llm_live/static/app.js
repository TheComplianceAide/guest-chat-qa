const $ = (id) => document.getElementById(id);
const sessionId = crypto.randomUUID();
let busy = false;
let mode = "route";
let fanoutSize = 10;
let useTools = false;

for (const id of ["mode-route", "mode-fanout"]) {
  $(id).addEventListener("click", () => {
    mode = id === "mode-fanout" ? "fanout" : "route";
    document.querySelectorAll(".mode button").forEach((b) => b.classList.remove("active"));
    $(id).classList.add("active");
    document.querySelector(".fanout-n").classList.toggle("visible", mode === "fanout");
  });
}

$("fanout-n").addEventListener("input", (e) => {
  fanoutSize = Number(e.target.value);
  $("fanout-n-label").textContent = String(fanoutSize);
});

$("tools-toggle").addEventListener("click", () => {
  useTools = !useTools;
  $("tools-toggle").classList.toggle("active", useTools);
});

async function loadTools() {
  try {
    const res = await fetch("/api/tools");
    const data = await res.json();
    $("tools-toggle").textContent = `Tools (${data.total_tools || 0})`;
    $("tools-toggle").title = `Built-in + MCP tools: ${(data.builtin_tools || []).join(", ")}`;
  } catch {}
}

async function loadPool() {
  try {
    const res = await fetch("/api/pool");
    const data = await res.json();
    $("pool").textContent = `${data.verified_live || 0} live / ${data.total} in pool`;
  } catch {
    $("pool").textContent = "pool loading";
  }
}

function bubble(cls, text) {
  const t = $("transcript");
  t.querySelector(".empty")?.remove();
  const el = document.createElement("div");
  el.className = "bubble " + cls;
  el.textContent = text;
  t.append(el);
  t.scrollTop = t.scrollHeight;
  return el;
}

$("composer").addEventListener("submit", async (e) => {
  e.preventDefault();
  if (busy) return;
  const message = $("message").value.trim();
  if (!message) return;
  busy = true;
  $("send").disabled = true;
  $("message").value = "";
  bubble("you", message);
  const pending = bubble(
    "pending",
    useTools
      ? "Thinking with tools & MCP..."
      : mode === "fanout"
      ? `Asking ${fanoutSize} endpoints in parallel...`
      : "Routing through public guest chats..."
  );
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message, session_id: sessionId, mode, n: fanoutSize, use_tools: useTools }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    if (data.status === "ok") {
      pending.remove();
      if (Array.isArray(data.tool_trace) && data.tool_trace.length) {
        const details = document.createElement("details");
        details.className = "tool-trace";
        const summary = document.createElement("summary");
        summary.textContent = `Used ${data.tool_trace.length} tool call${data.tool_trace.length === 1 ? "" : "s"}: ${data.tool_trace.map((t) => t.name).join(", ")}`;
        const pre = document.createElement("pre");
        pre.textContent = data.tool_trace
          .map((t) => `> ${t.name}(${JSON.stringify(t.arguments)})\n${t.result}`)
          .join("\n\n");
        details.append(summary, pre);
        $("transcript").append(details);
      }
      bubble("bot", data.reply);
      const skipped = (data.attempts || []).filter((a) => a.site !== data.site).length;
      bubble(
        "note",
        data.answers !== undefined
          ? `Best answer from ${data.site} (asked ${data.answers + skipped} endpoints, ${data.answers} replied, judged locally) in ${data.seconds}s.`
          : `Answered by ${data.site}` +
            (skipped ? ` after skipping ${skipped} unavailable site${skipped === 1 ? "" : "s"}` : "") +
            ` in ${data.seconds}s.`
      );
    } else {
      pending.remove();
      const trail = (data.attempts || []).map((a) => a.site).join(", ");
      bubble(
        "error",
        `No site returned a real reply this time.` +
          (trail ? ` Tried: ${trail}.` : "") +
          ` Failed sites cool down, so retrying soon will route differently.`
      );
    }
  } catch (err) {
    pending.remove();
    bubble("error", String(err.message || err));
  } finally {
    busy = false;
    $("send").disabled = false;
    $("message").focus();
    loadPool();
  }
});

$("message").addEventListener("input", (e) => {
  e.target.style.height = "auto";
  e.target.style.height = Math.min(e.target.scrollHeight, 160) + "px";
});

$("message").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    $("composer").requestSubmit();
  }
});

loadPool();
loadTools();
