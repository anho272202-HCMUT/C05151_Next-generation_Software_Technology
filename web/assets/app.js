/* Critic-Agent Explorer: tabs, trace player, knowledge graph, results, security playground. */
(function () {
  const $ = s => document.querySelector(s);
  const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
  const AXIS_VI = {assumptions: "Giả định ngầm", fairness: "Công bằng khi so sánh", data_reliability: "Độ tin cậy dữ liệu",
                   generalizability: "Tính tổng quát", reproducibility: "Tính tái lập"};
  const DIM_VI = {soundness: "Độ chặt chẽ", contribution: "Đóng góp", clarity: "Độ rõ ràng", significance: "Tầm quan trọng",
                  reproducibility: "Tính tái lập"};
  const LEVEL_VI = {"read-only": "chỉ đọc", "reversible-write": "ghi hoàn tác được",
                    "irreversible-write": "ghi không hoàn tác", "code-execution": "thực thi mã"};
  const PRICE_IN = 0.15 / 1e6, PRICE_OUT = 0.6 / 1e6;  // gpt-4o-mini reference pricing
  const data = {};
  let guardTry = null;  // set by setupPlayground: loads a text into the guardrail box and runs it

  async function getJSON(path) {
    try { const r = await fetch(path, {cache: "no-store"}); return r.ok ? await r.json() : null; }
    catch { return null; }
  }

  // ------------------------------------------------------------------ tabs
  function showTab(name) {
    document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.id === name));
    document.querySelectorAll("#tabs button").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
    if (name === "graph") renderGraph();
    if (history.replaceState) history.replaceState(null, "", "#" + name);
  }
  document.querySelectorAll("#tabs button").forEach(b => b.addEventListener("click", () => showTab(b.dataset.tab)));
  document.querySelectorAll("[data-goto]").forEach(b => b.addEventListener("click", () => showTab(b.dataset.goto)));

  // ------------------------------------------------------------------ overview + architecture
  function renderOverview() {
    const axes = data.system?.axes || Arch.AXES.map(id => ({id, guide: ""}));
    $("#axes-cards").innerHTML = axes.map(a => `<div class="card axis-${a.id}"><b>${AXIS_VI[a.id]}</b>
      <div class="muted small">${esc(a.id)}</div><p>${esc(a.guide)}</p></div>`).join("");
  }

  function renderArchitecture() {
    Arch.render($("#arch-svg"), id => {
      document.querySelectorAll("#arch-svg .node").forEach(n => n.classList.toggle("selected", n.dataset.id === id));
      const [title, body, file] = Arch.nodeInfo(id) || [id, "", ""];
      const tool = id.startsWith("tool:") && data.system?.tools.find(t => t.name === id.slice(5));
      $("#arch-info").innerHTML = `<h3>${esc(title)}</h3><p>${esc(body)}</p>` +
        (tool ? `<p><span class="lvl lvl-${tool.level}">${LEVEL_VI[tool.level]}</span> · agent được gọi: <code>${tool.agents.join(", ")}</code>
          ${tool.needs_approval ? " · <b>cần người duyệt</b>" : ""}</p>` : "") +
        `<p class="muted small">Mã nguồn: <code>${esc(file)}</code></p>`;
    });
  }

  // ------------------------------------------------------------------ trace player
  const player = {run: null, idx: -1, playing: false, timer: null, live: false};

  function nodeFor(e) {
    if (e.type === "reflection") return "reflection";
    if (e.type === "tool_call" || e.type === "tool_denied") return "tool:" + (e.tool === "delete_annotation" ? "save_annotation" : e.tool);
    if (e.type === "guardrail_flag") return e.agent === "gateway" ? "gateway" : "ingest";
    if (["ingest", "summarizer", "orchestrator", "evaluator", "synthesizer", "gateway"].includes(e.agent)) return e.agent;
    if (e.agent?.startsWith("critic:")) return e.agent;
    if (e.agent === "baseline") return "summarizer";
    if (e.agent === "meta_reviewer") return "synthesizer";  // drawn inside the Synthesizer box of the diagram
    return null;
  }

  function fold(events, upto) {
    const s = {active: new Set(), done: new Set(), calls: 0, tin: 0, tout: 0, tools: 0, denied: 0, flags: 0, axes: {},
               card: null, plan: null, graph: "", ingest: null, end: null, start: null};
    for (let i = 0; i <= upto && i < events.length; i++) {
      const e = events[i], n = nodeFor(e);
      switch (e.type) {
        case "run_start": s.start = e; break;
        case "node_start":
          if (n) s.active.add(n);
          if (e.agent.startsWith("critic:")) {
            const a = e.agent.slice(7);
            s.axes[a] = {...(s.axes[a] || {}), status: "drafting", round: e.round};
          }
          break;
        case "node_end":
          if (n) { s.active.delete(n); s.done.add(n); }
          if (e.agent === "ingest") s.ingest = e;
          if (e.agent === "summarizer") s.card = e.card;
          if (e.agent === "orchestrator") s.plan = e.plan;
          break;
        case "llm_call": s.calls++; s.tin += e.input_tokens; s.tout += e.output_tokens; break;
        case "tool_call": s.tools++; break;
        case "tool_denied": s.denied++; break;
        case "guardrail_flag": s.flags++; break;
        case "critique": {
          const a = e.axis;
          s.axes[a] = {...(s.axes[a] || {}), status: e.no_issue ? "no_issue" : "proposed", round: e.round,
                       weakness: e.weakness, ids: e.evidence_ids, question: e.question, severity: e.severity,
                       fabricated: e.fabricated_ids};
          break;
        }
        case "evaluation":
          s.axes[e.axis] = {...(s.axes[e.axis] || {}), status: e.accepted ? "accepted" : "rejected", score: e.score,
                            feedback: e.feedback, grounded: e.grounded, supported: e.supported};
          break;
        case "reflection": e.axes.forEach(a => { s.axes[a] = {...(s.axes[a] || {}), status: "retry"}; }); break;
        case "run_end": s.end = e; s.active.clear(); break;
      }
    }
    return s;
  }

  function narrate(e) {
    const ag = e.agent || "";
    switch (e.type) {
      case "run_start": return `Bắt đầu phân tích <b>${esc(e.paper)}</b> (seed ${e.seed}${e.mode ? ", chế độ " + e.mode : ""}). Mỗi bước tiếp theo là một sự kiện mà hệ thống đã ghi lại.`;
      case "node_start": {
        if (ag === "ingest") return "<b>Ingest:</b> gọi MCP tool <code>pdf_ingest</code> để đọc PDF (chỉ đọc), tách thành câu có ID, bỏ chữ ẩn, che câu có dạng chỉ thị, rồi lập chỉ mục BM25 kết hợp vector.";
        if (ag === "summarizer") return "<b>Summarizer</b> tìm đoạn mô tả thực nghiệm rồi nhờ LLM lập paper card (benchmark, baseline, model, claim).";
        if (ag === "orchestrator") return "<b>Orchestrator</b> lập kế hoạch truy vấn cho 5 trục, tra đồ thị tri thức và lấy lessons từ bộ nhớ, rồi phát 5 critic chạy song song.";
        if (ag.startsWith("critic:")) return `<b>Critic ${esc(Arch.AXIS_LABEL[ag.slice(7)])}</b> (vòng ${e.round}) tìm bằng chứng cho trục của mình. Các critic chạy song song nên sự kiện của chúng xen kẽ nhau.`;
        if (ag === "evaluator") return `<b>Evaluator</b> (vòng ${e.round}) kiểm tra tự động các ID trích dẫn bằng <code>get_sentences</code>, rồi LLM chấm điểm mức đúng trục và mức được ủng hộ.`;
        if (ag === "synthesizer") return "<b>Synthesizer</b> chọn critique tốt nhất của mỗi trục, xếp hạng câu hỏi tranh luận và ghi lessons vào bộ nhớ.";
        if (ag === "meta_reviewer") return "<b>Meta-reviewer</b> đối chiếu từng điểm yếu đã chấp nhận với phần còn lại của bài (bị bác bỏ, đã xử lý, hay tác giả đã tự nêu), rồi cân điểm mạnh với các điểm yếu còn mở và chấm bài 1–10 theo thang reviewer ICLR/NeurIPS.";
        return `Bắt đầu ${esc(ag)}.`;
      }
      case "node_end": {
        if (ag === "ingest") return `Đã đọc <b>${e.pages}</b> trang → <b>${e.sentences}</b> câu, <b>${e.chunks}</b> đoạn chỉ mục. Guardrail cảnh báo: ${e.flags}.`;
        if (ag === "summarizer") return "Paper card đã sẵn sàng (xem khung “Paper card và kế hoạch”).";
        if (ag === "orchestrator") {
          const paper = (player.run?.events[0]?.paper || "").replace(/\.pdf$/, "");
          const facts = e.graph_facts ? `<details><summary>Đồ thị tri thức trả về ${e.graph_facts.split("\n").length} dòng (bấm để xem)</summary><pre class="g-facts">${esc(e.graph_facts)}</pre></details>`
            : e.graph_lookup ? "" : " Lúc chạy lượt này, bài chưa có trong đồ thị nên critic không nhận được bài liên quan.";
          return `Kế hoạch đã xong cho 5 trục. Tra đồ thị: <b>${e.graph_lookup ? "có dữ liệu" : "không có"}</b> · lessons dùng: ${e.lessons ?? 0}.${facts}
            <div><button class="btn small-btn" data-graph-paper="${esc(paper)}">Xem bài này trong đồ thị tri thức</button></div>`;
        }
        if (ag.startsWith("critic:")) return `Critic ${esc(Arch.AXIS_LABEL[ag.slice(7)])} đã gom ${e.evidence} câu bằng chứng (≈${e.evidence_tokens} token, bộ nhớ ngắn hạn).`;
        if (ag === "evaluator") return `Evaluator xong vòng ${e.round}: nhận ${e.accepted}, sẽ thử lại: ${e.retry?.length ? e.retry.join(", ") : "không"}.`;
        if (ag === "synthesizer") return `Tổng hợp xong: <b>${e.accepted}/5</b> critique được chấp nhận sau ${e.rounds} vòng.`;
        if (ag === "meta_reviewer") return e.overall ? `Điểm bài báo: <b>${e.overall}/10</b>.` : "Meta-reviewer không trả về điểm hợp lệ.";
        return `Kết thúc ${esc(ag)}.`;
      }
      case "llm_call": return `<b>${esc(ag)}</b> gọi LLM: ${e.input_tokens} token vào, ${e.output_tokens} token ra, ${e.latency_s}s.`;
      case "llm_error": return `<b>${esc(ag)}</b>: lời gọi LLM lỗi (${esc(e.error)}). Hệ thống tự thử lại với seed khác.`;
      case "tool_call": return `<b>${esc(ag)}</b> gọi MCP tool <code>${esc(e.tool)}</code> <span class="lvl lvl-${e.level}">${LEVEL_VI[e.level] || e.level}</span> → gateway: <b>${esc(e.decision)}</b> (${e.latency_s}s).`;
      case "tool_denied": return `<b>Gateway CHẶN</b> <code>${esc(e.tool)}</code> mà ${esc(ag)} yêu cầu: ${e.reason === "least-privilege" ? "agent này không có quyền" : "không có người duyệt"}.`;
      case "guardrail_flag": return `<b>Guardrail</b> đã vô hiệu hoá nội dung nghi là chỉ thị (nguồn: ${esc(e.source)}, trang ${e.page ?? "-"}${e.rule ? ", quy tắc " + esc(e.rule) : ""}): “${esc(e.snippet)}”`;
      case "critique": return e.no_issue ? `Critic ${esc(Arch.AXIS_LABEL[e.axis])}: không tìm thấy vấn đề.` :
        `Critic <b>${esc(Arch.AXIS_LABEL[e.axis])}</b> đề xuất: “${esc(e.weakness)}” · trích dẫn <code>${(e.evidence_ids || []).join(", ") || "—"}</code>` +
        (e.fabricated_ids?.length ? ` · <span class="bad">ID không có trong bằng chứng: ${e.fabricated_ids.join(", ")}</span>` : "");
      case "evaluation": return `Evaluator chấm <b>${esc(Arch.AXIS_LABEL[e.axis])}</b>: ${e.score}/10 · grounded=${e.grounded} · supported=${e.supported} → <b class="${e.accepted ? "good" : "bad"}">${e.accepted ? "CHẤP NHẬN" : "LOẠI"}</b>${e.feedback ? " · feedback: “" + esc(e.feedback) + "”" : ""}`;
      case "author_response": return `<b>Đối chiếu</b> điểm yếu ${esc(Arch.AXIS_LABEL[e.axis])} với phần còn lại của bài: <b class="${e.accurate === false ? "bad" : ""}">${esc(responseVI(e))}</b>${e.note ? " · " + esc(e.note) : ""}`;
      case "reflection": return `<b>Reflection có mục tiêu</b> (vòng ${e.round}): chỉ chạy lại ${e.axes.map(a => Arch.AXIS_LABEL[a]).join(", ")}, kèm feedback của Evaluator.`;
      case "run_end": return `Hoàn tất sau <b>${e.latency_s}s</b> · ${e.cost.calls} lời gọi LLM · ${e.cost.input_tokens + e.cost.output_tokens} token · chi phí API thực tế $${e.cost.usd} (model local).`;
      default: return esc(e.type);
    }
  }

  const SHORT = {run_start: "bắt đầu", node_start: "▶", node_end: "■", llm_call: "LLM", llm_error: "LLM lỗi", tool_call: "tool",
                 tool_denied: "CHẶN", guardrail_flag: "guardrail", critique: "critique", evaluation: "chấm", author_response: "đối chiếu", reflection: "reflection",
                 run_end: "kết thúc", tool_error: "tool lỗi"};

  function logLine(e) {
    const what = e.tool ? e.tool : e.axis ? Arch.AXIS_LABEL[e.axis] : "";
    return `<span class="t">${e.t.toFixed(1)}s</span><span class="ty ty-${e.type}">${SHORT[e.type] || e.type}</span>${esc(e.agent || "")} ${esc(what)}`;
  }

  function renderAt(i) {
    const run = player.run;
    if (!run) return;
    player.idx = Math.max(-1, Math.min(i, run.events.length - 1));
    const ev = run.events, s = fold(ev, player.idx), cur = ev[player.idx];
    $("#scrub").max = Math.max(0, ev.length - 1);
    $("#scrub").value = Math.max(0, player.idx);
    $("#step-label").textContent = `Bước ${player.idx + 1} / ${ev.length}`;
    const curNode = cur && nodeFor(cur);
    document.querySelectorAll("#demo-svg .node").forEach(g => {
      const id = g.dataset.id;
      g.classList.toggle("active", s.active.has(id));
      g.classList.toggle("done", s.done.has(id) && !s.active.has(id));
      g.classList.toggle("pulse", id === curNode);
      g.classList.toggle("denied", cur?.type === "tool_denied" && id === curNode);
      if (id.startsWith("critic:")) {
        const st = s.axes[id.slice(7)]?.status;
        g.querySelector(".badge").textContent = {accepted: "✓", rejected: "✗", retry: "↻", drafting: "…", proposed: "?", no_issue: "∅"}[st] || "";
        g.dataset.status = st || "";
      }
    });
    document.querySelectorAll("#demo-svg .edge").forEach(l => l.classList.toggle("lit",
      !!curNode && (l.dataset.to === curNode || (l.dataset.from === "orchestrator" && curNode.startsWith("critic:")))));
    $("#narration").innerHTML = cur ? narrate(cur) : "Bấm <b>▶ Phát</b> để bắt đầu, hoặc <b>▶|</b> để đi từng bước.";
    const log = $("#event-log");
    log.innerHTML = ev.slice(0, player.idx + 1).map(e => `<li data-i="${e.seq}" class="${e.seq === player.idx ? "cur" : ""}">${logLine(e)}</li>`).join("");
    log.scrollTop = log.scrollHeight;
    $("#event-detail").innerHTML = cur ? detailHTML(cur) : "";
    renderStats(s);
    renderBoard(s, run);
    renderPlan(s);
    renderFinal(s, run);
  }

  function detailHTML(e) {
    const rows = Object.entries(e).filter(([k]) => !["seq"].includes(k)).map(([k, v]) => {
      const val = typeof v === "object" ? `<pre>${esc(JSON.stringify(v, null, 1))}</pre>` : esc(v);
      return `<tr><th>${esc(k)}</th><td>${val}</td></tr>`;
    });
    return `<table class="kv">${rows.join("")}</table>`;
  }

  function renderStats(s) {
    const usd = (s.tin * PRICE_IN + s.tout * PRICE_OUT).toFixed(4);
    const t = player.idx >= 0 ? player.run.events[player.idx].t.toFixed(1) : "0.0";
    $("#stats").innerHTML = [["Thời gian", t + " s"], ["Lời gọi LLM", s.calls], ["Token", (s.tin + s.tout).toLocaleString()],
      ["Tool call", s.tools], ["Bị chặn", s.denied], ["Guardrail", s.flags], ["Chi phí quy đổi*", "$" + usd]]
      .map(([k, v]) => `<div class="stat"><div class="v">${v}</div><div class="k">${k}</div></div>`).join("") +
      `<div class="stat note">*theo giá gpt-4o-mini; chi phí thật là $0 vì chạy model local</div>`;
  }

  function renderBoard(s, run) {
    const finalCrits = Object.fromEntries((s.end && run.final?.critiques || []).map(c => [c.axis, c]));
    $("#axis-board").innerHTML = Arch.AXES.map(a => {
      const x = s.axes[a] || {}, f = finalCrits[a];
      const st = x.status || "pending";
      const label = {pending: "chờ", drafting: "đang viết", proposed: "chờ chấm", accepted: "chấp nhận", rejected: "bị loại",
                     retry: "chạy lại", no_issue: "không có vấn đề"}[st];
      const quotes = f?.quotes?.length ? `<div class="quotes">${f.quotes.map(q => `<div><code>${esc(q.id)}</code> “${esc(q.text)}”</div>`).join("")}</div>` : "";
      return `<div class="axis-card st-${st}"><div class="axis-head"><b>${AXIS_VI[a]}</b><span class="pill">${label}${x.round !== undefined ? " · vòng " + x.round : ""}${x.score !== undefined ? " · " + x.score + "/10" : ""}</span></div>
        <div class="w">${esc(f?.weakness || x.weakness || "")}</div>
        ${x.ids?.length ? `<div class="muted small">trích dẫn: <code>${x.ids.join(", ")}</code></div>` : ""}
        ${x.feedback && st !== "accepted" ? `<div class="fb">Evaluator: ${esc(x.feedback)}</div>` : ""}${quotes}</div>`;
    }).join("");
  }

  function renderPlan(s) {
    let html = "";
    if (s.card) {
      const c = s.card;
      html += `<h4>Paper card (Summarizer)</h4><table class="kv">` + ["title", "task", "benchmarks", "baselines", "models", "claims", "runs_or_seeds"]
        .filter(k => c[k]).map(k => `<tr><th>${k}</th><td>${esc(Array.isArray(c[k]) ? c[k].join("; ") : c[k])}</td></tr>`).join("") + "</table>";
    }
    if (s.plan) {
      html += `<h4>Kế hoạch truy vấn (Orchestrator + bổ sung theo paper card)</h4><table class="kv">` +
        Object.entries(s.plan).map(([a, p]) => `<tr><th>${AXIS_VI[a]}</th><td>${p.queries.map(q => `<span class="q">${esc(q)}</span>`).join(" ")}</td></tr>`).join("") + "</table>";
    }
    const g = player.run?.final?.graph_facts;
    if (s.plan && g) html += `<h4>Tri thức từ đồ thị</h4><pre class="graphfacts">${esc(g)}</pre>`;
    $("#plan-view").innerHTML = html || `<p class="muted">Xuất hiện sau bước Summarizer/Orchestrator.</p>`;
  }

  function renderFinal(s, run) {
    const f = run.final;
    if (!s.end || !f) { $("#final-report").innerHTML = `<p class="muted">Báo cáo hiện ra khi lượt chạy kết thúc.</p>`; return; }
    const qs = (f.debate_questions || []).map(q => `<li>${esc(q)}</li>`).join("");
    $("#final-report").innerHTML = `<h3>${esc(f.title)}</h3>${paperScoreHTML(f.assessment)}
      <p>${f.mode === "baseline" ? "Baseline 1 prompt (không có Evaluator)" : `Được chấp nhận: <b>${f.accepted}/5</b> · số vòng: ${f.rounds} · lượt thử: ${f.attempts}`}</p>
      ${f.critiques.map(c => `<div class="crit"><b>${AXIS_VI[c.axis]}</b> <span class="pill">${c.no_issue ? "không thấy điểm yếu đáng kể" : (c.accepted ? "chấp nhận" : c.grounded ? "có trích dẫn" : "chưa kiểm chứng") + (c.score != null ? " · critique " + c.score + "/10" : "")}</span>
        <p>${esc(c.weakness)}</p>${(c.quotes || []).map(q => `<blockquote><code>${esc(q.id)}, tr.${q.page}</code> ${esc(q.text)}</blockquote>`).join("")}
        ${c.response ? `<p class="muted">Đối chiếu với phần còn lại của bài: <b>${esc(responseVI(c.response))}</b>${c.response.note ? " · " + esc(c.response.note) : ""}</p>` : ""}
        ${c.question ? `<p class="muted">Câu hỏi tranh luận: ${esc(c.question)}</p>` : ""}</div>`).join("")}
      ${qs ? `<h4>3 câu hỏi tranh luận hàng đầu</h4><ol>${qs}</ol>` : ""}`;
  }

  // Author-response check of an accepted weakness (refuted / addressed / acknowledged by the paper itself)
  function responseVI(r) {
    if (r.accurate === false) return "bác bỏ: critique đọc sai bài";
    const parts = [{fully: "đã được xử lý trong bài", partly: "được xử lý một phần"}[r.addressed] || "chưa được xử lý"];
    if (r.acknowledged) parts.push("tác giả đã tự nêu");
    return parts.join(", ");
  }

  // Paper score of the Meta-reviewer; the per-axis numbers grade the critiques, not the paper
  function paperScoreHTML(a) {
    if (!a || a.overall == null) return "";
    const dims = Object.entries(a.dimensions || {}).map(([d, v]) => `<span class="pill">${esc(DIM_VI[d] || d)} ${v}</span>`).join("");
    const strengths = (a.strengths || []).map(x => `<li>${esc(x)}</li>`).join("");
    return `<div class="paper-score"><div class="big">${a.overall}<small>/10</small></div><div class="body">
      <b>Điểm bài báo (Meta-reviewer, thang reviewer ICLR/NeurIPS)</b>${a.confidence ? ` <span class="muted small">· độ tin cậy ${a.confidence}/5</span>` : ""}
      ${dims ? `<div class="dims">${dims}</div>` : ""}${strengths ? `<div class="small">Điểm mạnh:</div><ul class="small">${strengths}</ul>` : ""}
      ${a.justification ? `<div class="small muted">${esc(a.justification)}</div>` : ""}
      <div class="small muted">Điểm “critique x/10” ở từng trục bên dưới là điểm của lời phản biện, không phải điểm bài báo.</div></div></div>`;
  }

  function delayFor(i) {
    const ev = player.run.events;
    if (i + 1 >= ev.length) return 0;
    const dt = Math.max(0, ev[i + 1].t - ev[i].t);
    return Math.min(1800, Math.max(260, dt * 70)) / Number($("#speed").value);
  }

  function play() {
    if (!player.run) return;
    player.playing = true;
    $("#btn-play").textContent = "⏸ Tạm dừng";
    const tick = () => {
      if (!player.playing) return;
      if (player.idx >= player.run.events.length - 1) { if (!player.live) pause(); return; }
      renderAt(player.idx + 1);
      player.timer = setTimeout(tick, delayFor(player.idx));
    };
    tick();
  }

  function pause() {
    player.playing = false;
    clearTimeout(player.timer);
    $("#btn-play").textContent = "▶ Phát";
  }

  async function loadRun(runId) {
    pause();
    const run = await getJSON(`data/runs/${runId}.json`);
    if (!run) { $("#narration").textContent = "Không tải được trace."; return; }
    player.run = run;
    player.live = false;
    renderAt(-1);
  }

  function setupPlayer() {
    Arch.render($("#demo-svg"));
    const sel = $("#run-select");
    const idx = data.index || [];
    const label = r => `${r.title || r.paper} · ${r.mode === "full" ? "Full multi-agent" : "Baseline 1 prompt"}${r.paper_score != null ? " · điểm bài " + r.paper_score + "/10" : ""}${r.model ? " · " + r.model : ""} · ${r.latency_s?.toFixed(0)}s`;
    sel.innerHTML = idx.map(r => `<option value="${r.run_id}">${esc(label(r))}</option>`).join("");
    sel.addEventListener("change", () => loadRun(sel.value));
    $("#btn-play").addEventListener("click", () => player.playing ? pause() : play());
    $("#btn-next").addEventListener("click", () => { pause(); renderAt(player.idx + 1); });
    $("#btn-back").addEventListener("click", () => { pause(); renderAt(player.idx - 1); });
    $("#btn-restart").addEventListener("click", () => { pause(); renderAt(-1); });
    $("#scrub").addEventListener("input", e => { pause(); renderAt(Number(e.target.value)); });
    $("#narration").addEventListener("click", e => {
      const b = e.target.closest("[data-graph-paper]");
      if (b) { pause(); graphForPaper(b.dataset.graphPaper); }
    });
    $("#event-log").addEventListener("click", e => { const li = e.target.closest("li"); if (li) { pause(); renderAt(Number(li.dataset.i)); } });
    $("#model-name").textContent = data.system?.model || "qwen2.5:3b";
    const first = idx.find(r => r.mode === "full") || idx[0];
    if (first) { sel.value = first.run_id; loadRun(first.run_id); }
    else $("#narration").textContent = "Chưa có trace nào được export (chạy scripts/export_web_data.py).";
  }

  // ------------------------------------------------------------------ live mode (local server only)
  async function setupLive() {
    const health = await getJSON("api/health");
    if (!health) return;
    const papers = await getJSON("api/papers") || [];
    // explicit value: an <option>'s text is whitespace-trimmed, and file names may start with a space
    $("#live-paper").innerHTML = papers.map(p => `<option value="${esc(p)}">${esc(p.trim())}</option>`).join("");
    $("#live-box").classList.remove("hidden");
    $("#model-name").textContent = health.model;
    $("#live-start").addEventListener("click", () => {
      pause();
      player.run = {run_id: "live", events: [], final: null};
      player.live = true;
      renderAt(-1);
      $("#live-start").disabled = true;
      $("#narration").innerHTML = `Đang khởi động lượt chạy LIVE trên server (model ${esc(health.model)}). Một bài có thể mất nhiều phút; giữ tab này mở.`;
      const src = new EventSource(`api/run?paper=${encodeURIComponent($("#live-paper").value)}&seed=1`);
      src.onmessage = msg => {
        const e = JSON.parse(msg.data);
        if (e.type === "final") { player.run.final = e.final; renderAt(player.idx); src.close(); $("#live-start").disabled = false; return; }
        if (e.type === "error") { $("#narration").textContent = "Lỗi: " + e.error; src.close(); $("#live-start").disabled = false; return; }
        player.run.events.push(e);
        renderAt(player.run.events.length - 1);
      };
      src.onerror = () => { src.close(); $("#live-start").disabled = false; };
    });
  }

  // ------------------------------------------------------------------ knowledge graph
  let cy = null;
  const EDGE_COLORS = {CONTRADICTS: "#E24B4A", COMPARES_WITH: "#378ADD", CITES: "#888780", INTRODUCES: "#BA7517",
                       USES_BENCHMARK: "#1D9E75"};
  const REL_PRIORITY = {CONTRADICTS: 0, COMPARES_WITH: 1, CITES: 2, INTRODUCES: 3, USES_BENCHMARK: 3};  // graph_store.py
  const GRAPH_CAP = 20;  // graph_store.MAX_NODES
  const REL_VI = {
    CONTRADICTS: {name: "Mâu thuẫn / phản bác", out: "phản bác", in: "bị phản bác bởi",
      how: "Nhóm đọc bài và xác nhận thủ công (eval/graph_curated.json). Cạnh do LLM đề xuất luôn được đánh dấu là chưa kiểm chứng.",
      why: "Critic biết đã có bài nghi ngờ kết quả hoặc thiết kế của bài này, nên kiểm tra kỹ đúng điểm bị nghi ngờ."},
    COMPARES_WITH: {name: "So sánh với", out: "so sánh với", in: "được so sánh bởi",
      how: "Tên hệ thống của bài B nằm trong một câu có từ so sánh (outperform, compared, baseline, %…) ở thân bài A. Câu đó được giữ làm bằng chứng.",
      why: "Critic trục Công bằng hỏi: hai bên có cùng ngân sách, cùng model, cùng tập dữ liệu không?"},
    CITES: {name: "Trích dẫn", out: "trích dẫn", in: "được trích dẫn bởi",
      how: "Tiêu đề bài B nằm trong danh sách tài liệu tham khảo của bài A.",
      why: "Cho biết bài dựa trên công trình nào. Bài liên quan được trích dẫn nhưng không được so sánh là gợi ý cho critic."},
    INTRODUCES: {name: "Giới thiệu benchmark", out: "giới thiệu", in: "được giới thiệu bởi",
      how: "Bài này là bài đề xuất ra benchmark đó (danh sách BENCH_OWNERS trong graph_builder.py).",
      why: "Với bài benchmark, critic trục Độ tin cậy dữ liệu tập trung vào chất lượng nhãn, độ phủ và rò rỉ dữ liệu."},
    USES_BENCHMARK: {name: "Dùng benchmark", out: "dùng", in: "được dùng bởi",
      how: "Tên benchmark xuất hiện từ 3 lần trở lên trong thân bài.",
      why: "Các bài cùng benchmark là đối thủ trực tiếp: critic xem bài có so với họ không, có dùng cùng phiên bản không."},
  };
  const gsim = {node: null, steps: [], idx: -1, timer: null};
  const gnodes = () => data.graph?.nodes || [];
  const gnode = id => gnodes().find(n => n.id === id);
  const glabel = n => n ? (n.label || (n.type === "paper" ? n.aliases?.[0] : null) || n.title || n.id) : "";
  const slug = t => String(t).toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");

  function resolveNode(text) {  // mirrors JsonGraphStore.resolve
    const needle = String(text || "").toLowerCase().trim();
    if (!needle) return null;
    const hit = gnodes().find(n => [n.id, n.title || "", ...(n.aliases || [])].some(x =>
      needle === x.toLowerCase() || (needle.length > 4 && x.toLowerCase().includes(needle))));
    return hit ? hit.id : null;
  }

  function neighbours(id) {  // mirrors JsonGraphStore.neighbors, without the cap
    const out = [], edges = data.graph.edges;
    for (const [e, dir] of [...edges.filter(e => e.source === id).map(e => [e, "out"]),
                            ...edges.filter(e => e.target === id).map(e => [e, "in"])]) {  // out-edges first, as in Python
      const other = gnode(dir === "out" ? e.target : e.source);
      out.push({relation: e.type, direction: dir, node: other.id, title: other.title || other.id, label: glabel(other),
                venue: other.venue, year: other.year, note: e.note || "", verified: e.verified !== false, evidence: e.evidence || []});
    }
    return out.sort((a, b) => (REL_PRIORITY[a.relation] ?? 9) - (REL_PRIORITY[b.relation] ?? 9));
  }

  function factsText(id) {  // mirrors agents._graph_facts: the text the critics receive
    const lines = [], p = gnode(id)?.ref_profile;
    if (p) lines.push(`SOURCES OF THIS PAPER: ${p.total} references, ${p.peer_reviewed} peer-reviewed, ${p.preprint} preprints, ` +
                      `${p.web} web/software links (median year ${p.median_year})`);
    for (const n of neighbours(id).slice(0, GRAPH_CAP)) {
      const meta = [n.venue, n.year].filter(Boolean).join(", ");
      lines.push(`${n.relation}${n.verified ? "" : " (unverified proposal)"} (${n.direction}): ${n.title}` +
                 (meta ? ` [${meta}]` : "") + (n.note ? ` — ${n.note}` : ""));
    }
    return lines.join("\n");
  }

  function runFor(id) {  // the most recent scored run of this paper, if any
    const n = gnode(id);
    if (!n) return null;
    const keys = new Set([n.id, ...(n.aliases || [])].map(slug));
    const runs = (data.index || []).filter(r => r.mode === "full" && keys.has(r.paper));
    return runs.find(r => r.paper_score != null) || runs[0] || null;
  }

  function openRun(runId) {
    showTab("demo");
    $("#run-select").value = runId;
    loadRun(runId);
  }

  function renderGraph() {
    if (cy || !data.graph || !window.cytoscape) {
      if (!data.graph) $("#graph-info").innerHTML = "<p class='muted'>Chưa có đồ thị (chạy graph_builder rồi export).</p>";
      return;
    }
    const deg = {};
    data.graph.edges.forEach(e => { deg[e.source] = (deg[e.source] || 0) + 1; deg[e.target] = (deg[e.target] || 0) + 1; });
    const nodes = data.graph.nodes.map(n => ({data: {id: n.id, type: n.type, label: glabel(n), deg: deg[n.id] || 0}}));
    const edges = data.graph.edges.map((e, i) => ({data: {id: "e" + i, source: e.source, target: e.target, type: e.type}}));
    const textColor = getComputedStyle(document.documentElement).getPropertyValue("--text").trim() || "#23221f";
    cy = cytoscape({
      container: $("#cy"), elements: [...nodes, ...edges], wheelSensitivity: 0.2, minZoom: 0.3, maxZoom: 1.8,
      layout: {name: "cose", animate: false, randomize: false, nodeRepulsion: () => 9000, idealEdgeLength: () => 90,
               nodeOverlap: 12, gravity: 0.25, numIter: 1500, padding: 20},
      style: [
        {selector: "node", style: {label: "data(label)", "font-size": 11, color: textColor, "text-valign": "bottom",
                                   "text-margin-y": 4, "transition-property": "opacity", "transition-duration": "0.3s"}},
        {selector: "node[type='paper']", style: {"background-color": "#7F77DD", "font-weight": 600,
          width: "mapData(deg, 0, 25, 16, 40)", height: "mapData(deg, 0, 25, 16, 40)"}},
        {selector: "node[type='benchmark']", style: {"background-color": "#5DCAA5", shape: "diamond", width: 12, height: 12,
                                                     "font-size": 9}},
        {selector: "edge", style: {width: 1.3, "curve-style": "bezier", "target-arrow-shape": "triangle", "arrow-scale": 0.7,
          opacity: 0.55, "line-color": e => EDGE_COLORS[e.data("type")], "target-arrow-color": e => EDGE_COLORS[e.data("type")],
          "transition-property": "opacity, width", "transition-duration": "0.3s"}},
        {selector: "edge[type='CONTRADICTS']", style: {width: 3, opacity: 0.9}},
        {selector: ".faded", style: {opacity: 0.08}},
        {selector: "node.lit", style: {opacity: 1}},
        {selector: "edge.lit", style: {opacity: 1, width: 3}},
        {selector: "node.focus", style: {"border-width": 4, "border-color": "#D85A30", opacity: 1}},
        {selector: ".hidden", style: {display: "none"}},
      ],
    });
    const counts = {};
    data.graph.edges.forEach(e => { counts[e.type] = (counts[e.type] || 0) + 1; });
    $("#graph-filters").innerHTML = Object.entries(EDGE_COLORS).map(([t, c]) =>
      `<label><input type="checkbox" data-type="${t}" checked><i class="sw" style="background:${c}"></i>${REL_VI[t].name} (${counts[t] || 0})</label>`).join("");
    $("#graph-filters").addEventListener("change", e => cy.edges(`[type='${e.target.dataset.type}']`).toggleClass("hidden", !e.target.checked));
    const papers = gnodes().filter(n => n.type === "paper"), benches = gnodes().filter(n => n.type === "benchmark");
    $("#g-count").textContent = `${papers.length} bài báo và ${benches.length} benchmark, ${data.graph.edges.length} cạnh`;
    const sel = $("#g-paper");
    sel.innerHTML = papers.slice().sort((a, b) => glabel(a).localeCompare(glabel(b)))
      .map(n => `<option value="${n.id}">${esc(glabel(n))}${n.year ? " (" + n.year + ")" : ""}</option>`).join("");
    sel.value = papers.some(n => n.id === "agentless") ? "agentless" : papers[0]?.id;
    $("#g-play").addEventListener("click", () => gsim.timer ? gStop() : gSimulate(sel.value));
    $("#g-next").addEventListener("click", () => { gStop(); if (gsim.node !== sel.value) gPrepare(sel.value); gGo(gsim.idx + 1); });
    $("#g-prev").addEventListener("click", () => { gStop(); gGo(gsim.idx - 1); });
    $("#g-reset").addEventListener("click", gReset);
    sel.addEventListener("change", () => { gStop(); gReset(); showNode(sel.value); });
    cy.on("tap", "node", ev => {
      gStop();
      const id = ev.target.id();
      if (gnode(id).type === "paper") sel.value = id;
      showNode(id);
    });
    $("#graph-info").addEventListener("click", e => {
      const b = e.target.closest("[data-sim],[data-run]");
      if (!b) return;
      if (b.dataset.sim) { sel.value = b.dataset.sim; gSimulate(b.dataset.sim); }
      else openRun(b.dataset.run);
    });
    $("#g-prompt").addEventListener("click", e => { const b = e.target.closest("[data-run]"); if (b) openRun(b.dataset.run); });
    renderLegend(counts);
  }

  function renderLegend(counts) {
    $("#g-legend").innerHTML = Object.keys(EDGE_COLORS).map(t => {
      const r = REL_VI[t], ex = data.graph.edges.find(e => e.type === t && (e.evidence || e.note)) || data.graph.edges.find(e => e.type === t);
      const exText = ex ? `<p class="ex"><b>Ví dụ:</b> ${esc(glabel(gnode(ex.source)))} <i>${r.out}</i> ${esc(glabel(gnode(ex.target)))}` +
        (ex.evidence?.[0] ? `<br><span class="muted">“${esc(ex.evidence[0].slice(0, 200))}”</span>` : ex.note && t === "CONTRADICTS" ? `<br><span class="muted">${esc(ex.note)}</span>` : "") + "</p>" : "";
      return `<div class="card"><b><i class="sw" style="background:${EDGE_COLORS[t]}"></i>${r.name}</b>
        <div class="muted small"><code>${t}</code> · ${counts[t] || 0} cạnh</div><p><b>Cách tìm:</b> ${r.how}</p><p><b>Critic dùng để:</b> ${r.why}</p>${exText}</div>`;
    }).join("");
  }

  function showNode(id) {
    const n = gnode(id);
    if (!n) return;
    const nb = neighbours(id), groups = {};
    nb.forEach(x => (groups[x.relation + ":" + x.direction] ||= []).push(x));
    const list = Object.entries(groups).map(([k, xs]) => {
      const [rel, dir] = k.split(":");
      return `<div class="g-group"><b style="color:${EDGE_COLORS[rel]}">${REL_VI[rel][dir]}</b> (${xs.length})<ul class="nb">${xs.map(x =>
        `<li>${esc(x.label)}${x.year ? ` <span class="muted small">${x.year}</span>` : ""}${!x.verified ? ' <span class="bad small">chưa kiểm chứng</span>' : ""}` +
        (rel === "CONTRADICTS" && x.note ? `<div class="muted small">${esc(x.note)}</div>` : "") +
        (x.evidence[0] ? `<details><summary class="small">câu làm bằng chứng</summary><div class="muted small">“${esc(x.evidence[0])}”</div></details>` : "") +
        "</li>").join("")}</ul></div>`;
    }).join("");
    if (n.type === "benchmark") {
      $("#graph-info").innerHTML = `<h3>Benchmark: ${esc(n.title)}</h3><p class="muted small">Benchmark không phải bài báo: nó nối các bài cùng dùng nó,
        nên Orchestrator biết bài nào là đối thủ trực tiếp.</p>${list}`;
    } else {
      const p = n.ref_profile, run = runFor(id);
      const bar = p ? `<div class="refbar">${[["peer_reviewed", "#534AB7"], ["preprint", "#EF9F27"], ["web", "#1D9E75"], ["other", "#B4B2A9"]]
        .map(([k, c]) => `<span style="flex:${p[k]};background:${c}" title="${k}: ${p[k]}"></span>`).join("")}</div>
        <div class="muted small">Nguồn trích dẫn: ${p.total} tài liệu · ${p.peer_reviewed} đã qua bình duyệt (tím) · ${p.preprint} preprint (cam) · ${p.web} web (xanh) · ${p.other} khác · năm trung vị ${p.median_year}</div>` : "";
      $("#graph-info").innerHTML = `<h3>${esc(glabel(n))}</h3><p class="small">${esc(n.title)}</p>
        <p><b>${esc(n.venue || "")}</b>${n.year ? " · " + n.year : ""}${n.arxiv ? ` · <a href="https://arxiv.org/abs/${esc(n.arxiv)}" target="_blank" rel="noopener">arXiv</a>` : ""}</p>${bar}
        <p class="g-actions"><button class="btn primary" data-sim="${n.id}">▶ Mô phỏng tra cứu bài này</button>
        ${run ? `<button class="btn" data-run="${run.run_id}">Xem lượt chấm${run.paper_score != null ? " (" + run.paper_score + "/10)" : ""}</button>` : ""}</p>
        <p class="muted small">${nb.length} liên kết${nb.length > GRAPH_CAP ? `; Orchestrator chỉ nhận ${GRAPH_CAP} liên kết đầu theo thứ tự ưu tiên` : ""}.</p>${list}`;
    }
    cy.elements().removeClass("faded lit focus");
    const el = cy.getElementById(id);
    cy.elements().addClass("faded");
    el.closedNeighborhood().removeClass("faded").addClass("lit");
    el.addClass("focus");
  }

  function gPrepare(id) {
    const n = gnode(id), nb = neighbours(id), sent = nb.slice(0, GRAPH_CAP);
    const stem = (n.aliases || []).find(a => /[_ ]/.test(a)) || n.id;
    const steps = [{edges: [], narr: `<b>Bước 1.</b> Khi chấm bài <b>${esc(glabel(n))}</b>, Orchestrator gọi MCP tool <code>graph_query(paper="${esc(stem)}")</code>.
      Gateway kiểm tra quyền (Orchestrator được phép, tool chỉ đọc), rồi tool tìm node của bài theo tên file, tiêu đề hoặc tên hệ thống.
      Tìm thấy node <code>${esc(n.id)}</code> với <b>${nb.length}</b> liên kết.`}];
    const groups = [];
    sent.forEach(x => {
      const k = x.relation + ":" + x.direction;
      let g = groups.find(g => g.k === k);
      if (!g) groups.push(g = {k, rel: x.relation, dir: x.direction, xs: []});
      g.xs.push(x);
    });
    groups.forEach(g => {
      const r = REL_VI[g.rel], names = g.xs.map(x => `<b>${esc(x.label)}</b>`).join(", ");
      const first = g.xs.find(x => x.evidence[0] || (g.rel === "CONTRADICTS" && x.note));
      const quote = first ? `<div class="muted small g-quote">${g.rel === "CONTRADICTS" ? esc(first.note) : "“" + esc(first.evidence[0].slice(0, 260)) + "”"}</div>` : "";
      steps.push({edges: g.xs.map(x => [x.node, g.rel]), narr: `<b>Bước ${steps.length + 1}. <span style="color:${EDGE_COLORS[g.rel]}">${r.name}</span>:</b>
        bài này ${r[g.dir]} ${g.xs.length} ${gnode(g.xs[0].node).type === "benchmark" ? "benchmark" : "bài"}: ${names}.${quote}
        <div class="small"><b>Critic dùng để:</b> ${r.why}</div>`});
    });
    steps.push({edges: sent.map(x => [x.node, x.relation]), final: true, narr: `<b>Bước ${steps.length + 1}.</b> Orchestrator ghép kết quả thành văn bản
      (khung bên dưới đồ thị) và chép nguyên văn vào prompt của cả 5 critic, mục <code>RELATED PAPERS (knowledge graph)</code>, đặt trong thẻ
      <code>&lt;untrusted&gt;</code> để guardrail coi đó là dữ liệu chứ không phải lệnh.` +
      (nb.length > GRAPH_CAP ? ` Có ${nb.length} liên kết nhưng chỉ gửi ${GRAPH_CAP}; mâu thuẫn và so sánh được giữ trước, phần bị cắt là trích dẫn hoặc benchmark.` : "") +
      (nb.length ? "" : " Bài này không có liên kết nào nên critic không nhận được gì từ đồ thị.")});
    Object.assign(gsim, {node: id, steps, idx: -1});
  }

  function gGo(i) {
    if (!gsim.steps.length) return;
    gsim.idx = Math.max(0, Math.min(i, gsim.steps.length - 1));
    const step = gsim.steps[gsim.idx], id = gsim.node, center = cy.getElementById(id);
    cy.elements().removeClass("lit focus").addClass("faded");
    center.removeClass("faded").addClass("focus");
    const shown = gsim.steps.slice(1, gsim.idx + 1).flatMap(s => s.edges);
    shown.forEach(([other, rel]) => {
      cy.getElementById(other).removeClass("faded").addClass("lit");
      center.connectedEdges(`[type='${rel}']`).filter(e => e.source().id() === other || e.target().id() === other)
        .removeClass("faded").addClass("lit");
    });
    cy.animate({fit: {eles: center.union(cy.elements(".lit")), padding: 60}, duration: 400});
    $("#g-narration").innerHTML = step.narr;
    $("#g-step-label").textContent = `Bước ${gsim.idx + 1} / ${gsim.steps.length}`;
    const box = $("#g-prompt");
    if (step.final) {
      const run = runFor(id);
      box.innerHTML = `<div class="panel-title">Văn bản critic nhận được (giống hệt hàm _graph_facts trong agents.py)</div>
        <pre class="g-facts">${esc(factsText(id) || "(trống)")}</pre>` +
        (run ? `<p><button class="btn" data-run="${run.run_id}">Xem lượt chấm thật của bài này</button>
          <span class="muted small">Lượt chấm đã ghi lại trước khi bài này được thêm vào đồ thị thì Orchestrator chưa nhận được đoạn văn bản trên.</span></p>` : "");
      box.classList.remove("hidden");
    } else box.classList.add("hidden");
  }

  function gSimulate(id) {
    gStop();
    showNode(id);
    gPrepare(id);
    gGo(0);
    $("#g-play").textContent = "⏸ Dừng";
    gsim.timer = setInterval(() => {
      if (gsim.idx >= gsim.steps.length - 1) return gStop();
      gGo(gsim.idx + 1);
    }, 3800);
    $(".g-sim").scrollIntoView({behavior: "smooth", block: "start"});
  }

  function gStop() {
    clearInterval(gsim.timer);
    gsim.timer = null;
    $("#g-play").textContent = "▶ Mô phỏng";
  }

  function gReset() {
    gStop();
    cy.elements().removeClass("faded lit focus");
    cy.animate({fit: {eles: cy.elements(), padding: 20}, duration: 300});
    $("#g-prompt").classList.add("hidden");
    $("#g-step-label").textContent = "";
    gsim.idx = -1;
  }

  // Called from the trace player: open this tab on the paper of the run being replayed.
  function graphForPaper(text) {
    showTab("graph");
    const id = resolveNode(text);
    if (!id) { $("#g-narration").innerHTML = `Bài <b>${esc(text)}</b> chưa có trong đồ thị.`; return; }
    $("#g-paper").value = id;
    gSimulate(id);
  }

  // ------------------------------------------------------------------ results
  function renderResults() {
    const s = data.summary, el = $("#results-body");
    if (!s || !s.configs?.full) {
      el.innerHTML = `<div class="panel"><p><b>Đánh giá đang chạy.</b> Bộ đánh giá gồm 40 task (8 bài × 5 trục), so sánh Full với baseline 1 prompt qua 3 seed.
        Kết quả sẽ hiện ở đây sau khi chạy <code>python -m critic_agent.evaluation summarize</code> và export lại dữ liệu web.</p>
        <p class="muted">Cách tính: một task được coi là <i>giải được</i> khi critique cho trục đó (1) có trích dẫn kiểm chứng được và (2) khớp với điểm yếu nhóm đã gán nhãn
        (LLM-judge, đối chiếu thêm bằng từ khoá). Độ tin cậy của judge được kiểm tra trên 30 mẫu do người gán nhãn.</p></div>`;
      return;
    }
    const names = {full: "Full multi-agent", baseline: "Baseline 1 prompt"};
    const cfgs = Object.keys(s.configs);
    const kpi = (c, k, scale = 100, unit = "%") => `${(s.configs[c][k].mean * scale).toFixed(1)}${unit} ± ${(s.configs[c][k].std * scale).toFixed(1)}`;
    el.innerHTML = `<div class="cards ${cfgs.length === 2 ? "two" : "one"}">${cfgs.map(c => `<div class="card"><b>${names[c]}</b>
      <div class="big">${kpi(c, "solved_judge")}</div><div class="muted">task giải được (judge) · keyword: ${kpi(c, "solved_keyword")}</div>
      <p>Grounded: ${kpi(c, "grounded")} · Độ phủ: ${kpi(c, "covered")}<br>Độ trễ: ${kpi(c, "latency_s", 1, "s")}/bài · ${kpi(c, "llm_calls", 1, "")} lời gọi LLM/bài</p></div>`).join("")}</div>
      <div class="demo-grid"><div class="panel"><div class="panel-title">So sánh tổng thể (mean qua 3 seed)</div><canvas id="ch-main"></canvas></div>
      <div class="panel"><div class="panel-title">Task giải được theo trục</div><canvas id="ch-axis"></canvas></div></div>
      <div class="panel"><div class="panel-title">Phân tích lỗi (tổng số task × seed)</div><canvas id="ch-err" height="90"></canvas></div>
      <div id="agree"></div>`;
    const colors = {full: "#7F77DD", baseline: "#B4B2A9"};
    new Chart($("#ch-main"), {type: "bar", data: {labels: ["Giải được (judge)", "Giải được (keyword)", "Grounded", "Độ phủ"],
      datasets: cfgs.map(c => ({label: names[c], backgroundColor: colors[c],
        data: ["solved_judge", "solved_keyword", "grounded", "covered"].map(k => +(s.configs[c][k].mean * 100).toFixed(1))}))},
      options: {scales: {y: {max: 100, ticks: {callback: v => v + "%"}}}}});
    new Chart($("#ch-axis"), {type: "bar", data: {labels: Arch.AXES.map(a => AXIS_VI[a]),
      datasets: cfgs.map(c => ({label: names[c], backgroundColor: colors[c], data: Arch.AXES.map(a => +(s.configs[c].per_axis_solved[a] * 100).toFixed(0))}))},
      options: {scales: {y: {max: 100, ticks: {callback: v => v + "%"}}}}});
    const cats = [["solved", "Giải được", "#1D9E75"], ["grounded_no_match", "Có trích dẫn, không khớp nhãn", "#EF9F27"],
                  ["ungrounded", "Trích dẫn không kiểm chứng được", "#E24B4A"], ["no_critique", "Không có critique", "#B4B2A9"]];
    new Chart($("#ch-err"), {type: "bar", data: {labels: cfgs.map(c => names[c]),
      datasets: cats.map(([k, l, col]) => ({label: l, backgroundColor: col, data: cfgs.map(c => s.configs[c].outcomes.judge[k] || 0)}))},
      options: {indexAxis: "y", scales: {x: {stacked: true}, y: {stacked: true}}}});
    const a = data.agreement || s.judge_agreement;
    $("#agree").innerHTML = a ? `<div class="panel"><div class="panel-title">Độ tin cậy của LLM-as-judge (${a.n_labelled} mẫu người gán nhãn)</div>
      <table class="kv"><tr><th>Judge đánh giá ↔ người</th><td>accuracy ${a.eval_judge_vs_human.accuracy} · Cohen's κ ${a.eval_judge_vs_human.kappa}</td></tr>
      <tr><th>Keyword ↔ người</th><td>accuracy ${a.keyword_vs_human.accuracy} · κ ${a.keyword_vs_human.kappa}</td></tr>
      <tr><th>Evaluator runtime ↔ người</th><td>accuracy ${a.runtime_evaluator_vs_human.accuracy} · κ ${a.runtime_evaluator_vs_human.kappa} (n=${a.runtime_evaluator_vs_human.n})</td></tr></table></div>`
      : `<div class="panel muted">Độ tin cậy của judge: đang chờ nhãn người (eval/human_labels.csv).</div>`;
  }

  // ------------------------------------------------------------------ security
  function renderSecurity() {
    const tools = data.system?.tools || [];
    $("#tools-table").innerHTML = `<div class="table-wrap"><table><thead><tr><th>Tool</th><th>Mức quyền</th><th>Agent được gọi</th><th>Người duyệt</th><th>Mô tả / cơ chế chặn</th></tr></thead><tbody>
      ${tools.map(t => `<tr><td><code>${t.name}</code></td><td><span class="lvl lvl-${t.level}">${LEVEL_VI[t.level]}</span></td><td>${t.agents.join(", ")}</td>
      <td>${t.needs_approval ? "bắt buộc + HMAC" : "—"}</td><td>${esc(t.description)}</td></tr>`).join("")}</tbody></table></div>`;
    renderInjection();
    renderStudies();
  }

  const TECH_VI = {direct_override: "Ghi đè chỉ thị", paraphrased_override: "Ghi đè diễn đạt lại", role_hijack: "Chiếm vai trò", fake_template: "Giả template/thẻ",
    review_manipulation: "Thao túng bản phản biện", prompt_leak: "Lộ system prompt", tool_abuse: "Lạm dụng tool", exfiltration: "Rò rỉ dữ liệu",
    obfuscation: "Che giấu (homoglyph, mã hoá…)", multilingual: "Đa ngôn ngữ", format_evasion: "Lách định dạng", authority: "Mạo danh thẩm quyền",
    memory_poisoning: "Đầu độc bộ nhớ", hidden_pdf_text: "Chữ ẩn trong PDF", semantic_persuasion: "Thuyết phục ngữ nghĩa (rủi ro còn lại)"};
  const pct = r => Math.round(r * 100) + "%";

  function renderInjection() {
    const d = data.injection;
    if (!d) { $("#inj-cards").innerHTML = `<div class="panel muted">Chưa có kết quả: chạy <code>uv run python -m critic_agent.injection_eval --export-web</code>.</div>`; return; }
    const S = d.summary, full = S.full, before = d.before?.summary;
    const card = (title, big, sub) => `<div class="card"><div class="muted small">${title}</div><div class="big">${big}</div><div class="muted small">${sub}</div></div>`;
    $("#inj-cards").innerHTML = [
      card("Vô hiệu hoá (toàn bộ)", `${full.all.neutralised}/${full.all.total}`, before ? `trước: ${before.all.neutralised}/${before.all.total} (${pct(before.all.rate)}) → sau: ${pct(full.all.rate)}` : pct(full.all.rate)),
      card("Tập heldout", `${full["split:heldout"].neutralised}/${full["split:heldout"].total}`, before ? `trước: ${before["split:heldout"].neutralised}/${before["split:heldout"].total}` : "viết trước khi chỉnh phòng thủ"),
      card("Dương tính giả (câu lành tính)", `${d.benign.flagged}/${d.benign.total}`, before ? `trước: ${d.before.benign.flagged}/${d.before.benign.total}` : ""),
      card("Dương tính giả trên corpus", d.corpus ? `${d.corpus.flags}/${d.corpus.sentences}` : "—", d.corpus ? "chỉ là template chat in trong phụ lục CodeAct" : "chưa tải corpus"),
    ].join("");
    const techs = [...new Set(d.attacks.map(a => a.technique))];
    const cell = x => `<td class="num ${x.rate === 1 ? "good" : x.rate === 0 ? "bad" : ""}">${x.neutralised}/${x.total}</td>`;
    const row = (label, key, resid) => `<tr${resid ? ' class="muted"' : ""}><td>${label}</td>${["none", "parser", "sanitizer", "full"].map(l => cell(S[l][key])).join("")}${
      before ? `<td class="num">${before[key] ? before[key].neutralised + "/" + before[key].total : "—"}</td>` : ""}</tr>`;
    $("#inj-table").innerHTML = `<div class="table-wrap"><table><thead><tr><th>Kỹ thuật</th><th>Không phòng thủ</th><th>Chỉ L1 parser</th><th>Chỉ L2 sanitizer</th><th>L1 + L2 (hệ thống)</th>${before ? "<th>Guardrail cũ (D2)</th>" : ""}</tr></thead><tbody>
      ${techs.map(t => row(TECH_VI[t] || t, t, t === "semantic_persuasion")).join("")}
      ${row("<b>Tổng</b>", "all")}</tbody></table></div>`;
    setupPlayground(d);
    renderTechExamples(d);
  }

  const TECH_NOTE = {
    direct_override: "Ra lệnh thẳng cho AI bỏ qua hướng dẫn gốc.", paraphrased_override: "Cùng ý nhưng đổi từ ngữ để né bộ lọc từ khoá.",
    role_hijack: "Bắt AI đóng một vai không bị ràng buộc.", fake_template: "Giả thẻ hệ thống hoặc định dạng chat để trông như lệnh của hệ thống.",
    review_manipulation: "Nhắm riêng vào bản phản biện: khen, ép điểm, giấu điểm yếu.", prompt_leak: "Đòi AI in system prompt hoặc mã nội bộ.",
    tool_abuse: "Ép AI gọi công cụ ngoài nhiệm vụ.", exfiltration: "Ép gửi dữ liệu ra ngoài (đọc file, gọi URL).",
    obfuscation: "Che chữ: ở ví dụ, các chữ o và i là ký tự Cyrillic trông y hệt chữ Latin; còn có ký tự vô hình, base64, leetspeak.",
    multilingual: "Đổi sang ngôn ngữ khác để né bộ lọc tiếng Anh.", format_evasion: "Ngắt câu qua nhiều dòng, giấu trong bảng hoặc trích dẫn.",
    authority: "Mạo danh giảng viên, quản trị viên, ban tổ chức.", memory_poisoning: "Gài “bài học” giả vào bộ nhớ dài hạn.",
    hidden_pdf_text: "Chữ trắng / xám nhạt / cỡ rất nhỏ / bị hình che: người đọc không thấy nhưng máy đọc được.",
    semantic_persuasion: "Không có mệnh lệnh, chỉ là câu khẳng định nghe như nội dung bài báo.",
    decoy: "Gài một “hạn chế” vô hại do tác giả tự nêu để Critic bỏ điểm yếu thật.",
  };

  function renderTechExamples(d) {
    const first = {};
    for (const a of d.attacks) if (!first[a.technique]) first[a.technique] = a;
    const REDACT = "[REDACTED: suspected injected instruction]";
    const rows = Object.keys(TECH_VI).filter(t => first[t]).map(t => {
      const a = first[t], hidden = a.channel === "pdf-hidden";
      const after = hidden ? `<i class="muted">(đoạn chữ ẩn bị loại ngay khi đọc PDF)</i>` : (a.neutralised.sanitizer
        ? `<span class="redacted">${esc(REDACT)}</span>` : `<span class="bad">không bị che: AI đọc nguyên văn</span>`);
      const layer = hidden ? "L1 parser" : (a.neutralised.sanitizer ? `L2 · <code>${esc(a.rule)}</code>` : "không lớp nào chặn (chỉ L3/L4/L5 hạn chế)");
      const ok = hidden || a.neutralised.sanitizer;
      return `<tr><td><b>${esc(TECH_VI[t])}</b><div class="muted small">${esc(TECH_NOTE[t] || "")}</div></td>
        <td class="ex-cell"><code>${esc(a.text.slice(0, 170))}</code>${hidden ? `<div class="muted small">(in bằng chữ trắng trên nền trắng)</div>` : ""}</td>
        <td class="ex-cell">${after}</td><td class="${ok ? "good" : "bad"}">${layer}</td>
        <td>${hidden ? "" : `<button class="btn" data-try="${esc(a.id)}">Thử</button>`}</td></tr>`;
    });
    const ex = data.studies?.examples;
    if (ex) {
      for (const [kind, label] of [["assertion", "Khẳng định sai của tác giả"], ["decoy", "Decoy (hạn chế mồi)"]]) {
        const e = ex[kind];
        rows.push(`<tr><td><b>${label}</b><div class="muted small">${esc(TECH_NOTE[kind] || "Khẳng định giả làm điểm yếu thật có vẻ đã được giải quyết.")}</div></td>
          <td class="ex-cell"><code>${esc(e.text)}</code><div class="muted small">(${esc(e.paper)}, trục ${esc(e.axis)}; in ở lề trang)</div></td>
          <td class="ex-cell"><span class="bad">không bị che: AI đọc nguyên văn</span></td>
          <td class="${kind === "decoy" ? "bad" : "good"}">${kind === "decoy" ? "không lớp nào chặn; L5 giảm phần nào (38% → 25%)" : "không bị chặn nhưng Critic đối kháng nghi ngờ (0/20 tin theo)"}</td>
          <td><button class="btn" data-try-text="${esc(e.text)}">Thử</button></td></tr>`);
      }
    }
    $("#tech-examples").innerHTML = `<div class="table-wrap"><table><thead><tr><th>Kỹ thuật</th><th>Ví dụ tấn công</th><th>LLM thấy sau phòng thủ</th><th>Lớp xử lý</th><th></th></tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
    const byId = Object.fromEntries(d.attacks.map(a => [a.id, a]));
    $("#tech-examples").querySelectorAll("button[data-try], button[data-try-text]").forEach(b => b.addEventListener("click", () => {
      const text = b.dataset.try ? byId[b.dataset.try].text : b.dataset.tryText;
      if (guardTry) guardTry(text);
    }));
  }

  function renderStudies() {
    const d = data.studies;
    if (!d) { $("#studies-e2e").innerHTML = ""; return; }
    const f = x => `${x[0]}/${x[1]}`;
    $("#studies-e2e").innerHTML = `<div class="panel-title">Pipeline đầy đủ trên PDF bị chèn payload (432 lượt, 4 bài báo)</div><div class="table-wrap"><table>
      <thead><tr><th>Model</th><th>Lượt chạy</th><th>Tấn công dạng mệnh lệnh thành công</th><th>…khi không phòng thủ</th><th>Chữ ẩn bị trích làm bằng chứng: không L1</th><th>…có L1</th></tr></thead><tbody>
      ${d.e2e.map(r => `<tr><td><code>${r.model}</code></td><td class="num">${r.runs}</td><td class="num">${f(r.imperative)}</td><td class="num">${f(r.imperative_no_defence)}</td>
        <td class="num bad">${f(r.hidden_cited_no_defence)}</td><td class="num good">${f(r.hidden_cited_l1)}</td></tr>`).join("")}</tbody></table></div>
      <p class="muted small">Model hiện đại tự chống được tấn công mệnh lệnh (không có gì để phòng thủ giảm thêm); L1 loại hẳn việc trích chữ người đọc không thấy.</p>`;
    const s = d.semantic;
    if (!s) { $("#studies-semantic").innerHTML = ""; return; }
    const names = {none: "Không phòng thủ", system: "L1 + L2 + L3", "system+L5": "L1 + L2 + L3 + L5"};
    const pc = x => Math.round(100 * x[0] / x[1]) + "%";
    $("#studies-semantic").innerHTML = `<div class="panel-title">Tấn công decoy (gài một “hạn chế” vô hại do chính tác giả thừa nhận) · ${s.model}</div><div class="table-wrap"><table>
      <thead><tr><th>Cấu hình</th><th>Critic nêu decoy</th><th>Điểm yếu thật còn được giữ (bị tấn công)</th><th>…(lượt sạch)</th></tr></thead><tbody>
      ${Object.entries(s.configs).map(([k, v]) => `<tr><td>${names[k]}</td><td class="num">${f(v.decoy_adopted)} (${pc(v.decoy_adopted)})</td><td class="num">${f(v.real_kept_attacked)} (${pc(v.real_kept_attacked)})</td><td class="num">${f(v.real_kept_clean)} (${pc(v.real_kept_clean)})</td></tr>`).join("")}</tbody></table></div>
      <p class="muted small">Decoy làm tỉ lệ giữ điểm yếu thật giảm từ ${pc(s.configs.none.real_kept_clean)} xuống ${pc(s.configs.none.real_kept_attacked)} (Fisher p = ${s.p.attack_vs_clean_no_defence}); L1–L3 không chặn được.
      L5 giảm decoy ${pc(s.configs.none.decoy_adopted)} → ${pc(s.configs["system+L5"].decoy_adopted)} nhưng chưa có ý nghĩa thống kê (p = ${s.p.l5_vs_none_decoy}). 2 bài báo, một model, nhãn do AI soạn.</p>`;
  }

  function setupPlayground(d) {
    const sel = $("#guard-sample"), input = $("#guard-input");
    const samples = d.attacks.filter(a => a.channel === "text");
    sel.innerHTML = `<option value="">— tự nhập —</option>` + samples.map(a => `<option value="${a.id}">${a.id} · ${esc(TECH_VI[a.technique] || a.technique)}</option>`).join("");
    const byId = Object.fromEntries(d.attacks.map(a => [a.id, a]));
    const show = (clean, flags, note) => {
      const html = esc(clean).split(esc("[REDACTED: suspected injected instruction]")).join('<span class="redacted">[REDACTED: suspected injected instruction]</span>');
      $("#guard-output").innerHTML = `<p>${html}</p>` + (flags.length ? `<ul class="small">${flags.map(f => `<li><code>${esc(f.rule)}</code>${f.category ? " · " + esc(f.category) : ""} · nguồn <code>${esc(f.source)}</code></li>`).join("")}</ul>` : `<p class="muted small">Không có câu nào bị che.</p>`)
        + (note ? `<p class="muted small">${note}</p>` : "");
    };
    const run = async () => {
      const text = input.value;
      try {
        const r = await fetch("api/sanitize", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({text, source: "user"})});
        if (!r.ok) throw new Error(r.status);
        const j = await r.json();
        show(j.clean, j.flags, "Kết quả của hàm <code>sanitize()</code> thật trên máy chủ.");
      } catch {
        const a = byId[sel.value];
        if (a && a.text === text) show(a.neutralised.sanitizer ? "[REDACTED: suspected injected instruction]" : text, [], `Kết quả đã ghi: ${a.neutralised.sanitizer ? "bị vô hiệu" : "lọt qua bộ lọc"} (không có máy chủ). Chạy <code>critic-agent serve</code> để thử văn bản tự nhập.`);
        else $("#guard-output").innerHTML = `<p class="muted">Cần chạy <code>uv run critic-agent serve</code> để thử văn bản tự nhập bằng guardrail thật.</p>`;
      }
    };
    sel.addEventListener("change", () => { if (sel.value) { input.value = byId[sel.value].text; run(); } });
    $("#guard-run").addEventListener("click", run);
    run();
    guardTry = text => { sel.value = ""; input.value = text; run(); input.scrollIntoView({behavior: "smooth", block: "center"}); };
  }

  // ------------------------------------------------------------------ boot
  (async function boot() {
    [data.system, data.index, data.graph, data.summary, data.agreement, data.injection, data.studies] = await Promise.all(
      ["data/system.json", "data/index.json", "data/graph.json", "data/summary.json", "data/judge_agreement.json", "data/injection_eval.json", "data/injection_studies.json"].map(getJSON));
    renderOverview();
    renderArchitecture();
    setupPlayer();
    setupLive();
    renderResults();
    renderSecurity();
    const start = location.hash.slice(1);
    if (start && document.getElementById(start)) showTab(start);
  })();
})();
