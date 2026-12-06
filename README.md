# Critic-Agent — CO5151 Next-generation Software Technology (Group 1)

Multi-agent system that produces **evidence-grounded critical reviews** of research papers along five axes:
assumptions, fairness of comparison, data reliability, generalizability, reproducibility. Every critique cites a
sentence that the system verifies against the PDF, and a Meta-reviewer scores the paper 1-10 on the ICLR/NeurIPS
reviewer scale. Untrusted content (the PDF, the user request, tool results, memory) passes through five
prompt-injection defence layers.

> Status: **final** (tag `final`). D2 covered the interim system on 8 coding-agent papers with `qwen2.5:3b`; the final
> version adds the Meta-reviewer, the rebuttal-style check, domain-specific axes, a 28-paper knowledge graph, the
> threat model with three evaluation tiers, and reviews of 21 ICLR/NeurIPS/arXiv papers with `gpt-oss:20b`.

**Live demo (GitHub Pages):** https://anho272202-hcmut.github.io/C05151_Next-generation_Software_Technology/ —
the Critic-Agent Explorer replays real recorded runs step by step (architecture highlighting, tool calls with permission
levels, critiques, evaluator verdicts, targeted reflection), plus the knowledge graph, evaluation results and a
guardrail playground. Run it locally with live reviews: `uv run critic-agent serve` → http://localhost:8000 (Vietnamese guide: `docs/LOCAL_DEMO.md`).

## Repository layout

| Path | Content |
|---|---|
| `src/critic_agent/` | LangGraph pipeline, MCP server + tool gateway, memory, knowledge graph, evaluation |
| `tests/` | Offline tests (mock LLM) |
| `eval/` | Paper corpus manifest, human labels, task definitions, prompt-injection attack set (`injections.json`, `benign.json`) |
| `scripts/` | Download, reproduction and export scripts |
| `web/` | Critic-Agent Explorer (static site for GitHub Pages) |
| `docs/` | Architecture, model choice, evaluation protocol, threat model and the prompt-injection studies |
| `results/` | Prompt-injection measurements: filter (`injection_eval*.json`), end-to-end and semantic studies (`*.jsonl` + `*_summary.json`) |
| `web/data/runs/` | The recorded review runs shown by the Explorer (full trace, critiques, scores) |

## Setup

Requirements: macOS/Linux, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com).

```bash
cp .env.example .env
uv sync --frozen
./scripts/download_papers.sh
ollama pull gpt-oss:20b && ollama pull nomic-embed-text   # needs ~16 GB GPU/unified memory; qwen2.5:3b also works (D2 setup)
```

On a Desktop folder synced by iCloud, keep the virtualenv, papers and run artefacts in `*.nosync` folders
(`.venv -> .venv.nosync`, `data/papers -> data/papers.nosync`, `runs -> runs.nosync`) so iCloud never evicts them mid-run.

## Usage

```bash
uv run python -m critic_agent.graph_builder                       # build the paper graph once (runs/graph/)
uv run critic-agent review swe-agent.pdf --seed 1                 # full multi-agent review -> runs/<run_id>/
uv run critic-agent review autocoderover.pdf --focus "focus on fairness"
uv run critic-agent baseline swe-agent.pdf --seed 1               # simpler config: one LLM call, no tools/loop
uv run pytest -q                                                  # offline tests (mock LLM)
uv run critic-agent serve                                         # web Explorer + live runs on http://localhost:8000
uv run python scripts/export_web_data.py                          # refresh web/data from runs/ and results/
uv run python -m critic_agent.injection_eval --export-web      # measure the prompt-injection defences, refresh web/data/injection_eval.json
uv run python scripts/calibrate.py --papers-dir ~/Desktop/Paper --seeds 1 2 3   # paper scores on a PDF folder vs eval/calibration.json
```

Two different scores appear in a review. The **critique score** (0-10 per axis) is the Evaluator's grade of a critique:
on-axis, specific, supported by the cited sentences. The **paper score** (1-10, ICLR/NeurIPS reviewer scale) is the
Meta-reviewer's assessment of the paper, weighing its strengths against the verified weaknesses. A strong paper can
get low critique scores simply because it has few real weaknesses to find.

Before scoring, the Meta-reviewer checks every accepted weakness against the rest of the paper, as an author rebuttal
would: it searches the passages that discuss the weakness and marks it refuted (the critique misreads the paper),
fully or partly addressed, and acknowledged by the authors. A critic only sees the sentences that support its
weakness, so without this step a limitation the paper openly bounds would weigh like a hidden flaw.

The axis definitions depend on the kind of paper, picked by the Summarizer: `coding_agent`, `agent_benchmark`,
`llm_training`, `llm_evaluation` or `general` (`prompts.DOMAIN_AXIS_GUIDES`).

Each run writes `output.json`, `report.md`, `trace.jsonl` (event log replayed by the web Explorer),
`audit.jsonl` (every tool request incl. denials) and `cost.json` (tokens, latency, USD, gpt-4o-mini-equivalent USD).

## Architecture

`ingest → Summarizer → Orchestrator → 5 axis Critics (parallel, LangGraph Send) → Evaluator → targeted reflection
(rejected axes only, ≤2 rounds, stop when no improvement) → Meta-reviewer (paper score) → Synthesizer`. Critics cite sentence ids; the system copies the
verbatim sentence, and the Evaluator checks ids deterministically before an LLM judge scores axis-fit and support.
All tools go through `ToolGateway` → MCP server. See `docs/architecture.md` and `docs/model_choice.md`.

Prompt-injection defences (threat model in `docs/threat_model.md`): L1 PDF parser drops hidden text, L2 sanitizer
(normalisation + 54 rules), L3 spotlighting (`<untrusted>` tags), L4 verification and tool isolation (sentence-id
citations, fixed LangGraph order, allow-list, human approval + HMAC, audit log), L5 optional epistemic rule.

## Data

| Set | Papers | Source |
|---|---|---|
| D2 corpus (`eval/papers.json`) | 8 coding-agent papers: SWE-agent, AutoCodeRover, Agentless, MetaGPT, ChatDev, Reflexion, SWE-bench, CodeAct | arXiv, `scripts/download_papers.sh` |
| Final review set (`eval/calibration.json`) | 21 papers: 11 chosen by the group (AgentBench, GAIA, WebArena, τ-bench, AI Agents That Matter, LLM-as-a-Judge, Let's Verify Step by Step, InstructGPT, DeepSeekMath, DeepSeek-R1, SWE-Gym) + 10 ICLR/NeurIPS papers (SWE-bench, OpenHands, ReAct, Toolformer, ToolLLM, DPO, LIMA, Tree of Thoughts, Self-Refine, LiveCodeBench) | public arXiv PDFs (ids in the manifest), `scripts/fetch_papers.py` |
| Knowledge graph (`web/data/graph.json`) | 28 papers, 27 benchmarks, 185 edges | built from the PDFs above by `graph_builder.py`, no LLM |

PDFs are not committed (copyright); the scripts download them from arXiv.

## Final results

21 papers reviewed with `gpt-oss:20b` (Ollama on a free Colab T4, seed 1, `scripts/colab_calibrate.ipynb`):

- 21/21 papers get a paper score; mean **6.1/10** (sd 0.81), from 4 (GAIA) to 8 (AgentBench).
- Compared with D2 (`qwen2.5:3b`): mean critique score 3.8 → 6.0, axes with an accepted critique 1.6 → 3.5 of 5;
  cost 7.9 min per paper (14.5 LLM calls, ~67k tokens, $0 API).
- Mean per criterion: clarity 7.7, contribution 7.0, significance 6.9, soundness 6.1, reproducibility 4.1.
- The rebuttal-style check refuted 7 critiques that misread the paper.
- Prompt injection: the filter neutralises 78/84 attacks (D2 guardrail: 19/84) with 0/40 false positives; command-style
  attacks succeed 0/184 times end to end; L1 cuts hidden-text fake evidence from 13/20 to 0/20; decoy limitations
  remain the open risk (true weakness kept 40% → 18%).

Logs: every run in `web/data/runs/` holds the full event trace, tool calls, critiques, Evaluator verdicts and scores
(replayed at the demo link); the injection experiments are in `results/`.

## Team

| Member | Student ID | Role |
|---|---|---|
| Hồ Bảo An | 2570164 | Architecture and implementation (LangGraph pipeline, MCP tools, Meta-reviewer, knowledge graph), model switch to gpt-oss:20b, paper reviews and analysis, web Explorer, report and slides (architecture and results) |
| Cao Nguyễn Minh Hiếu | 2470575 | Threat model and prompt-injection defences L1-L5, attack and benign sets, filter / end-to-end / semantic experiments, Security tab of the Explorer, report and slides (security) |
