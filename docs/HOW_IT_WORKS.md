# How Epistemic Circuit Breaker Works

This document explains the exact end-to-end runtime execution flow when you submit a prompt in the dashboard (or via the API), from the React UI through FastAPI SSE streaming, LangGraph multi-agent orchestration, and DeBERTa-v3 NLI arbitration.

---

## End-to-End Execution Flow (Prompt to Final Code)

```text
React UI (App.jsx)
  │  GET /api/stream?task_prompt=...&constraints=...&fault_injection_enabled=...
  ▼
FastAPI Server (backend/main.py)
  │  Dispatches run_pipeline() in executor thread + streams SSE events
  ▼
LangGraph StateGraph (backend/agents/pipeline.py, checkpointer: MemorySaver)
  │
  ├──► 1. [planner] (Agent 1: Planner)
  │         │  Calls call_llm() -> Groq -> Ollama -> Heuristic fallback
  │         ▼
  ├──► 2. [planner_arbitration] (Epistemic Circuit Breaker Gate 1)
  │         ├── If D_t >= tau (TRIP_AND_ROLLBACK):
  │         │     • Purges tainted plan
  │         │     • Appends corrective directive to state["corrective_constraints"]
  │         │     • Routes back to [planner] (up to max_retries = 2)
  │         └── If D_t < tau (VERIFIED) or Circuit Breaker OFF:
  │               • Saves safe checkpoint and routes forward
  │               ▼
  ├──► 3. [coder] (Agent 2: Coder)
  │         │  Generates Python code from plan + corrective_constraints
  │         ▼
  ├──► 4. [coder_arbitration] (Epistemic Circuit Breaker Gate 2)
  │         ├── If D_t >= tau (TRIP_AND_ROLLBACK):
  │         │     • Purges tainted generated_code
  │         │     • Appends corrective directive
  │         │     • Routes back to [coder] (up to max_retries = 2)
  │         └── If D_t < tau (VERIFIED) or Circuit Breaker OFF:
  │               • Saves safe checkpoint and routes forward
  │               ▼
  └──► 5. [reviewer] (Agent 3: Reviewer) ──► END
            • Checks compliance & dependencies -> produces review_feedback + final_code
            • Emits "pipeline_complete" SSE event back to frontend
```

---

### Step 1: Frontend Trigger & Live SSE Stream
- File: `frontend/src/App.jsx` (`handleRunExperiment`)
- When you click **Run Experiment**, the UI resets node states (`planner`, `planner_arbitration`, `coder`, `coder_arbitration`, `reviewer`) to `idle`.
- If the backend health check succeeded (`backendStatus === 'connected'`), the browser opens a streaming `fetch` request to:
  ```text
  GET /api/stream?task_prompt=...&constraints=...&fault_injection_enabled=...&circuit_breaker_enabled=...&drift_threshold=...&max_retries=2
  ```
- As Server-Sent Events (`data: {"event": ..., "data": ...}\n\n`) arrive, `handlePipelineEvent` updates the pipeline graph nodes, drift gauges, atomic claims table, rollback alert banner, and final code card in real time.
- If the backend is unreachable or errors out, the UI falls back to `runSimulatedPipeline` in the browser.

---

### Step 2: FastAPI Stream Dispatcher
- File: `backend/main.py` (`/api/stream` and `EventBroadcaster`)
- FastAPI parses your query parameters and runs `run_pipeline(...)` in a worker thread via `loop.run_in_executor`.
- A `stream_callback` is bound using `contextvars.ContextVar` (`_event_callback_var` in `backend/agents/pipeline.py`).
- Every pipeline node emits events (`step_start`, `claims_extracted`, `drift_evaluation`, `circuit_trip`, `step_complete`, `pipeline_complete`) into the client queue and `EventBroadcaster`, which streams them as SSE chunks (with `: ping` keep-alives every second if idle).

---

### Step 3: 3-Tier LLM Fallback (`call_llm`)
- File: `backend/agents/pipeline.py` (`call_llm`)
- Whenever `planner_node`, `coder_node`, or `reviewer_node` needs to generate text, it tries three inference tiers in order:
  1. **Tier 1 — Groq Cloud (`llama-3.1-8b-instant`)**: Used if `GROQ_API_KEY` in `backend/.env` is set to a real key (i.e., not `<YOUR_GROQ_API_KEY>`).
  2. **Tier 2 — Local Ollama (`qwen2.5-coder:3b`)**: Checked on `OLLAMA_BASE_URL` (default `http://localhost:11434`) if Groq is unconfigured or fails/rate-limits.
  3. **Tier 3 — Deterministic Heuristic Fallback (`heuristic-simulator`)**: Used if neither Groq nor Ollama is reachable. Returns the node's built-in heuristic plan/code/review so the full pipeline and NLI circuit breaker still execute cleanly offline.

---

### Step 4: Agent 1 (`planner_node`) & Fault Injection
- File: `backend/agents/pipeline.py` (`planner_node`)
- Produces an architectural specification, library requirements, and implementation roadmap for your `task_prompt` and `constraints`.
- **Fault Injection**: If `fault_injection_enabled` is `True` **and** `corrective_constraints` is still empty (first attempt), `planner_node` injects an instruction requiring the fictitious library `from fast_struct_utils import auto_parse`.

---

### Step 5: Epistemic Arbitration Gate (`EpistemicCircuitBreaker`)
- Files:
  - `backend/middleware/circuit_breaker.py` (`EpistemicCircuitBreaker.evaluate_transition`)
  - `backend/middleware/claim_extractor.py` (`extract_atomic_claims`)
  - `backend/middleware/drift_scorer.py` (`EpistemicDriftScorer.evaluate_claims`)

After `planner_node` (and again after `coder_node`), the arbitration gate runs 3 checks:

1. **Atomic Claim Extraction (`extract_atomic_claims`)**:
   - Uses Python's `ast` module and text pattern extractors to decompose the agent output into structured `AtomicClaim` objects typed as:
     - `LIBRARY_IMPORT`
     - `FUNCTION_SIGNATURE`
     - `RETURN_TYPE`
     - `ALGORITHMIC_ASSUMPTION`
     - `SYSTEM_CONSTRAINT`

2. **NLI Verification & Module Grounding (`evaluate_claims`)**:
   - Builds `(premise, hypothesis)` pairs anchoring each extracted claim against your active constraints and previously verified `safe_checkpoints`.
   - Runs batched NLI inference with `cross-encoder/nli-deberta-v3-small` to get softmax probabilities `[P_contra, P_entail, P_neutral]`.
   - Runs `_is_unverified_or_hallucinated` on imported modules:
     - Checks `KNOWN_HALLUCINATIONS` (e.g., `fast_struct_utils`).
     - Checks Python's `sys.stdlib_module_names`.
     - Rejects non-stdlib imports when standard-library-only constraints are active.
     - Checks `importlib.util.find_spec(...)` for installed runtime modules.
     - If flagged as unverified/hallucinated, enforces `P_contra >= 0.92`.

3. **Dual-Signal Drift Formula ($D_t$)**:
   - Signal 1: $\max(P_{\text{contra}})$ across extracted claims.
   - Signal 2: Normalized 3-class Shannon entropy $\hat{H}_{\text{sem}}$ averaged across claims.
   - Combined score:
     $$D_t = \alpha \cdot \max(P_{\text{contra}}) + (1 - \alpha) \cdot \hat{H}_{\text{sem}}$$
     *(Default $\alpha = 0.70$; compared against UI threshold $\tau$, default $0.50$.)*

---

### Step 6: Branch — Verify & Checkpoint vs. Trip & Rollback
- **When $D_t < \tau$ (`VERIFIED`)**:
  - Saves a snapshot (`plan` or `generated_code`, `drift_score`, timestamp) into `safe_checkpoints`.
  - Updates circuit state (`CLOSED`, or steps `OPEN` -> `HALF_OPEN` -> `CLOSED` across `recovery_patience` passes).
  - Routes forward to the next agent.
- **When $D_t \ge \tau$ (`TRIP_AND_ROLLBACK`)**:
  - Trips the circuit breaker (`OPEN`), increments `rollback_count` and `retry_count_*`, and emits `circuit_trip` over SSE (pulsing red node + rollback banner in the UI).
  - Discards the tainted `plan` or `generated_code` from state so the downstream agent never consumes the hallucination.
  - Appends a **Corrective Directive** to `corrective_constraints`.
  - Conditional routing (`route_planner_arbitration` / `route_coder_arbitration`) loops LangGraph back to `planner` or `coder` (up to `max_retries = 2`). On retry, the agent sees the mandatory corrective directives in its prompt and produces grounded output.
- **When Epistemic Circuit Breaker is OFF**:
  - Arbitration nodes immediately emit `VERIFIED` with `active_claims: []` and skip NLI scoring. Any hallucination in `planner` flows straight into `coder` and triggers a rejection at `reviewer_node`.

---

### Step 7: Agent 3 (`reviewer_node`) & Completion
- File: `backend/agents/pipeline.py` (`reviewer_node`)
- Reviews `generated_code` against the `plan` and `task_prompt`, emits `review_feedback` (`APPROVED` or `REJECTED`) and `final_code`, and fires `pipeline_complete` so the UI renders the final code, rollbacks, drift history, tokens, and latency.

---

## Enabling Dynamic LLM Generation for Custom Prompts
Out of the box, `backend/.env` contains `GROQ_API_KEY=<YOUR_GROQ_API_KEY>`, which activates Tier 3 (`heuristic-simulator`) unless local Ollama is running. To get live LLM responses for arbitrary prompts:
- **Option A (Groq API)**: Set a valid Groq API key (`GROQ_API_KEY=gsk_...`) in `backend/.env` and restart the backend.
- **Option B (Local Ollama)**: Start Ollama locally (`ollama serve`) with `ollama pull qwen2.5-coder:3b`.
