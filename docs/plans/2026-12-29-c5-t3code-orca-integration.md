# Agent Connect C5 (T3 Code & Orca Orchestrator Integration) Plan

**Goal:** Integrate **T3 Code** (`pingdotgg/t3code`) and **Orca** (`stablyai/orca` / `orca.dev`) with Hyperburn so a
single GPU workstation delivers:

1. **Frontier intelligence & planning + local GPU execution:** Frontier models (Claude Opus/Sonnet on Anthropic
   subscription, GPT/Codex on ChatGPT subscription) own architecture, planning, hard debugging, and diff review;
   local Hyperburn (`qwen4-35b-a3b:ud-q4_k_m` on a single consumer GPU) executes bounded coding, refactoring, and
   test work at zero marginal token cost.
2. **Full remote coding (phone, tablet, laptop):** Start, steer, inspect diffs, and approve tool calls away from the
   GPU desk via `T3 Connect` or Orca's mobile/SSH workflow — solving the gap created by Claude Code's
   `ANTHROPIC_BASE_URL` block on native Remote Control (`/rc` / `claude remote-control`).
3. **Minimal or zero Claude Code gateway tradeoffs:** Avoid globally setting `ANTHROPIC_BASE_URL` on `~/.claude/settings.json`
   when running through T3 Code (and isolate it in Orca) so Claude Code keeps settings sync and native `/rc` outside
   the orchestrator.
4. **Single-GPU multi-worktree hygiene & always-on local serving:** Prevent parallel Git worktrees from stalling or
   thrashing the local engine, and allow `hyperburn serve` to stay available as a background login service while you
   are away from the desk.

**Extends:** `docs/specs/2026-12-16-agent-connect-design.md` (especially §5.9 Claude Code gateway tradeoffs and §9's
deferred login-service design). Builds on C1 (`opencode`), C2 (`claude-code`), C3 (`usage`), and C4 (`codex`).

---

## 1. Current Baseline (Layer 0 — Works Today, Zero New Code)

Both T3 Code and Orca orchestrate the user's already-installed CLI agents (`claude`, `codex`, `opencode`) rather than
bundling proprietary runtimes. That means the existing `hyperburn connect` targets already run inside both tools:

- **Inside T3 Code today:** Connect `claude-code`, `codex`, or `opencode` via `hyperburn connect`; launch a thread in
  T3 Code; steer from desktop, web, or mobile via `T3 Connect`.
- **Inside Orca today:** Connect `claude-code`, `codex`, or `opencode`; open worktrees in Orca desktop (or over SSH
  to the GPU rig); monitor diffs and approve prompts from Orca's iOS/Android companion app.

### Four Gaps Layer 0 Leaves Open (What C5 Solves)

| Gap | Why it hurts in remote / orchestrator workflows | How C5 fixes it |
|---|---|---|
| **1. Claude Code gateway lock-in** | `hyperburn connect claude-code` sets `ANTHROPIC_BASE_URL` in `~/.claude/settings.json`, turning off Claude Code settings sync and native `/rc` everywhere, and coupling Claude uptime to `hyperburn serve`. | **T3 Code Mode A** keeps Claude/Codex direct on vendor APIs and routes only delegated local worker tasks to Hyperburn via OpenCode/ACP. **Orca** can scope Hyperburn via an isolated `CLAUDE_CONFIG_DIR` profile or project connect. |
| **2. Parallel worktrees vs. single GPU** | Both T3 Code and Orca encourage parallel Git worktrees. Concurrent local coder requests queue FIFO on `hyperburn serve` (SSE keepalive pings already prevent immediate disconnect, `app.rs`), but interleaved worktrees can thrash the single KV prefix cache slot (`model.rs`) or hit client wall-clock timeouts. | Serialize local worker delegation ("one local worker at a time"), verify client timeouts against `ping_every`, and measure whether a 2-slot worktree KV prefix cache is warranted. |
| **3. Remote reliability (`hyperburn serve` uptime)** | Today `hyperburn serve` runs in a manual terminal. If the machine reboots or the shell closes while you are coding from your phone, every local worker call fails. | Add a user-level login service (`hyperburn service install/status/uninstall`, spec §9) combined with existing `serve.idle_timeout` VRAM unload. |
| **4. Usage attribution** | Chat Completions only recognizes `X-Hyperburn-Agent: opencode` (else `other`). Orchestrator-spawned local workers are indistinguishable from standalone CLI usage. | Accept `X-Hyperburn-Agent: t3code` and `X-Hyperburn-Agent: orca` (`Agent::T3Code`, `Agent::Orca`) in `hyperburn-server` and `hyperburn usage`. |

---

## 2. Architecture: T3 Code vs. Orca

T3 Code and Orca solve overlapping remote-coding problems with meaningfully different orchestration models, so C5
treats them differently rather than forcing a one-size-fits-all connector.

### 2.1 T3 Code (`C5a`) — First-Class `hyperburn connect t3code`

T3 Code's Orchestrator V2 supports **cross-provider `delegate_task`** alongside OpenCode and local **Agent Client
Protocol (ACP)** providers (`opencode acp`). That unlocks an architecture that is cleaner than proxying Claude Code:

```
Phone / Laptop (Web / Mobile via T3 Connect or Tailscale)
        │
        ▼
T3 Code Server (on GPU workstation)
  ├── Frontier Planner Thread: Claude Code / Codex  ──► Direct to api.anthropic.com / OpenAI
  │     (plans, debugs, reviews diffs; ZERO gateway feature loss)
  │
  └── delegate_task ──► Local Worker: Hyperburn OpenCode / ACP instance
                          └── http://127.0.0.1:8090/v1 (X-Hyperburn-Agent: t3code)
                                └── hyperburn serve (RTX GPU, local Qwen4-35B-A3B)
```

**Two supported modes for `hyperburn connect t3code`:**

- **Mode A — Direct Frontier + Local ACP/OpenCode Worker (Recommended default):**
  - Frontier Claude Code and Codex threads talk **directly** to Anthropic / OpenAI (no `ANTHROPIC_BASE_URL` or
    `model_provider = "hyperburn"` rewrite). Settings sync and standalone CLI `/rc` stay intact, and frontier threads
    still run if `hyperburn serve` is stopped.
  - Hyperburn writes an **isolated worker config** under Hyperburn's connect directory (e.g.,
    `<hyperburn_data>/connect/t3code/opencode.json`) so it never collides with the user's standalone
    `~/.config/opencode/opencode.json`, pointing exclusively at `http://127.0.0.1:<port>/v1` with
    `X-Hyperburn-Agent: t3code`.
  - Hyperburn registers that local worker provider in T3 Code's settings (`<t3-home>/userdata/settings.json`, exact
    schema confirmed in C5.0) and restricts visible models (`providerModelPreferences` / isolated provider) so the
    local worker cannot auto-escalate to frontier models.
  - Hyperburn installs a marked delegation block instructing frontier threads to send substantial implementation,
    refactors, and test runs to the Hyperburn local worker via `delegate_task` — strictly **one local worker task at a
    time** — and review the resulting diff before accepting (same 2-round review loop as `assets/coder/delegation.md`).
  - *Tradeoff to note:* Because frontier calls bypass `hyperburn serve`, `hyperburn usage` records all local worker
    tokens under `t3code`, while T3 Code's built-in usage panel tracks frontier usage.
- **Mode B — Existing CLI Subagents (`--passthrough` / Layer 0):**
  - If the user wants unified local+frontier accounting inside `hyperburn usage` or prefers Claude Code / Codex's
    native subagent tool inside a single T3 Code thread, they simply keep `hyperburn connect claude-code / codex`
    connected and use T3 Code purely as the UI + `T3 Connect` remote layer.

### 2.2 Orca (`C5b`) — Isolated Profile + Remote GPU Rig + Worktree Setup

Orca (`stablyai/orca`) is an **Agent Development Environment (ADE)** centered on isolated Git worktrees per task,
SSH remote execution (`Settings -> SSH` / `orca serve`), `orca.yaml` / `orca.local.yaml` workspace automation, and an
iOS/Android mobile companion app.

```
Laptop (Orca Desktop UI) or Phone (Orca Mobile Companion)
        │  SSH / Orca relay
        ▼
GPU Workstation (Git worktrees + hyperburn serve on 127.0.0.1:8090)
  ├── Worktree A: claude (isolated CLAUDE_CONFIG_DIR -> Hyperburn hybrid)
  ├── Worktree B: codex  (Hyperburn hybrid)
  └── Worktree C: opencode (frontier + local hyperburn-coder, or pure-local worker)
```

**Why Orca does not need a heavy custom gateway:**

- Orca already drives `claude`, `codex`, and `opencode` natively and surfaces diffs, approvals, and notifications to
  mobile out of the box.
- The two real friction points in Orca are:
  1. **Protecting global CLI Claude Code `/rc`:** Adding a clean `--config-dir <path>` (or isolated profile) option to
     `hyperburn connect claude-code` lets Orca launch Claude Code with an isolated `CLAUDE_CONFIG_DIR` (via Orca's
     project secrets/env or agent command override) while leaving `~/.claude/settings.json` untouched for native
     terminal `claude remote-control`.
  2. **Worktree ergonomics & server readiness:** A lightweight `orca.local.yaml` recipe (gitignored, never modifying a
     team's tracked `orca.yaml`) can check `http://127.0.0.1:<port>/v1/models` on worktree creation, print a crisp
     reminder if `hyperburn serve` is down, and inject `CLAUDE_CONFIG_DIR` / agent env overrides cleanly.
  3. **Conditional upgrade (gated on C5.0 spike):** If Orca's `orca mcp` / coordinator layer supports programmatically
     delegating bounded coding subtasks from a frontier Claude worktree to a local OpenCode worktree with reliable
     diff handback, `C5b` can optionally add a Mode A direct-frontier recipe for Orca too. Otherwise keep Orca simple
     and zero-bloat.

---

## 3. Global Constraints & Invariants

- **Loopback-only security (spec §2, §3):** `hyperburn serve` MUST remain bound to `127.0.0.1:<port>`. Remote access
  from phone or laptop terminates at T3 Code (`T3 Connect` / Tailscale) or Orca (SSH / mobile relay) on the host —
  never expose `hyperburn serve` on `0.0.0.0`.
- **Zero logging of traffic/credentials:** Unchanged; usage logs contain only timestamp, agent, model, local/upstream,
  and token counts.
- **Connect safety (C1–C4 rules):** Every edited JSON/YAML/Markdown file gets a backup before write; conflicts refuse
  unless `--force`; `--undo` restores byte-identically; comments and unrelated settings are preserved.
- **Spike-first discipline:** Never guess T3 Code or Orca config schemas or delegation behavior. Task 0 (C5.0) verifies
  every path, JSON/YAML key, and runtime interaction against the real apps first.
- **No AI attribution / co-author trailers** in commits, PRs, or files; pure LF line endings.

---

## 4. Phased Delivery Plan

### Phase C5.0 — Protocol & Config Spike (Author's Machine, Throwaway)

Before writing production code, run a focused verification pass against real **T3 Code** and **Orca** on the GPU
workstation and record findings in `docs/specs/2026-12-16-agent-connect-design.md` §10 ("Orchestrator findings").

**T3 Code questions to answer:**
1. Exact settings path across OSes (`~/.t3/userdata/settings.json`, `T3CODE_HOME`, Windows `%APPDATA%` vs `%USERPROFILE%\.t3`).
2. Exact schema to register a dedicated local OpenCode or Local ACP (`opencode acp`) provider instance with an
   isolated `OPENCODE_CONFIG` / `OPENCODE_CONFIG_DIR` pointing at `http://127.0.0.1:8090/v1` + `X-Hyperburn-Agent: t3code`.
3. Exact `delegate_task` behavior:
   - How a Claude Code or Codex parent thread targets the Hyperburn local worker specifically (provider instance id /
     model name / routing hint).
   - Whether the delegated local worker edits the parent's worktree directly or forks a child worktree, and how the
     parent reviews diffs cleanly.
   - How `providerModelPreferences` (or isolated config) prevents the local worker from escalating to a frontier model.
4. Remote UX check over `T3 Connect` from phone: verify streaming, diff review, and tool permission approvals work
   smoothly when a frontier thread delegates to local `hyperburn serve`.
5. Client timeout check: queue two simultaneous local worker calls against `hyperburn serve` (while the first runs
   30–60 s) and verify T3 Code respects Hyperburn's SSE keepalive pings (`ping_every`) without timing out.

**Orca questions to answer:**
1. Exact config/data paths on Windows (`%LOCALAPPDATA%\orca\`), Linux, and macOS, plus exact `orca.local.yaml` schema
   for `scripts.setup` and environment injection.
2. Whether Orca's per-project `Secrets & environment` or `Settings -> Agents` command override cleanly passes an
   isolated `CLAUDE_CONFIG_DIR` to Claude Code worktrees without affecting global `~/.claude/settings.json`.
3. Remote SSH + mobile companion check: verify Orca running against the GPU rig (with `hyperburn serve` on loopback
   `127.0.0.1:8090`) streams local `hyperburn-coder` subagent turns and approval prompts cleanly to iOS/Android.
4. Check whether Orca's `orca mcp` / multi-agent coordinator supports frontier-to-local cross-agent delegation reliably,
   or if Orca is best kept in isolated-hybrid / worktree mode.

- [ ] **Step 1:** Run T3 Code and Orca spikes on the workstation.
- [ ] **Step 2:** Record verified schemas, file paths, and quirks in `docs/specs/2026-12-16-agent-connect-design.md` §10.
- [ ] **Step 3:** Lock final scope of `C5.3` (`t3code`) and `C5.4` (`orca`) based on spike findings.

---

### Phase C5.1 — Shared Server & Usage Support (`hyperburn-server`, `hyperburn-cli`)

**Files:**
- Modify `crates/hyperburn-server/src/usage.rs`: add `Agent::T3Code` (`"t3code"`) and `Agent::Orca` (`"orca"`).
- Modify `crates/hyperburn-server/src/app.rs`: parse `X-Hyperburn-Agent` values `"t3code"` and `"orca"` on
  `/v1/chat/completions` and `/v1/responses` (preserving existing `"opencode"`, `"codex"`, and legacy
  `X-Torsion-Agent` handling).
- Modify `crates/hyperburn-cli/src/commands/usage.rs`: display `t3code` and `orca` rows cleanly in `hyperburn usage`.
- **Conditional (C5.1b, gated on C5.0 contention measurement):** If interleaving 2 active worktrees causes repeated
  multi-second prefix re-prefills on the single prefix cache slot in `crates/hyperburn-server/src/model.rs`, evaluate
  a bounded 2-slot LRU KV prefix cache (or RAM-backed prefix snapshot) in a separate follow-up PR. Do not add memory
  overhead before measuring real interleaving latency.

**Verification:**
- Unit & integration tests in `hyperburn-server` (`tests/usage.rs`, `tests/api.rs`) and `hyperburn-cli` (`tests/cli.rs`)
  covering `X-Hyperburn-Agent: t3code` and `X-Hyperburn-Agent: orca` attribution, queue keepalive under 2 concurrent
  streams, and `hyperburn usage --json`.

---

### Phase C5.2 — Always-On Background Login Service (`hyperburn service`, Spec §9)

Closes spec §9 and makes remote mobile coding reliable across reboots and closed terminal windows.

**CLI interface:**
```
hyperburn service install [--port 8090] [--ctx 32K] [--idle-timeout 10m]
hyperburn service status
hyperburn service logs [--tail 100]
hyperburn service uninstall
```

**Design:**
- Strictly user-scoped (no admin/root privileges) and **always loopback-only** (`127.0.0.1`).
- Leverages Hyperburn's existing `serve.idle_timeout` so the GPU model unloads cleanly when idle (0 MiB VRAM while
  gaming or away) and auto-reloads on the first remote request.
- Platform backends:
  - **Windows:** User-level Scheduled Task (`HyperburnServe`, trigger at logon, restart on failure, hidden window)
    writing rotating logs to `%LOCALAPPDATA%\hyperburn\logs\serve.log`.
  - **Linux:** `~/.config/systemd/user/hyperburn.service` (`Restart=on-failure`, `systemctl --user enable --now`).
  - **macOS:** `~/Library/LaunchAgents/dev.hyperburn.serve.plist` (`RunAtLoad`, `KeepAlive` on non-zero exit).
- `hyperburn connect --status` continues probing `127.0.0.1:<port>` and reports the running service seamlessly.

**Verification:**
- Unit tests for generated task XML / systemd unit / launchd plist templates and loopback guard.
- Live workstation check: install service → reboot/re-login (or start task) → verify `hyperburn connect --status`
  shows `up`, first remote request loads model, idle timeout unloads VRAM cleanly, `uninstall` removes service cleanly.

---

### Phase C5.3 — `hyperburn connect t3code`

**Files:**
- Create `crates/hyperburn-cli/src/connect/t3code.rs`
- Create `crates/hyperburn-cli/assets/coder/delegation_t3code.md` (tailored for `delegate_task` targeting the
  Hyperburn local worker, enforcing one local worker task at a time + 2-round diff review loop)
- Modify `crates/hyperburn-cli/src/connect/mod.rs` and `crates/hyperburn-cli/src/commands/connect.rs`: add `T3code`
  variant to `Agent`, scope resolution for T3 Code's config dir (`$T3CODE_HOME` / `~/.t3`), and `--status` / `--undo`.
- Modify `crates/hyperburn-cli/tests/cli.rs` and `README.md`.

**What `hyperburn connect t3code` writes (exact JSON paths locked in C5.0):**
1. Isolated local worker OpenCode config `<hyperburn_data>/connect/t3code/opencode.json` pointing exclusively at
   `http://127.0.0.1:<port>/v1` with `X-Hyperburn-Agent: t3code`, model `<model>`, and context/output limits.
2. Provider entry in `<t3-home>/userdata/settings.json` registering the Hyperburn local ACP/OpenCode worker (with
   JSONC/JSON merge, conflict refusal without `--force`, full backup, byte-identical `--undo`).
3. Marked delegation block in T3 Code's global (or `--project`) instructions file so frontier Claude/Codex threads
   automatically delegate substantial implementation and test work to the local Hyperburn worker via `delegate_task`.

**Verification:**
- Isolated temp-home CLI tests: fresh install, existing `settings.json` with comments/unrelated providers, conflict
  refusal + `--force`, idempotence, byte-identical `--undo`, user-edit protection on undo.
- Live end-to-end check on workstation + phone via `T3 Connect`: frontier Claude Code thread (direct on
  `api.anthropic.com`, no `ANTHROPIC_BASE_URL`!) delegates a coding+test task to local Hyperburn worker → worker runs
  on RTX 4060 → frontier reviews diff → `hyperburn usage` logs local tokens under `t3code`.

---

### Phase C5.4 — Orca Integration (`hyperburn connect orca` / Isolated Profile)

Scoped cleanly to what Orca actually needs (confirmed in C5.0):

1. **Isolated Claude Code profile option (`--claude-config-dir <dir>` or `hyperburn connect orca`):**
   - Allows wiring Hyperburn's Claude Code gateway into a dedicated directory (e.g., `<hyperburn_data>/profiles/orca-claude`)
     instead of global `~/.claude/settings.json`.
   - Global terminal `claude` stays unproxied (keeping settings sync and native `/rc`), while Orca launches worktree
     Claude sessions with `CLAUDE_CONFIG_DIR=<profile>` for hybrid frontier+local coding + Orca mobile control.
2. **Project `orca.local.yaml` helper (`hyperburn connect orca --project`, if confirmed clean in C5.0):**
   - Adds non-intrusive, gitignored `orca.local.yaml` entries (backup + byte-identical `--undo`) injecting the isolated
     env vars and an optional `scripts.setup` loopback readiness check against `127.0.0.1:<port>`.
3. **Documentation (`README.md`):**
   - Short recipe for the **Remote GPU Workstation** setup: laptop Orca Desktop → SSH to GPU workstation running
     `hyperburn service` on `127.0.0.1:8090` + Orca iOS/Android companion app, plus the single-GPU worktree
     concurrency rule (avoid firing >1 local heavy coder task concurrently unless comfortable with FIFO queueing).

**Verification:**
- Isolated temp-home/project CLI tests for isolated profile connect + undo + `orca.local.yaml` safety.
- Live workstation + Orca mobile companion check: open worktree → frontier plans → `hyperburn-coder` executes locally
  on RTX 4060 → approve/review diff from phone → verify standalone terminal `claude` outside Orca still has no
  `ANTHROPIC_BASE_URL`.

---

## 5. Recommended Execution Order & Open Decisions

**Recommended order:**
1. **C5.0 Spike** (30–60 min on your machine once you finish your C1–C4 interactive smoke test) — locks the exact
   T3 Code & Orca schemas so we build zero throwaway code.
2. **C5.2 Login Service (`hyperburn service`)** — immediately benefits C1–C4 *and* both T3 Code and Orca for remote
   mobile coding.
3. **C5.1 + C5.3 (`hyperburn connect t3code`)** — highest architectural payoff (unproxied frontier Claude/Codex +
   native `delegate_task` to local GPU worker + `T3 Connect` remote).
4. **C5.4 (Orca isolated profile + `orca.local.yaml` + remote SSH/mobile docs)** — clean, minimal footprint on top of
   Orca's native CLI orchestration.

**Decided by the author (2026-12-30):**
1. **Order:** Build **`hyperburn service` (C5.2)** first so always-on local serving is ready for C1–C4, T3 Code,
   and Orca right away; then run C5.0 spike → C5.1 + C5.3 (`hyperburn connect t3code`) → C5.4 (Orca).
2. **T3 Code default mode:** **Mode A** (unproxied frontier Claude/Codex + `delegate_task` to local Hyperburn
   OpenCode/ACP worker; `hyperburn usage` tracks local tokens while T3 Code tracks frontier).
3. **Orca scope:** Keep Orca lightweight (isolated `CLAUDE_CONFIG_DIR` profile + `orca.local.yaml` + remote
   SSH/mobile workflow) unless C5.0 reveals a clean native cross-worktree delegation primitive in Orca.
