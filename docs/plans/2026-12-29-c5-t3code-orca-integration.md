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

T3 Code's Orchestrator V2 supports **cross-provider `delegate_task`** and **multiple isolated `driver: "opencode"`
provider instances** (`providerInstances["hyperburn"]`, confirmed in C5.0). Using native `driver: "opencode"` instead
of Local ACP (`driver: "acpRegistry"`) supports both OpenCode 1.x and 2.x natively, handles Windows npm `.cmd`/`.ps1`
shims automatically (which Local ACP rejects with `shell: false`), and keeps frontier Claude Code / Codex completely
unproxied:

```
Phone / Laptop (Web / Mobile via T3 Connect or Tailscale)
        │
        ▼
T3 Code Server (on GPU workstation, ~/.t3/userdata/settings.json)
  ├── Frontier Planner Thread: Claude Code / Codex  ──► Direct to api.anthropic.com / OpenAI
  │     (plans, debugs, reviews diffs; ZERO gateway feature loss)
  │
  └── delegate_task (isolation: "shared", mode: "async")
        └── providerInstances["hyperburn"] (driver: "opencode", isolated XDG_CONFIG_HOME / OPENCODE_CONFIG)
              └── opencode serve (enabled_providers: ["hyperburn"], timeout: false)
                    └── http://127.0.0.1:8090/v1 (X-Hyperburn-Agent: t3code)
                          └── hyperburn serve / service (RTX GPU, local Qwen4-35B-A3B)
```

**Two supported modes for `hyperburn connect t3code`:**

- **Mode A — Direct Frontier + Isolated OpenCode Worker (Default, decided 2026-12-30):**
  - Frontier Claude Code and Codex threads talk **directly** to Anthropic / OpenAI (no `ANTHROPIC_BASE_URL` or
    `model_provider = "hyperburn"` rewrite). Settings sync and standalone CLI `/rc` stay intact, and frontier threads
    still run if `hyperburn serve` is stopped.
  - Hyperburn writes an **isolated OpenCode config** under Hyperburn's data directory
    (`<hyperburn_data>/connect/t3code/opencode/opencode.json`) with `"enabled_providers": ["hyperburn"]`,
    `"model": "hyperburn/<model>"`, `"options": { "baseURL": "http://127.0.0.1:<port>/v1", "timeout": false, "headers": { "X-Hyperburn-Agent": "t3code" } }`.
    Setting `enabled_providers: ["hyperburn"]` plus isolated `XDG_CONFIG_HOME` / `XDG_DATA_HOME` is an **airtight
    model lock** (C5.0 proved `providerModelPreferences.hiddenModels` is UI-only and does not stop `delegate_task`
    escalation).
  - Hyperburn edits `~/.t3/userdata/settings.json` (or `$T3CODE_HOME/userdata/settings.json`, lenient JSONC across
    Windows, Linux, and macOS) to register `providerInstances.hyperburn` with `driver: "opencode"`, `enabled: true`,
    and isolated `environment[]` (`XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_CACHE_HOME`, `XDG_STATE_HOME`,
    `OPENCODE_CONFIG`, `OPENCODE_DISABLE_MODELS_FETCH=1`), keeping existing comments and unrelated settings intact.
  - Hyperburn installs a marked delegation block (`assets/coder/delegation_t3code.md`) in the instructions files T3
    Code loads natively for frontier threads (`~/.claude/CLAUDE.md` / `~/.codex/AGENTS.md`, or `--project`
    `./CLAUDE.md` / `./AGENTS.md`), instructing frontier threads to dispatch substantial coding/refactoring/test work
    via `delegate_task` with `target: { providerInstanceId: "hyperburn", model: "hyperburn/<model>" }`,
    `isolation: "shared"`, `mode: "async"`, strictly **one local worker task at a time** (preserving the 99% KV
    prefix cache hit rate measured in C5.0), then review `git diff` up to 2 rounds.
  - *Tradeoff:* Because frontier calls bypass `hyperburn serve`, `hyperburn usage` records all local worker tokens
    under `t3code`, while T3 Code tracks frontier usage.
- **Mode B — Existing CLI Subagents (Layer 0):**
  - If the user wants unified local+frontier accounting inside `hyperburn usage` or prefers Claude Code / Codex's
    native subagent tool inside a single T3 Code thread, keep `hyperburn connect claude-code / codex` connected and
    use T3 Code purely as the UI + `T3 Connect` remote layer.

### 2.2 Orca (`C5b`) — Isolated Hyperburn Profiles + Cross-Agent Orchestration Recipe

C5.0 verified that `stablyai/orca` (v1.4.214) has **no `orca.local.yaml`** (`orca.yaml` cannot hold agent commands or
env values) and stores all host-owned agent settings (`agentDefaultEnv`, `customCliAgents`, `customAcpAgents`) in a
host-local SQLite WAL database (`<userData>/profiles/<profileId>/profile-state.db`), which external CLIs must not
mutate while Orca runs. At the same time, C5.0 uncovered two strong native Orca extension points:

```
Laptop (Orca Desktop UI) or Phone (Orca Mobile Companion via E2EE WS / Orca Relay)
        │
        ▼
GPU Workstation (orca serve / SSH-managed orcad + hyperburn service on 127.0.0.1:8090)
  ├── Frontier Claude Code (unproxied) ──► orca orchestration worker-start --worktree new-child --agent opencode
  ├── customAcpAgents["hyperburn"]     ──► opencode acp (OPENCODE_CONFIG_DIR=<hyperburn>/connect/orca/opencode)
  └── customCliAgents["claude-hyperburn"] (optional) ──► claude (hookPreset: claude-hooks, CLAUDE_CONFIG_DIR=<isolated>)
```

**Scoped C5.4 design (zero SQLite mutation, zero bloat):**

- `hyperburn connect orca` prepares an isolated, Hyperburn-only OpenCode profile directory under
  `<hyperburn_data>/connect/orca/opencode/` (`enabled_providers: ["hyperburn"]`, `timeout: false`,
  `X-Hyperburn-Agent: orca`) and optionally an isolated Claude Code profile (`--claude-profile`, writing into
  `<hyperburn_data>/connect/orca/claude/` without touching `~/.claude/settings.json`), with full backup and `--undo`.
- Prints the exact ready-to-paste `customAcpAgents` (`opencode acp` with `OPENCODE_CONFIG_DIR`) and optional
  `customCliAgents` (`claude` with `hookPreset: "claude-hooks"` + `CLAUDE_CONFIG_DIR`) settings for Orca, plus the
  `orca orchestration worker-start` workflow and documented footguns (`Project.config.envVars` strips
  `ANTHROPIC_BASE_URL` / `OPENAI_BASE_URL`; `httpProxyUrl` requires `127.0.0.1,localhost` in `httpProxyBypassRules`;
  Windows WSL2 NAT localhost boundary).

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

- [x] **Step 1:** Inspect `pingdotgg/t3code` (v0.1.18) and `stablyai/orca` (v1.4.214) source trees + run live `opencode v2.3.2` ACP & 2-worktree GPU spike on the workstation.
- [x] **Step 2:** Record verified schemas, file paths, and quirks in `docs/specs/2026-12-16-agent-connect-design.md` §12.
- [x] **Step 3:** Lock final scope of `C5.1`, `C5.3` (`t3code`), and `C5.4` (`orca`) based on spike findings.

---

### Phase C5.1 — Shared Server Keepalives & Usage Attribution (`hyperburn-server`, `hyperburn-cli`)

**Files:**
- Modify `crates/hyperburn-server/src/usage.rs`: add `Agent::T3Code` (`"t3code"`) and `Agent::Orca` (`"orca"`).
- Modify `crates/hyperburn-server/src/app.rs`:
  - Parse `X-Hyperburn-Agent` values `"t3code"` and `"orca"` (ahead of `User-Agent` OpenCode fallback!) on
    `/v1/chat/completions` and `/v1/responses` (preserving `"opencode"`, `"codex"`, and legacy `X-Torsion-Agent`).
  - **Fix C5.0 keepalive gap on `POST /v1/chat/completions` (`chat()`):** adopt the same
    `tokio::time::timeout(s.ping_every, rx.recv())` + `.with_ping(s.ping_every, ...)` SSE keepalive comment
    (`: keepalive\n\n`) pattern already used by `/v1/messages` and `/codex/responses`, plus late-error SSE frame
    rendering in `openai.rs`, so OpenCode / T3 Code / Orca streams never hit headers/body timeouts during 30–90 s
    queued GPU turns or 32K–256K prefills.
- Modify `crates/hyperburn-cli/src/commands/usage.rs`: display `t3code` and `orca` rows cleanly in `hyperburn usage`.
- **Prefix cache decision (from C5.0 live measurement):** Single-session local worker turns already hit **99.0%**
  prefix cache (`6,317 / 6,380` tokens, ~1 s); alternating two worktrees drops to the shared prefix. Enforce serialized
  1-at-a-time local worker delegation rather than adding multi-branch VRAM/RAM KV cache complexity now.

**Verification:**
- Unit & integration tests in `hyperburn-server` (`tests/usage.rs`, `tests/api.rs`) and `hyperburn-cli` (`tests/cli.rs`)
  covering `X-Hyperburn-Agent: t3code` / `orca` precedence over `User-Agent: opencode/...`, streaming `/v1/chat/completions`
  keepalives while queued or prefilling, late-error SSE event formatting, and `hyperburn usage --json`.

---

### Phase C5.2 — Always-On Background Login Service (`hyperburn service`, Spec §9) — **DONE (PR #20, merged `8385d82`)**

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
- Create `crates/hyperburn-cli/assets/coder/delegation_t3code.md` (tailored for `delegate_task` with
  `target: { providerInstanceId: "hyperburn", model: "hyperburn/<model>" }`, `isolation: "shared"`, `mode: "async"`,
  enforcing one local worker task at a time + 2-round diff review loop)
- Modify `crates/hyperburn-cli/src/connect/mod.rs` and `crates/hyperburn-cli/src/commands/connect.rs`: add `T3code`
  variant to `Agent` (`min_ctx = 16384` for OpenCode v2's ~6.3K-token prefix), resolve T3 Code's state dir
  (`$T3CODE_HOME/userdata` else `~/.t3/userdata` across Windows, Linux, and macOS), and support `--status` / `--undo`.
- Modify `crates/hyperburn-cli/tests/cli.rs` and `README.md`.

**What `hyperburn connect t3code` writes (exact schemas verified in C5.0):**
1. Isolated local worker OpenCode config `<hyperburn_data>/connect/t3code/opencode/opencode.json` setting
   `enabled_providers: ["hyperburn"]`, `model: "hyperburn/<model>"`, and `provider.hyperburn` pointing exclusively at
   `http://127.0.0.1:<port>/v1` with `timeout: false`, `headers: { "X-Hyperburn-Agent": "t3code" }`, and model
   `limit.context` / `limit.output`.
2. `providerInstances.hyperburn` member in `<t3_state>/settings.json` (JSONC comment-preserving merge, conflict
   refusal without `--force`, full backup, byte-identical `--undo`):
   - `driver: "opencode"`, `displayName: "Hyperburn"`, `enabled: true`, `config: { enabled: true, binaryPath: "opencode" }`,
   - `environment`: isolated `XDG_CONFIG_HOME`, `XDG_DATA_HOME`, `XDG_CACHE_HOME`, `XDG_STATE_HOME`,
     `OPENCODE_CONFIG`, and `OPENCODE_DISABLE_MODELS_FETCH=1`.
3. Marked delegation block in the instructions files T3 Code loads natively for frontier threads (`~/.claude/CLAUDE.md`
   and/or `~/.codex/AGENTS.md` for user scope, or `./CLAUDE.md` / `./AGENTS.md` for `--project`).
4. Prints a short security note pointing out T3 Code's optional `"enablePreviewTunnel": false` setting when using
   `T3 Connect` remotely.

**Verification:**
- Isolated temp-home CLI tests: fresh install, existing `settings.json` with comments/unrelated `providerInstances`,
  conflict refusal + `--force`, idempotence, byte-identical `--undo`, user-edit protection on undo.
- Live end-to-end check on workstation + phone via `T3 Connect`: frontier Claude Code thread (direct on
  `api.anthropic.com`, no `ANTHROPIC_BASE_URL`!) delegates a coding+test task to `providerInstances.hyperburn` →
  worker runs on RTX 4060 → frontier reviews `git diff` → `hyperburn usage` logs local tokens under `t3code`.

---

### Phase C5.4 — Orca Integration (`hyperburn connect orca` — Isolated Profiles & Orchestration Recipe)

Scoped cleanly to `stablyai/orca` v1.4.214's real host-owned SQLite architecture (zero direct DB mutation):

1. **`hyperburn connect orca` (`crates/hyperburn-cli/src/connect/orca.rs`):**
   - Writes an isolated Hyperburn-only OpenCode config under `<hyperburn_data>/connect/orca/opencode/opencode.json`
     (`enabled_providers: ["hyperburn"]`, `model: "hyperburn/<model>"`, `timeout: false`,
     `headers: { "X-Hyperburn-Agent": "orca" }`) with full backup, `--status`, and byte-identical `--undo`.
   - Optionally (`--claude-profile`) also writes an isolated hybrid Claude Code config under
     `<hyperburn_data>/connect/orca/claude/` (reusing `claude_code::edits` + `accept_feature_loss`) so Orca runs
     hybrid Claude Code without modifying global `~/.claude/settings.json` or disabling standalone CLI `/rc`.
   - Prints ready-to-paste `customAcpAgents` (`opencode acp` + `OPENCODE_CONFIG_DIR`) and optional `customCliAgents`
     (`claude` + `hookPreset: "claude-hooks"` + `CLAUDE_CONFIG_DIR`) snippets for Orca Settings, plus the
     `orca orchestration worker-start --worktree new-child --agent opencode --model hyperburn/<model>` workflow.
2. **Documentation (`README.md`):**
   - Remote GPU Workstation recipe (`orca serve` / SSH-managed `orcad` + `hyperburn service` on `127.0.0.1:8090` +
     Orca mobile companion), plus verified gotchas (`Project.config.envVars` strips `ANTHROPIC_BASE_URL` /
     `OPENAI_BASE_URL`; `httpProxyUrl` requires `127.0.0.1,localhost` in `httpProxyBypassRules`; Windows WSL2 NAT
     localhost isolation).

**Verification:**
- Isolated temp-home CLI tests for `hyperburn connect orca`, `--claude-profile`, `--status`, and byte-identical `--undo`.
- Live workstation + Orca mobile companion check: open worktree → frontier plans → local Hyperburn worker executes on
  RTX 4060 → approve/review diff from phone → verify standalone terminal `claude` outside Orca still has no
  `ANTHROPIC_BASE_URL` and `hyperburn usage` logs local tokens under `orca`.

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
