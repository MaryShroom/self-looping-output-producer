# TODO

## Done
- [x] Chat loop with tool calls (`slop/agent.py`), 15-step cap, stops after repeated tool failures
- [x] Multi-provider failover: Gemini, Groq, Cerebras, OpenRouter, Ollama
  - [x] Retry and backoff on transient errors (503, 429, timeouts), request timeouts
  - [x] Fast failover when another provider exists; escalating cooldown for flaky ones
  - [x] Skip a provider for the session on bad key / unknown model (401, 403, 404) or when it needs
        credits (402)
  - [x] Ollama on another machine or ollama.com (`OLLAMA_BASE_URL`, `OLLAMA_API_KEY`)
  - [x] Neutral history format, provider-specific `raw` kept for Gemini
  - [x] Notice when switching providers, with timing
- [x] `write_file` / `edit_file` with diff preview and approval (y/N/a)
- [x] `bash` tool with approval, timeout, secret-stripped environment, risky-command warnings
- [x] bubblewrap sandbox, switchable at runtime (`/sandbox`), `.env` hidden, network off by default
- [x] Hardening: path confinement, `.env` and `.git` protection, argument type checks,
      terminal escape sanitising, bounded `read_file` (offset/limit)
- [x] Context management: per-provider limits, old tool output shortened, oldest turns dropped, `/context`, `/clear`
- [x] Gemini that rejects another provider's tool calls (400 thought_signature) is skipped for the session
- [x] `/auto files|shell on|off` switch (shell auto-approve only for sandboxed, safe-looking commands)
- [x] `grep` and `glob` (pure Python, capped, skips noise folders)
- [x] Models that cannot use tools reliably: <7B flagged at startup, `SLOP_ONLY_RELIABLE` to drop them, MODELS.md
- [x] `/providers` and `/providers test` (connection and tool-call check per provider)
- [x] Anthropic provider (OpenAI-compatible endpoint); a billing error is treated as "needs credits"
- [x] Offline `mock` provider (`PROVIDERS=mock`) for trying SLOP and testing trimming, approvals and failover without an API
- [x] Empty model replies and failed turns (all providers down, Ctrl+C) leave no stray messages in the history
- [x] Per-project `.slop.toml` (sandbox mode, read-only paths, provider order); loosening settings need a typed yes
- [x] Sessions saved after each turn; `/sessions`, `/resume`, `--resume`
- [x] "waiting for <provider> ... Ns" line while a reply is slow (tells slow from hung); Ctrl+C cancels
- [x] Sessions sorted by last save; `/sessions delete <n>`
- [x] `allowed_commands` in `.slop.toml`: plain-word commands run without asking inside the sandbox (typed-yes trust rule)
- [x] Gemini rejoins after another provider's tool calls and on resumed sessions (documented placeholder thought
      signature; if refused, it is skipped for the session as before)
- [x] `.gitignore`-aware `grep`/`glob` (nested files, `info/exclude`, `include_ignored=true` to override; matched against real git in tests)
- [x] `deny` list in `.slop.toml` (files the model may never see: all file tools, search, and the sandbox)
- [x] Empty grep/glob results name the ignored files that do match (so the model does not conclude "not found")
- [x] A used-up *daily* quota skips that provider for an hour (`SLOP_QUOTA_COOLDOWN`), then retries by itself; `/providers retry [name]`
- [x] Rate-limit hints ("try again in 7s", `retryDelay`) set the cooldown; when every provider is limited and the
      soonest is free within a minute, SLOP waits and retries once
- [x] `/providers why [name]`: the full last error per provider
- [x] Unicode spaces (U+202F, no-break space) in model replies show as plain spaces; control and bidi characters stay escaped
- [x] `<NAME>_TIMEOUT` / `SLOP_TIMEOUT` (ollama default 300s); a timed-out request is no longer retried
- [x] Ollama: model loaded at startup (`OLLAMA_WARMUP`), "loading the model" in the waiting line, load state in `/providers`
- [x] Long `read_file` results are continued by SLOP for providers with a request limit (joined up to 80% of the room left), with an exact next offset for the rest
- [x] A tool call written as text (local models) gets one correction per turn and is never run
- [x] Ollama's real context window is read after the first reply (warning if too small); `/fits <file>` estimates what fits
- [x] `cd <the project's own path>` no longer warns "outside the project"; the step-limit message says how to go on; a refused connection to Ollama says what to check
- [x] Token counts on every reply line and `/usage` (totals, fixed-prompt share, what is left per provider)
- [x] Shorter tool descriptions (4,794 -> 3,679 characters of tool list per request); paths are explained once in the system prompt
- [x] A model that cannot call tools (Ollama 400 "does not support tools") is skipped with a clear message; `/providers` says so
- [x] The system prompt tells the model today's date, the project folder name and the OS
- [x] "file not found" from `read_file`/`edit_file` names same-named files elsewhere in the project (ignored, denied and secret files never listed)
- [x] Streamed replies for OpenAI-compatible providers: text shown as it arrives, timeout measured between pieces, a stream that fails half-way is dropped and the next provider starts over; `<PROVIDER>_STREAM=off`
- [x] `SLOP_KEEP_RESULTS=N`: older long tool results become a one-line stub in the request (off by default; stored history unchanged)
- [x] Gemini streams too (parts kept exactly as received so thought signatures survive; tested with a stand-in SDK only, so check it on the real one)
- [x] `/continue` after "too many tool steps": sends a fixed "carry on, do not repeat" message
- [x] Code lives in `slop/` (`main.py`, `tests/` and the docs stay at the root)
- [x] `changed this turn:` line after edits (SLOP's own record, not the model's); the prompt says to fix code before tests
- [x] Offline test suite (fake providers, fake bwrap, real-bwrap tests that skip when unavailable)

## Next
- [ ] Dogfood: use SLOP on a real task in its own repo (add a test, refactor something) and log where
      it fails; add the results to MODELS.md
- [ ] The occasional "stuck after asking" report: needs a reproduction (note the last line shown, how
      long it waited, and the provider)
- [ ] Try the Anthropic provider with a funded key and record the result in MODELS.md
- [ ] Grow MODELS.md with more tested models (run `/providers test` plus a few real tasks)
      (cold-start `explain fallback.py`: qwen3-coder:30b ~3.6 min, gpt-oss:20b ~5.4 min, qwen3:14b ~7 min)

## Later
- [ ] Pass the user's git name/email into the sandbox (env only) so an approved `git commit` works there
- [ ] Run a tool call the model wrote as text (`<function=...>`) through the normal approval flow, once SLOP is bigger
      (parked: a reply that only quotes such text must not run anything)
- [ ] Native Anthropic Messages API adapter (Anthropic calls the OpenAI-compatible route a testing aid,
      not a production one)
- [ ] Try `SLOP_KEEP_RESULTS=4` on real tasks, then decide whether it should be on by default (and whether the stub should keep the first lines)
- [ ] Summarise dropped turns (a model-written recap) instead of just leaving them out; could grow
      into notes that persist between sessions
- [ ] Count real tokens (provider usage numbers) instead of characters
- [ ] TUI / GUI (long commands and diffs do not fit a small terminal window)
- [ ] Image support: a `view_image` tool for models with vision, and a clear message otherwise
- [ ] Optional ripgrep acceleration for `grep` when `rg` is installed
- [ ] Automatically prune old saved sessions (keep-last-N setting)
- [ ] `web_fetch` tool: read one web page as plain text, with approval; page text is data, never instructions
- [ ] Subagents: a separate run with a fresh context for one sub-task (search the code, read a page) that
      returns only a short summary; saves main-context tokens, costs an extra fixed prompt per run; build
      after `web_fetch` and streaming
- [ ] "Brief answers" setting (short prose, no tables or diagrams), a toggle once there is a GUI

## Known limits
- bubblewrap is not a virtual machine; a kernel bug could still escape it (see SANDBOX.md)
- Regex search runs inside SLOP, so a pathological pattern can be slow
- Very small models (e.g. qwen2.5:0.5b) call tools wrongly and summarise unreliably; the guard
  rails keep that harmless, but use a larger model for real work
