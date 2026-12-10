# Self-Looping Output Producer

A small Claude Code-style coding assistant for the terminal, written in Python. You type a
request; the model reads, searches and edits your project and runs commands, asking you before
anything that changes something.

> Early project. It works, but expect rough edges. Local models (tiny ones especially) make
> mistakes; judge results by the `|` lines SLOP prints under each tool call, not by the model's
> summary.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then edit .env and add your keys
python main.py
```

Run it from the folder of the project you want it to look at; the tools are
restricted to that folder.

Keys, models and options live in `.env` (never committed). See `.env.example` for all of them.

## Providers

SLOP talks to several providers and fails over between them, in the order of `PROVIDERS`:

| Provider   | Notes                                            |
|------------|--------------------------------------------------|
| Gemini     | `GEMINI_API_KEY`, `GEMINI_MODEL`                 |
| Groq       | `GROQ_API_KEY`, `GROQ_MODEL`                     |
| Cerebras   | `CEREBRAS_API_KEY`, `CEREBRAS_MODEL`             |
| OpenRouter | `OPENROUTER_API_KEY`, `OPENROUTER_MODEL`         |
| Anthropic  | `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` (needs credits; uses Anthropic's OpenAI-compatible endpoint, which they call a testing route) |
| Ollama     | local needs no key: `OLLAMA_MODEL`. Another machine or ollama.com: also `OLLAMA_BASE_URL` (ending in `/v1`) and `OLLAMA_API_KEY` |

```
PROVIDERS=openrouter,gemini,groq,ollama
```

`/providers` shows the chain and each provider's state. `/providers test` sends one tiny request to each
provider and tells you whether SLOP can connect, and whether the model actually makes a tool call, which
is the thing a coding assistant needs. It costs a few tokens per provider.

Not every model can drive tools. Models under 7 billion parameters are flagged with a warning at startup,
and `SLOP_ONLY_RELIABLE=on` leaves them out of the chain. What has been tried is in [MODELS.md](MODELS.md).

If a provider is overloaded or rate-limited, SLOP moves to the next one straight away and prints
which one answered and how long it took. A provider that keeps failing is put on a cooldown; one
with a bad key, an unknown model or an account that needs credits is skipped for the rest of the session.
A provider whose *daily* quota is used up (a 429 that says "per day", as Gemini, OpenRouter's free models
and Groq do) is skipped for an hour (`SLOP_QUOTA_COOLDOWN`, in seconds) and then tried again by itself.
A per-minute rate limit that says when to come back ("try again in 7s", Gemini's `retryDelay`) puts the provider
aside for exactly that long. If every provider is limited and the soonest is free within a minute, SLOP prints
a waiting line and tries once more instead of giving up the turn.
With a local Ollama model, SLOP loads it in the background at startup (when ollama is the first provider; `OLLAMA_WARMUP=off`
turns that off), the waiting line says "loading the model into memory" while it is not loaded yet, and `/providers`
shows whether it is loaded. Ollama unloads an idle model after 5 minutes: set `OLLAMA_KEEP_ALIVE=1h` on the Ollama server to keep it.
`/fits <file>` tells you how much of a file each provider can be given, and whether Ollama's real window holds it.
**Ollama's own window matters most:** without a big GPU it defaults to 4096 tokens and silently cuts the start of longer
requests. SLOP reads the real window from Ollama after the first reply and warns if it is smaller than what SLOP may send.
Raise it on the server (`OLLAMA_CONTEXT_LENGTH=32768`; `ollama ps` shows the `CONTEXT` it has).
A bigger window needs more memory. If the machine starts swapping, lower it, or look at the server settings
`OLLAMA_NUM_PARALLEL=1`, `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` (check your Ollama version's docs).
Every reply line shows the tokens it used (`(gemini, 4.1s, 5,200 in / 310 out tokens)`), as the provider reported them,
and warns when a limit is nearly used up. `/usage` adds up the session per provider, estimates how much of the input is the
system prompt and tool list that go out with every request, and shows what is left where a provider says: Groq and
Cerebras send it with each reply, OpenRouter's key endpoint gives free-model requests and spending. Gemini and Ollama
report no remaining quota.
`/providers` shows what is being held back and why; `/providers why [name]` prints each provider's full last
error (is a 429 per-minute or per-day?); `/providers retry [name]` stops skipping a provider
right now, e.g. after your quota reset or you added credits. A bad key or model fails again, and after
editing `.env` you still restart SLOP.

## Tools

| Tool         | What it does                                                          | Asks first? |
|--------------|-----------------------------------------------------------------------|-------------|
| `read_file`  | Reads a text file, 500 lines per call by default (`offset`, `limit`)  | no          |
| `list_files` | Lists a folder                                                        | no          |
| `grep`       | Searches file contents (regex or plain text, `include` filter)        | no          |
| `glob`       | Finds files by name (`*.py`, `**/*.py`, `tests/test_*.py`, `*.{md,txt}`) | no       |
| `write_file` | Creates or overwrites a file, shows a diff                            | yes (y/N/a) |
| `edit_file`  | Replaces one exact piece of text in a file, shows a diff              | yes (y/N/a) |
| `bash`       | Runs a shell command (in a sandbox when available)                    | yes (y/N)   |

Answering `a` at a file-change prompt approves the rest of the session's file changes. Shell
commands are always asked about, unless you turn on auto-approve (below).

### Auto-approve

Off by default, and only switchable while SLOP is running (not from `.env`, so a project you
just cloned cannot turn your prompts off). Only you can type these; the model cannot.

```
/auto                 show the settings
/auto files on|off    apply write_file/edit_file changes without asking (the diff is still printed)
/auto shell on|off    run commands without asking (asks you to type "yes" first)
/auto off             turn both off
```

With `/auto shell on`, only commands that run **inside the sandbox** and do **not** look risky
skip the prompt. Anything that would run unsandboxed, or that triggers a warning (deleting files,
touching secrets, piping to a shell, ...), still asks.

### Guard rails

- Everything stays inside the folder you started SLOP in; `..` and symlinks pointing out are refused.
- `.env*` files (except `.env.example`) cannot be read, searched or written, and `.git/` cannot be written.
- Reads are bounded: output is capped in lines and characters, very long lines are clipped, and
  binary files, pipes and devices are refused. A huge file is never loaded into memory.
- `grep` and `glob` skip `.git`, virtual environments, `node_modules` and caches, skip binary
  files and files over 1 MB, and stop after a result cap or a time budget (and say so).
- They also skip whatever your `.gitignore` files exclude (build output, dependencies, logs), including
  nested `.gitignore` files and `.git/info/exclude`, using the same rules as git (checked against real
  git in the tests). A search that finds nothing says when `.gitignore` rules were applied; the model
  can pass `include_ignored=true` to search those files too, and pointing `path` straight at an
  ignored folder searches it. Not read: your global ignore file. Files git tracks despite a matching
  pattern are still treated as ignored. Nothing runs `git`.
- Tool arguments are type-checked; a wrong call gets a clear error the model can fix, and four
  failed calls in a row stop the turn.
- A turn is limited to 15 tool round-trips (`SLOP_MAX_STEPS`, a number from 1 to 50, changes it; `/continue` goes on).
- After a turn that edited files, SLOP prints `changed this turn: ...` from its own record of successful
  `write_file`/`edit_file` calls. A model can claim a change it never made; this line cannot. Changes made
  through `bash` are not listed, so check `git diff`.
- If a model sends back nothing at all (small local models sometimes do), SLOP says so and does not keep the
  empty answer in the conversation, so it cannot copy it next time.
- Terminal escape sequences in model output or file contents are shown as text, never obeyed.
- API keys are removed from the environment of every command the model runs.

## Sandbox for shell commands

`bash` runs inside [bubblewrap](https://github.com/containers/bubblewrap) when it is installed:
the project folder is writable, the rest of the system is read-only, `.env` files are unreadable
and there is no network by default. Switch it while running:

```
/sandbox            show status
/sandbox test       check that it works on this machine
/sandbox on|auto|off
/sandbox net on|off
```

`/help` lists every command.

## Long conversations

Every request carries the whole conversation, so long sessions get big and slow, and small models
(and some free tiers) have small windows. SLOP keeps each request under a per-provider limit:

1. tool output from older turns is shortened (the model has already used it),
2. if that is not enough, the oldest turns are left out, whole, so no tool result ever loses its call,
3. as a last resort the current turn's own tool output is shortened, oldest first.

Your stored conversation is never changed, so after a failover a provider with a bigger window still
sees everything. When trimming starts you get one notice, e.g.
`[context trimmed for ollama: older messages are left out ...]`. If a server answers 413 (request too large, e.g. Groq's
8,000-token minute), SLOP lowers that provider's limit for the session and asks again at once; set `<PROVIDER>_CONTEXT_CHARS` to keep the lower value.

```
/context   conversation size and each provider's limit, and whether it is being trimmed
/clear     forget the conversation and start fresh (the saved copy stays)
```

Limits are in characters (about 4 per token) for the whole request, including the system prompt and
tool descriptions. Defaults are conservative: Ollama 16,000, Groq 40,000, everything else 200,000. The system prompt and tool
descriptions take about 5,000 characters of that, so do not go below roughly 12,000 (SLOP warns once if you do).
Change them with `<PROVIDER>_CONTEXT_CHARS` or `SLOP_CONTEXT_CHARS` (a number, or `off`). Ollama's own
context window is set on the Ollama side and is often small; raise it there if you raise the limit here.
`read_file` returns at most 20,000 characters per call. For a provider with a request limit, SLOP reads the next pieces
itself and joins them, up to about 80% of the room the conversation has left (never more than 40,000), so a small
model is not handed half a file. What does not fit ends with `call read_file again with offset=N before you answer`.

**Saving tokens on a long task (off by default).** Each step resends everything, so a task that reads five big files
pays for those files on every later step: in one real run the fixed prompt was about 5% of the input and old file
reads most of the rest. `SLOP_KEEP_RESULTS=4` (or `<PROVIDER>_KEEP_RESULTS`, a number from 1 to 50, or `off`) sends only
the newest 4 tool results in full; an older result longer than 4,000 characters is replaced by one line such as
`[Earlier output of read_file(path='search.py') left out to save tokens: 9,000 characters. Call the tool again if you need it.]`.
Short results (errors, edit confirmations) are never stubbed, and your stored conversation is never changed. The cost is an
extra read when the model needs a file it read several steps ago, and a very small or eager model can loop on that. In one
test it read the same three files 14 times. So match the setting to the limit you actually hit: a **token** limit (Groq's
8,000 a minute) gains from it, a **request** limit (OpenRouter's 50 free requests a day) loses, because every re-read is
one more request. For example `GROQ_KEEP_RESULTS=4` and `OPENROUTER_KEEP_RESULTS=off`. Compare the `in` tokens, or use `/usage`. Providers that cache the start of the
conversation (some do, quietly) lose a little of that saving when an old result becomes a stub.

If a model writes a tool call out as text (`<tool_call>`, `<function=...>`) instead of making it, SLOP does not run
the text; it asks the model once per turn to use the real tool interface.

It is a strong barrier, not a virtual machine. Setup (including the Ubuntu 24.04 AppArmor
note) and its limits are in [SANDBOX.md](SANDBOX.md).

## Trying SLOP without an API key

`PROVIDERS=mock` uses a fake model that needs no key and no internet. It is not smart: it follows a few
commands by making real tool calls, then reports exactly how much of the result it was sent. Handy when
your real providers are rate-limited, and for checking trimming, approvals and the sandbox.

```
read <file>    grep <text>    ls    run <command>    empty    fail
```

`empty` mimics a model that returns nothing, and `fail` makes it error out so you can watch failover to the
next provider. `stream 5` writes a reply word by word over five seconds, and `halfway` breaks a reply
half-way (see "Replies as they are written"). Set `MOCK_CONTEXT_CHARS=12000` to see trimming with a few big reads.

## What the model is told about its surroundings

Every request carries a short environment note: today's date with the weekday and your UTC offset, the
*name* of the project folder, and the operating system (`slop/prompt.py`). Without it models guess the date.
It is rebuilt for every request, so a session left open past midnight stays right. Left out on purpose:
the clock time, the full path (it contains your user name) and anything from `.env`.

## Slow replies

If a provider takes more than a few seconds you see `waiting for gemini ... 23s  (Ctrl+C cancels)`,
updated in place and named after whoever is being asked right now (it changes when SLOP fails over).
That tells a slow provider from a hang; Ctrl+C stops the request and leaves the conversation intact.
When output is piped to a file, a plain line is printed every 15 seconds instead. To see it, run
`PROVIDERS=mock python main.py` and type `slow 10`.

## Replies as they are written

Gemini, Groq, OpenRouter, Cerebras, Ollama and the other providers stream: the answer appears
while the model writes it, instead of after the whole thing. The `waiting for ... Ns` line shows until the
first words arrive. Two consequences:

- The timeout (`<PROVIDER>_TIMEOUT`) now measures the pause *between pieces*, not the whole reply. A slow
  local model that keeps writing no longer times out; one that goes silent still does. A timeout is retried once for an
  online provider that is the last one left (overload often clears at once), never for a local Ollama model, where a repeat
  would only start the slow request over.
- If a provider fails part-way through an answer, SLOP shows `[the partial reply above is dropped; it will be
  written again]`, discards that text (it is never stored in the conversation) and the next provider starts the
  answer over. With only one provider left, the retry rules apply as usual.

The reply line (`(groq, 4.2s, ...)`) comes after streamed text and before other text. Ctrl+C mid-answer ends the
line and leaves the conversation as it was.
If a server refuses streaming (an HTTP 400 that mentions it), SLOP asks it plainly from then on.
`<PROVIDER>_STREAM=off` (for example `OLLAMA_STREAM=off`) turns streaming off for one provider.

## Saved sessions

The conversation is saved after every turn, so closing the terminal does not lose it.

```
/sessions      saved conversations for this project, most recently saved first
/sessions delete <n>   remove one (asks first; not the conversation you are in)
/resume [n]    continue one (default: the newest); asks first if you are mid-conversation
python main.py --resume     start with the newest saved conversation
```

After "too many tool steps" (15 per message), type `/continue` and the model carries on from where
it stopped. It is sent as an ordinary message, so it is saved with the conversation.

Files are in `~/.local/state/slop/sessions/<project>/` (or `$XDG_STATE_HOME`), one folder per project
you launch from, readable only by you. They hold the conversation as plain text, including tool
output the model saw; delete a file to forget it. Provider-private data is not saved, so Gemini sees
the saved tool calls as ones it did not write (see "Gemini and other providers' tool calls" below).

### Gemini and other providers' tool calls

Gemini 3+ wants a "thought signature" on tool calls. Calls written by another provider (after a
failover, e.g. `openrouter -> gemini`) or loaded from a saved session have none. For those, SLOP sends
the placeholder value Google documents for this case (`skip_thought_signature_validator`); Gemini's own
messages are sent back unchanged. Google describes the placeholder as a last resort, so Gemini may
reason slightly worse about tool calls it did not write. If Gemini still refuses the conversation, SLOP
falls back to skipping it for the rest of the session, as before, and says so once.

## Project config

An optional `.slop.toml` in the folder you launch from sets defaults for that project:

```toml
sandbox = "on"                      # off | auto | on
read_only_paths = ["~/docs/api"]    # extra folders the sandbox may read (never write)
providers = ["groq", "ollama"]      # try these first, in this order
allowed_commands = ["pytest", "git status", "git diff"]   # run without asking
deny = ["secrets/", "*.pem", "super_secret.txt"]           # the model may never see these
```

`allowed_commands` skips the `Run this command?` question for commands you use all the time. An entry
matches that command and the same command with more arguments (`git status` allows `git status -s`,
not `git statusx`). It applies only when all of these hold: the command is plain words (no quotes, `$`,
backticks, `; & | < > ( )`, globs, `~` or newlines, so `pytest; rm -rf ~` still asks), it runs inside
the sandbox (with the sandbox off, everything asks), and it does not look risky or touch a `.env`
file. Shells and wrappers (`bash`, `env`, `sudo`, `xargs`, ...) are refused as entries. Keep entries
narrow: `pytest` lets the model pass any arguments, and an interpreter such as `python` lets it run
any code, though only inside the sandbox.

`deny` hides files and folders from the model. Entries use `.gitignore` pattern syntax relative to the
project: a plain name matches at any depth, `/name` only at the top, a trailing `/` means folders, and
`*`, `?`, `[a-z]` and `**` work as usual (no `!` or `#` lines). A denied path is refused by `read_file`,
`write_file`, `edit_file`, `list_files`, `grep` and `glob`, and it is left out of listings and search
results (`include_ignored` does not override it). Links cannot get round it: the path as written and
where it really points are both checked. Inside the sandbox, `bash` sees a denied file as empty and a
denied folder as empty too. Limits: a command that runs *without* the sandbox cannot be held back (SLOP
says so when it asks), the sandbox cannot forbid a *new* file whose name matches, matching is
case-sensitive, and the model can still propose editing `.slop.toml` itself (you see the diff; a change
only takes effect when SLOP restarts). `.gitignore` is not protection: it only keeps files out of search.

`/config` shows what is in effect. A project file may only make SLOP safer without asking: `providers`,
`deny` and `sandbox = "auto"`/`"on"` apply silently. `sandbox = "off"`, `read_only_paths` and `allowed_commands` show you what they
want and need a typed `yes`; the answer is remembered only for that exact file content, so editing the
file asks again (`~/.config/slop/trusted.json`). Auto-approve is never a project setting. Your own
`SLOP_SANDBOX` and `PROVIDERS` variables win over the file. Requires Python 3.11+.

## Layout

`main.py` is the entry point (`python main.py`). Everything else is the `slop/` package:

- `main.py` — startup, `.env` loading and the input loop
- `slop/prompt.py` — the system prompt and its environment note
- `slop/commands.py` — slash commands you type (`/auto`, `/sandbox`, `/sessions`, `/resume`, `/help`, ...)
- `slop/config.py` — the per-project `.slop.toml` and its trust rule; `slop/deny.py` — its deny list
- `slop/sessions.py` — saving and resuming conversations
- `slop/agent.py` — the agent loop (model -> tools -> model ...)
- `slop/tools.py` — tool implementations, schemas, argument checking, approval prompts
- `slop/search.py` — `grep` and `glob`; `slop/gitignore.py` — the `.gitignore` reader they use
- `slop/shell.py` — the `bash` tool and the bubblewrap sandbox
- `slop/providers/` — Gemini and OpenAI-compatible adapters, the failover wrapper, `waiting.py` (the "waiting" line), `context.py` (fits history to each provider's limit) and `mock.py` (offline test model)
- `tests/` — one `test_*.py` per area; docs: `README.md`, `MODELS.md`, `SANDBOX.md`, `TODO.md`

## Tests

No network or API keys needed:

```bash
for f in tests/test_*.py; do python3 "$f"; done      # or: pytest
```

The three real-sandbox tests skip themselves when bubblewrap is not usable.

## Try

- `find where run_turn is defined`
- `list all test files`
- `read main.py and explain how failover works`
- `add a docstring to slop/agent.py` (shows a diff and asks first)
- `run the tests` (asks before running)

## Options worth knowing

| Variable                   | Effect                                                     |
|----------------------------|------------------------------------------------------------|
| `PROVIDERS`                | Provider order for failover                                |
| `SLOP_SANDBOX`             | `auto` (default), `on`, `off`                              |
| `SLOP_SANDBOX_NETWORK`     | `off` (default) or `on`                                    |
| `SLOP_SANDBOX_RO`          | Extra read-only folders inside the sandbox                 |
| `SLOP_ONLY_RELIABLE`       | `on` leaves models under 7B parameters out of the chain     |
| `SLOP_SHOW_OUTPUT`         | `off` hides the `\|` result previews                       |
| `SLOP_MAX_STEPS`           | max tool round-trips per user message (1-50, default 15)   |
| `<PROVIDER>_CONTEXT_CHARS` | Request size limit in characters (`SLOP_CONTEXT_CHARS` for all) |
| `<PROVIDER>_MAX_TOKENS`    | Cap on reply length (Ollama defaults to 4096)              |
| `OLLAMA_WARMUP`            | `off` stops SLOP loading the local Ollama model at startup |
| `<PROVIDER>_TIMEOUT`       | Seconds to wait for a reply, or between pieces of a streamed one (Ollama 300, others 30; `SLOP_TIMEOUT` for all) |
| `<PROVIDER>_STREAM`        | `off` stops one provider streaming its replies (default on) |
