# Models and tool calling

SLOP is only as good as the model behind it. To be useful a model has to *call tools correctly*:
read a file instead of guessing what is in it, edit with the right arguments, and run commands.
Many small or free models cannot do that reliably.

## Check your own models

```
/providers          the chain, each model, and its state
/providers test     one tiny live request per provider
```

`/providers test` tells you three different things:

| Result                                        | Meaning                                                   |
|-----------------------------------------------|-----------------------------------------------------------|
| `ok ... tool call: yes`                       | It connected and the model made the tool call             |
| `ok ... tool call: NO - it answered in words` | It connected, but the model ignored the tool: do not use it for work |
| `FAILED ... the server was reached, but ...`  | Your key, model name, credits or rate limit is the problem |
| `FAILED ... could not reach the server`       | Network, address or timeout                               |

Passing the probe is necessary, not sufficient: a model can make one simple tool call and still
fall apart on a long task.

## What SLOP flags by itself

A model whose name says it has fewer than 7 billion parameters (`qwen2.5:0.5b`, `llama3.2:1b`,
`gemma:2b`, ...) gets a warning at startup and in `/providers`. SLOP does not claim anything about
other models. Set `SLOP_ONLY_RELIABLE=on` to leave flagged models out of the chain, for example so
that a failover never lands on a tiny local model in the middle of a task.

## What has been tried

Results from the maintainer's own runs with SLOP, not a benchmark. "Works" means it completed simple
read, list, search and edit tasks through the tools without needing its arguments fixed.

| Provider   | Model                       | Tool calling | Notes |
|------------|-----------------------------|--------------|-------|
| Gemini     | `models/gemini-4-hydrogen`  | works        | Often 503/504 under load (the latest `/providers test` timed out with 504), which SLOP handles by failing over. |
| Gemini     | `models/gemini-3.8-flash`, `models/gemini-3.6-flash` | works | Older defaults. |
| Groq       | `openai/gpt-oss-120b`       | works        | Probe ok. Free-tier rate limits (429) can cut a long reply short. |
| OpenRouter | `nvidia/nemotron-3.5-super-vl:free` | works | Probe ok. Free models come and go. |
| Ollama     | `qwen2.5:0.5b`              | weak         | Sometimes edits files correctly. Also nests arguments wrongly, invents file lists and sometimes returns nothing. Kept on purpose as a stress test of SLOP's guard rails. |
| Anthropic  | `claude-haiku-5-5`          | not tried    | `/providers test` reaches the server, which answers HTTP 400 "credit balance is too low": the key works, the account needs credits. Anthropic's documentation lists tool calling as supported on its OpenAI-compatible endpoint. |
| Ollama     | `qwen3-coder:30b`           | mostly works | Local, CPU only, 40000-character context. One-step tasks (`git status`, `git log`, list, glob, read, grep) work, with correct arguments and the normal approval prompts. The first reply after Ollama starts takes about a minute (SLOP now loads the model at startup); later replies take 3 to 10 s, and reading a large file takes 30 to 85 s. Weak spots: it guesses file paths (`fallback.py` instead of `providers/fallback.py`) and, if it cannot find the file, may read a related one and answer a different question, so give it the path. It has stopped after the first piece of a long file without reading on. Sometimes it writes a tool call as text (`<function=read_file>...`, missing the opening `<tool_call>`), which Ollama does not turn into a call; SLOP asks once and does not run the text, but the model may repeat it. Long files and long sessions make this more likely. |

Free models and free tiers change often. Treat this table as a record of what happened, and run
`/providers test` yourself.

## Adding a result

Run `/providers test`, then give the model a real task such as "read tools.py and explain it", "add a
comment to agent.py" and "run the tests". Add a row with what happened, including the model id exactly
as you wrote it in `.env`.
