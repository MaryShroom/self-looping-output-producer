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
| Groq       | `openai/gpt-oss-120b`       | works        | Probe ok. The free tier allows 8,000 tokens a minute (`/usage` shows it), and every step resends the conversation, so one 6k-token file read leaves almost nothing for the next request. Settings: `GROQ_CONTEXT_CHARS=28000` read a 15k-character file whole in one go and answered `explain fallback.py` in about 70 s, but in a multi-step task the request grew past the 8,000-token minute (HTTP 413 "Request too large": waiting cannot fix that) so use about `22000` with `GROQ_MAX_TOKENS=1500`; SLOP now also lowers the limit by itself after a 413. At 20000 and below a 15k-character file arrives in pieces that are trimmed again, and the model re-reads. A multi-step coding task (about 20 requests of 5-7k tokens) took about 4 minutes of waiting on this tier and did not finish: use Groq for short questions or as the last provider, not alone. `GROQ_CONTEXT_CHARS` has a minimum of 4000. Keep Groq last in `PROVIDERS`. Now and then gpt-oss writes a tool call Groq rejects ("tool call validation failed ... 'commentary'"); SLOP retries it. |
| OpenRouter | `nvidia/nemotron-3.5-super-vl:free` | works | Probe ok. Free models come and go. |
| Ollama     | `qwen2.5:0.5b`              | weak         | Sometimes edits files correctly. Also nests arguments wrongly, invents file lists and sometimes returns nothing. Kept on purpose as a stress test of SLOP's guard rails. |
| Ollama     | `starcoder2:15b`            | no tools     | Ollama answers HTTP 400 "does not support tools": a code-completion model, not a chat/agent one. SLOP skips it with a clear message, and `/providers` says so (read from Ollama's capabilities). |
| Anthropic  | `claude-haiku-5-5`          | not tried    | `/providers test` reaches the server, which answers HTTP 400 "credit balance is too low": the key works, the account needs credits. Anthropic's documentation lists tool calling as supported on its OpenAI-compatible endpoint. |
| Ollama     | `qwen3-coder:30b`           | works        | Local, CPU only, 31 GiB RAM, Ollama window 32768 tokens (`OLLAMA_CONTEXT_LENGTH`), `OLLAMA_CONTEXT_CHARS=40000`. One-step tasks (`git status`, `git log`, list, glob, read, grep) work with correct arguments and the normal approval prompts, and with the whole file in view (`explain what tools.py does`, 587 lines) its explanation was accurate. Speed: the first reply after Ollama starts takes about a minute (SLOP loads the model at startup); later short replies take 3 to 10 s, and a 23k-character file takes over two minutes to read on CPU. **Set the window first.** Ollama's default is 4096 tokens without a big GPU; it then silently cuts the start of a longer request, and every symptom looked like a bad model: code excerpts instead of explanations, invented files, answers to a question nobody asked. `ollama ps` shows the `CONTEXT` it really has. In a longer session (small edits, a new test file, a typo fix, git branch/ignore commands) it did the real work, and edits asked for approval each time. With 32k and the 30B model the machine ran out of memory once and Ollama was stopped; a request can also time out (300 s) while the system is swapping. Ambiguous requests ("rename gemini", no new name) made it wander until the step limit instead of asking. Still true: it guesses paths (give it the path) and sometimes writes a tool call as text (`<function=read_file>...`), which Ollama does not turn into a call; SLOP asks once and does not run the text. |
| Ollama     | `gpt-oss:20b`               | works        | Local, CPU only, mixture-of-experts (about 3.6B active parameters). About 10 tokens a second. Went straight to `grep`, read the whole file in two pieces and gave a detailed explanation; one detail wrong (said a timeout is retried). Writes long answers, so the final reply took 213 s. |
| Ollama     | `qwen3:14b`                 | slow         | Local, CPU only, dense 14B: about 4 tokens a second and it thinks before every call, so each short step took 43 to 82 s and the 300 s default timeout was hit on the first try (`OLLAMA_TIMEOUT=900` fixed it). Read only the first 50 lines and explained the file's docstring. |

## What one small task costs

`explain what slop/providers/fallback.py does` (a 322-line file), one provider at a time, tokens as `/usage` reported them:

| Provider   | Requests | Input / output tokens | Fixed prompt share | Notes |
|------------|----------|-----------------------|--------------------|-------|
| Gemini     | 3        | 8,884 / 913           | 46%                | Accurate answer. Two 504s added about 80 s, and the first attempt of an earlier run failed after the retries; `SLOP_RETRIES` raises them. |
| OpenRouter | 3        | 9,790 / 923           | 55%                | Accurate answer in about 11 s. 29 of 50 free-model requests left that day. |
| Groq       | 4        | 8,513 / 1,532         | 48%                | Fastest, but 111 of 8,000 tokens left afterwards, and some invented details in the explanation (an "Anthropic" back-end, a `Retry-After` header). |
| Groq (28000, cap 2500) | 5 | 14,320 / 1,274 | about 30% | Whole file in two reads, complete and mostly accurate answer in about 72 s, nearly all of it waiting for the 8,000-token minute. |

The fixed share is the system prompt and tool list that go out with every request (1,000 to 1,800 tokens, depending
on the provider's tokenizer). A short task is mostly overhead.

On CPU, local models, same task from a cold start (`explain what fallback.py does`, window 32768): `qwen3-coder:30b` about 3.6 minutes, `gpt-oss:20b` about 5.4, `qwen3:14b` about 7. Mixture-of-experts models (30B with 3B active, 20B with 3.6B active) generate faster on CPU than a dense 14B.

Free models and free tiers change often. Treat this table as a record of what happened, and run
`/providers test` yourself.

## Adding a result

Run `/providers test`, then give the model a real task such as "read slop/tools.py and explain it", "add a
comment to slop/agent.py" and "run the tests". Add a row with what happened, including the model id exactly
as you wrote it in `.env`.
