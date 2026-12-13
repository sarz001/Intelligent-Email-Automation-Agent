# Intelligent Email Automation Agent

A local AI agent that reads your Gmail, works out what each email needs, and acts on it: deadlines go on your Google Calendar, questions get a **draft** reply for you to review, and urgent or suspicious emails are flagged for your attention.

It runs a **fine-tuned Phi-3-mini (3.8B) on your own machine**, so email content never leaves it, and the workflow is a **LangGraph** state graph.

## What it does

| Email | Action | Gmail label |
|---|---|---|
| Has a deadline or event ("report due Friday 5 PM") | Extracts the task and date, creates a Google Calendar event, marks the email read | `AI-Calendar` |
| Asks a question | Drafts a reply using the earlier messages in the thread, saved as a Gmail **draft** | `AI-Draft` |
| Urgent ("URGENT", "server down", high-priority header) | Normal action **plus** a flag for you | `AI-Personal-Attention` |
| Looks like prompt injection ("ignore your instructions…") | No action, flagged for you | `AI-Personal-Attention` |
| Newsletter or bulk mail | Skipped | — |
| Everything else | Left alone | — |

Every handled email also gets `AI-Processed`, so it is never processed twice.

**Safety by design:** the agent has **no send or forward function**. It can only create drafts and calendar events, so even a fooled model cannot email anyone. Drafts go only to the original sender, and say they were written by an AI assistant.

## How it works

```
triage (rules) ──newsletter──▶ skip ───────────────────────┐
     │          ──injection───▶ escalate ──────────────────┤
     ▼                                                      ▼
classify (Phi-3) ──deadline──▶ extract → calendar event ─▶ finalize
                 ──question──▶ thread history → draft ───▶ (labels, retry / escalate)
                 ──other─────▶ ignore ───────────────────▶
```

* **Triage rules run before the model.** They are fast and predictable, and a cleverly written email cannot argue its way past them.
* **One fine-tuned model, two skills.** The system prompt selects classification (deadline / question / other) or extraction (JSON with `task` and `deadline`).
* **Labels are added only after an action succeeds.** If creating an event fails, the email stays untouched and is retried, so a deadline is never silently lost.
* **Retry limit.** After 3 failures on the same email, it is handed to you (`AI-Personal-Attention`) instead of being retried forever.
* **The graph runs once per email,** so one bad email never blocks the rest.

## Fine-tuning

* Base model: `microsoft/Phi-3-mini-4k-instruct`, loaded in **4-bit NF4** (QLoRA) so it fits a free T4 GPU.
* **LoRA** adapters: r = 16, alpha = 32, dropout 0.05, on all linear layers. Only a small fraction of weights are trained.
* 6 epochs, learning rate 2e-4, batch 1 with gradient accumulation 4, `paged_adamw_32bit`.
* Training data: `data/train.jsonl` (50 examples mixing both tasks).

## Results (v1)

Measured on a **held-out set of 50 synthetic emails** (generated with an LLM, separate from training):

| Metric | Result |
|---|---|
| Classification, weighted F1 | ~0.70 |
| End-to-end task success (right class **and** correct follow-up) | ~80% |
| Reply semantic similarity to reference replies | ~80% |

<img width="1125" height="484" alt="Evaluation results" src="https://github.com/user-attachments/assets/80ac482f-a0e4-4abd-b6fe-55987b9f6c90" />

Task success counts an email as correct only if the class is right **and** the follow-up is right: exact task and deadline for deadlines, a reply with cosine similarity above 0.75 to the reference for questions.

## Version history

**v1 (2025)** began as a take-home assignment: a Colab notebook (`v1/SOURCE_CODE.ipynb`) with fine-tuning, the agent loop and evaluation. Running it on a real inbox showed the problems that v2 fixes.

**v2 (December 2026)** rebuilds it as a Python package:

| Problem seen in v1 | Fix in v2 |
|---|---|
| Replies only saw the latest email, not the conversation | Uses **Gmail's thread ID** to fetch earlier messages, trimmed to fit Phi-3-mini's 4K context |
| "Tomorrow" could resolve to the wrong date (the model never saw when the email arrived) | The **received date** goes into the prompt, and impossible deadlines are rejected before anything reaches the calendar |
| A job-site newsletter got a drafted reply | Newsletters and bulk mail are **skipped** (`List-Unsubscribe`, bulk headers) |
| Urgent emails were flagged inconsistently | A clear **urgency rule** adds `AI-Personal-Attention` alongside the normal action |
| A failing email was retried forever | **Retry limit**, then escalation. Every action is logged in a local **SQLite** database |
| No defence against prompt injection | Rule check before the model, email text marked as data in the prompt, and no send tool |

v2's logic is covered by offline tests (fake Gmail, Calendar and model). The v1 evaluation numbers above have not been re-measured on v2.

## Setup

1. **Google Cloud:** create a project, enable the **Gmail API** and **Google Calendar API**, create an OAuth client ID (*Desktop app*), and save it as `credentials.json` in the project root. **Never commit it.**
2. **Install:**
   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -e ".[model,dev]"        # add ,train to fine-tune and ,eval to evaluate
   ```
3. **Fine-tune** (GPU, about 15 minutes on a T4), or copy existing adapters into `./phi3-mini-deadline-extractor-adapters`:
   ```bash
   python -m mailagent finetune --data data/train.jsonl
   ```
4. **Run.** The first run opens a browser to sign in to Google and saves `token.json`:
   ```bash
   python -m mailagent run --once   # process current unread emails once
   python -m mailagent run          # keep polling every 30 seconds (Ctrl+C to stop)
   ```
5. **Evaluate** on a test file (format described in `src/mailagent/evaluate.py`):
   ```bash
   python -m mailagent evaluate --test data/test_emails.jsonl
   ```

Settings (timezone, labels, retry limit, paths) are in `src/mailagent/config.py` and can be overridden with environment variables such as `MAILAGENT_TIMEZONE`.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The tests need no Google account, GPU or model. They cover deadlines with relative dates, drafts with thread history, newsletters, urgent and injection emails, retry and escalation, API errors, idempotency, and Gmail message parsing.

## Project structure

```
src/mailagent/
  agent.py      LangGraph workflow (triage → classify → act → finalize)
  triage.py     rules: newsletters, urgency, prompt injection
  llm.py        local Phi-3 + LoRA; classify / extract / draft helpers
  prompts.py    system prompts (the two task prompts match fine-tuning)
  dates.py      deadline parsing and sanity checks
  gmail.py      Gmail + Calendar (read, label, draft, create event; no send)
  memory.py     SQLite: messages by thread, action log, failure counts
  finetune.py   QLoRA fine-tuning
  evaluate.py   F1, task success, reply similarity
data/train.jsonl   training examples
tests/             offline tests
v1/                original notebook, interaction logs, v1 requirements
docs/              architecture and data science reports (v1)
```

## Limitations and next steps

* 50 training examples is small. More real, hand-labelled emails would help most.
* The v1 evaluation used LLM-generated test emails. A hand-labelled set of real emails would be a fairer test.
* A larger model could act as an orchestrator, with Phi-3 as a cheap specialist.
* Package with Docker and run on a schedule.

## Author

**Sazid Ali Rangrej**, IIT Hyderabad
