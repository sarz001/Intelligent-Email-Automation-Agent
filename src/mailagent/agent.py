"""The agent: a LangGraph workflow that handles ONE email per run.

    triage ──promotional──▶ skip ──────────────────────────────┐
      │    ──injection────▶ escalate ──────────────────────────┤
      ▼                                                         ▼
    classify ──deadline──▶ calendar ─────────────────────▶ finalize
             ──question──▶ draft ────────────────────────▶ (labels, retry/escalate)
             ──other─────▶ ignore ───────────────────────▶

Running the graph once per email (instead of looping inside the graph) keeps each
run short and well under LangGraph's step limit, and makes failures independent.
"""
import logging
from typing import Literal

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from . import llm as model_ops
from . import triage
from .dates import parse_deadline
from .gmail import Email

log = logging.getLogger("mailagent")


class EmailState(TypedDict, total=False):
    email: Email
    promotional: bool
    injection: bool
    urgent: bool
    classification: str
    ok: bool
    labels: list[str]
    mark_read: bool
    detail: str


class Agent:
    def __init__(self, services, llm, memory, settings):
        self.g = services
        self.llm = llm
        self.memory = memory
        self.s = settings
        self.graph = self._build()

    # ------------------------------------------------------------------ nodes
    def triage(self, state: EmailState) -> dict:
        e = state["email"]
        self.memory.remember(e)
        return {
            "promotional": triage.is_promotional(e),
            "injection": triage.looks_like_injection(e),
            "urgent": triage.is_urgent(e),
            "labels": [],
            "mark_read": False,
        }

    def after_triage(self, state: EmailState) -> Literal["skip", "escalate", "classify"]:
        if state["promotional"]:
            return "skip"
        if state["injection"]:
            return "escalate"
        return "classify"

    def skip(self, state: EmailState) -> dict:
        return {"ok": True, "detail": "promotional/bulk mail, no action"}

    def escalate(self, state: EmailState) -> dict:
        return {"ok": True, "labels": [self.s.label_attention],
                "detail": "possible prompt injection, left for a human"}

    def classify(self, state: EmailState) -> dict:
        return {"classification": model_ops.classify(self.llm, state["email"].text)}

    def route(self, state: EmailState) -> Literal["calendar", "draft", "ignore"]:
        return {"deadline": "calendar", "question": "draft"}.get(state["classification"], "ignore")

    def calendar(self, state: EmailState) -> dict:
        e = state["email"]
        received = e.received_at.strftime("%Y-%m-%d %H:%M (%A)")
        data = model_ops.extract(self.llm, e.text, received)
        if not data:
            return {"ok": False, "detail": "model output was not valid JSON"}
        when = parse_deadline(data["deadline"], e.received_at)
        if when is None:
            return {"ok": False, "detail": f"unusable deadline: {data['deadline']!r}"}
        link = self.g.create_event(str(data["task"])[:200], when)
        # Label only AFTER the event exists, so a crash never loses a deadline.
        return {"ok": True, "labels": [self.s.label_calendar], "mark_read": True,
                "detail": f"event '{data['task']}' at {when.isoformat()} {link}"}

    def draft(self, state: EmailState) -> dict:
        e = state["email"]
        history = self._thread_history(e)
        reply = model_ops.draft_reply(self.llm, e.text, history)
        if not reply.strip():
            return {"ok": False, "detail": "empty reply"}
        draft_id = self.g.create_draft_reply(e, reply)
        return {"ok": True, "labels": [self.s.label_draft],
                "detail": f"draft {draft_id} with {len(history)} earlier messages as context"}

    def ignore(self, state: EmailState) -> dict:
        return {"ok": True, "detail": "classified as other"}

    def finalize(self, state: EmailState) -> dict:
        e = state["email"]
        action = state.get("classification") or ("skip" if state.get("promotional") else "escalate")
        labels = list(state.get("labels", []))

        if state.get("ok"):
            if state.get("urgent") and self.s.label_attention not in labels:
                labels.append(self.s.label_attention)  # one email can get several labels
            labels.append(self.s.label_processed)
            self.g.add_labels(e.id, labels, mark_read=state.get("mark_read", False))
            self.memory.log_action(e.id, action, True, state.get("detail", ""))
            log.info("%s | %s | %s", e.subject[:50], action, state.get("detail", ""))
            return {"labels": labels}

        failures = self.memory.record_failure(e.id)
        self.memory.log_action(e.id, action, False, state.get("detail", ""))
        if failures >= self.s.max_attempts:
            # Stop retrying the same failure forever: hand it to a human.
            labels = [self.s.label_attention, self.s.label_processed]
            self.g.add_labels(e.id, labels)
            self.memory.log_action(e.id, "escalate", True, f"failed {failures} times")
            log.warning("%s | escalated after %d failures", e.subject[:50], failures)
            return {"labels": labels}
        log.warning("%s | failed (%d/%d), will retry: %s", e.subject[:50], failures,
                    self.s.max_attempts, state.get("detail", ""))
        return {"labels": []}  # untouched: picked up again next run

    # ----------------------------------------------------------------- helpers
    def _thread_history(self, e: Email) -> list[str]:
        """Earlier messages in the same Gmail thread, newest last, trimmed to fit the context."""
        try:
            msgs = [m for m in self.g.get_thread(e.thread_id) if m.id != e.id]
        except Exception:  # fall back to what the agent has already seen
            msgs = [Email(r["message_id"], r["thread_id"], r["sender"], r["subject"], r["body"], e.received_at)
                    for r in self.memory.thread_messages(e.thread_id, exclude_id=e.id)]
        msgs = msgs[-self.s.history_messages:]
        out, budget = [], self.s.history_char_budget
        for m in reversed(msgs):  # keep the most recent messages if we run out of room
            chunk = f"From: {m.sender}\n{m.body}"[: budget]
            if not chunk:
                break
            out.insert(0, chunk)
            budget -= len(chunk)
        return out

    # ------------------------------------------------------------------- graph
    def _build(self):
        g = StateGraph(EmailState)
        for name in ("triage", "skip", "escalate", "classify", "calendar", "draft", "ignore", "finalize"):
            g.add_node(name, getattr(self, name))
        g.add_edge(START, "triage")
        g.add_conditional_edges("triage", self.after_triage, {"skip": "skip", "escalate": "escalate", "classify": "classify"})
        g.add_conditional_edges("classify", self.route, {"calendar": "calendar", "draft": "draft", "ignore": "ignore"})
        for name in ("skip", "escalate", "calendar", "draft", "ignore"):
            g.add_edge(name, "finalize")
        g.add_edge("finalize", END)
        return g.compile()

    # --------------------------------------------------------------------- run
    def process(self, email: Email) -> dict:
        try:
            return self.graph.invoke({"email": email})
        except Exception as exc:  # an API error on one email must not stop the others
            failures = self.memory.record_failure(email.id)
            self.memory.log_action(email.id, "error", False, repr(exc))
            log.exception("error processing %s", email.id)
            if failures >= self.s.max_attempts:
                try:
                    self.g.add_labels(email.id, [self.s.label_attention, self.s.label_processed])
                    self.memory.log_action(email.id, "escalate", True, f"failed {failures} times")
                except Exception:
                    log.exception("could not escalate %s", email.id)
            return {"ok": False, "detail": repr(exc)}

    def run_once(self) -> int:
        ids = self.g.list_unread(self.s.fetch_query)
        log.info("%d new emails", len(ids))
        for msg_id in ids:
            self.process(self.g.get_email(msg_id))
        return len(ids)
