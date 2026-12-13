"""Gmail and Google Calendar access. Only these operations exist:
read mail, add labels, mark read, create DRAFTS, create calendar events.

There is deliberately no send or forward function: even if the model were fooled
by an email, the agent has no way to send anything. A human reviews every draft.
"""
import base64
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from email.utils import parseaddr, parsedate_to_datetime

SCOPES = [
    "https://www.googleapis.com/auth/gmail.modify",
    "https://www.googleapis.com/auth/calendar.events",
]


@dataclass
class Email:
    id: str
    thread_id: str
    sender: str
    subject: str
    body: str
    received_at: datetime
    message_id_header: str = ""
    headers: dict = field(default_factory=dict)
    label_ids: list = field(default_factory=list)

    @property
    def text(self) -> str:
        return f"Subject: {self.subject}\n\n{self.body}"


def _decode(data: str) -> str:
    return base64.urlsafe_b64decode(data.encode("ascii")).decode("utf-8", errors="replace")


def _find_part(payload: dict, mime: str) -> str:
    if payload.get("mimeType") == mime and payload.get("body", {}).get("data"):
        return _decode(payload["body"]["data"])
    for part in payload.get("parts", []) or []:
        found = _find_part(part, mime)  # handles nested multipart messages
        if found:
            return found
    return ""


def parse_message(msg: dict, body_limit: int = 3000) -> Email:
    payload = msg.get("payload", {})
    headers = {h["name"]: h["value"] for h in payload.get("headers", [])}
    get = lambda name: next((v for k, v in headers.items() if k.lower() == name.lower()), "")

    body = _find_part(payload, "text/plain")
    if not body:
        html = _find_part(payload, "text/html")
        if html:
            import html2text
            body = html2text.html2text(html)

    try:
        received = parsedate_to_datetime(get("Date")).astimezone().replace(tzinfo=None)
    except (TypeError, ValueError):
        received = datetime.fromtimestamp(int(msg.get("internalDate", "0")) / 1000)

    return Email(
        id=msg["id"],
        thread_id=msg.get("threadId", msg["id"]),
        sender=parseaddr(get("From"))[1] or get("From"),
        subject=get("Subject") or "(no subject)",
        body=re.sub(r"\n{3,}", "\n\n", body.strip())[:body_limit],
        received_at=received,
        message_id_header=get("Message-ID"),
        headers=headers,
        label_ids=msg.get("labelIds", []),
    )


class GoogleServices:
    """Real Gmail + Calendar, via OAuth. Tests use fakes with the same methods."""

    def __init__(self, settings):
        import os

        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow
        from googleapiclient.discovery import build

        self.settings = settings
        creds = None
        if os.path.exists(settings.token_file):
            creds = Credentials.from_authorized_user_file(settings.token_file, SCOPES)
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                flow = InstalledAppFlow.from_client_secrets_file(settings.credentials_file, SCOPES)
                creds = flow.run_local_server(port=0)
            with open(settings.token_file, "w") as f:
                f.write(creds.to_json())
        self.gmail = build("gmail", "v1", credentials=creds)
        self.calendar = build("calendar", "v3", credentials=creds)
        self._label_cache: dict[str, str] = {}

    # ---- reading ----
    def list_unread(self, query: str) -> list[str]:
        ids, token = [], None
        while True:
            resp = self.gmail.users().messages().list(userId="me", q=query, pageToken=token).execute()
            ids += [m["id"] for m in resp.get("messages", [])]
            token = resp.get("nextPageToken")
            if not token:
                return ids

    def get_email(self, msg_id: str) -> Email:
        msg = self.gmail.users().messages().get(userId="me", id=msg_id, format="full").execute()
        return parse_message(msg, self.settings.body_char_limit)

    def get_thread(self, thread_id: str) -> list[Email]:
        thread = self.gmail.users().threads().get(userId="me", id=thread_id, format="full").execute()
        return [parse_message(m, self.settings.body_char_limit) for m in thread.get("messages", [])]

    # ---- labels ----
    def _label_id(self, name: str) -> str:
        if name not in self._label_cache:
            labels = self.gmail.users().labels().list(userId="me").execute().get("labels", [])
            self._label_cache.update({l["name"]: l["id"] for l in labels})
        if name not in self._label_cache:
            created = self.gmail.users().labels().create(userId="me", body={"name": name}).execute()
            self._label_cache[name] = created["id"]
        return self._label_cache[name]

    def add_labels(self, msg_id: str, names: list[str], mark_read: bool = False) -> None:
        body = {"addLabelIds": [self._label_id(n) for n in names]}
        if mark_read:
            body["removeLabelIds"] = ["UNREAD"]
        self.gmail.users().messages().modify(userId="me", id=msg_id, body=body).execute()

    # ---- drafts (never send) ----
    def create_draft_reply(self, email: Email, reply_body: str) -> str:
        msg = MIMEText(reply_body)
        msg["to"] = email.sender  # replies only ever go to the original sender
        msg["subject"] = email.subject if email.subject.lower().startswith("re:") else f"Re: {email.subject}"
        if email.message_id_header:
            msg["In-Reply-To"] = email.message_id_header
            msg["References"] = email.message_id_header
        raw = base64.urlsafe_b64encode(msg.as_bytes()).decode()
        draft = self.gmail.users().drafts().create(
            userId="me", body={"message": {"raw": raw, "threadId": email.thread_id}}
        ).execute()
        return draft["id"]

    # ---- calendar ----
    def create_event(self, title: str, start: datetime) -> str:
        tz = self.settings.timezone
        event = {
            "summary": title,
            "start": {"dateTime": start.isoformat(), "timeZone": tz},
            "end": {"dateTime": (start + timedelta(hours=1)).isoformat(), "timeZone": tz},
        }
        created = self.calendar.events().insert(calendarId="primary", body=event).execute()
        return created.get("htmlLink", created.get("id", ""))
