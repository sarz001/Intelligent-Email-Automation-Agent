import base64

from mailagent.gmail import parse_message
from mailagent.triage import is_promotional


def b64(s):
    return base64.urlsafe_b64encode(s.encode()).decode()


def test_nested_multipart_plain_text():
    msg = {
        "id": "m1", "threadId": "t9", "labelIds": ["INBOX", "UNREAD"],
        "payload": {
            "mimeType": "multipart/mixed",
            "headers": [{"name": "From", "value": "Yeti <yeti@example.com>"},
                        {"name": "Subject", "value": "Exam tomorrow"},
                        {"name": "Date", "value": "Mon, 24 Nov 2025 10:00:00 +0530"},
                        {"name": "Message-ID", "value": "<abc@mail>"}],
            "parts": [{"mimeType": "multipart/alternative", "parts": [
                {"mimeType": "text/plain", "body": {"data": b64("Exam is tomorrow at 4pm.")}},
                {"mimeType": "text/html", "body": {"data": b64("<p>Exam</p>")}}]}],
        },
    }
    e = parse_message(msg)
    assert (e.sender, e.thread_id, e.subject) == ("yeti@example.com", "t9", "Exam tomorrow")
    assert e.body == "Exam is tomorrow at 4pm." and e.received_at.year == 2025
    assert not is_promotional(e)


def test_html_only_body_is_converted():
    msg = {"id": "m2", "internalDate": "1764000000000",
           "payload": {"mimeType": "text/html", "headers": [{"name": "From", "value": "a@b.com"}],
                       "body": {"data": b64("<h1>Hello</h1><p>Are you free?</p>")}}}
    e = parse_message(msg)
    assert "Hello" in e.body and "Are you free?" in e.body and e.subject == "(no subject)"
