"""Command line.

  python -m mailagent run            # poll Gmail every 30 s (Ctrl+C to stop)
  python -m mailagent run --once     # process the current unread emails once
  python -m mailagent finetune       # train the LoRA adapters (GPU)
  python -m mailagent evaluate --test data/test_emails.jsonl
"""
import argparse
import json
import logging
import sys
import time

from .config import Settings


def main(argv=None):
    p = argparse.ArgumentParser(prog="mailagent")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--once", action="store_true")
    f = sub.add_parser("finetune")
    f.add_argument("--data", default="data/train.jsonl")
    e = sub.add_parser("evaluate")
    e.add_argument("--test", required=True)
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = Settings()

    if args.cmd == "finetune":
        from .finetune import run
        run(s, args.data)
        return 0

    from .llm import Phi3Local
    llm = Phi3Local(s)

    if args.cmd == "evaluate":
        from .evaluate import evaluate
        print(json.dumps(evaluate(llm, args.test), indent=2))
        return 0

    from .agent import Agent
    from .gmail import GoogleServices
    from .memory import Memory

    agent = Agent(GoogleServices(s), llm, Memory(s.db_path), s)
    while True:
        try:
            agent.run_once()
        except KeyboardInterrupt:
            return 0
        except Exception:
            logging.exception("run failed; retrying after a pause")
            time.sleep(300)
            continue
        if args.once:
            return 0
        try:
            time.sleep(s.poll_seconds)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    sys.exit(main())
