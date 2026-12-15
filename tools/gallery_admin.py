"""Admin CLI for the Evidence Brief Cloudflare R2 gallery Worker.

Reads configuration from environment variables (never prints secrets):
  ARTICLEGEN_GALLERY_URL    Worker base URL (defaults to articlegen.gallery.DEFAULT_GALLERY_URL)
  GALLERY_ADMIN_TOKEN       Bearer token for /api/admin/* endpoints

Examples:
  python tools/gallery_admin.py list
  python tools/gallery_admin.py inspect <id>
  python tools/gallery_admin.py promote <id>
  python tools/gallery_admin.py unpromote <id> [--delete]
  python tools/gallery_admin.py seed --html drafts/example.html --title "Question"
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from articlegen import gallery


def _base_url(cli_url: str | None) -> str:
    url = (
        (cli_url or os.environ.get("ARTICLEGEN_GALLERY_URL") or gallery.DEFAULT_GALLERY_URL)
        .strip()
        .rstrip("/")
    )
    if not url:
        sys.exit("Error: set ARTICLEGEN_GALLERY_URL or pass --url.")
    return url


def _admin_token() -> str:
    token = os.environ.get("GALLERY_ADMIN_TOKEN", "").strip()
    if not token:
        sys.exit("Error: GALLERY_ADMIN_TOKEN environment variable is required for admin commands.")
    return token


def _extract_h1(html: str) -> str:
    match = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.IGNORECASE | re.DOTALL)
    if not match:
        return ""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", match.group(1))).strip()


def _request(
    method: str,
    url: str,
    *,
    token: str | None = None,
    payload: dict | None = None,
) -> dict:
    headers = {"Accept": "application/json", "User-Agent": "articlegen-gallery-admin"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    resp = requests.request(method, url, headers=headers, json=payload, timeout=30)
    try:
        body = resp.json() if resp.content else {}
    except ValueError:
        body = {"raw": resp.text[:300]}
    if resp.status_code >= 400:
        msg = body.get("error") if isinstance(body, dict) else str(body)
        sys.exit(f"Error ({resp.status_code}): {msg}")
    return body


def cmd_list(args: argparse.Namespace) -> None:
    base = _base_url(args.url)
    data = _request("GET", f"{base}/index.json")
    items = data.get("items") or []
    print(f"Curated briefings ({len(items)}):")
    for idx, item in enumerate(items, 1):
        print(f"  {idx:2d}. {item.get('id')}  {item.get('date', '')[:10]}  {item.get('title', '')}")


def cmd_inspect(args: argparse.Namespace) -> None:
    base = _base_url(args.url)
    data = _request("GET", f"{base}/api/admin/briefings/{args.id}", token=_admin_token())
    print(json.dumps(data, indent=2))


def cmd_promote(args: argparse.Namespace) -> None:
    base = _base_url(args.url)
    payload: dict = {"id": args.id}
    if args.title:
        payload["title"] = args.title
    if args.date:
        payload["date"] = args.date
    data = _request("POST", f"{base}/api/admin/promote", token=_admin_token(), payload=payload)
    item = data.get("item") or {}
    print(f"Promoted {item.get('id')} -> {item.get('html_url')} (curated count: {data.get('count')})")


def cmd_unpromote(args: argparse.Namespace) -> None:
    base = _base_url(args.url)
    payload = {"id": args.id, "delete_object": bool(args.delete)}
    data = _request("POST", f"{base}/api/admin/unpromote", token=_admin_token(), payload=payload)
    action = "removed & deleted" if data.get("deleted_object") else "unpromoted (kept unlisted)"
    print(f"{args.id}: {action} (curated count: {data.get('count')})")


def cmd_seed(args: argparse.Namespace) -> None:
    base = _base_url(args.url)
    with open(args.html, encoding="utf-8") as fh:
        html = fh.read()
    title = (args.title or _extract_h1(html) or "Untitled briefing").strip()
    payload: dict = {
        "title": title,
        "html": html,
        "curated": not args.unlisted,
    }
    if args.id:
        payload["id"] = args.id
    if args.date:
        payload["date"] = args.date
    data = _request("POST", f"{base}/api/admin/seed", token=_admin_token(), payload=payload)
    item = data.get("item") or {}
    print(
        f"Seeded {item.get('id')} ({'curated' if data.get('curated') else 'unlisted'}) -> {item.get('html_url')}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Manage the Evidence Brief R2 gallery.")
    parser.add_argument("--url", help="Override Worker base URL (default: ARTICLEGEN_GALLERY_URL).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List curated briefings in /index.json.")
    p_list.set_defaults(func=cmd_list)

    p_inspect = sub.add_parser("inspect", help="Inspect one R2 briefing object's metadata.")
    p_inspect.add_argument("id", help="Briefing id.")
    p_inspect.set_defaults(func=cmd_inspect)

    p_promote = sub.add_parser("promote", help="Promote an existing R2 briefing into /index.json.")
    p_promote.add_argument("id", help="Briefing id.")
    p_promote.add_argument("--title", help="Optional override title.")
    p_promote.add_argument("--date", help="Optional ISO-8601 UTC date override.")
    p_promote.set_defaults(func=cmd_promote)

    p_unpromote = sub.add_parser("unpromote", help="Remove a briefing from /index.json.")
    p_unpromote.add_argument("id", help="Briefing id.")
    p_unpromote.add_argument("--delete", action="store_true", help="Also delete the HTML object from R2.")
    p_unpromote.set_defaults(func=cmd_unpromote)

    p_seed = sub.add_parser("seed", help="Upload a local HTML briefing file into R2.")
    p_seed.add_argument("--html", required=True, help="Path to rendered briefing HTML.")
    p_seed.add_argument("--title", help="Briefing title (defaults to <h1> text).")
    p_seed.add_argument("--id", help="Optional explicit briefing id.")
    p_seed.add_argument("--date", help="Optional ISO-8601 UTC date.")
    p_seed.add_argument("--unlisted", action="store_true", help="Store unlisted instead of curating.")
    p_seed.set_defaults(func=cmd_seed)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
