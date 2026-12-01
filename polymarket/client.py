"""Polymarket US access through the official `polymarket-us` SDK (2.4.x).

Only Polymarket US hosts are used: the public gateway (gateway.polymarket.us) for market data
and the authenticated API (api.polymarket.us) for account endpoints. The paper flow needs only
public data, so it never loads credentials.

Credentials (needed only by the authenticated endpoints that live trading uses):
  POLYMARKET_KEY_ID       the API key id
  POLYMARKET_PRIVATE_KEY  the base64 Ed25519 private key, passed to the SDK as `secret_key`
read from the environment or from `.env` at the repo root (gitignored). Values are never
printed, logged or stored: Credentials.__repr__ hides them and redact() scrubs any text.

Orders are placed only by polymarket/live.py, behind its safety gates (see that module).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
KEY_ID_VAR = "POLYMARKET_KEY_ID"
PRIVATE_KEY_VAR = "POLYMARKET_PRIVATE_KEY"
GATEWAY = "https://gateway.polymarket.us"
API = "https://api.polymarket.us"
PAGE = 100


class NotSettled(LookupError):
    """The exchange has no settlement price for the market yet."""


@dataclass(frozen=True)
class Credentials:
    key_id: str | None = field(default=None, repr=False)
    private_key: str | None = field(default=None, repr=False)

    @property
    def complete(self) -> bool:
        return bool(self.key_id and self.private_key)

    def __repr__(self) -> str:
        return f"Credentials(key_id={'set' if self.key_id else 'missing'}, " \
               f"private_key={'set' if self.private_key else 'missing'})"


def _env_file_values(path: Path) -> dict[str, str]:
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        out[k.strip().removeprefix("export ").strip()] = v.strip().strip("'\"")
    return out


def load_credentials(env_file: Path | None = None) -> Credentials:
    """Environment variables first, then `.env`. Never prints anything."""
    file_vals = _env_file_values(env_file or ENV_FILE)
    vals = {}
    for name in (KEY_ID_VAR, PRIVATE_KEY_VAR):
        v = os.environ.get(name)
        vals[name] = (v if v is not None else file_vals.get(name, "")).strip() or None
    return Credentials(vals[KEY_ID_VAR], vals[PRIVATE_KEY_VAR])


def redact(text, creds: Credentials | None = None) -> str:
    text = str(text)
    creds = creds or load_credentials()
    for secret in (creds.key_id, creds.private_key):
        if secret:
            text = text.replace(secret, "***")
    return text


def make_client(authenticated: bool = False, creds: Credentials | None = None, max_retries: int | None = None):
    """A PolymarketUS SDK client pinned to the US hosts. Public-only unless asked otherwise.

    max_retries=0 turns off the SDK's own retries (the recorder paces and backs off itself)."""
    try:
        from polymarket_us import PolymarketUS
    except ImportError as e:   # pragma: no cover - depends on the environment
        raise SystemExit("The polymarket-us SDK is not installed: python3 -m pip install -r requirements.txt") from e
    kw = dict(gateway_base_url=GATEWAY, api_base_url=API)
    if max_retries is not None:
        kw["max_retries"] = max_retries
    if authenticated:
        creds = creds or load_credentials()
        if not creds.complete:
            raise SystemExit(f"Set {KEY_ID_VAR} and {PRIVATE_KEY_VAR} (environment or .env) for authenticated calls.")
        kw.update(key_id=creds.key_id, secret_key=creds.private_key)
    return PolymarketUS(**kw)


# ---------------------------------------------------------------- public reads

class APIUnavailable(RuntimeError):
    """A request failed after the SDK's own retries; the message is short (no HTML pages)."""


def short_error(e: Exception, limit: int = 160) -> str:
    status = getattr(e, "status_code", None)
    msg = " ".join(str(e).split())
    if "<html" in msg.lower() or "<!doctype" in msg.lower():
        msg = "HTML error page (gateway or Cloudflare)"
    msg = msg[:limit] + ("..." if len(msg) > limit else "")
    return f"{type(e).__name__}{f' {status}' if status else ''}: {msg}"


def _call(fn, *a):
    try:
        return fn(*a)
    except Exception as e:
        if type(e).__name__ == "NotFoundError" or getattr(e, "status_code", None) == 404:
            raise
        raise APIUnavailable(short_error(e)) from e


def week_events(client, week: int) -> list[dict]:
    """Open NFL game events tagged `nfl-week-{week}` (markets and sides are embedded)."""
    out, offset = [], 0
    while True:
        resp = _call(client.events.list, {"tagSlug": f"nfl-week-{int(week)}", "active": True, "closed": False,
                                   "limit": PAGE, "offset": offset})
        page = (resp or {}).get("events") or []
        out.extend(page)
        if len(page) < PAGE:
            return out
        offset += PAGE


def book(client, slug: str) -> dict:
    return (_call(client.markets.book, slug) or {}).get("marketData") or {}


def settlement(client, slug: str) -> float:
    """The LONG side's settlement price. Raises NotSettled while the exchange has none (HTTP 404)."""
    try:
        resp = _call(client.markets.settlement, slug)
    except APIUnavailable:
        raise
    except Exception as e:   # 404: no settlement yet
        raise NotSettled(slug) from e
    v = (resp or {}).get("settlement")
    if v is None:
        raise NotSettled(slug)
    return float(v)


# ---------------------------------------------------------------- authenticated (live trading)
# Used only by polymarket/live.py, after its safety gates. The client must be made with
# make_client(authenticated=True, max_retries=0): the SDK never retries POSTs, and with 0 it does
# not retry reads either, so every request the ledger sees happened exactly once.

def balances(client) -> dict:
    """The account's USD balance record (first entry of /v1/account/balances)."""
    bals = (_call(client.account.balances) or {}).get("balances") or []
    return bals[0] if bals else {}


def open_orders(client, slugs: list[str] | None = None) -> list[dict]:
    return (_call(client.orders.list, {"slugs": slugs} if slugs else None) or {}).get("orders") or []


def positions(client, slug: str | None = None) -> dict[str, dict]:
    return (_call(client.portfolio.positions, {"market": slug} if slug else None) or {}).get("positions") or {}


def preview_order(client, request: dict) -> dict:
    return (_call(client.orders.preview, {"request": request}) or {}).get("order") or {}


def create_order(client, request: dict) -> dict:
    """POST /v1/orders exactly once. Never retried here or by the SDK; on any failure the outcome
    is unknown and live.py reconciles against open orders and positions before anything else."""
    return _call(client.orders.create, request) or {}


def get_order(client, order_id: str) -> dict:
    return (_call(client.orders.retrieve, order_id) or {}).get("order") or {}


def cancel_order(client, order_id: str, slug: str) -> None:
    _call(client.orders.cancel, order_id, {"marketSlug": slug})
