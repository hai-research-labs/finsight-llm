"""Who a request belongs to, before there are accounts.

Everything the server stores for a visitor carries a tenant id (the
organization) and a user id (the person). There is no login yet, so each
browser is its own tenant with one user, both the same anonymous id. When
accounts arrive, `identify` will read the ids from the login token instead, and
nothing that uses a `Tenant` changes.

The id is made by the server and signed, in a cookie page scripts cannot read.
Without the signature, anyone could send another visitor's id and read their
data. MCP clients keep no cookies, so theirs is derived from the network
address with the same secret: the address itself is never stored, but clients
behind one address share an id until they can sign in.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

COOKIE = "finsight_id"
COOKIE_MAX_AGE_S = 365 * 24 * 3600
_ID = re.compile(r"[0-9a-f]{32}")


@dataclass(frozen=True)
class Tenant:
    tenant_id: str
    user_id: str


# The tenant of the request being answered; asyncio copies it into the worker
# thread, where the trace reads it (finsight.ops.tracing).
current: ContextVar[Tenant | None] = ContextVar("finsight_tenant", default=None)


class Identity:
    def __init__(self, secret: bytes) -> None:
        if len(secret) < 32:
            raise ValueError("the identity secret needs at least 32 bytes")
        self._secret = secret

    def _mac(self, purpose: str, value: str) -> str:
        return hmac.new(self._secret, f"{purpose}:{value}".encode(), hashlib.sha256).hexdigest()

    def new(self) -> Tenant:
        anonymous = secrets.token_hex(16)
        return Tenant(anonymous, anonymous)

    def to_cookie(self, tenant: Tenant) -> str:
        return f"{tenant.tenant_id}.{self._mac('cookie', tenant.tenant_id)}"

    def from_cookie(self, value: str | None) -> Tenant | None:
        """The tenant of a cookie this server signed; None for any other value."""
        anonymous, _, mac = (value or "").partition(".")
        if not _ID.fullmatch(anonymous):
            return None
        if not hmac.compare_digest(mac.encode(), self._mac("cookie", anonymous).encode()):
            return None
        return Tenant(anonymous, anonymous)

    def for_address(self, address: str) -> Tenant:
        """Tenant of an MCP client, which has no cookie."""
        derived = "mcp-" + self._mac("address", address)[:28]
        return Tenant(derived, derived)


def load_secret(path: Path | None) -> bytes:
    """The signing secret, created on first use and kept beside the database, so
    ids stay valid across releases. Without a path it lasts until the restart."""
    if path is None:
        return secrets.token_bytes(32)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # O_EXCL: never overwrite a secret another process has just written.
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError:
        return bytes.fromhex(path.read_text("ascii").strip())
    with os.fdopen(fd, "w", encoding="ascii") as f:
        secret = secrets.token_bytes(32)
        f.write(secret.hex())
    log.info("created a new identity secret at %s", path)
    return secret
