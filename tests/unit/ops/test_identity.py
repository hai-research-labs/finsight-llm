"""Visitor ids: signed by the server, stable, and useless when altered."""

from __future__ import annotations

from pathlib import Path

import pytest

from finsight.ops.identity import Identity, load_secret

SECRET = b"s" * 32


def test_cookie_round_trip() -> None:
    ids = Identity(SECRET)
    tenant = ids.new()
    assert ids.from_cookie(ids.to_cookie(tenant)) == tenant
    assert ids.new() != tenant


def test_altered_or_foreign_cookies_are_ignored() -> None:
    ids = Identity(SECRET)
    mine, other = ids.new(), ids.new()
    mac = ids.to_cookie(mine).split(".")[1]
    for value in (
        None,
        "",
        mine.tenant_id,  # no signature
        f"{other.tenant_id}.{mac}",  # another id under my signature
        f"{mine.tenant_id}.{'0' * 64}",
        f"{mine.tenant_id}.\u00e9",
        ids.for_address("203.0.113.7").tenant_id + "." + mac,
        Identity(b"t" * 32).to_cookie(mine),  # signed with another secret
    ):
        assert ids.from_cookie(value) is None


def test_address_id_is_stable_and_depends_on_the_secret() -> None:
    ids = Identity(SECRET)
    a = ids.for_address("203.0.113.7")
    assert a == ids.for_address("203.0.113.7") != ids.for_address("203.0.113.8")
    assert a != Identity(b"t" * 32).for_address("203.0.113.7")


def test_secret_is_created_once_and_kept(tmp_path: Path) -> None:
    path = tmp_path / "state" / "identity.key"
    first = load_secret(path)
    assert len(first) == 32 and load_secret(path) == first
    assert load_secret(None) != load_secret(None)


def test_short_secret_is_refused() -> None:
    with pytest.raises(ValueError):
        Identity(b"short")
