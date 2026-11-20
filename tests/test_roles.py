"""Tests for the role taxonomy.

The integer role ids are a storage format: every tokenized corpus on disk encodes
roles with them. Reordering the enum would silently reinterpret old data, so the
values are pinned here.
"""
from __future__ import annotations

import pytest

from motifrole_diff.tokenizer.roles import (
    CONTENT_ROLES,
    NUM_ROLES,
    ROLE_NAMES,
    MotifRole,
    role_id,
)


def test_role_ids_are_pinned():
    """Stored `roles` tensors depend on these exact values."""
    assert int(MotifRole.SPECIAL) == 0
    assert int(MotifRole.INTERIOR) == 1
    assert int(MotifRole.INTERFACE) == 2
    assert int(MotifRole.SYNTAX) == 3
    assert NUM_ROLES == 4


def test_role_names_are_in_id_order():
    assert ROLE_NAMES == ("special", "interior", "interface", "syntax")
    for index, name in enumerate(ROLE_NAMES):
        assert role_id(name) == index


def test_special_is_excluded_from_the_content_roles():
    """The control role carries no molecular content and is not allocated."""
    assert MotifRole.SPECIAL not in CONTENT_ROLES
    assert set(CONTENT_ROLES) == {
        MotifRole.INTERIOR,
        MotifRole.INTERFACE,
        MotifRole.SYNTAX,
    }


@pytest.mark.parametrize("key", ["interface", "INTERFACE", 2, MotifRole.INTERFACE])
def test_role_id_accepts_every_spelling(key):
    assert role_id(key) == 2


def test_unknown_role_name_is_rejected():
    with pytest.raises(KeyError):
        role_id("backbone")
