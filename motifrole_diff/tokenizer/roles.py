"""The four structural token roles of the mSENT serialization.

These are the roles of Table 1 in the paper. A role is a property of a *token
occurrence*, not of a token id: the same atom-index token is ``INTERIOR`` when it
continues the current motif and ``INTERFACE`` when it crosses a motif boundary.
Roles are therefore emitted by the tokenizer alongside the token ids and stored
with the tokenized dataset (see :mod:`motifrole_diff.tokenizer.msent_tokenizer`).

======== =========================================== =================================
Role     Meaning                                     Consequence of a reconstruction error
======== =========================================== =================================
SPECIAL  control / ``[MASK]`` tokens, padding        invalid boundary or padding
INTERIOR atoms and bonds within one motif            local motif corruption
INTERFACE cross-motif attachment tokens              attachment ambiguity, connectivity error
SYNTAX   grammar tokens: reset, ``[`` / ``]``        malformed or undecodable graph
======== =========================================== =================================

The integer values are fixed by the serialization format and are relied upon by
stored ``roles`` tensors, so they must not be reordered.
"""
from __future__ import annotations

from enum import IntEnum


class MotifRole(IntEnum):
    """Structural role of an mSENT token occurrence (paper Table 1)."""

    SPECIAL = 0
    INTERIOR = 1
    INTERFACE = 2
    SYNTAX = 3


#: Role names in id order; index with an int role id.
ROLE_NAMES: tuple[str, ...] = tuple(r.name.lower() for r in MotifRole)

#: Number of roles, ``|R|`` in the paper.
NUM_ROLES: int = len(MotifRole)

#: Roles carrying molecular content. ``SPECIAL`` is a control role and is held at
#: ``gamma = 1``: it is not part of the molecular content schedule, so the budget
#: in Eq. 7 is allocated across these three roles only.
CONTENT_ROLES: tuple[MotifRole, ...] = (
    MotifRole.INTERIOR,
    MotifRole.INTERFACE,
    MotifRole.SYNTAX,
)


def role_id(key: "MotifRole | str | int") -> int:
    """Resolve a role given as an enum member, a name, or an int id.

    >>> role_id("interface"), role_id(2), role_id(MotifRole.INTERFACE)
    (2, 2, 2)
    """
    if isinstance(key, MotifRole):
        return int(key)
    if isinstance(key, int):
        return int(MotifRole(key))
    return int(MotifRole[str(key).upper()])
