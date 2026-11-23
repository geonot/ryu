"""Reaching a ryu instance on another machine, without opening a port.

The control channel is a Unix socket with a ``SO_PEERCRED`` same-uid check
(:mod:`ryu_ai.ipc`).  That check is the only access control there is, and it is
sound — but only because the credentials come from the kernel about the process
on the other end of the socket.

**Splicing TCP onto that socket destroys the check without failing it.**  With
``socat TCP-LISTEN:9000 UNIX-CONNECT:<socket>`` the bytes arrive at the unix
socket from *socat*, which runs as you.  ``_peer_is_owner`` sees your uid,
returns True, and the log says "same user" — while the real authority is
"anyone who can reach port 9000".  Measured: a direct connection reports the
client's own pid, a bridged one reports socat's::

    peer pid=146966  argv0=python3   (direct)
    peer pid=146973  argv0=socat     (via TCP bridge)

So this module offers the forward that keeps the check meaningful.  SSH
streamlocal forwarding connects to the socket on the *owner's* machine as the
owner's user, so the kernel-verified peer really is the owner's ``sshd`` acting
for an authenticated key holder.  Authorisation is the SSH key; encryption is
SSH's; no listener is bound to a network interface; and nothing about the IPC
protocol changes.

Why not just bind ryu to TCP and be done
----------------------------------------
Because ``send`` executes work and ``transcript`` returns tool output — command
output, file contents, whatever the last turn printed.  An unauthenticated port
that grants both is a remote code execution surface, and a same-uid check that
passes vacuously is worse than no check, because it looks like one.

The honest limit
----------------
From inside the process a *forwarded* connection is indistinguishable from a
local one owned by a different uid-1000 process — both arrive as "some other
process of mine connected".  :func:`provenance` narrows it to a guess by
identifying the peer process, and reports what it found instead of pretending
to a verdict.  It is for making forwarding visible in receipts and logs; it is
not an authorisation mechanism.  Never treat it as one.
"""

from __future__ import annotations

import stat
from pathlib import Path

from .ipc import describe_peer, provenance
from .projects import instance_key, socket_path_for

__all__ = [
    "remote_socket_name",
    "forward_command",
    "forward_hint",
    "provenance",
    "describe_peer",
    "is_forwarded_socket",
]

def remote_socket_name(project: str | Path) -> str:
    """Filename to park a forwarded socket under, locally.

    Same hash as the real socket so the two are recognisable as the same
    project, with a ``remote-`` prefix so a forwarded socket is never mistaken
    for the local instance's own channel (writing to the wrong one would be a
    silent misdirect).
    """
    return f"remote-{instance_key(project)}.sock"


def forward_command(project: str | Path, *, peer_host: str, peer_user: str = "") -> str:
    """The ``ssh`` line a *guest* runs to reach this project's instance.

    Run it on the guest machine.  The result places a socket at
    ``~/.ryu/instances/remote-<key>.sock`` there, so the guest's own ryu can
    address it by path::

        /projects dispatch ~/.ryu/instances/remote-<key>.sock hello

    ``-o StreamLocalBindUnlink=yes`` is not optional: sshd defaults to *not*
    unlinking an existing streamlocal socket, and the tunnel fails on the second
    connect with "Address already in use" after the first one exits.

    ``-N`` matters too — without it the command also opens a shell, which
    invites people to close the terminal and kill their own tunnel.
    """
    local = Path("~/.ryu/instances") / remote_socket_name(project)
    target = str(socket_path_for(project))
    host = f"{peer_user}@{peer_host}" if peer_user else peer_host
    return (
        f"ssh -N -o StreamLocalBindUnlink=yes -o ExitOnForwardFailure=yes "
        f"-L {local}:{target} {host}"
    )


def forward_hint(project: str | Path, *, peer_host: str, peer_user: str = "") -> str:
    """Human-facing block: the command plus what to do with it."""
    local = Path("~/.ryu/instances") / remote_socket_name(project)
    cmd = forward_command(project, peer_host=peer_host, peer_user=peer_user)
    return (
        f"Forward {Path(project).name} to {peer_host}:\n\n"
        f"  {cmd}\n\n"
        f"Then, from the remote ryu:\n\n"
        f"  /projects dispatch {local} <prompt>\n"
        f"  /projects transcript {local} 40\n\n"
        "SSH authenticates the connection, so the owner's same-uid check stays\n"
        "meaningful. Do not put socat in front of the socket instead: it forwards\n"
        "the bytes as itself, so the check passes vacuously and the socket becomes\n"
        "an unauthenticated remote-execution channel."
    )


def is_forwarded_socket(path: str | Path) -> bool:
    """True if *path* is a socket in the local registry dir with the remote- prefix."""
    try:
        p = Path(path)
        return (
            p.is_absolute()
            and p.name.startswith("remote-")
            and stat.S_ISSOCK(p.stat().st_mode)
        )
    except OSError:
        return False
