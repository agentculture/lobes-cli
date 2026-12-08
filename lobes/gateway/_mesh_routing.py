"""Membership-driven routing snapshot for the mesh.

Builds an immutable view of verified member roles from a :class:`~lobes.gateway._mesh_roster.Roster`
and probe-based capability data, then exposes the snapshot for gateway routing
decisions.  The snapshot is copy-on-write: each request reads one frozen copy;
a roster change mid-request never affects it and no lock is held across a dial.

Public API
----------
* :class:`MemberInfo` — one verified or unverified member
* :class:`RoutingSnapshot` — immutable per-request view of the mesh roster
* :func:`build_snapshot` — build a :class:`RoutingSnapshot` from Roster + optional
  probe data (capacities from /capabilities)
* :func:`lane_placement` — placement for a specialist lane, restricted to the
  lane's own checkpoint
"""

from __future__ import annotations

import threading
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lobes.gateway._mesh_roster import Roster
    from lobes.gateway._mesh_wire import Announcement, Fingerprint
    from lobes.gateway._replicas import Fingerprint as ReplicaFingerprint
    from lobes.gateway._replicas import ReplicaState


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MemberInfo:
    """One mesh member as known to the routing layer.

    Parameters
    ----------
    name:
        Operator-declared name (unique within the roster).
    origin:
        Gateway origin URL that peers dial.
    announced_roles:
        Role names the member advertised in its :class:`Announcement` (may be
        empty when the member has no announcement yet).
    verified_roles:
        Role names verified by the ``/capabilities`` probe.  These are the ONLY
        roles that should be used for forwarding; a member that is not verified
        for a role must never receive forwarded traffic for it.
    ready_roles:
        Role names whose probed ``/capabilities`` entry reported ``ready:
        true``.  Readiness is NOT verification — a lane can be ready while
        serving a fingerprint that disagrees with what the member announced —
        so this is a separate, purely informational tuple used to advertise an
        honest ``ready`` on a proxied ``/capabilities`` entry.  Empty when the
        member has never been probed or the probe reported no ready lane.
    capacity:
        Resolved capacity from the roster.
    probed:
        ``True`` once the FIRST ``/capabilities`` probe result for this member
        has landed (whether it verified anything or not); ``False`` while the
        member is still inside the boot window.  This is the sentinel that
        separates "probed and verified nothing" (a hard negative) from "not
        yet probed" (a not-yet), which ``verified_roles == ()`` alone
        conflated.
    unverified_reason:
        Short, operator-facing reason the last verification probe of this
        member failed or found nothing verified (item C, t9) — e.g. an HTTP
        status or an exception class name from the ``/capabilities`` dial.
        ``None`` when the member has never been probed, or its last probe
        succeeded. Never derived from the member's own credential or
        response body verbatim (mirrors the ``RejectionLog`` reason
        convention) — just a short, stable category for triage.  A
        never-probed member carries ``None`` HERE, at the model level: the
        ``"not_yet_probed"`` string belongs to the ``GET /mesh/roster``
        presentation, which reads ``probed`` to decide it.
    role_context:
        ``(role, context)`` pairs the member's own ``/capabilities`` probe
        advertised — the SERVING window of the lane that will actually answer
        a forwarded request.  Sorted by role name, so the tuple never depends
        on payload iteration order, and a tuple (not a mapping) so the member
        stays frozen and hashable.  Empty when the member has never been
        probed, or when its probe carried no integer context for any role;
        :meth:`context_for` is the reader.  Qodo thread 2: without this the
        proxied ``/capabilities`` entry kept this box's own local or
        env-derived context for a role it does not host.
    role_model:
        ``(role, model)`` pairs from the same probe — the model id the
        SERVING lane advertised, sorted by role name like ``role_context``.
        :meth:`model_for` is the reader. Without it a proxied entry kept
        this box's own env-derived model id (live 2026-09-19: the Thor and
        Orin advertised the Spark's senses as the retired 12B).
    """

    name: str
    origin: str
    announced_roles: tuple[str, ...]
    verified_roles: tuple[str, ...]
    capacity: float
    unverified_reason: str | None = None
    # Additive, defaulted so every pre-boot-window construction (all keyword,
    # all without these) keeps its exact previous meaning.
    probed: bool = False
    ready_roles: tuple[str, ...] = ()
    role_context: tuple[tuple[str, int], ...] = ()
    role_model: tuple[tuple[str, str], ...] = ()

    def context_for(self, role: str) -> int | None:
        """The context this member's probe advertised for *role*, or ``None``."""
        for name, context in self.role_context:
            if name == role:
                return context
        return None

    def model_for(self, role: str) -> str | None:
        """The model id this member's probe advertised for *role*, or ``None``."""
        for name, model in self.role_model:
            if name == role:
                return model
        return None


@dataclass(frozen=True)
class RoutingSnapshot:
    """Immutable per-request view of the mesh membership.

    Built once per request from :func:`build_snapshot`; a roster change mid-request
    never affects it and no lock is held across a dial.
    """

    # origin -> MemberInfo for every member in the roster.
    members: tuple["MemberInfo", ...]
    # origin -> Announcement (decoded) for every member that announced.
    announcements: tuple[tuple[str, "Announcement"], ...]

    # --- lookup helpers ---

    def member_origins(self, role: str) -> tuple[str, ...]:
        """Origins of members verified for *role*, in roster order."""
        return tuple(m.origin for m in self.members if role in m.verified_roles)

    def has_member(self, origin: str) -> bool:
        """True when *origin* is known."""
        for m in self.members:
            if m.origin == origin:
                return True
        return False

    def member_count(self) -> int:
        return len(self.members)

    def announced_roles(self, origin: str) -> tuple[str, ...]:
        """Roles the member *origin* announced (may include non-verified)."""
        for m in self.members:
            if m.origin == origin:
                return m.announced_roles
        return ()

    def is_verified(self, origin: str, role: str) -> bool:
        """True when *origin* is verified for *role*."""
        for m in self.members:
            if m.origin == origin and role in m.verified_roles:
                return True
        return False


# ---------------------------------------------------------------------------
# MeshRoutingView + wire fingerprint converter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MeshRoutingView:
    """Bundle of routing snapshot + per-origin replica states.

    Replaces ``RoutingSnapshot | None`` on :class:`SnapshotHolder` so that
    consumers can also inspect live replica state per peer.
    """

    snapshot: RoutingSnapshot
    peer_states: Mapping[str, Mapping[str, "ReplicaState"]]


def as_routing_snapshot(obj: "object | None") -> "RoutingSnapshot | None":
    """Unwrap a :class:`MeshRoutingView` to its :class:`RoutingSnapshot`.

    The snapshot holder publishes a view (snapshot + per-peer replica states);
    every routing/advert consumer wants the snapshot. Accepting both here is
    what keeps a holder-returned view from reaching ``compute_role_placement``
    — the live 2026-09-12 ``/capabilities`` crash on the Thor (Qodo #12).
    """
    if obj is None:
        return None
    if isinstance(obj, MeshRoutingView):
        return obj.snapshot
    return obj  # already a RoutingSnapshot (or a test double)


# ---------------------------------------------------------------------------
# Fingerprint verification
# ---------------------------------------------------------------------------


def fingerprints_identical(a: object, b: object) -> bool:
    """Field-by-field identity of two replica fingerprints (verification rule).

    ``None`` / ``""`` / ``"unknown"`` / ``0`` all normalise to unknown, so an
    unknown on both sides is a match; any other difference is not.
    """
    if a is None or b is None:
        return False

    def norm(v: object) -> str:
        if v is None or v == "" or v == 0 or str(v).lower() == "unknown":
            return "unknown"
        return str(v)

    return all(
        norm(getattr(a, f, None)) == norm(getattr(b, f, None))
        for f in ("served_id", "quantization", "max_model_len", "runtime")
    )


def verify_member_roles(
    announced: "Announcement",
    probed_roles: dict[str, dict],  # role -> {fingerprint: {...}, ready: bool|None}
) -> frozenset[str]:
    """Compare announced fingerprints against probed fingerprints.

    Returns the frozenset of role names that are verified (compatible AND ready).
    Roles with no fingerprint key or with incompatible fingerprints are excluded.
    """
    verified: list[str] = []
    for role_name, probed_entry in probed_roles.items():
        if role_name not in announced.roles:
            continue
        # Skip if probed entry has no fingerprint key.
        if "fingerprint" not in probed_entry:
            continue
        # Skip if probed entry is not ready.
        if probed_entry.get("ready") is not True:
            continue

        # Get the announced fingerprint.
        announced_fp = announced.roles[role_name].fingerprint
        # Get the probed fingerprint.
        probed_fp_data = probed_entry.get("fingerprint")

        # Convert both to replica Fingerprint for comparison.
        announced_replica_fp: ReplicaFingerprint | None = (
            _wire_fingerprint_to_replica(announced_fp) if announced_fp is not None else None
        )
        probed_replica_fp: ReplicaFingerprint | None = (
            _wire_fingerprint_to_replica(probed_fp_data) if probed_fp_data is not None else None
        )

        # Run comparison.
        # VERIFICATION asks "does the member serve what it announced?", so the
        # announced and probed fingerprints must be IDENTICAL, unknowns
        # included — a lane with no declared quantization announces
        # `unknown` and advertises `unknown`, and that is a match. Pooling
        # keeps the strict compare_fingerprints rule (unknown never pools).
        compatible = fingerprints_identical(announced_replica_fp, probed_replica_fp)
        if compatible:
            verified.append(role_name)

    return frozenset(verified)


# ---------------------------------------------------------------------------
# Wire fingerprint converter
# ---------------------------------------------------------------------------


def _wire_fingerprint_to_replica(
    fp: "Fingerprint | Mapping[str, object] | None",
) -> "lobes.gateway._replicas.Fingerprint | None":  # noqa: F821 — resolved at runtime
    """Convert a wire-shaped fingerprint to a replica :class:`~lobes.gateway._replicas.Fingerprint`.

    *fp* may be either a decoded :class:`~lobes.gateway._mesh_wire.Fingerprint`
    (the announced side, from a stored :class:`Announcement`) or a plain
    ``dict`` parsed straight off a peer's ``GET /capabilities`` JSON body (the
    probed side) — both shapes carry the same four field names, so this reads
    them uniformly via ``.get``/``getattr`` rather than assuming one type.

    Conversions (D7):
    * ``max_model_len=0`` → ``None`` (unknown; ``0`` is the wire's "N/A", not
      a real window)
    * ``null`` / ``""`` fields → ``None`` (unknown)
    * Otherwise pass through.
    """
    if fp is None:
        return None

    from lobes.gateway._replicas import Fingerprint as ReplicaFingerprint

    if isinstance(fp, Mapping):
        served_id = fp.get("served_id")
        max_model_len = fp.get("max_model_len")
        runtime = fp.get("runtime")
        quantization = fp.get("quantization")
    else:
        served_id = fp.served_id
        max_model_len = fp.max_model_len
        runtime = fp.runtime
        quantization = fp.quantization

    return ReplicaFingerprint(
        served_id=served_id if served_id else None,
        max_model_len=None if not max_model_len else max_model_len,
        runtime=runtime if runtime else None,
        quantization=quantization if quantization else None,
        kv_cache_dtype="",
        reasoning_parser="",
        tool_parser="",
        speculative_config="",
    )


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def _resolve_member_roles(
    ann: "Announcement | None",
    verified_set: "frozenset[str] | None",
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """(announced, verified) role tuples for one member (Sonar S3776).

    Extracted from :func:`build_snapshot`'s per-member loop — identical
    return semantics: verification is PER ROLE (the subset of *announced*
    roles the probe verified), a member with no announcement but existing
    probe data is treated as fully verified from that probe, and a member
    with neither is unverified (empty tuple).
    """
    announced = tuple(ann.roles.keys()) if ann is not None else ()
    if verified_set is not None and announced:
        return announced, tuple(r for r in announced if r in verified_set)
    if verified_set is not None and not announced:
        # No announcement but probe data exists → fully verified from probe.
        return announced, tuple(sorted(verified_set))
    # No probe data → unverified.
    return announced, ()


def build_snapshot(
    roster: "Roster",
    *,
    # Optional per-member announcement data: origin -> Announcement.
    # When the roster was populated by /mesh/announce, MeshRoutes decodes the
    # announcement and can pass it here so roles are known.  Without it, members
    # appear with empty announced_roles and empty verified_roles.
    announcements: Mapping[str, "Announcement"] | None = None,
    # Optional per-origin role data from /capabilities probes.  Keys are member
    # origins, values are frozensets of role names the probe verified.  A member
    # whose probe result does NOT match its announcement is marked unverified
    # (verified_roles is empty).  When omitted, every member is treated as
    # unverified.
    verified_roles: Mapping[str, "frozenset[str]"] | None = None,
    # Optional per-origin reason the last verification probe failed (item C,
    # t9) — keys are member origins, values are short operator-facing
    # strings (see MemberInfo.unverified_reason). Carried straight onto the
    # matching MemberInfo; an origin absent here simply gets None.
    unverified_reasons: Mapping[str, str] | None = None,
    # Optional per-origin sets of roles the probe found READY (the probed
    # /capabilities entry's ``ready: true``).  Readiness is independent of
    # verification: a ready lane whose fingerprint disagrees with the
    # announcement is ready but not verified, and vice versa.  Carried onto
    # MemberInfo.ready_roles; an origin absent here gets an empty tuple.
    ready_roles: Mapping[str, "frozenset[str]"] | None = None,
    # d1: origin -> roles a SEED ROSTER listed for a member we hold no
    # announcement for yet. Stands in for ``announced_roles`` ONLY while the
    # announcement is absent, so the pending (503) path can name the member;
    # never routed and never verified from — a real announcement always wins.
    discovered_roles: Mapping[str, "Sequence[str]"] | None = None,
    # Qodo thread 2: origin -> {role: context} as the member's OWN
    # /capabilities probe advertised it. Carried onto MemberInfo.role_context
    # and read by lobes.roles._annotate_plain_member so a proxied entry
    # publishes the serving lane's window instead of this box's local one.
    # An origin absent here (or a role absent from its map) simply gets
    # nothing, and the entry keeps whatever context it already carried.
    role_contexts: Mapping[str, Mapping[str, int]] | None = None,
    # The same, for the model id each lane advertised: origin -> {role: model}.
    role_models: Mapping[str, Mapping[str, str]] | None = None,
) -> RoutingSnapshot:
    """Build a :class:`RoutingSnapshot` from *roster* + probe data.

    Parameters
    ----------
    roster:
        The current :class:`~lobes.gateway._mesh_roster.Roster` — read under no
        lock; the caller owns concurrency.  Only ``members()`` and per-member
        reads are used (never ``announce``, ``tick``, or ``roster._roster``
        mutation).
    announcements:
        Per-member announcements decoded from ``POST /mesh/announce``.  Keys are
        member *origins* (URLs); values are the :class:`Announcement` objects.
        Without these, members appear with empty role lists.
    verified_roles:
        Per-origin sets of roles verified by a ``/capabilities`` probe.
        Verification is PER ROLE: a member's ``verified_roles`` is the subset
        of its *announced_roles* the probe verified (identical fingerprint AND
        ready), and only those roles receive forwards.  A member none of whose
        announced roles verifies is **unverified** (empty tuple).  This used to
        be all-or-nothing — every announced role had to verify or the member
        got nothing — which threw away the live Orin's one running lane
        (``associate``) because it also announced five hosted-but-not-ready
        lanes (2026-09-12, dev527: ``orin[v=False, roles=0]`` on every peer).
        When a member has no announcement but *does* have verified_roles,
        those roles are carried as both announced and verified (the member is
        fully verified).

    Returns
    -------
    A :class:`RoutingSnapshot` that is immutable: the returned tuple of
    :class:`MemberInfo` objects cannot be modified, and the dict of per-member
    data is frozen at construction time.
    """
    ann_map: dict[str, Announcement] = {} if announcements is None else dict(announcements)
    ver_map: dict[str, frozenset[str]] = {} if verified_roles is None else dict(verified_roles)
    reason_map: dict[str, str] = {} if unverified_reasons is None else dict(unverified_reasons)
    ready_map: dict[str, frozenset[str]] = {} if ready_roles is None else dict(ready_roles)
    context_map: dict[str, Mapping[str, int]] = {} if role_contexts is None else dict(role_contexts)
    model_map: dict[str, Mapping[str, str]] = {} if role_models is None else dict(role_models)

    # Collect the set of known origins from the roster so we can prune stale data.
    roster_origins: set[str] = set()

    members: list[MemberInfo] = []

    for name in roster.members():
        rec = roster._roster.get(name)  # noqa: SLF001 — read-only access
        if rec is None:
            continue

        origin = rec.origin
        roster_origins.add(origin)
        announced, verified = _resolve_member_roles(ann_map.get(origin), ver_map.get(origin))
        if not announced and ann_map.get(origin) is None and discovered_roles:
            announced = tuple(sorted(str(r) for r in discovered_roles.get(origin, ()) if r))

        members.append(
            MemberInfo(
                name=rec.name,
                origin=origin,
                announced_roles=announced,
                verified_roles=verified,
                capacity=rec.capacity,
                unverified_reason=reason_map.get(origin),
                # A member is "probed" once ANY probe result for it has
                # landed.  Every probe outcome leaves a trace in exactly one
                # of these three maps: a verified set, a failure reason, or
                # (clean probe, nothing ready) a readiness set.  Presence in
                # none of them is the boot window.
                probed=(origin in ver_map or origin in reason_map or origin in ready_map),
                ready_roles=tuple(sorted(ready_map.get(origin, frozenset()))),
                role_context=tuple(sorted(context_map.get(origin, {}).items())),
                role_model=tuple(sorted(model_map.get(origin, {}).items())),
            )
        )

    # Prune stale announcements and verified roles to origins still in the roster.
    ann_map = {o: a for o, a in ann_map.items() if o in roster_origins}
    ver_map = {o: v for o, v in ver_map.items() if o in roster_origins}

    # Build announcement tuples for lookups.
    ann_tuples: list[tuple[str, Announcement]] = []
    for origin, ann in ann_map.items():
        ann_tuples.append((origin, ann))

    return RoutingSnapshot(
        members=tuple(members),
        announcements=tuple(ann_tuples),
    )


# ---------------------------------------------------------------------------
# Thread-safe snapshot holder (copy-on-write, no lock across dial)
# ---------------------------------------------------------------------------


class SnapshotHolder:
    """Thread-safe snapshot holder with copy-on-write semantics.

    Usage:
        holder = SnapshotHolder(roster)
        # Background thread:
        new_view = holder.update(...)  # Returns MeshRoutingView
        holder.replace(new_view)

        # Request handler:
        view = holder.current()  # Returns MeshRoutingView | None
        if view is not None:
            snap = view.snapshot
            ...
        # Dial: no lock.

    The holder stores a :class:`MeshRoutingView` (snapshot + peer states), not
    just a bare :class:`RoutingSnapshot`.  The ``update`` method is a
    convenience builder – it is **not** a context manager.
    """

    def __init__(self, roster: "Roster") -> None:
        self._roster = roster
        self._lock = threading.Lock()
        self._snapshot: MeshRoutingView | None = None

    def replace(self, view: MeshRoutingView) -> None:
        """Replace the current view.  Atomic with respect to .current()."""
        with self._lock:
            self._snapshot = view

    def current(self) -> MeshRoutingView | None:
        """Return the current view (immutable, not held under lock)."""
        with self._lock:
            snap = self._snapshot
        return snap

    def update(self, **kwargs) -> MeshRoutingView:
        """Build a new view from the current roster and kwargs, then replace.

        Convenience method: read the roster under the lock, build, and replace
        atomically.  Returns the new :class:`MeshRoutingView`.
        """
        # Build the snapshot (build_snapshot reads the roster via its own
        # public, lock-protected accessors — see D4/D3).
        new_snap = build_snapshot(self._roster, **kwargs)
        view = MeshRoutingView(
            snapshot=new_snap,
            peer_states={},  # peer_states wired by the caller; empty by default.
        )
        with self._lock:
            self._snapshot = view
        return view


# ---------------------------------------------------------------------------
# Route reason helpers — these keep the existing X-Lobes-Route-Reason values
# and add mesh-specific markers in NEW X-Lobes-Mesh-* headers.
# ---------------------------------------------------------------------------


# Mesh-specific header names (NOT X-Lobes-Route-Reason — those are closed).
MESH_VERIFIED_HEADER = "X-Lobes-Mesh-Verified"
MESH_ORIGIN_HEADER = "X-Lobes-Mesh-Origin"
MESH_ROLE_HEADER = "X-Lobes-Mesh-Role"
MESH_UNVERIFIED_HEADER = "X-Lobes-Mesh-Unverified"


def mesh_markers(
    snapshot: RoutingSnapshot,
    role: str,
    *,
    chosen_origin: str | None = None,
    unverified: bool = False,
) -> list[tuple[str, str]]:
    """Mesh-specific response markers for one routing decision.

    These are NEW headers, not ``X-Lobes-Route-Reason`` — the latter is closed
    and unchanged.  This function adds:

    * ``X-Lobes-Mesh-Origin`` — the origin that will serve (or would serve).
    * ``X-Lobes-Mesh-Role`` — the role being routed.
    * ``X-Lobes-Mesh-Verified`` / ``X-Lobes-Mesh-Unverified`` — whether the
      chosen member was verified for this role.
    """
    markers: list[tuple[str, str]] = []
    if chosen_origin:
        markers.append((MESH_ORIGIN_HEADER, chosen_origin))
    markers.append((MESH_ROLE_HEADER, role))
    if unverified:
        markers.append((MESH_UNVERIFIED_HEADER, "true"))
    elif chosen_origin and snapshot.is_verified(chosen_origin, role):
        markers.append((MESH_VERIFIED_HEADER, "true"))
    return markers


def origins_for_role(
    snapshot: RoutingSnapshot | None,
    role: str,
) -> tuple[str, ...]:
    """Origins that verified support *role*, from *snapshot*.

    Returns an empty tuple when *snapshot* is ``None`` or no member verified
    for the role.  This is the single-point lookup that replaces
    ``table.replica_origins`` and ``table.peer_origins`` in mesh-driven routing.
    """
    if snapshot is None:
        return ()
    return snapshot.member_origins(role)


def member_exists(
    snapshot: RoutingSnapshot | None,
    origin: str,
) -> bool:
    """True when *origin* is in the snapshot."""
    if snapshot is None:
        return False
    return snapshot.has_member(origin)


def roster_member_count(
    snapshot: RoutingSnapshot | None,
) -> int:
    """Number of members in the snapshot."""
    if snapshot is None:
        return 0
    return snapshot.member_count()


def snapshot_member_roles(
    snapshot: RoutingSnapshot | None,
    origin: str,
) -> tuple[str, ...]:
    """Announced roles for *origin*, or empty tuple."""
    if snapshot is None:
        return ()
    return snapshot.announced_roles(origin)


# ---------------------------------------------------------------------------
# Suffixed-lane naming (t8, issue #237 naming/exposure)
# ---------------------------------------------------------------------------
#
# When two or more mesh members disagree on the FINGERPRINT they serve for
# one role, the role name alone ("cortex") is ambiguous: a plain request
# cannot honestly pick one without silently favouring an arbitrary member. A
# member whose fingerprint for a role does not match the REFERENCE for that
# role (this box's own local fingerprint when it hosts the role, or — when it
# does not — the fingerprint every OTHER verified member agrees on) is
# exposed only as a suffixed lane ``"{role}-{member.name}"``, never through
# the plain role name.  A plain role name is exposed only when every
# candidate member's fingerprint agrees with the reference; on any
# disagreement with no local reference to arbitrate, NO member is exposed
# plain — every one of them is suffixed, so a plain-role request 404s rather
# than silently picking a side.

MESH_MEMBER_HEADER = "X-Lobes-Mesh-Member"


def suffixed_lane_name(role: str, member: str) -> str:
    """The wire name for one member's disagreeing lane of *role*."""
    return f"{role}-{member}"


@dataclass(frozen=True)
class SuffixedLane:
    """One member's role, exposed only under its suffixed name."""

    name: str  # "{role}-{member}"
    role: str
    member: str
    origin: str


@dataclass(frozen=True)
class RolePlacement:
    """Where one role's mesh candidates land: the plain pool, or suffixed.

    ``plain_origins`` are usable for the bare role name (merged into the
    existing replica-pool / mesh-forward machinery exactly as before);
    ``suffixed`` lists every member whose fingerprint disagreed with the
    reference, each addressable only by its own suffixed name.

    ``pending_origins`` are origins of members that PUBLICLY announce the role
    but whose first ``/capabilities`` probe has not landed yet
    (``MemberInfo.probed is False``) — the boot window.  They are NOT
    routable: a pending origin never widens ``plain_origins`` and never
    becomes a suffixed lane.  It exists so a caller can be answered "not yet"
    (503 ``role_unverified``, naming the pending origin) instead of "never"
    (404 ``role_infeasible``).  A member that WAS probed and verified nothing
    is a hard negative and is never pending.  Ordered by member name so the
    listing never depends on roster iteration order.
    """

    role: str
    plain_origins: tuple[str, ...]
    suffixed: tuple[SuffixedLane, ...]
    # Additive, defaulted: every pre-boot-window construction stays valid.
    pending_origins: tuple[str, ...] = ()

    def suffixed_names(self) -> tuple[str, ...]:
        return tuple(lane.name for lane in self.suffixed)

    def origin_for_suffixed(self, name: str) -> str | None:
        for lane in self.suffixed:
            if lane.name == name:
                return lane.origin
        return None


def _role_fingerprint(
    ann: "Announcement",
    role: str,
) -> "ReplicaFingerprint | None":
    """The replica-shaped Fingerprint a member announced for *role*, if any."""
    info = ann.roles.get(role)
    if info is None:
        return None
    return _wire_fingerprint_to_replica(info.fingerprint)


def _pending_origins_for_role(snapshot: RoutingSnapshot, role: str) -> tuple[str, ...]:
    """Origins announcing *role* whose first probe has not landed yet.

    A role a member announced ``private`` was stripped from the stored
    :class:`~lobes.gateway._mesh_wire.Announcement` at the wire boundary
    (``Announcement.public()``), so reading ``announced_roles`` here already
    means "publicly announces the role" — nothing extra is excluded.
    """
    pending = [
        (m.name, m.origin) for m in snapshot.members if not m.probed and role in m.announced_roles
    ]
    pending.sort(key=lambda p: p[0])
    return tuple(origin for _name, origin in pending)


def _collect_role_candidates(
    snapshot: RoutingSnapshot, role: str
) -> list[tuple[str, str, "ReplicaFingerprint | None"]]:
    """Verified-for-``role`` members as ``(name, origin, fingerprint)``.

    Extracted from :func:`compute_role_placement` (Sonar S3776) — identical
    behaviour: a member that never verified ``role`` is skipped outright, and
    a verified member with no announced fingerprint for it (a private role
    stripped by ``Announcement.public()``) still becomes a candidate with a
    ``None`` fingerprint.
    """
    ann_by_origin = dict(snapshot.announcements)
    candidates: list[tuple[str, str, "ReplicaFingerprint | None"]] = []
    for member in snapshot.members:
        if role not in member.verified_roles:
            continue
        ann = ann_by_origin.get(member.origin)
        fp = _role_fingerprint(ann, role) if ann is not None else None
        candidates.append((member.name, member.origin, fp))
    return candidates


def _split_candidates_by_reference(
    role: str,
    candidates: list[tuple[str, str, "ReplicaFingerprint | None"]],
    reference: "ReplicaFingerprint | None",
) -> RolePlacement:
    """Sort verified candidates into plain vs. suffixed lanes against *reference*.

    Extracted from :func:`compute_role_placement` (Sonar S3776) — identical
    behaviour: a candidate whose fingerprint compares compatible with
    *reference* is exposed plain, every other one gets its own suffixed lane.
    """
    from lobes.gateway._replicas import compare_fingerprints

    plain: list[str] = []
    suffixed_list: list[SuffixedLane] = []
    for name, origin, fp in candidates:
        compatible, _reason = compare_fingerprints(reference, fp)
        if compatible:
            plain.append(origin)
        else:
            suffixed_list.append(
                SuffixedLane(
                    name=suffixed_lane_name(role, name),
                    role=role,
                    member=name,
                    origin=origin,
                )
            )
    return RolePlacement(role=role, plain_origins=tuple(plain), suffixed=tuple(suffixed_list))


def compute_role_placement(
    snapshot: RoutingSnapshot,
    role: str,
    *,
    local_fingerprint: "ReplicaFingerprint | None" = None,
) -> RolePlacement:
    """Split *role*'s verified mesh members into plain vs. suffixed lanes.

    Parameters
    ----------
    snapshot:
        The current routing snapshot (verified members + their announcements).
    role:
        The role name being placed (e.g. ``"cortex"``).
    local_fingerprint:
        This box's OWN fingerprint for *role* when it hosts it locally
        (``None`` when this box does not host the role at all — the
        peers-agree-with-each-other fallback applies).
    """
    from lobes.gateway._replicas import compare_fingerprints

    candidates = _collect_role_candidates(snapshot, role)
    pending = _pending_origins_for_role(snapshot, role)

    if not candidates:
        return RolePlacement(role=role, plain_origins=(), suffixed=(), pending_origins=pending)

    # Deterministic ordering (by member name) so the reference member and the
    # emitted suffixed order never depend on roster/dict iteration order.
    candidates.sort(key=lambda c: c[0])

    if local_fingerprint is not None:
        reference = local_fingerprint
    elif len(candidates) == 1 and candidates[0][2] is not None:
        # No local hosting and ONE verified member: nothing to pool, nothing
        # to disagree with — it is exposed plain. The strict pool rule below
        # (unknown never pools) made a sole candidate disagree with ITSELF
        # whenever its fingerprint carried an unknown field: live dev528,
        # 2026-09-12, the Spark exposed the Thor's embedder (the only one in
        # the mesh, quantization unknown) as `embedder-thor` only, and
        # `model=embedder` 404'd role_infeasible. A candidate whose
        # announcement carries no fingerprint for the role (a private role
        # stripped by `Announcement.public()`) is still never plain.
        return RolePlacement(
            role=role,
            plain_origins=(candidates[0][1],),
            suffixed=(),
            pending_origins=pending,
        )
    else:
        # No local hosting: the reference is only trustworthy when every
        # candidate agrees with the FIRST one — otherwise there is no
        # authority to arbitrate and nobody is exposed plain (see module
        # docstring above).
        reference = candidates[0][2]
        all_agree = all(compare_fingerprints(reference, fp)[0] for _n, _o, fp in candidates)
        if not all_agree:
            suffixed = tuple(
                SuffixedLane(
                    name=suffixed_lane_name(role, name),
                    role=role,
                    member=name,
                    origin=origin,
                )
                for name, origin, _fp in candidates
            )
            return RolePlacement(
                role=role, plain_origins=(), suffixed=suffixed, pending_origins=pending
            )

    # S5886: build the placement through RolePlacement's own constructor
    # rather than `dataclasses.replace`, whose return type is the generic
    # DataclassInstance (the same treatment `Announcement.public()` got).
    split = _split_candidates_by_reference(role, candidates, reference)
    return RolePlacement(
        role=split.role,
        plain_origins=split.plain_origins,
        suffixed=split.suffixed,
        pending_origins=pending,
    )


def find_suffixed_lane(
    snapshot: RoutingSnapshot | None,
    requested: str,
    roles: "tuple[str, ...] | list[str]",
    *,
    local_fingerprints: "Mapping[str, ReplicaFingerprint | None] | None" = None,
) -> SuffixedLane | None:
    """Resolve a raw requested name (e.g. ``"cortex-thor"``) to a suffixed lane.

    Tries every role the requested name could plausibly be suffixing (a
    ``"{role}-"`` prefix match), computing that role's placement and checking
    whether *requested* is one of its suffixed names. Returns ``None`` when
    *snapshot* is ``None`` or no role's placement contains *requested*.
    """
    if snapshot is None:
        return None
    local_fingerprints = local_fingerprints or {}
    for role in roles:
        prefix = role + "-"
        if not requested.startswith(prefix):
            continue
        placement = compute_role_placement(
            snapshot, role, local_fingerprint=local_fingerprints.get(role)
        )
        for lane in placement.suffixed:
            if lane.name == requested:
                return lane
    return None


@dataclass(frozen=True)
class MemberLane:
    """One member's lane of a role, addressable as ``{role}-{member}``.

    Unlike :class:`SuffixedLane` this covers agreeing members too, plus this
    box's own lane (``is_self``, empty ``origin`` — it never forwards).
    ``pending`` marks a member that announces the role but whose first probe
    has not landed (not yet routable).
    """

    name: str  # "{role}-{member}"
    role: str
    member: str
    origin: str  # "" for the self lane
    is_self: bool = False
    pending: bool = False


def _peer_member_lanes(snapshot: RoutingSnapshot, role: str, skip_member: str) -> list[MemberLane]:
    """Verified and pending peer lanes of *role*, sorted by member name."""
    lanes = []
    for m in snapshot.members:
        if m.name == skip_member:
            continue
        if role in m.verified_roles:
            pending = False
        elif not m.probed and role in m.announced_roles:
            pending = True
        else:
            continue
        lanes.append(
            MemberLane(
                name=suffixed_lane_name(role, m.name),
                role=role,
                member=m.name,
                origin=m.origin,
                pending=pending,
            )
        )
    lanes.sort(key=lambda lane: lane.member)
    return lanes


def member_lanes(
    snapshot: RoutingSnapshot | None,
    role: str,
    *,
    self_name: str = "",
    self_hosts: bool = False,
) -> tuple[MemberLane, ...]:
    """Every addressable lane of *role*: self first, then peers by name.

    Self is not in the roster, so the self lane comes only from *self_name*.
    A peer whose name equals *self_name* is skipped (self wins). Roles in
    ``MESH_UNFORWARDABLE_ROLES`` get no peer lanes. Pure; no I/O.
    """
    from lobes.roles import MESH_UNFORWARDABLE_ROLES

    lanes: list[MemberLane] = []
    if self_name and self_hosts:
        lanes.append(
            MemberLane(
                name=suffixed_lane_name(role, self_name),
                role=role,
                member=self_name,
                origin="",
                is_self=True,
            )
        )
    if snapshot is not None and role not in MESH_UNFORWARDABLE_ROLES:
        lanes.extend(_peer_member_lanes(snapshot, role, self_name))
    return tuple(lanes)


def find_member_lane(
    snapshot: RoutingSnapshot | None,
    requested: str,
    roles: "tuple[str, ...] | list[str]",
    *,
    self_name: str = "",
    hosted_roles: "Collection[str]" = (),
) -> MemberLane | None:
    """Resolve ``"{role}-{member}"`` to a :class:`MemberLane`, else ``None``."""
    for role in roles:
        if not requested.startswith(role + "-"):
            continue
        for lane in member_lanes(
            snapshot, role, self_name=self_name, self_hosts=role in hosted_roles
        ):
            if lane.name == requested:
                return lane
    return None


def exposed_role_names(
    snapshot: RoutingSnapshot | None,
    origin: str,
) -> tuple[str, ...]:
    """Role names *origin* currently exposes — plain or suffixed (t8 follow-up).

    For every role *origin* is verified for, this names it as the PLAIN role
    (e.g. ``"cortex"``) when it agrees with that role's placement reference,
    or as its own suffixed lane (e.g. ``"cortex-thor"``) when it disagrees.
    A role announced ``private`` never appears here in the first place: it
    was already stripped from the stored :class:`~lobes.gateway._mesh_wire.Announcement`
    at the wire boundary (``Announcement.public()``, applied on receipt), so
    it is never in ``verified_roles`` to begin with — this function excludes
    nothing extra.

    No ``local_fingerprint`` is passed to :func:`compute_role_placement` here
    deliberately: this is a roster-wide listing (``GET /mesh/roster``), not a
    per-request dispatch with one box's own hosting fingerprint in hand — the
    peers-agree-with-each-other reference is the only one this view has.
    """
    if snapshot is None:
        return ()
    member = next((m for m in snapshot.members if m.origin == origin), None)
    if member is None:
        return ()
    names: list[str] = []
    for role in member.verified_roles:
        placement = compute_role_placement(snapshot, role)
        if origin in placement.plain_origins:
            names.append(role)
        else:
            lane = placement_origin_lane(placement, origin)
            if lane is not None:
                names.append(lane.name)
    return tuple(names)


def placement_origin_lane(placement: RolePlacement, origin: str) -> SuffixedLane | None:
    """The :class:`SuffixedLane` in *placement* served by *origin*, if any."""
    for lane in placement.suffixed:
        if lane.origin == origin:
            return lane
    return None


# ---------------------------------------------------------------------------
# Specialist lanes over the mesh (orin-embedding-specialist t8)
# ---------------------------------------------------------------------------
#
# A specialist embed/rerank lane (``lobes.embed_lanes``) is announced exactly
# like a role — its hosting box's ``/capabilities`` carries it as a top-level
# key with a fingerprint — so the roster, verification and placement above
# already handle it by name. What is lane-specific is the checkpoint rule: a
# lane name is ONE vector space, so a member is a candidate for it only when
# the served id it announced for the lane IS the lane's catalog id. Two
# members that agree with each other on some OTHER checkpoint under the lane
# name are not a pool for this lane at all.


def lane_for_model(requested: str | None, lanes: "Sequence[object]") -> object | None:
    """The registry lane *requested* names — by lane name or raw catalog id."""
    if not requested:
        return None
    for lane in lanes:
        if requested in (getattr(lane, "name", None), getattr(lane, "catalog_id", None)):
            return lane
    return None


def _announces_served_id(
    ann_by_origin: Mapping[str, "Announcement"], origin: str, lane: str, served_id: str | None
) -> bool:
    if served_id is None:
        return True  # an unpinned lane (stt-en): any checkpoint announced under its name
    ann = ann_by_origin.get(origin)
    info = ann.roles.get(lane) if ann is not None else None
    fp = getattr(info, "fingerprint", None)
    return getattr(fp, "served_id", None) == served_id


def lane_placement(snapshot: RoutingSnapshot, lane: str, served_id: str | None) -> RolePlacement:
    """Where a lane this box does not host is served, restricted to its checkpoint.

    A lane's vector space is its checkpoint, so the served id is the gate:
    candidates are filtered to members that announced exactly *served_id* for
    *lane* FIRST, and every one of those is a plain origin (ordered by member
    name). The role-style "every fingerprint field must agree" rule is NOT
    applied here: it would let a member serving a different checkpoint -- or two
    identical hosts whose fingerprints carry an ``unknown`` field (#297) --
    strand the correct members with no plain origin, and lanes have no
    ``{lane}-{member}`` addresses to fall back on. A member announcing another
    checkpoint under the lane's name is never a candidate. No local fingerprint:
    this is only consulted for a lane this box does not host.

    ``served_id=None`` is a lane with NO pinned checkpoint (``stt-en`` serves
    whatever its host's ``stt`` container declares): every verified member
    announcing the lane name is a candidate. A transcription lane is defined by
    its language, not a vector space, so there is no checkpoint to gate on.
    """
    ann_by_origin = dict(snapshot.announcements)
    plain = tuple(
        origin
        for _name, origin, _fp in sorted(_collect_role_candidates(snapshot, lane))
        if _announces_served_id(ann_by_origin, origin, lane, served_id)
    )
    # A pending member a seed roster listed before its announcement arrived
    # has no served id to check yet; it is only ever a 503 "not yet", never a
    # forward, so it stays pending until its announcement says otherwise.
    pending = tuple(
        origin
        for origin in _pending_origins_for_role(snapshot, lane)
        if origin not in ann_by_origin
        or _announces_served_id(ann_by_origin, origin, lane, served_id)
    )
    return RolePlacement(role=lane, plain_origins=plain, suffixed=(), pending_origins=pending)


def proxied_names(
    snapshot: RoutingSnapshot | None,
    lanes: Mapping[str, str | None],
    *,
    local_fingerprints: "Mapping[str, ReplicaFingerprint | None] | None" = None,
    hosted: Collection[str] = (),
    pooled_lanes: Mapping[str, str | None] | None = None,
    plain_roles: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Request spellings this gateway would forward to a verified mesh member.

    The admission signal's proxy capacity (issue #349). Every spelling is
    decided by the SAME placement function the matching request path calls,
    so a name is listed only when a request for it would be forwarded:

    * a **role** (a key of ``lobes.roles.ROLE_BACKEND`` reached by
      ``model``): the plain role name only when it is a key of *plain_roles*
      AND :func:`compute_role_placement` of the role *plain_roles* maps it to
      has a ``plain_origins`` entry. *plain_roles* is the request path's own
      gate, built by the caller from the routing table: a role whose
      request resolves to a backend declared infeasible here maps to THAT
      backend's role, the one the forwarder places (``senses`` on a box
      that drops it and falls back to an infeasible primary is placed as
      ``cortex``). A role with no such entry that is not pooled (below)
      is answered 404 or by a local fallback, never forwarded, so it
      is NOT listed, whatever a member announces. A role absent from
      *plain_roles* (and every role when it is ``None``) is not listed
      plain. Plus every ``{role}-{member}`` name in the role's own
      ``suffixed`` lanes: a member-pinned name is routed by the member
      roster alone, whatever this box hosts (a member whose fingerprint
      disagrees is reachable only by that name; a plain request for the
      role then gets 404 ``role_infeasible``, so the plain name is NOT
      listed);
    * a **specialist lane not hosted here** (*lanes*: lane name -> pinned
      checkpoint, ``None`` for an unpinned one): its name when
      :func:`lane_placement` has a plain origin on that checkpoint;
    * a **lane or role hosted here whose request path pools**
      (*pooled_lanes*: the embed/rerank lanes, and each role this box
      hosts whose name resolves to its own backend; name -> the
      checkpoint the local backend serves): its name when the pool's
      :func:`compute_role_placement` has a plain origin that ALSO announces
      the lane's checkpoint. The pool itself does not apply that checkpoint
      gate (a known gap, reported separately); this listing does, so a
      member on another checkpoint is never counted;
    * a **decider domain** key ``decider:<domain>`` (the ``X-Lobes-Model``
      spelling on ``POST /v1/systemone``): when
      :func:`decider_domain_placement` says ``forward`` (a conflict is 409,
      never forwarded).

    Never listed: a name in *hosted* (an stt lane or a decider domain served
    on this box — those request paths serve locally and never fail over),
    the path-routed roles in ``lobes.roles.MEMBER_LANE_EXCLUDED_ROLES``
    (``stt``/``tts`` audio POSTs are not forwarded over the mesh; ``decider``
    is reached only by domain; ``innereye`` never), and any name no request
    path forwards.

    It is not every forwarded spelling: the ``{role}-{member}`` member lanes
    of members that agree with the plain pool, and the tier aliases
    (``main``, ``minor``, ...) that resolve to a listed role, are forwarded
    too but not listed. Every listed spelling is forwarded.

    "Verified" and "live" are routing's own: a member in *snapshot* is in
    the roster (the heartbeat tick evicts a silent member) and its
    ``verified_roles`` passed the ``/capabilities`` verification. A member
    that has just died keeps both until then — the same window routing has.
    Names only, sorted: no origin or address leaves here (a suffixed name
    carries a member's NAME, as ``/capabilities`` and ``/v1/models`` do).
    """
    if snapshot is None:
        return ()
    local = local_fingerprints or {}
    pooled = pooled_lanes or {}
    plain = plain_roles or {}
    verified = {role for member in snapshot.members for role in member.verified_roles}
    names: set[str] = set()
    for name in verified - set(hosted):
        if name in pooled:
            if _pooled_lane_forwarded(snapshot, name, pooled[name], local.get(name)):
                names.add(name)
            # A role hosted here keeps its member-pinned names; a lane has none.
            names.update(_suffixed_spellings(snapshot, name, local))
            continue
        names.update(_forwarded_spellings(snapshot, name, lanes, local, plain))
    return tuple(sorted(names))


def _pooled_lane_forwarded(
    snapshot: RoutingSnapshot,
    lane: str,
    served_id: str | None,
    local_fingerprint: "ReplicaFingerprint | None",
) -> bool:
    """Does a hosted lane's pool include a member on the lane's own checkpoint?"""
    placement = compute_role_placement(snapshot, lane, local_fingerprint=local_fingerprint)
    ann_by_origin = dict(snapshot.announcements)
    return any(
        _announces_served_id(ann_by_origin, origin, lane, served_id)
        for origin in placement.plain_origins
    )


def _forwarded_spellings(
    snapshot: RoutingSnapshot,
    name: str,
    lanes: Mapping[str, str | None],
    local: "Mapping[str, ReplicaFingerprint | None]",
    plain_roles: Mapping[str, str],
) -> tuple[str, ...]:
    """The spellings verified name *name* is forwarded under. See :func:`proxied_names`."""
    from lobes.gateway._routing import decider_domain_of_key
    from lobes.roles import MEMBER_LANE_EXCLUDED_ROLES, ROLE_BACKEND

    if name in lanes:
        return (name,) if lane_placement(snapshot, name, lanes[name]).plain_origins else ()
    domain = decider_domain_of_key(name)
    if domain is not None:
        return (name,) if decider_domain_placement(snapshot, domain).kind == "forward" else ()
    suffixed = _suffixed_spellings(snapshot, name, local)
    placed = plain_roles.get(name)
    if placed is None or name not in ROLE_BACKEND or name in MEMBER_LANE_EXCLUDED_ROLES:
        return suffixed
    # The forwarder places the OWNING backend's role with that backend's own
    # fingerprint, which is not always the requested role.
    placement = compute_role_placement(snapshot, placed, local_fingerprint=local.get(placed))
    return ((name,) if placement.plain_origins else ()) + suffixed


def _suffixed_spellings(
    snapshot: RoutingSnapshot,
    name: str,
    local: "Mapping[str, ReplicaFingerprint | None]",
) -> tuple[str, ...]:
    """The ``{role}-{member}`` names of role *name*; ``()`` for a name that takes none."""
    from lobes.roles import MEMBER_LANE_EXCLUDED_ROLES, ROLE_BACKEND

    if name not in ROLE_BACKEND or name in MEMBER_LANE_EXCLUDED_ROLES:
        return ()
    return compute_role_placement(
        snapshot, name, local_fingerprint=local.get(name)
    ).suffixed_names()


def member_name_for_origin(snapshot: RoutingSnapshot, origin: str) -> str:
    """The roster name of the member at *origin*, or *origin* itself."""
    return next((m.name for m in snapshot.members if m.origin == origin), origin)


# ---------------------------------------------------------------------------
# Decider domains over the mesh (orin-decision-models t7)
# ---------------------------------------------------------------------------
#
# A decider domain is announced under its own roster key, ``decider:<domain>``
# (``lobes.gateway._mesh_wire.capability_entries``), and its namespace is FLAT
# and mesh-wide: a caller names the domain, never the box. That rules out the
# role rule above — a disagreeing member exposed as ``{role}-{member}`` — since
# there is no member-qualified spelling of a domain. Instead a domain name must
# be mesh-unique: verified members serving it with IDENTICAL fingerprints are
# replicas of one domain (served by the first, in member-name order), and any
# disagreement is a CONFLICT that is refused, never silently picked.


@dataclass(frozen=True)
class DomainPlacement:
    """Where one decider domain is served in the mesh, or why it is not.

    ``kind`` is ``"forward"`` (``origin``/``member`` name the one member to
    forward to), ``"conflict"`` (``members`` name every verified member, whose
    fingerprints disagree), ``"pending"`` (``origin``/``member`` name a member
    that announced the domain but whose first probe has not landed) or
    ``"none"`` (no member announces it).
    """

    kind: str
    key: str
    origin: str = ""
    member: str = ""
    members: tuple[str, ...] = ()


def decider_domain_placement(snapshot: RoutingSnapshot | None, domain: str) -> DomainPlacement:
    """Place one decider *domain* over the verified mesh members. Pure.

    Candidates are members VERIFIED for the ``decider:<domain>`` key (an
    announced-but-unverified fingerprint never receives a forward). One
    candidate, or several whose fingerprints are field-for-field identical
    (:func:`fingerprints_identical`), forward to the first by member name;
    several that disagree are a ``conflict``. With no candidate, a member
    still inside the boot window makes it ``pending``.
    """
    from lobes.gateway._routing import decider_domain_key

    key = decider_domain_key(domain)
    if snapshot is None:
        return DomainPlacement(kind="none", key=key)
    candidates = sorted(_collect_role_candidates(snapshot, key), key=lambda c: c[0])
    if candidates:
        first_name, first_origin, first_fp = candidates[0]
        if all(fingerprints_identical(first_fp, fp) for _n, _o, fp in candidates[1:]):
            return DomainPlacement(kind="forward", key=key, origin=first_origin, member=first_name)
        return DomainPlacement(
            kind="conflict", key=key, members=tuple(name for name, _o, _fp in candidates)
        )
    pending = _pending_origins_for_role(snapshot, key)
    if pending:
        origin = pending[0]
        return DomainPlacement(
            kind="pending",
            key=key,
            origin=origin,
            member=member_name_for_origin(snapshot, origin),
        )
    return DomainPlacement(kind="none", key=key)


def mesh_decider_domains(snapshot: RoutingSnapshot | None) -> tuple[str, ...]:
    """Every decider domain any member announces, sorted. Pure."""
    from lobes.gateway._routing import decider_domain_of_key

    if snapshot is None:
        return ()
    found = {
        domain
        for member in snapshot.members
        for key in member.announced_roles
        if (domain := decider_domain_of_key(key)) is not None
    }
    return tuple(sorted(found))
