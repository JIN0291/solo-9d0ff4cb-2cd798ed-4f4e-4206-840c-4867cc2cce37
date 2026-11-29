"""Durable volume data for the rehearsal.

The real StatefulSet mounts a PersistentVolumeClaim per ordinal.  Here a
volume is represented by two kinds of JSON files:

* an immutable *payload* file that carries the sample orders (and any other
  business data).  The original ``data-<set>-<ordinal>.json`` file keeps
  working as-is and is never rewritten by mount/unmount operations;
* a small *state* file (``data-<set>-<ordinal>.meta.json``) that carries the
  mutable mount bookkeeping (``mounts``, ``last_writer``, ``last_image``,
  ``last_mount_at``) and points at the payload currently in use.

A volume is "owned" by at most one pod at a time: ownership changes only
inside :meth:`VolumeStore.attach`, which detaches any other pod before
attaching the new one.  The owner itself is runtime state and is not written
to disk.

Keeping the two files apart means detaching or attaching a pod writes only a
few hundred bytes of metadata regardless of how large the order payload is.
A reset writes a fresh payload and atomically replaces the state file, so an
interrupted reset leaves each ordinal either completely on the old payload and
old counters, or completely on the new payload and new counters (never a mix).
"""

from __future__ import annotations

import copy
import json
import os
import re
import secrets
import threading
from dataclasses import dataclass, field
from pathlib import Path

# Fields that belong to the mutable mount record rather than the order payload.
MOUNT_FIELDS = ("mounts", "last_writer", "last_image", "last_mount_at")
STATE_VERSION = 1
SAMPLE_TAG_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _compose_data(base: dict, meta: dict) -> dict:
    """Return the public ``data`` view: payload fields overlaid with metadata."""
    data = copy.deepcopy(base)
    for key, value in meta.items():
        data[key] = copy.deepcopy(value)
    return data


@dataclass
class Volume:
    claim: str
    ordinal: int
    data: dict = field(default_factory=dict)
    owner: str | None = None
    generation: int = 0  # bumped on every attach/detach
    # Immutable payload fields and mutable mount metadata kept separately so
    # that persisting metadata never touches the order file.
    base_data: dict = field(default_factory=dict, repr=False)
    meta: dict = field(default_factory=dict, repr=False)
    payload_path: Path | None = field(default=None, repr=False)
    state_path: Path | None = field(default=None, repr=False)
    sample: str = "legacy"

    def __post_init__(self) -> None:
        if not self.base_data:
            self.base_data = {
                key: copy.deepcopy(value)
                for key, value in self.data.items()
                if key not in MOUNT_FIELDS
            }
        if not self.meta:
            self.meta = {
                key: copy.deepcopy(self.data[key])
                for key in MOUNT_FIELDS
                if key in self.data
            }
        self.meta.setdefault("mounts", 0)
        self.refresh()

    def refresh(self) -> None:
        self.data = _compose_data(self.base_data, self.meta)

    def to_dict(self) -> dict:
        return {
            "claim": self.claim,
            "ordinal": self.ordinal,
            "owner": self.owner,
            "generation": self.generation,
            "data": copy.deepcopy(self.data),
        }


class VolumeStore:
    """File-per-claim persistent volume store with exclusive ownership."""

    def __init__(self, root: str | os.PathLike[str], statefulset: str):
        self.root = Path(root)
        self.statefulset = statefulset
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._volumes: dict[int, Volume] = {}
        self._load()

    # ------------------------------------------------------------------ paths

    def claim_name(self, ordinal: int) -> str:
        return f"data-{self.statefulset}-{ordinal}"

    def _payload_path_for(self, ordinal: int) -> Path:
        return self.root / f"{self.claim_name(ordinal)}.json"

    def _state_path_for(self, ordinal: int) -> Path:
        return self.root / f"{self.claim_name(ordinal)}.meta.json"

    def _sample_path_for(self, ordinal: int, token: str) -> Path:
        return self.root / f"{self.claim_name(ordinal)}.sample-{token}.json"

    # -------------------------------------------------------------- persistence

    @staticmethod
    def _serialize(obj: dict) -> str:
        return json.dumps(obj, indent=2, sort_keys=True) + "\n"

    def _write_text_atomic(self, path: Path, text: str) -> None:
        """Write ``text`` and atomically publish it at ``path``.

        The temporary file lives in the same directory, so ``os.replace`` is a
        rename rather than a cross-device copy.  ``fsync`` makes an interrupted
        container restart observe either the old or the new file, never a
        truncated mix.
        """
        tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
        try:
            with open(tmp, "w", encoding="utf-8") as handle:
                handle.write(text)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
        try:
            dir_fd = os.open(path.parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
        finally:
            os.close(dir_fd)

    def _atomic_write_json(self, path: Path, obj: dict) -> None:
        self._write_text_atomic(path, self._serialize(obj))

    def _persist_state(self, vol: Volume) -> None:
        """Persist only the small mutable state file, never the payload."""
        payload_path = vol.payload_path or self._payload_path_for(vol.ordinal)
        if not payload_path.exists():
            # Only reachable for a volume that was never seeded.  Materialise
            # the payload once so the state file always names a real file.
            payload = copy.deepcopy(vol.base_data)
            payload["ordinal"] = vol.ordinal
            self._atomic_write_json(
                payload_path,
                {"claim": vol.claim, "ordinal": vol.ordinal, "data": payload},
            )
            vol.payload_path = payload_path
        state_path = vol.state_path or self._state_path_for(vol.ordinal)
        self._atomic_write_json(
            state_path,
            {
                "version": STATE_VERSION,
                "claim": vol.claim,
                "ordinal": vol.ordinal,
                "payload": payload_path.name,
                "metadata": copy.deepcopy(vol.meta),
                "sample": vol.sample,
            },
        )
        vol.state_path = state_path
        vol.refresh()

    # -------------------------------------------------------------------- load

    @staticmethod
    def _read_payload(path: Path) -> tuple[dict, dict] | None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None
        data = raw.get("data")
        if not isinstance(data, dict):
            return None
        return raw, data

    def _load(self) -> None:
        with self._lock:
            referenced: set[str] = set()

            # 1. State files are authoritative: they name the payload in use
            #    and carry the mount counters.  They are read first so a
            #    payload left over from an older reset is not adopted.
            for state_path in sorted(self.root.glob(f"data-{self.statefulset}-*.meta.json")):
                try:
                    raw = json.loads(state_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                ordinal = raw.get("ordinal")
                payload_name = raw.get("payload")
                if not isinstance(ordinal, int) or not isinstance(payload_name, str):
                    continue
                if Path(payload_name).name != payload_name:
                    continue
                payload = self._read_payload(self.root / payload_name)
                if payload is None:
                    # The state file points at a payload that is gone or
                    # unreadable.  Its counter is not trusted; fall through to
                    # the original single-file layout for this ordinal below.
                    continue
                payload_raw, base = payload
                meta = raw.get("metadata")
                meta = dict(meta) if isinstance(meta, dict) else {}
                try:
                    meta["mounts"] = int(meta.get("mounts", base.get("mounts", 0)))
                except (TypeError, ValueError):
                    meta["mounts"] = 0
                claim = raw.get("claim") or payload_raw.get("claim") or self.claim_name(ordinal)
                self._volumes[ordinal] = Volume(
                    claim=str(claim),
                    ordinal=ordinal,
                    base_data=base,
                    meta=meta,
                    payload_path=self.root / payload_name,
                    state_path=state_path,
                    sample=str(raw.get("sample") or "legacy"),
                )
                referenced.add(payload_name)
                referenced.add(state_path.name)

            # 2. Existing single-file JSON volumes (the original layout) are
            #    used directly.  Their ``mounts``/``last_*`` fields seed the
            #    mutable state, but the order file itself is left untouched.
            prefix = f"data-{self.statefulset}-"
            for path in sorted(self.root.glob(f"{prefix}*.json")):
                name = path.name
                if name.endswith(".meta.json") or ".sample-" in name:
                    continue
                stem = name[len(prefix):-len(".json")]
                if not stem.isdigit():
                    continue
                ordinal = int(stem)
                if ordinal in self._volumes:
                    continue
                payload = self._read_payload(path)
                if payload is None:
                    continue
                payload_raw, base = payload
                claim = payload_raw.get("claim") or self.claim_name(ordinal)
                self._volumes[ordinal] = Volume(
                    claim=str(claim),
                    ordinal=ordinal,
                    base_data=base,
                    meta={
                        key: copy.deepcopy(base[key])
                        for key in MOUNT_FIELDS
                        if key in base
                    },
                    payload_path=path,
                    sample="legacy",
                )
                referenced.add(name)

            self._cleanup_unreferenced(referenced)

    def _cleanup_unreferenced(self, referenced: set[str]) -> None:
        """Remove orphan sample payloads left by an interrupted reset.

        Only the ``.sample-<token>`` files this store creates are removed.
        Digit-named files are never deleted here: a payload the state file
        does not reference may still be the operator's only copy of the old
        orders and is better left in place than destroyed on startup.
        """
        prefix = f"data-{self.statefulset}-"
        for path in self.root.glob(f"{prefix}*.json"):
            if path.name in referenced or ".sample-" not in path.name:
                continue
            try:
                path.unlink()
            except OSError:
                pass

    def _cleanup_ordinal_payloads(self, ordinal: int, keep: Path) -> None:
        claim = self.claim_name(ordinal)
        candidates = [self.root / f"{claim}.json", *self.root.glob(f"{claim}.sample-*.json")]
        for path in candidates:
            if path == keep:
                continue
            try:
                path.unlink()
            except OSError:
                pass

    # ------------------------------------------------------------------ public

    def seed(self, ordinal: int, data: dict) -> Volume:
        """Create the canonical payload if this ordinal has none yet.

        Existing payloads are adopted as-is; they are not rewritten or
        extended.  The mount counter starts at zero for a newly seeded volume
        and is only bumped when a pod attaches.
        """
        with self._lock:
            existing = self._volumes.get(ordinal)
            if existing is not None and existing.payload_path is not None:
                if existing.payload_path.exists():
                    return existing

            payload = copy.deepcopy(dict(data))
            payload["ordinal"] = ordinal
            path = self._payload_path_for(ordinal)
            self._atomic_write_json(
                path,
                {"claim": self.claim_name(ordinal), "ordinal": ordinal, "data": payload},
            )

            if existing is None:
                vol = Volume(
                    self.claim_name(ordinal),
                    ordinal,
                    base_data=payload,
                    meta={"mounts": 0},
                    payload_path=path,
                    sample="seed",
                )
                self._volumes[ordinal] = vol
                return vol

            existing.base_data = payload
            existing.meta = {"mounts": 0}
            existing.payload_path = path
            existing.state_path = None
            existing.sample = "seed"
            existing.refresh()
            return existing

    def replace_sample(self, ordinal: int, data: dict, *, token: str | None = None) -> Volume:
        """Atomically switch one ordinal to a fresh sample payload.

        The new payload is written first, then a state file naming it (with a
        zeroed mount counter) is atomically installed.  If the process stops
        before that final rename, the old state still points at the old
        payload; if it stops after, the new payload and new counter are both
        visible.  A mixed payload/counter pair is never committed.
        """
        with self._lock:
            token = token or secrets.token_hex(6)
            if not SAMPLE_TAG_RE.match(token):
                raise ValueError("sample token contains unsupported characters")
            payload = copy.deepcopy(dict(data))
            payload["ordinal"] = ordinal
            payload_path = self._sample_path_for(ordinal, token)
            self._atomic_write_json(
                payload_path,
                {"claim": self.claim_name(ordinal), "ordinal": ordinal, "data": payload},
            )

            meta = {"mounts": 0}
            state_path = self._state_path_for(ordinal)
            state = {
                "version": STATE_VERSION,
                "claim": self.claim_name(ordinal),
                "ordinal": ordinal,
                "payload": payload_path.name,
                "metadata": copy.deepcopy(meta),
                "sample": token,
            }
            try:
                self._atomic_write_json(state_path, state)
            except BaseException:
                # Keep the old state authoritative; the unreferenced payload
                # is removed on the next load.
                try:
                    payload_path.unlink()
                except OSError:
                    pass
                raise

            existing = self._volumes.get(ordinal)
            if existing is None:
                vol = Volume(
                    self.claim_name(ordinal),
                    ordinal,
                    base_data=payload,
                    meta=meta,
                    payload_path=payload_path,
                    state_path=state_path,
                    sample=token,
                )
                self._volumes[ordinal] = vol
            else:
                vol = existing
                vol.base_data = payload
                vol.meta = meta
                vol.payload_path = payload_path
                vol.state_path = state_path
                vol.sample = token
                # Keep the runtime owner until reset recreates the pods; the
                # persisted state carries no owner, so this only matters if a
                # live reset fails part-way and the process keeps running.
                vol.refresh()
            self._cleanup_ordinal_payloads(ordinal, keep=payload_path)
            return vol

    def get(self, ordinal: int) -> Volume:
        with self._lock:
            vol = self._volumes.get(ordinal)
            if vol is None:
                vol = Volume(
                    self.claim_name(ordinal),
                    ordinal,
                    data={"ordinal": ordinal},
                )
                self._volumes[ordinal] = vol
            return vol

    def attach(self, ordinal: int, pod_uid: str, **metadata) -> Volume:
        """Give the claim to ``pod_uid``, detaching any previous owner.

        Only the small state file is written.  ``metadata`` (``last_writer``,
        ``last_image``, ...) is committed in the same write.
        """
        with self._lock:
            vol = self.get(ordinal)
            changed = False
            if vol.owner is not None and vol.owner != pod_uid:
                vol.owner = None
                vol.generation += 1
                changed = True
            if vol.owner != pod_uid:
                vol.owner = pod_uid
                vol.generation += 1
                try:
                    vol.meta["mounts"] = int(vol.meta.get("mounts", 0)) + 1
                except (TypeError, ValueError):
                    vol.meta["mounts"] = 1
                changed = True
            for key, value in metadata.items():
                if vol.meta.get(key) != value:
                    vol.meta[key] = value
                    changed = True
            vol.refresh()
            if changed:
                self._persist_state(vol)
            return vol

    def detach(self, ordinal: int, pod_uid: str) -> None:
        with self._lock:
            vol = self.get(ordinal)
            if vol.owner == pod_uid:
                vol.owner = None
                vol.generation += 1
                # The persisted state contains no owner, so detaching does not
                # rewrite anything.  It is intentionally a zero-byte write.

    def release_all(self) -> None:
        """Drop every runtime owner, e.g. before rebuilding all pods."""
        with self._lock:
            for vol in self._volumes.values():
                if vol.owner is not None:
                    vol.owner = None
                    vol.generation += 1

    def write(self, ordinal: int, **values) -> Volume:
        """Update persisted mount metadata without touching the payload."""
        with self._lock:
            vol = self.get(ordinal)
            changed = False
            for key, value in values.items():
                if vol.meta.get(key) != value:
                    vol.meta[key] = value
                    changed = True
            vol.refresh()
            if changed and vol.payload_path is not None:
                self._persist_state(vol)
            return vol

    def reset(self) -> None:
        """Delete every file for this StatefulSet (explicit wipe only).

        The drill's reset button does not call this: it uses
        :meth:`replace_sample` per ordinal so a crash halfway cannot leave a
        half-wiped store.  This method exists for tests and explicit cleanup.
        """
        with self._lock:
            for path in self.root.glob(f"data-{self.statefulset}-*"):
                try:
                    if path.is_file():
                        path.unlink()
                except OSError:
                    pass
            self._volumes.clear()

    def snapshot(self) -> dict[int, dict]:
        with self._lock:
            return {o: v.to_dict() for o, v in sorted(self._volumes.items())}
