"""
Clean criterion state machine.

Transitions:
  support  → boost active confidence
  conflict → stage challenger; switch after ≥2 recent conflicts with margin ≥ 0.15
  unclear  → gentle decay on confidence
"""

from __future__ import annotations

# ── Thresholds ────────────────────────────────────────────────────────────────
CONVERGE_THRESHOLD = 0.50   # active.confidence to declare convergence
COLD_START_MIN_CONF = 0.35  # minimum confidence to initialise active criterion
SWITCH_CONFLICTS    = 2     # challenger conflicts needed (within window) to switch
SWITCH_MARGIN       = 0.15  # challenger must exceed active confidence by this
CONFLICT_WINDOW     = 4     # max steps back when counting challenger conflicts
BOOST               = 0.14  # confidence boost per support step
DECAY               = 0.04  # confidence decay per unclear step


class CriterionState:
    """Single active criterion + staged challengers."""

    def __init__(self, reference_dims: list[dict]):
        self._dims = {d["name"]: d for d in reference_dims}
        # active: {name, confidence, step_since}  or None
        self.active: dict | None = None
        # challengers: {name: [{step, confidence}, ...]}
        self._challengers: dict[str, list[dict]] = {}
        # history: list of step summary dicts
        self._history: list[dict] = []

    # ── Public API ────────────────────────────────────────────────────────────

    def update(
        self,
        step: int,
        check: str,         # "support" | "conflict" | "unclear"
        selected: str,      # selected criterion name from LLM
        confidence: float,  # confidence of selected criterion
    ) -> dict:
        """Update state and return a summary dict for logging."""
        action = "no_change"

        if self.active is None:
            if selected in self._dims and confidence >= COLD_START_MIN_CONF:
                self.active = {"name": selected, "confidence": confidence, "step_since": step}
                action = "init_active"
        elif check == "support":
            self.active["confidence"] = min(1.0, self.active["confidence"] + BOOST)
            action = "boosted"
        elif check == "conflict" and selected != self.active["name"]:
            self._record_challenger(step, selected, confidence)
            if self._should_switch(selected, confidence):
                self.active = {"name": selected, "confidence": confidence, "step_since": step}
                self._challengers.pop(selected, None)
                action = "switched"
            else:
                action = "staged_challenger"
        elif check == "unclear":
            self.active["confidence"] = max(0.0, self.active["confidence"] - DECAY)

        rec = {
            "step": step,
            "check": check,
            "selected": selected,
            "confidence": round(confidence, 3),
            "action": action,
            "active_after": self.active["name"] if self.active else None,
            "active_conf_after": round(self.active["confidence"], 3) if self.active else 0.0,
        }
        self._history.append(rec)
        return rec

    def get_best(self) -> dict | None:
        if self.active is None:
            return None
        dim = self._dims.get(self.active["name"], {})
        return {
            "name": self.active["name"],
            "values": dim.get("values", []),
            "confidence": self.active["confidence"],
        }

    def is_converged(self) -> bool:
        return (
            self.active is not None
            and self.active["confidence"] >= CONVERGE_THRESHOLD
        )

    def snapshot(self) -> dict:
        return {
            "active": dict(self.active) if self.active else None,
            "challengers": {
                name: recs[-3:]
                for name, recs in self._challengers.items()
            },
        }

    def manual_confirm(self, criterion_name: str, confidence: float = 1.0) -> None:
        """
        User manually confirms the organizing criterion.
        Overrides whatever the tracker inferred.
        """
        step = self._history[-1]["step"] if self._history else 0
        self.active = {"name": criterion_name, "confidence": confidence, "step_since": step}
        self._challengers = {}

    def reset(self) -> None:
        self.active = None
        self._challengers = {}
        self._history = []

    # ── Formatting for prompt ─────────────────────────────────────────────────

    def format_state(self) -> str:
        if self.active is None:
            return "active: none  (cold start — no prior evidence)"
        lines = [
            f"active: {self.active['name']} ({self.active['confidence']:.0%})"
            f"  since step {self.active['step_since']}"
        ]
        if self._challengers:
            parts = []
            for name, recs in sorted(self._challengers.items(),
                                     key=lambda kv: -len(kv[1])):
                n = len(recs)
                last_conf = recs[-1]["confidence"]
                parts.append(f"{name} (×{n} conflict, last conf {last_conf:.2f})")
            lines.append(f"challengers: {', '.join(parts)}")
        return "\n".join(lines)

    def format_history(self, limit: int = 3) -> str:
        recent = self._history[-limit:] if self._history else []
        if not recent:
            return "(no history yet)"
        lines = []
        for r in recent:
            lines.append(
                f"step {r['step']}: {r['check']} → {r['selected']}"
                f" (conf {r['confidence']:.2f})"
                f"  active={r['active_after'] or '—'}"
            )
        return "\n".join(lines)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _record_challenger(self, step: int, name: str, confidence: float) -> None:
        self._challengers.setdefault(name, []).append(
            {"step": step, "confidence": confidence}
        )

    def _should_switch(self, challenger_name: str, challenger_conf: float) -> bool:
        if self.active is None:
            return True
        recs = self._challengers.get(challenger_name, [])
        # Count conflicts for this challenger within CONFLICT_WINDOW steps
        latest_step = recs[-1]["step"] if recs else 0
        recent = [r for r in recs if r["step"] >= latest_step - CONFLICT_WINDOW]
        if len(recent) < SWITCH_CONFLICTS:
            return False
        margin = challenger_conf - self.active["confidence"]
        return margin >= SWITCH_MARGIN
