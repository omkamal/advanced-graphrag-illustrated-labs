"""A bitemporal edge store in plain Python. Chapter 10, lab part (a).

Four fields on every edge, two clocks, half-open intervals, and a write
path that closes a contradicted edge instead of deleting it. No LLM, no
database: the contradiction test is a hand-written rule, so nothing is
hidden. Standard library only.
"""
from dataclasses import dataclass, replace
from datetime import date


# --- listing 1: the edge and the half-open test ---------------------------
@dataclass
class Edge:
    subject: str
    relation: str
    obj: str
    t_valid_from: date             # world: when the fact became true
    t_valid_to: date | None        # world: when it stopped; None = still true
    t_ingested: date               # ledger: when this row was written
    t_expired: date | None = None  # ledger: when we stopped asserting it

    def triple(self):
        return (self.subject, self.relation, self.obj)


def covers(start, end, t):
    """Half-open test [start, end): an empty end means 'no end yet'."""
    return start <= t and (end is None or t < end)


def overlaps(a, b):
    """Do the validity intervals of two edges share at least one instant?"""
    a_first = a.t_valid_to is not None and a.t_valid_to <= b.t_valid_from
    b_first = b.t_valid_to is not None and b.t_valid_to <= a.t_valid_from
    return not (a_first or b_first)


# --- listing 2: the write path ---------------------------------------------
# Relations where a subject holds one object at a time, and the reverse:
# one person is CTO of one company, and one company has one CTO.
ONE_AT_A_TIME = {"cto_of"}


class BitemporalStore:
    def __init__(self):
        self.rows: list[Edge] = []

    def _open(self):
        """Rows the ledger still stands behind."""
        return [e for e in self.rows if e.t_expired is None]

    def _close(self, old, at, now):
        """Close, never delete: retire the old row, append a closed copy."""
        old.t_expired = now                    # the belief ends (ledger)
        self.rows.append(replace(              # the fact ends (world)
            old, t_valid_to=at, t_ingested=now, t_expired=None))

    def add_fact(self, subject, relation, obj, valid_from, now,
                 valid_to=None):
        new = Edge(subject, relation, obj, valid_from, valid_to, now)
        closed = 0
        for old in self._open():
            if old.relation != relation or not overlaps(old, new):
                continue                       # the periods do not collide
            if old.triple() == new.triple():
                return "already known"         # cheap exit: a repeat
            one_end = (old.subject == subject) != (old.obj == obj)
            if relation in ONE_AT_A_TIME and one_end:
                if old.t_valid_from < new.t_valid_from:
                    self._close(old, at=new.t_valid_from, now=now)
                    closed += 1
                else:                          # an older fact arrived late
                    new.t_valid_to = old.t_valid_from
        self.rows.append(new)
        return f"added, closed {closed} older edge(s)"

    def retract(self, subject, relation, obj, valid_to, now):
        """The fact ended and nothing replaced it."""
        for old in self._open():
            if old.triple() == (subject, relation, obj):
                if old.t_valid_to is None:
                    self._close(old, at=valid_to, now=now)

    def correct(self, subject, relation, obj, now):
        """It was never true: stop asserting it; the world gets no end."""
        for old in self._open():
            if old.triple() == (subject, relation, obj):
                old.t_expired = now

    # --- listing 3: the read path ------------------------------------------
    def as_of(self, t_event, t_ledger=date.max):
        """What was true at t_event, judged by what the ledger held at
        t_ledger. The default, date.max, means 'all we know today'."""
        return [e for e in self.rows
                if covers(e.t_valid_from, e.t_valid_to, t_event)
                and covers(e.t_ingested, e.t_expired, t_ledger)]

    def as_believed(self, t_ledger, t_event=None):
        """What the store asserted on t_ledger about t_event (default:
        about that same day). A faithful replay, mistakes included."""
        return self.as_of(t_event or t_ledger, t_ledger)


def show(d):
    return "--" if d is None else d.isoformat()


def dump(rows, title, ledger=False):
    print(title)
    if not rows:
        print("  (nothing)")
    for e in rows:
        line = (f"  {e.subject:<14}{e.relation:<8}{e.obj:<15}"
                f"world [{show(e.t_valid_from)}, {show(e.t_valid_to)})")
        if ledger:
            line += (f"\n{'':<39}"
                     f"ledger [{show(e.t_ingested)}, {show(e.t_expired)})")
        print(line)
