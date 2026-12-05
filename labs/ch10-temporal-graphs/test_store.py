"""Sanity checks for bitemporal_store.py. Run: python test_store.py"""
from datetime import date

from bitemporal_store import BitemporalStore

D = date.fromisoformat


def test_repeat_is_a_cheap_exit():
    s = BitemporalStore()
    s.add_fact("Dana Reyes", "cto_of", "Meridian Labs",
               valid_from=D("2025-01-06"), now=D("2026-02-10"))
    verdict = s.add_fact("Dana Reyes", "cto_of", "Meridian Labs",
                         valid_from=D("2025-01-06"), now=D("2026-02-11"))
    assert verdict == "already known" and len(s.rows) == 1


def test_succession_tiles_with_no_gap_and_no_overlap():
    s = BitemporalStore()
    s.add_fact("Dana Reyes", "cto_of", "Meridian Labs",
               valid_from=D("2025-01-06"), now=D("2026-02-10"))
    s.add_fact("Priya Raman", "cto_of", "Meridian Labs",
               valid_from=D("2026-03-16"), now=D("2026-07-08"))
    for day in ("2026-03-15", "2026-03-16", "2026-03-17"):
        holders = [e.subject for e in s.as_of(D(day))]
        assert len(holders) == 1, (day, holders)
    assert len(s.rows) == 3          # nothing was deleted


def test_out_of_order_arrival_closes_the_newcomer():
    s = BitemporalStore()
    s.add_fact("Dana Reyes", "cto_of", "Helio Systems",
               valid_from=D("2026-03-16"), now=D("2026-07-08"))
    s.add_fact("Dana Reyes", "cto_of", "Meridian Labs",
               valid_from=D("2025-01-06"), now=D("2026-07-09"))
    late = s.rows[-1]
    assert late.t_valid_to == D("2026-03-16")
    assert [e.obj for e in s.as_of(D("2026-04-03"))] == ["Helio Systems"]


def test_replay_reproduces_the_april_mistake():
    s = BitemporalStore()
    s.add_fact("Dana Reyes", "cto_of", "Meridian Labs",
               valid_from=D("2025-01-06"), now=D("2026-02-10"))
    s.add_fact("Dana Reyes", "cto_of", "Helio Systems",
               valid_from=D("2026-03-16"), now=D("2026-07-08"))
    april = D("2026-04-03")
    assert [e.obj for e in s.as_believed(april)] == ["Meridian Labs"]
    assert [e.obj for e in s.as_of(april)] == ["Helio Systems"]


def test_write_order_does_not_matter():
    def rows(order):
        s = BitemporalStore()
        s.add_fact("Dana Reyes", "cto_of", "Meridian Labs",
                   valid_from=D("2025-01-06"), now=D("2026-02-10"))
        for who, where in order:
            s.add_fact(who, "cto_of", where,
                       valid_from=D("2026-03-16"), now=D("2026-07-08"))
        return sorted(str(e) for e in s.rows)
    dana = ("Dana Reyes", "Helio Systems")
    priya = ("Priya Raman", "Meridian Labs")
    assert rows([dana, priya]) == rows([priya, dana])


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("ok  ", t.__name__)
    print(f"{len(tests)} passed")
