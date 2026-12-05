"""Chapter 10, lab part (a): correction, retraction and advance notice."""
from datetime import date

from bitemporal_store import BitemporalStore, dump

D = date.fromisoformat
store = BitemporalStore()

# --- listing 5: the other ways a fact changes -------------------------------
# CORRECTION. The extractor misread an org chart on 10 Feb; a reviewer
# flags it on 24 Feb. Dana was never VP of Engineering.
store.add_fact("Dana Reyes", "vp_eng", "Meridian Labs",
               valid_from=D("2025-01-06"), now=D("2026-02-10"))
store.correct("Dana Reyes", "vp_eng", "Meridian Labs", now=D("2026-02-24"))
dump(store.as_believed(D("2026-02-15")), "Believed on 15 Feb:")
dump(store.as_of(D("2026-02-15")), "True on 15 Feb, as we know it today:")

# RETRACTION, silent. A 90-day handover badge issued on 16 March. Its end
# is known the day it starts, so the edge is born with t_valid_to filled.
store.add_fact("Dana Reyes", "badge", "Meridian Labs",
               valid_from=D("2026-03-16"), valid_to=D("2026-06-14"),
               now=D("2026-07-08"))
dump(store.as_of(D("2026-06-13")), "\nTrue on 13 Jun:")
dump(store.as_of(D("2026-06-14")), "True on 14 Jun:")

# ADVANCE NOTICE. On 8 July Helio says Dana joins its board on 1 Sep.
store.add_fact("Dana Reyes", "board", "Helio Systems",
               valid_from=D("2026-09-01"), now=D("2026-07-08"))
dump(store.as_of(D("2026-08-01")), "\nTrue on 1 Aug (known, not yet true):")
dump(store.as_of(D("2026-09-01")), "True on 1 Sep:")

# RETRACTION, announced. Meridian closes its Lisbon office on 30 Sep;
# the notice is read on 2 Oct. The fact ends and nothing replaces it.
store.add_fact("Meridian Labs", "office", "Lisbon",
               valid_from=D("2019-05-01"), now=D("2026-02-10"))
store.retract("Meridian Labs", "office", "Lisbon",
              valid_to=D("2026-09-30"), now=D("2026-10-02"))
dump(store.as_of(D("2026-09-29")), "\nTrue on 29 Sep:")
dump(store.as_of(D("2026-09-30")), "True on 30 Sep:")

print(f"\nRows written: {len(store.rows)}   rows deleted: 0")
