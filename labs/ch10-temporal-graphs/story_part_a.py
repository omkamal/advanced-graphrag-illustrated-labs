"""Chapter 10, lab part (a): the Dana Reyes story on the plain store."""
from datetime import date

from bitemporal_store import BitemporalStore, dump

D = date.fromisoformat
store = BitemporalStore()

# --- listing 4: the story, then four questions ------------------------------
# 10 Feb 2026: the assistant indexes the Meridian Labs wiki.
store.add_fact("Dana Reyes", "cto_of", "Meridian Labs",
               valid_from=D("2025-01-06"), now=D("2026-02-10"))

# 3 Apr 2026: a new hire asks who runs technology at Meridian.
dump(store.as_of(D("2026-04-03"), t_ledger=D("2026-04-03")),
     "Asked on 3 April, answered from the February index:")

# 8 Jul 2026: the assistant finally reads the March announcement.
for who, where in [("Dana Reyes", "Helio Systems"),
                   ("Priya Raman", "Meridian Labs")]:
    verdict = store.add_fact(who, "cto_of", where,
                             valid_from=D("2026-03-16"), now=D("2026-07-08"))
    print(f"add_fact({who} -> {where}): {verdict}")

dump(store.rows, "\nThe whole store after the July write:", ledger=True)

dump(store.as_of(D("2026-12-04")), "\nQ1  What is true now?")
dump(store.as_of(D("2026-04-03")), "\nQ2  What was true on 3 April?")
dump(store.as_believed(D("2026-04-03")),
     "\nQ3  What did we believe on 3 April?")
dump(store.as_believed(D("2026-04-03"), t_event=D("2026-03-20")),
     "\nQ4  On 3 April, what did we believe about 20 March?")
dump(store.as_of(D("2026-03-16")),
     "\nThe handover instant itself, 16 March:")
