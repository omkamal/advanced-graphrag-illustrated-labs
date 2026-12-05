"""Write the lab corpus: 24 invented contracts and one group memo.

Everything is generated from a table of records with a fixed random
seed, so the corpus, the ground truth (data/records.json) and the
gold answers (data/questions.json) always agree with one another.
No language model is used here.

    python make_corpus.py
"""
import json
import pathlib
import random

HERE = pathlib.Path(__file__).parent
OUT = HERE / "data"
US = "Tessera Freight"

PARTIES = [
    "Aldgate Robotics", "Brightwater Foods", "Corvus Packaging",
    "Dunmore Cold Chain", "Eastfield Tyres", "Fenwick Customs",
    "Greyling Software", "Hollis Warehousing", "Ironbridge Fuel",
    "Juniper Insurance", "Kelso Telematics", "Larkhill Staffing",
    "Mossgate Pallets", "Northgate Leasing", "Oakhurst Security",
    "Pendle Analytics", "Quarry Lane Repairs", "Redfern Couriers",
    "Stanmore Cloud", "Thornbury Signage", "Upwell Scanners",
    "Varley Forklifts", "Westcombe Cleaning", "Yarrow Maps",
]
TYPES = ["supply agreement", "services agreement",
         "software licence", "equipment lease"]
LAWS = ["England and Wales", "the Netherlands", "Germany",
        "New York", "Singapore"]
COVERS = ["data breaches", "intellectual property claims",
          "product defects", "personal injury"]
TRIGGERS = ["insolvency", "change of control",
            "material breach", "convenience"]
PARENTS = {
    "Orion Holdings": ["Corvus Packaging", "Greyling Software",
                       "Kelso Telematics", "Stanmore Cloud",
                       "Upwell Scanners"],
    "Halden Group": ["Dunmore Cold Chain", "Hollis Warehousing",
                     "Mossgate Pallets", "Varley Forklifts"],
    "Marlow Capital": ["Juniper Insurance", "Northgate Leasing",
                       "Pendle Analytics"],
}


def make_records() -> list[dict]:
    rng = random.Random(13)
    recs = []
    for i, party in enumerate(PARTIES, start=1):
        trig = ["material breach"]
        trig += [t for t in ("insolvency", "change of control",
                             "convenience") if rng.random() < 0.45]
        indemnifier = party if rng.random() < 0.7 else US
        recs.append({
            "id": f"TF-{i:03d}",
            "party": party,
            "type": rng.choice(TYPES),
            "law": rng.choice(LAWS),
            "year": rng.choice([2022, 2023, 2024, 2025]),
            "term_years": rng.choice([1, 2, 3, 5]),
            "notice_days": rng.choice([30, 45, 60, 90, 120]),
            "cap_eur": rng.choice([250, 500, 750, 1000, 2000,
                                   5000]) * 1000,
            "indemnifier": indemnifier,
            "indemnified": US if indemnifier == party else party,
            "covers": rng.choice(COVERS),
            "indemnity_survives": rng.random() < 0.5,
            "conf_years": rng.choice([2, 3, 5, 7]),
            "triggers": sorted(trig),
        })
    return recs


def contract_text(r: dict, rng: random.Random) -> str:
    cap = f"EUR {r['cap_eur']:,}"
    trig = {
        "material breach": "a material breach that is not cured "
                           "within thirty days of written notice",
        "insolvency": "the insolvency of the other party",
        "change of control": "a change of control of the other "
                             "party",
        "convenience": "its own convenience, without giving a "
                       "reason",
    }
    reasons = [trig[t] for t in r["triggers"]]
    if len(reasons) > 1:
        reason_text = ", ".join(reasons[:-1]) + " or " + reasons[-1]
    else:
        reason_text = reasons[0]
    surv = ("This indemnity survives termination of the agreement."
            if r["indemnity_survives"] else
            "This indemnity ends when the agreement terminates.")
    a = "an" if r["type"][0] in "aeiou" else "a"
    opening = rng.choice([
        "This {type} (reference {id}) is made between {us} and "
        "{party}.",
        "Agreement {id}: {a} {type} between {us} and {party}.",
        "{us} and {party} enter into this {type}, reference {id}.",
    ]).format(us=US, a=a, **r)
    filler = rng.choice([
        "Invoices are payable within thirty days of receipt.",
        "Each party will name a contract manager within ten days.",
        "Notices must be sent in writing to the registered office.",
        "Neither party may assign this agreement without consent.",
    ])
    lines = [
        opening,
        f"It takes effect on 1 March {r['year']} and runs for an "
        f"initial term of {r['term_years']} "
        f"year{'s' if r['term_years'] > 1 else ''}.",
        filler,
        f"Either party may terminate on {r['notice_days']} days' "
        f"written notice for {reason_text}.",
        f"{r['indemnifier']} shall indemnify {r['indemnified']} "
        f"against losses arising from {r['covers']}. {surv}",
        f"The total liability of each party under this agreement "
        f"is capped at {cap}.",
        f"Confidentiality obligations continue for "
        f"{r['conf_years']} years after termination.",
        f"This agreement is governed by the law of {r['law']}.",
    ]
    return "\n".join(lines) + "\n"


def memo_text() -> str:
    lines = ["Group structure memo, prepared for the legal team of "
             f"{US}.", ""]
    for parent, subs in PARENTS.items():
        names = ", ".join(subs[:-1]) + " and " + subs[-1]
        lines.append(f"{names} are wholly owned subsidiaries of "
                     f"{parent}.")
    lines.append("All other counterparties are independent "
                 "companies.")
    return "\n".join(lines) + "\n"


ADJ = {"Germany": "German", "the Netherlands": "Dutch",
       "England and Wales": "English", "Singapore": "Singapor",
       "New York": "New York"}


def adj(law: str) -> str:
    """Gold for a law: the place or its adjective ("a|b")."""
    return law.replace("the ", "") + "|" + ADJ[law]


def names(rs: list[dict]) -> list[str]:
    return sorted(r["party"] for r in rs)


def make_questions(recs: list[dict]) -> list[dict]:
    by = {r["party"]: r for r in recs}
    orion = set(PARENTS["Orion Holdings"])
    dutch = [r for r in recs if r["law"] == "the Netherlands"]
    top_cap = max(r["cap_eur"] for r in dutch)
    top_dutch = names([r for r in dutch if r["cap_eur"] == top_cap])
    lo = min(recs, key=lambda r: (r["cap_eur"], r["party"]))
    hi = max(recs, key=lambda r: (r["cap_eur"], r["party"]))
    lows = names([r for r in recs if r["cap_eur"] == lo["cap_eur"]])
    highs = names([r for r in recs if r["cap_eur"] == hi["cap_eur"]])
    count = lambda key: {v: sum(1 for r in recs if r[key] == v)
                         for v in sorted({r[key] for r in recs})}
    trig_count = {t: sum(1 for r in recs if t in r["triggers"])
                  for t in TRIGGERS}
    law_count = count("law")
    top_law = max(law_count, key=law_count.get)
    type_count = count("type")
    qs = [
        # --- lookup: one clause of one contract ---
        ("L1", "lookup", "What notice period applies to terminating "
         "the agreement with Corvus Packaging?",
         "any", [f"{by['Corvus Packaging']['notice_days']} days"]),
        ("L2", "lookup", "Which law governs the agreement with "
         "Brightwater Foods?",
         "any", [adj(by["Brightwater Foods"]["law"])]),
        ("L3", "lookup", "What is the liability cap in the "
         "agreement with Aldgate Robotics?",
         "any", [f"{by['Aldgate Robotics']['cap_eur']:,}"]),
        ("L4", "lookup", "For how many years does confidentiality "
         "continue after the agreement with Pendle Analytics ends?",
         "any", [f"{by['Pendle Analytics']['conf_years']} years"]),
        # --- relational: join or filter across contracts ---
        ("R1", "relational", "Which counterparties must indemnify "
         f"{US} against data breaches?",
         "set", names([r for r in recs
                       if r["covers"] == "data breaches"
                       and r["indemnifier"] == r["party"]])),
        ("R2", "relational", "Which agreements with subsidiaries "
         "of Orion Holdings can be terminated for a change of "
         "control? Name the counterparties.",
         "set", names([r for r in recs if r["party"] in orion
                       and "change of control" in r["triggers"]])),
        ("R3", "relational", "Which counterparty has the highest "
         "liability cap among the agreements governed by Dutch "
         "law?",
         "set", top_dutch),
        ("R4", "relational", "Which counterparties owe "
         f"{US} an indemnity that survives termination, in an "
         "agreement with a notice period shorter than 60 days?",
         "set", names([r for r in recs
                       if r["indemnifier"] == r["party"]
                       and r["indemnity_survives"]
                       and r["notice_days"] < 60])),
        # --- overview: the whole portfolio ---
        ("O1", "overview", "Across the whole portfolio, how many "
         "agreements can be terminated for convenience?",
         "any", [str(trig_count["convenience"])]),
        ("O2", "overview", "Which governing law is the most common "
         "across the portfolio, and how many agreements use it?",
         "all", [adj(top_law), str(law_count[top_law])]),
        ("O3", "overview", "Across all agreements, which "
         "counterparties have the lowest liability cap and which "
         "have the highest?",
         "set", sorted(set(lows + highs))),
        ("O4", "overview", "How many agreements of each type "
         "(supply, services, software licence, equipment lease) "
         "are in the portfolio?",
         "all", [f"{k.split()[0]}:{v}"
                 for k, v in type_count.items()]),
    ]
    return [dict(id=a, type=b, question=c, check=d, gold=e)
            for a, b, c, d, e in qs]


def main() -> None:
    recs = make_records()
    rng = random.Random(7)
    cdir = OUT / "contracts"
    cdir.mkdir(parents=True, exist_ok=True)
    for r in recs:
        (cdir / f"{r['id']}.txt").write_text(contract_text(r, rng))
    (cdir / "group-memo.txt").write_text(memo_text())
    (OUT / "records.json").write_text(json.dumps(
        {"us": US, "parents": PARENTS, "contracts": recs}, indent=1))
    qs = make_questions(recs)
    (OUT / "questions.json").write_text(json.dumps(qs, indent=1))
    words = sum(len(p.read_text().split())
                for p in cdir.glob("*.txt"))
    print(f"wrote {len(recs)} contracts and 1 memo, {words} words")
    for q in qs:
        print(q["id"], q["type"], "gold:", q["gold"])


if __name__ == "__main__":
    main()
