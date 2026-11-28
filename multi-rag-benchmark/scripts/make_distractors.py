"""Generate SYNTHETIC distractor documents (same vocabulary, different rules) so retrieval has to discriminate.
Deterministic (seeded). Gold-source documents are never touched."""
import random
from pathlib import Path
random.seed(42)
OUT = Path("data/raw/distractors"); OUT.mkdir(parents=True, exist_ok=True)
SPEC = {
 "tax": dict(kind="Section", head="circular", auth="Synthetic Tax Board",
   topics=["Input Tax Credit on capital goods", "Input Tax Credit reversal", "Time limit for refund claims", "Input Service Distributor registration",
           "E-invoicing for exports", "E-way bill validity", "Retrospective amendment of valuation rules", "Prospective change to composition scheme"],
   rules=["A registered taxpayer may claim credit only if the recipient has received the goods and the return is filed.",
          "The claim must be made on or before the due date of the March return following the financial year.",
          "Units sharing the same registration may receive distributed credit; units with a different registration may not.",
          "Taxpayers with turnover above {n} crore rupees must issue e-invoices from {d}.",
          "The Board clarifies, with retrospective effect from {d}, that the earlier circular applies to all pending assessments."]),
 "grc": dict(kind="Clause", head="circular", auth="Synthetic Reserve Authority",
   topics=["Customer due diligence for legal entities", "Periodic KYC updation for medium-risk customers", "Cash transaction reporting", "Beneficial ownership identification",
           "Record retention", "Sanctions screening", "Suspicious transaction escalation to the compliance officer", "Penalty for record-keeping failure"],
   rules=["Regulated entities must verify the identity of the customer before opening the account.",
          "Medium-risk customers must have KYC records updated at least every {n} years.",
          "A report must be filed with the Financial Intelligence Unit within {n} days of the event.",
          "Failure to comply may attract a monetary penalty as specified in Schedule {s} of the Synthetic Rules.",
          "Records must be retained for {n} years after the end of the business relationship."]),
 "deals": dict(kind="Clause", head="spa", auth="Gamma Capital / Delta Works",
   topics=["Indemnity for tax liabilities", "Survival of fundamental warranties", "Material Adverse Change definition", "Conditions precedent to completion",
           "Escrow and retention", "Non-compete covenant", "Limitation of liability", "Regulatory approvals"],
   rules=["The Sellers shall indemnify the Buyer against losses from breach, subject to a cap of {n} percent of the purchase price.",
          "Warranties survive for {n} months after completion; tax warranties survive for {n} years.",
          "The Buyer may terminate if an event reduces consolidated EBITDA by more than {n} percent.",
          "Completion is conditional on approvals required under applicable investment rules.",
          "An amount of {n} percent of the price shall be retained in escrow for 12 months."]),
}
for area, s in SPEC.items():
    for d in range(1, 9):
        lines = [f"# SYNTHETIC DISTRACTOR - not real law", f"authority: {s['auth']} {d} | document_type: {s['head']} | effective_date: 202{random.randint(2,5)}-0{random.randint(1,9)}-01", ""]
        for c in range(1, 7):
            t = random.choice(s["topics"])
            r = random.choice(s["rules"]).format(n=random.choice([3, 7, 10, 12, 15, 30, 60]), d=f"202{random.randint(2,5)}-0{random.randint(1,9)}-01", s=random.choice("BCDE"))
            lines += [f"{s['kind']} {c}. {t}", r, ""]
        (OUT / f"{area}_synthetic_distractor_{d:02d}.md").write_text("\n".join(lines))
print("ok")
