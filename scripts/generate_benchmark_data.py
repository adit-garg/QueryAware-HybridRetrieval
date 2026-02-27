from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def money_pair(base: float) -> tuple[int, int]:
    whole = int(base)
    frac = int(round((base - whole) * 100))
    return whole, frac


def make_docs(n_docs: int, seed: int) -> list[dict]:
    rng = random.Random(seed)

    companies = [
        "Atlas", "Beacon", "Cobalt", "Delta", "Equinox", "Falcon", "Granite", "Helios",
        "Ionis", "Juniper", "Keystone", "Lumina", "Meridian", "Nimbus", "Orion", "Pioneer",
        "Quasar", "Redwood", "Solstice", "Titan", "Umbra", "Vantage", "Westlake", "Xenon",
    ]
    sectors = [
        "semiconductor", "fintech", "healthcare", "cloud", "logistics", "energy", "retail",
        "biotech", "cybersecurity", "media", "industrial", "telecom",
    ]
    regions = ["North America", "Europe", "APAC", "Latin America", "Middle East", "Africa"]
    reasons = [
        "AI infrastructure expansion",
        "data center upgrades",
        "regulatory compliance programs",
        "international market expansion",
        "new product launches",
        "supply chain normalization",
        "sales and marketing scale-up",
        "R&D headcount growth",
        "platform modernization",
        "acquisition integration costs",
        "cybersecurity hardening",
        "customer support investments",
    ]
    products = [
        "enterprise analytics suite",
        "payments orchestration platform",
        "clinical data pipeline",
        "edge compute toolkit",
        "inventory forecasting service",
        "grid optimization software",
        "retail personalization engine",
        "genomics interpretation stack",
        "security operations platform",
        "ad planning system",
    ]
    risks = [
        "currency volatility",
        "component lead-time uncertainty",
        "seasonal demand variability",
        "regulatory review cycles",
        "contract renewal concentration",
        "elevated freight costs",
    ]

    docs: list[dict] = []
    for i in range(1, n_docs + 1):
        year = 2016 + ((i - 1) % 10)
        quarter = ((i - 1) % 4) + 1

        company = companies[(i - 1) % len(companies)]
        sector = sectors[(i + 3) % len(sectors)]
        region = regions[(i + 5) % len(regions)]
        reason = reasons[(i + 7) % len(reasons)]
        product = products[(i + 11) % len(products)]
        risk = risks[(i + 13) % len(risks)]

        rev = 8.0 + (i % 120) * 0.22 + rng.uniform(0.01, 0.99)
        yoy = -3 + (i * 7) % 32
        gross_margin = 28 + (i * 3) % 29
        op_margin = 8 + (i * 5) % 24

        next_low = rev + 0.8 + (i % 4) * 0.3
        next_high = next_low + 1.1 + (i % 3) * 0.2

        cfo = 0.12 * rev + ((i % 5) * 0.08)
        buyback = (i % 7) * 0.15
        capex = 0.10 * rev + ((i % 6) * 0.05)
        enterprise_share = 40 + (i * 2) % 35
        smb_share = 100 - enterprise_share
        renewal = 82 + (i * 3) % 15
        nrr = 96 + (i * 2) % 20
        backlog = 1.40 * rev + ((i % 9) * 0.25)
        dso = 38 + (i % 14)
        churn = 2 + (i % 5)
        incidents = 9 + (i % 11)
        sla = 97 + (i % 3)
        partners = 120 + (i % 80)
        pipeline_cov = 1.8 + (i % 7) * 0.3
        headcount = 4200 + (i % 900)
        attrition = 6 + (i % 7)

        rw, rf = money_pair(rev)
        lw, lf = money_pair(next_low)
        hw, hf = money_pair(next_high)
        cw, cf = money_pair(cfo)
        bw, bf = money_pair(buyback)
        xw, xf = money_pair(capex)
        gw, gf = money_pair(backlog)

        text = (
            f"In Q{quarter} {year}, Company {company} published a detailed operating review for its {sector} business. "
            f"The report covered commercial performance in {region}, channel mix changes, pricing discipline, and backlog conversion. "
            f"Management highlighted that the flagship {product} moved from pilot deployments to scaled production contracts across regulated customers. "
            f"The document also included commentary on customer retention, upsell motion, implementation timelines, and partner-enabled distribution. "
            f"Revenue for the quarter was ${rw}.{rf:02d} billion, representing {yoy}% year-over-year growth, while gross margin reached {gross_margin}%. "
            f"Operating margin was {op_margin}% as teams prioritized execution quality over short-term spend suppression. "
            f"Operating expense pressure was primarily linked to {reason}, and leadership noted this spend was front-loaded to support multi-year efficiency gains. "
            f"Risk factors included {risk}, but management stated that demand indicators and renewal pipeline remained resilient through the period. "
            f"For the next quarter, the company guided revenue between ${lw}.{lf:02d} and ${hw}.{hf:02d} billion under current visibility assumptions. "
            f"The finance section reported operating cash flow of ${cw}.{cf:02d} billion, buybacks of ${bw}.{bf:02d} billion, and capital expenditure of ${xw}.{xf:02d} billion. "
            f"Customer mix remained balanced with enterprise at {enterprise_share}% and SMB at {smb_share}%, while renewal rates held near {renewal}%. "
            f"Management reported net revenue retention of {nrr}%, reflecting expansion in multi-product accounts and lower logo churn. "
            f"Total backlog ended the quarter at ${gw}.{gf:02d} billion, giving visibility into phased conversions over upcoming periods. "
            f"The collections team reported days sales outstanding of {dso} days and no material deterioration in customer payment behavior. "
            f"Operationally, engineering teams reduced incident recovery time, improved release stability, and increased automation coverage in production. "
            f"Commercial teams emphasized disciplined discounting and partner enablement to protect margin while sustaining win rates in competitive deals. "
            f"The customer success organization reported logo churn of {churn}% and maintained service-level adherence near {sla}%. "
            f"Platform operations tracked {incidents} priority incidents during the quarter and highlighted measurable reductions in customer-impact duration. "
            f"Partner ecosystems expanded to {partners} active implementation and resale relationships, improving regional execution depth. "
            f"Sales leadership described pipeline coverage at approximately {pipeline_cov:.1f}x of quarterly targets entering the next planning cycle. "
            f"Workforce levels ended the period at roughly {headcount} employees with annualized attrition near {attrition}%. "
            f"Product teams shipped updates across data ingestion, governance controls, and observability tooling to improve enterprise adoption confidence. "
            f"Regional operations noted incremental demand from regulated industries, especially accounts requiring auditability and deployment reliability. "
            f"Leadership discussed pricing architecture updates, emphasizing value-based packaging and tighter alignment between usage and contract tiers. "
            f"Forecast confidence was supported by renewal visibility, partner contribution quality, and reduced implementation cycle variance. "
            f"Management reiterated a bias toward durable execution, balancing near-term efficiency with long-term product and distribution capacity. "
            f"Leadership reiterated that product velocity, platform reliability, and disciplined go-to-market investments should support durable growth."
        )

        docs.append({
            "doc_id": f"doc_{i:04d}",
            "text": text,
            "meta": {
                "company": company,
                "quarter": quarter,
                "year": year,
                "sector": sector,
                "region": region,
            },
            "facts": {
                "revenue": f"${rw}.{rf:02d} billion",
                "yoy": yoy,
                "gross_margin": gross_margin,
                "op_margin": op_margin,
                "reason": reason,
                "guidance": f"${lw}.{lf:02d} to ${hw}.{hf:02d} billion",
            },
        })

    return docs


def make_queries(docs: list[dict], n_queries: int) -> list[dict]:
    queries: list[dict] = []

    for i in range(1, n_queries + 1):
        doc = docs[(i - 1) % len(docs)]
        doc_id = doc["doc_id"]
        meta = doc["meta"]
        facts = doc["facts"]

        qtype = i % 4
        if qtype == 0:
            question = (
                f"What revenue and year-over-year growth did Company {meta['company']} report in Q{meta['quarter']} {meta['year']}?"
            )
            answer = (
                f"Company {meta['company']} reported revenue of {facts['revenue']} with {facts['yoy']}% year-over-year growth."
            )
        elif qtype == 1:
            question = (
                f"What gross margin and operating margin did Company {meta['company']} report in Q{meta['quarter']} {meta['year']}?"
            )
            answer = (
                f"Company {meta['company']} reported gross margin of {facts['gross_margin']}% and operating margin of {facts['op_margin']}%."
            )
        elif qtype == 2:
            question = (
                f"What caused operating expense pressure for Company {meta['company']} in Q{meta['quarter']} {meta['year']}?"
            )
            answer = (
                f"Operating expense pressure was primarily linked to {facts['reason']}."
            )
        else:
            question = (
                f"What next-quarter revenue guidance range did Company {meta['company']} provide in Q{meta['quarter']} {meta['year']}?"
            )
            answer = (
                f"Company {meta['company']} guided next-quarter revenue between {facts['guidance']}."
            )

        queries.append(
            {
                "id": f"q{i:04d}",
                "question": question,
                "answer": answer,
                "relevant_doc_ids": [doc_id],
            }
        )

    return queries


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate long-document benchmark data for RAG experiments")
    parser.add_argument("--docs", default="data/docs.jsonl")
    parser.add_argument("--queries", default="data/benchmark.jsonl")
    parser.add_argument("--n-docs", type=int, default=3000)
    parser.add_argument("--n-queries", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    docs = make_docs(args.n_docs, args.seed)
    queries = make_queries(docs, args.n_queries)

    write_jsonl(Path(args.docs), docs)
    write_jsonl(Path(args.queries), queries)

    print(f"Wrote {len(docs)} docs to {args.docs}")
    print(f"Wrote {len(queries)} queries to {args.queries}")


if __name__ == "__main__":
    main()
