#!/usr/bin/env python3
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "literature"
OUT.mkdir(exist_ok=True)
DATE = datetime.now(timezone.utc).isoformat()
UA = "RNA-LM-resource-aware-adaptation-literature-search/0.1 (research use)"


def get(url, headers=None, timeout=45):
    req = urllib.request.Request(url, headers={"User-Agent": UA, **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def get_json(url, headers=None):
    return json.loads(get(url, headers=headers).decode("utf-8", errors="replace"))


def arxiv(query, max_results=50):
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({
        "search_query": query, "start": 0, "max_results": max_results,
        "sortBy": "submittedDate", "sortOrder": "descending"})
    root = ET.fromstring(get(url))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    rows = []
    for e in root.findall("a:entry", ns):
        rows.append({
            "source": "arxiv", "id": e.findtext("a:id", default="", namespaces=ns),
            "title": " ".join(e.findtext("a:title", default="", namespaces=ns).split()),
            "published": e.findtext("a:published", default="", namespaces=ns),
            "updated": e.findtext("a:updated", default="", namespaces=ns),
            "summary": " ".join(e.findtext("a:summary", default="", namespaces=ns).split()),
            "authors": [a.findtext("a:name", default="", namespaces=ns) for a in e.findall("a:author", ns)],
            "url": e.findtext("a:id", default="", namespaces=ns),
        })
    return rows


def semantic_scholar(query, limit=50):
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode({
        "query": query, "limit": limit,
        "fields": "title,year,abstract,url,externalIds,openAccessPdf,venue,citationCount"})
    data = get_json(url)
    return [{"source": "semantic_scholar", **x} for x in data.get("data", [])]


def crossref(query, rows=50):
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode({
        "query.bibliographic": query, "rows": rows,
        "filter": "from-pub-date:2023-01-01,until-pub-date:2026-12-31"})
    data = get_json(url)
    out = []
    for x in data.get("message", {}).get("items", []):
        out.append({"source": "crossref", "title": " ".join(x.get("title", [""])[0].split()),
                    "year": x.get("published", {}).get("date-parts", [[None]])[0][0],
                    "venue": " ".join(x.get("container-title", [""])[0].split()),
                    "doi": x.get("DOI"), "url": x.get("URL"),
                    "abstract": x.get("abstract", "")})
    return out


def europe_pmc(query, page_size=100):
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode({
        "query": query, "format": "json", "pageSize": page_size,
        "resultType": "core", "sort": "FIRST_PDATE_D"})
    data = get_json(url)
    return [{"source": "europe_pmc", **x} for x in data.get("resultList", {}).get("result", [])]


def github(query, per_page=50):
    url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode({
        "q": query, "per_page": per_page, "sort": "updated", "order": "desc"})
    data = get_json(url, headers={"Accept": "application/vnd.github+json"})
    return [{"source": "github", **{k: x.get(k) for k in (
        "full_name", "html_url", "description", "stargazers_count", "updated_at", "language", "license")}}
            for x in data.get("items", [])]


def huggingface(kind, query, limit=50):
    url = f"https://huggingface.co/api/{kind}?" + urllib.parse.urlencode({"search": query, "limit": limit})
    data = get_json(url)
    return [{"source": f"huggingface_{kind}", **x} for x in data]


def main():
    arxiv_queries = {
        "peft_vs_full": 'all:"parameter-efficient fine-tuning" AND all:"full fine-tuning"',
        "substitution": 'all:"model substitution" AND (all:"fine-tuning" OR all:"adaptation")',
        "compute_optimal": 'all:"compute" AND all:"fine-tuning" AND (all:"large language model" OR all:"protein" OR all:"RNA")',
        "label_efficiency": 'all:"label efficiency" AND (all:"fine-tuning" OR all:"adaptation")',
        "rna": 'all:"RNA language model" AND (all:"fine-tuning" OR all:"adapter" OR all:"PEFT")',
        "protein": 'all:"protein language model" AND (all:"fine-tuning" OR all:"adapter" OR all:"PEFT")',
    }
    s2_queries = {
        "peft_vs_full": "parameter efficient fine-tuning versus full fine-tuning model size",
        "substitution": "model substitution fine-tuning compute label efficiency",
        "rna": "RNA language model parameter efficient fine-tuning",
        "protein": "protein language model parameter efficient fine-tuning full fine-tuning",
    }
    crossref_queries = {
        "peft_vs_full": "parameter-efficient fine-tuning full fine-tuning comparative study",
        "compute": "compute-efficient fine-tuning large language models",
        "rna": "RNA language model fine-tuning adaptation",
    }
    epmc_queries = {
        "rna": '(TITLE_ABS:"RNA language model" OR TITLE_ABS:"RNA-LM") AND (TITLE_ABS:"fine-tuning" OR TITLE_ABS:"adapter" OR TITLE_ABS:"parameter-efficient")',
        "protein": '(TITLE_ABS:"protein language model") AND (TITLE_ABS:"fine-tuning" OR TITLE_ABS:"adapter" OR TITLE_ABS:"parameter-efficient")',
        "peft": '(TITLE_ABS:"parameter-efficient fine-tuning" OR TITLE_ABS:"PEFT") AND (TITLE_ABS:"full fine-tuning" OR TITLE_ABS:"compute" OR TITLE_ABS:"data efficiency")',
    }
    github_queries = {
        "peft": "parameter efficient fine-tuning full fine-tuning",
        "rna": "RNA language model fine-tuning",
        "rinalmo": "RiNALMo",
        "beacon": "BEACON RNA benchmark",
        "substitution": "model substitution fine-tuning",
    }
    hf_queries = {
        "models": ["rinalmo", "rna-fm", "ernie-rna", "splicebert"],
        "datasets": ["BEACON RNA", "RNAGym", "noncoding RNA family"],
    }
    log = {"started_utc": DATE, "queries": {}, "errors": [], "counts": {}}
    results = []

    def run_group(name, func, queries):
        for label, query in queries.items():
            log["queries"][f"{name}:{label}"] = query
            try:
                rows = func(query)
                results.extend(rows)
                log["counts"][f"{name}:{label}"] = len(rows)
                print(f"{name}:{label} {len(rows)}")
            except Exception as exc:
                log["errors"].append({"group": f"{name}:{label}", "error": repr(exc)})
                print(f"ERROR {name}:{label} {exc!r}")
            time.sleep(1.2)

    run_group("arxiv", arxiv, arxiv_queries)
    run_group("semantic_scholar", semantic_scholar, s2_queries)
    run_group("crossref", crossref, crossref_queries)
    run_group("europe_pmc", europe_pmc, epmc_queries)
    run_group("github", github, github_queries)
    for kind, queries in hf_queries.items():
        for query in queries:
            key = f"huggingface_{kind}:{query}"
            log["queries"][key] = query
            try:
                rows = huggingface(kind, query)
                results.extend(rows)
                log["counts"][key] = len(rows)
                print(f"{key} {len(rows)}")
            except Exception as exc:
                log["errors"].append({"group": key, "error": repr(exc)})
                print(f"ERROR {key} {exc!r}")
            time.sleep(1.2)

    seen = set()
    deduped = []
    for row in results:
        key = (row.get("source"), row.get("id") or row.get("doi") or row.get("url") or row.get("html_url") or row.get("full_name") or row.get("title"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    log["finished_utc"] = datetime.now(timezone.utc).isoformat()
    log["total_raw"] = len(results)
    log["total_deduped"] = len(deduped)
    (OUT / "search_results_20261207.json").write_text(json.dumps(deduped, ensure_ascii=False, indent=2) + "\n")
    (OUT / "search_log_20261207.json").write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"total_raw": len(results), "total_deduped": len(deduped), "errors": len(log["errors"])}, indent=2))


if __name__ == "__main__":
    main()
