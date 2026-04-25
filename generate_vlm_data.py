"""
Generate website-ready datasets for the VLM Big Data visualization project.

This script downloads OpenCompass/OpenVLM leaderboard JSON data, then creates:

1. data.csv
   One row per model, with cleaned high-level skill scores.
   Used for ranking charts, heatmaps, scatter plots, and overview dashboard.

2. details.json
   Nested benchmark/subcategory data for model drill-down visualizations.
   Used for model detail cards, radar charts, and subscore bar charts.

3. family_summary.json
   Aggregated family-level averages.
   Used for model-family comparison charts.

4. timeline.csv
   One row per model with release date/year and average score.
   Used for release timeline visualizations.

Run:
    python3 generate_vlm_data.py

Outputs:
    data.csv
    details.json
    family_summary.json
    timeline.csv
"""

import csv
import json
import re
from collections import defaultdict
from datetime import datetime
from statistics import mean
from urllib.request import Request, urlopen

URL = "http://opencompass.openxlab.space/assets/OpenVLM.json"

OUT_CSV = "data.csv"
OUT_DETAILS = "details.json"
OUT_FAMILY = "family_summary.json"
OUT_TIMELINE = "timeline.csv"

SKILL_GROUPS = {
    "generalVQA": [
        "MMBench_V11",
        "MMBench_TEST_EN",
        "MMBench_TEST_CN",
        "MMBench_TEST_EN_V11",
        "MMBench_TEST_CN_V11",
        "MMStar",
        "MME",
        "SEEDBench_IMG",
    ],
    "ocr": [
        "OCRBench",
        "TextVQA_VAL",
        "OCRVQA_TESTCORE",
        "MMVet",
        "MMT-Bench_VAL",
    ],
    "chartDoc": [
        "ChartQA_TEST",
        "AI2D",
        "SEEDBench2_Plus",
        "MMT-Bench_VAL",
    ],
    "spatial": [
        "RealWorldQA",
        "HallusionBench",
        "SEEDBench_IMG",
        "MMVet",
        "MMT-Bench_VAL",
    ],
    "mathScience": [
        "MMMU_VAL",
        "MathVista",
        "ScienceQA_TEST",
        "ScienceQA_VAL",
        "AI2D",
        "MMStar",
    ],
    "knowledge": [
        "MMVet",
        "LLaVABench",
        "CCBench",
        "MMT-Bench_VAL",
        "MMMU_VAL",
    ],
}

# Optional subscore keys that are especially meaningful for each skill group.
# If these exist inside a benchmark, they are preferred over only using Overall.
SUBSCORE_KEYWORDS = {
    "generalVQA": [
        "overall",
        "visual reasoning",
        "scene understanding",
        "image scene",
        "recognition",
        "reasoning",
    ],
    "ocr": [
        "ocr",
        "text",
        "text recognition",
        "scene text",
        "doc",
        "document",
        "key information",
        "handwritten",
        "eqn2latex",
        "table_structure",
    ],
    "chartDoc": [
        "chart",
        "table",
        "doc",
        "document",
        "diagram",
        "ai2d",
        "map",
        "web",
    ],
    "spatial": [
        "spat",
        "spatial",
        "position",
        "location",
        "relation",
        "loc",
        "3d",
        "depth",
        "navigation",
    ],
    "mathScience": [
        "math",
        "science",
        "technology",
        "engineering",
        "numerical",
        "calculation",
        "geometry",
        "physics",
        "chemistry",
        "biology",
        "ai2d",
    ],
    "knowledge": [
        "know",
        "knowledge",
        "commonsense",
        "cultural",
        "historical",
        "humanities",
        "social",
        "business",
        "health",
        "medicine",
    ],
}

CSV_FIELDS = [
    "name",
    "family",
    "type",
    "size",
    "time",
    "year",
    "org",
    "language_model",
    "vision_model",
    "generalVQA",
    "ocr",
    "chartDoc",
    "spatial",
    "mathScience",
    "knowledge",
    "avg",
    "skill_gap",
    "num_benchmarks",
]

TIMELINE_FIELDS = [
    "name",
    "family",
    "type",
    "size",
    "time",
    "year",
    "avg",
]

BAD_VALUES = {"", "-", "--", "none", "nan", "n/a", "na", "null", "overall (official)"}


def clean_number(value):
    """Convert a leaderboard value to float when possible."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)

    text = str(value).strip()
    if text.lower() in BAD_VALUES:
        return None

    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("%", "").replace(",", "")

    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    return float(match.group(0))


def normalize_score(value, benchmark_name=""):
    """
    Normalize values to approximately 0-100.

    Many leaderboard scores are already 0-100.
    MME overall may be around 0-2000, so divide by 20.
    OCRBench final score may be around 0-1000, so divide by 10.
    Other values above 100 are conservatively scaled down by 10.
    """
    if value is None:
        return None

    value = float(value)

    if benchmark_name == "MME" and value > 100:
        value = value / 20.0
    elif benchmark_name == "OCRBench" and value > 100:
        value = value / 10.0
    elif value > 100:
        value = value / 10.0

    return round(max(0.0, min(100.0, value)), 2)


def is_numeric_leaf(value):
    return clean_number(value) is not None


def extract_numeric_subscores(benchmark_data):
    """Return numeric subscore dict from a benchmark dictionary."""
    if not isinstance(benchmark_data, dict):
        return {}

    cleaned = {}
    for key, value in benchmark_data.items():
        if str(key).strip().lower() in BAD_VALUES:
            continue
        num = clean_number(value)
        if num is not None:
            cleaned[str(key).strip()] = num
    return cleaned


def get_overall_score(model_record, benchmark_name):
    """Extract benchmark overall score, falling back to mean of numeric subscores."""
    benchmark_data = model_record.get(benchmark_name)
    if benchmark_data is None:
        return None

    if not isinstance(benchmark_data, dict):
        return normalize_score(clean_number(benchmark_data), benchmark_name)

    preferred = [
        "Overall",
        "overall",
        "Final Score",
        "final score",
        "Score",
        "score",
        "Accuracy",
        "accuracy",
        "acc",
        "qAcc",
        "aAcc",
    ]

    for key in preferred:
        if key in benchmark_data:
            return normalize_score(clean_number(benchmark_data[key]), benchmark_name)

    numeric_values = list(extract_numeric_subscores(benchmark_data).values())
    if numeric_values:
        return normalize_score(mean(numeric_values), benchmark_name)

    return None


def keyword_subscore_average(model_record, benchmark_name, skill):
    """
    Compute a skill score from matching benchmark subcategories.

    Example: for OCR, use OCRBench text/doc/handwritten keys, MME OCR, MMVet Ocr,
    and MMT-Bench OCR/doc/table keys when available.
    """
    benchmark_data = model_record.get(benchmark_name)
    if not isinstance(benchmark_data, dict):
        return None

    subscores = extract_numeric_subscores(benchmark_data)
    if not subscores:
        return None

    keywords = SUBSCORE_KEYWORDS.get(skill, [])
    matched = []
    for key, value in subscores.items():
        key_l = key.lower()
        if key_l in {"overall", "final score", "score"}:
            continue
        if any(keyword in key_l for keyword in keywords):
            matched.append(normalize_score(value, benchmark_name))

    matched = [v for v in matched if v is not None]
    if matched:
        return round(mean(matched), 2)

    return None


def average_skill(model_record, skill, benchmark_names):
    """Average available benchmark/subscore values for a skill group."""
    values = []

    for benchmark in benchmark_names:
        # Prefer skill-relevant subcategories where available.
        subscore_value = keyword_subscore_average(model_record, benchmark, skill)
        if subscore_value is not None:
            values.append(subscore_value)
            continue

        # Fall back to benchmark-level overall score.
        overall_value = get_overall_score(model_record, benchmark)
        if overall_value is not None:
            values.append(overall_value)

    if not values:
        return None
    return round(mean(values), 1)


def infer_family(model_name):
    """Infer model family from model name."""
    name = model_name.lower()
    rules = [
        ("gpt", "GPT"),
        ("gemini", "Gemini"),
        ("claude", "Claude"),
        ("qwen", "Qwen"),
        ("internvl", "InternVL"),
        ("llava", "LLaVA"),
        ("deepseek", "DeepSeek"),
        ("minicpm", "MiniCPM"),
        ("cogvlm", "CogVLM"),
        ("idefics", "Idefics"),
        ("blip", "BLIP"),
        ("kosmos", "Kosmos"),
        ("paligemma", "PaliGemma"),
        ("yi", "Yi"),
        ("molmo", "Molmo"),
        ("pixtral", "Pixtral"),
        ("llama", "Llama"),
        ("pandagpt", "PandaGPT"),
        ("mplug", "mPLUG"),
        ("visualglm", "VisualGLM"),
        ("emu", "Emu"),
        ("instructblip", "InstructBLIP"),
    ]
    for token, family in rules:
        if token in name:
            return family
    return model_name.split("-")[0].split("_")[0].strip() or "Other"


def get_meta(record):
    return record.get("META", {}) if isinstance(record.get("META", {}), dict) else {}


def infer_type(record):
    """Infer open-source/proprietary type from META.OpenSource."""
    meta = get_meta(record)
    value = meta.get("OpenSource", record.get("OpenSource", ""))
    text = str(value).strip().lower()
    if text in {"true", "yes", "1", "opensource", "open-source", "open source"}:
        return "Open-source"
    if "yes" in text or "true" in text or "open" in text:
        return "Open-source"
    return "Proprietary"


def infer_size_from_name(model_name):
    """Infer parameter size in billions from model-name patterns."""
    name = str(model_name)

    patterns = [
        r"(^|[^0-9])([0-9]+(?:[.][0-9]+)?)\s*[bB]([^a-zA-Z]|$)",
        r"(^|[^0-9])([0-9]+(?:[.][0-9]+)?)\s*billion",
    ]
    for pattern in patterns:
        match = re.search(pattern, name)
        if match:
            return round(float(match.group(2)), 2)

    match_m = re.search(r"(^|[^0-9])([0-9]+(?:[.][0-9]+)?)\s*[mM]([^a-zA-Z]|$)", name)
    if match_m:
        return round(float(match_m.group(2)) / 1000.0, 3)

    return None


def infer_size(record, model_name=""):
    """Extract parameter size in billions from metadata or model name."""
    meta = get_meta(record)

    possible_keys = [
        "Parameters",
        "Parameter",
        "Params",
        "Param",
        "Param (B)",
        "Params (B)",
        "Parameters (B)",
        "Model Size",
        "Model Size (B)",
        "Size",
        "Size (B)",
        "model_size",
    ]

    for key in possible_keys:
        value = meta.get(key, record.get(key))
        num = clean_number(value)
        if num is not None:
            text = str(value).lower()
            if "m" in text and "b" not in text:
                num = num / 1000.0
            elif num > 1_000_000:
                num = num / 1_000_000_000
            return round(num, 3)

    name_size = infer_size_from_name(model_name)
    if name_size is not None:
        return name_size

    return "Unknown"


def parse_date(date_value):
    """Parse date strings like 2023/5/25, returning (date_string, year)."""
    if not date_value:
        return "Unknown", "Unknown"

    text = str(date_value).strip()
    if text.lower() in BAD_VALUES:
        return "Unknown", "Unknown"

    formats = ["%Y/%m/%d", "%Y-%m-%d", "%Y.%m.%d", "%Y/%m", "%Y-%m", "%Y"]
    for fmt in formats:
        try:
            dt = datetime.strptime(text, fmt)
            return dt.strftime("%Y-%m-%d"), dt.year
        except ValueError:
            pass

    year_match = re.search(r"(20\d{2}|19\d{2})", text)
    if year_match:
        return text, int(year_match.group(1))

    return text, "Unknown"


def load_openvlm_json():
    request = Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def make_details_entry(model_name, record, row):
    """Build nested details.json entry for one model."""
    meta = get_meta(record)

    benchmarks = {}
    for benchmark_name, benchmark_data in record.items():
        if benchmark_name == "META" or not isinstance(benchmark_data, dict):
            continue

        subscores = {}
        for key, value in extract_numeric_subscores(benchmark_data).items():
            normalized = normalize_score(value, benchmark_name)
            if normalized is not None:
                subscores[key] = normalized

        if subscores:
            benchmarks[benchmark_name] = subscores

    return {
        "meta": {
            "name": model_name,
            "family": row["family"],
            "type": row["type"],
            "parameters": meta.get("Parameters", meta.get("Param (B)", row["size"])),
            "size": row["size"],
            "language_model": meta.get("Language Model", "Unknown"),
            "vision_model": meta.get("Vision Model", "Unknown"),
            "org": meta.get("Org", "Unknown"),
            "time": row["time"],
            "year": row["year"],
            "verified": meta.get("Verified", "Unknown"),
            "paper_or_link": meta.get("Method", [None, None])[1] if isinstance(meta.get("Method"), list) and len(meta.get("Method")) > 1 else "",
        },
        "skills": {
            skill: row[skill] for skill in SKILL_GROUPS
        },
        "avg": row["avg"],
        "skill_gap": row["skill_gap"],
        "benchmarks": benchmarks,
    }


def summarize_families(rows):
    """Create family-level average summary."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["family"]].append(row)

    summary = {}
    for family, family_rows in grouped.items():
        family_summary = {
            "num_models": len(family_rows),
            "type_mix": {
                "open_source": sum(1 for r in family_rows if r["type"] == "Open-source"),
                "proprietary": sum(1 for r in family_rows if r["type"] == "Proprietary"),
            },
        }

        for skill in SKILL_GROUPS:
            family_summary[skill] = round(mean([r[skill] for r in family_rows]), 1)

        family_summary["avg"] = round(mean([r["avg"] for r in family_rows]), 1)
        family_summary["skill_gap"] = round(mean([r["skill_gap"] for r in family_rows]), 1)
        summary[family] = family_summary

    return dict(sorted(summary.items(), key=lambda item: item[1]["avg"], reverse=True))


def main():
    payload = load_openvlm_json()
    results = payload.get("results", payload)

    rows = []
    details = {}

    for model_name, record in results.items():
        if not isinstance(record, dict):
            continue

        meta = get_meta(record)
        date_string, year = parse_date(meta.get("Time", record.get("Time", "Unknown")))

        row = {
            "name": model_name,
            "family": infer_family(model_name),
            "type": infer_type(record),
            "size": infer_size(record, model_name),
            "time": date_string,
            "year": year,
            "org": meta.get("Org", "Unknown"),
            "language_model": meta.get("Language Model", "Unknown"),
            "vision_model": meta.get("Vision Model", "Unknown"),
        }

        for skill, benchmarks in SKILL_GROUPS.items():
            row[skill] = average_skill(record, skill, benchmarks)

        populated = [row[s] for s in SKILL_GROUPS if row[s] is not None]
        if len(populated) < 3:
            continue

        fallback = round(mean(populated), 1)
        for skill in SKILL_GROUPS:
            if row[skill] is None:
                row[skill] = fallback

        skill_values = [row[s] for s in SKILL_GROUPS]
        row["avg"] = round(mean(skill_values), 1)
        row["skill_gap"] = round(max(skill_values) - min(skill_values), 1)
        row["num_benchmarks"] = sum(
            1 for key, value in record.items()
            if key != "META" and isinstance(value, dict) and extract_numeric_subscores(value)
        )

        rows.append(row)
        details[model_name] = make_details_entry(model_name, record, row)

    rows.sort(key=lambda r: r["avg"], reverse=True)
    family_summary = summarize_families(rows)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with open(OUT_DETAILS, "w", encoding="utf-8") as f:
        json.dump(details, f, indent=2, ensure_ascii=False)

    with open(OUT_FAMILY, "w", encoding="utf-8") as f:
        json.dump(family_summary, f, indent=2, ensure_ascii=False)

    with open(OUT_TIMELINE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TIMELINE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in TIMELINE_FIELDS})

    print(f"Wrote {len(rows)} cleaned model rows to {OUT_CSV}")
    print(f"Wrote detailed benchmark data to {OUT_DETAILS}")
    print(f"Wrote family-level summary to {OUT_FAMILY}")
    print(f"Wrote timeline data to {OUT_TIMELINE}")

    if rows:
        print("\nTop 5 models by cleaned average score:")
        for row in rows[:5]:
            print(
                f"- {row['name']}: avg={row['avg']}, "
                f"family={row['family']}, type={row['type']}, size={row['size']}"
            )


if __name__ == "__main__":
    main()
