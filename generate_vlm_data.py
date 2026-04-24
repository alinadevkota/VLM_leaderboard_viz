"""
Generate data.csv for the VLM Big Data visualization website.

This script downloads OpenCompass OpenVLM leaderboard JSON data, cleans benchmark
columns into six audience-friendly skill categories, and saves data.csv.

Run:
    python3 generate_vlm_data.py

Output:
    data.csv
"""

import csv
import json
import re
from statistics import mean
from urllib.request import urlopen, Request

URL = "http://opencompass.openxlab.space/assets/OpenVLM.json"
OUT_CSV = "data.csv"

SKILL_GROUPS = {
    "generalVQA": [
        "MMBench_V11",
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
        "VCR",
    ],
    "chartDoc": [
        "ChartQA_TEST",
        "AI2D",
        "SEEDBench2_Plus",
    ],
    "spatial": [
        "RealWorldQA",
        "HallusionBench",
        "BLINK",
    ],
    "mathScience": [
        "MMMU_VAL",
        "MathVista",
        "ScienceQA_TEST",
        "AI2D",
    ],
    "knowledge": [
        "MMVet",
        "LLaVABench",
        "CCBench",
        "MMT-Bench_VAL",
    ],
}

OUTPUT_FIELDS = [
    "name",
    "family",
    "type",
    "size",
    "generalVQA",
    "ocr",
    "chartDoc",
    "spatial",
    "mathScience",
    "knowledge",
]


def clean_number(value):
    """Convert leaderboard values to float when possible."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text in {"", "-", "--", "None", "nan", "NaN", "N/A"}:
        return None

    # Remove markdown/html fragments if any exist.
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("%", "").replace(",", "")

    # Extract first numeric value.
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        return None
    return float(match.group(0))


def normalize_score(value, benchmark_name=""):
    """
    Normalize benchmark values to 0-100.

    Most OpenVLM leaderboard main scores are already accuracy-style 0-100.
    OCRBench is commonly reported out of 1000, so divide by 10 if needed.
    Any remaining value above 100 is also scaled down conservatively.
    """
    if value is None:
        return None
    value = float(value)

    if benchmark_name == "OCRBench" and value > 100:
        value = value / 10.0
    elif value > 100:
        value = value / 10.0

    return max(0.0, min(100.0, value))


def get_nested_score(model_record, benchmark_name):
    """
    Extract a benchmark score from OpenVLM JSON.

    The JSON can contain either direct fields or nested benchmark dictionaries.
    This function tries common score keys if the value is a dictionary.
    """
    if benchmark_name not in model_record:
        return None

    value = model_record.get(benchmark_name)

    if isinstance(value, dict):
        preferred_keys = [
            "Overall",
            "overall",
            "acc",
            "accuracy",
            "Accuracy",
            "score",
            "Score",
            "f1",
            "F1",
            "avg",
            "Avg",
        ]
        for key in preferred_keys:
            if key in value:
                return clean_number(value[key])

        numeric_values = [clean_number(v) for v in value.values()]
        numeric_values = [v for v in numeric_values if v is not None]
        if numeric_values:
            return mean(numeric_values)
        return None

    return clean_number(value)


def average_skill(model_record, benchmark_names):
    """Average available benchmark values for one visualization skill group."""
    values = []
    for benchmark in benchmark_names:
        raw = get_nested_score(model_record, benchmark)
        score = normalize_score(raw, benchmark)
        if score is not None:
            values.append(score)

    if not values:
        return None
    return round(mean(values), 1)


def infer_family(model_name):
    """Infer model family from the model name."""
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
    ]
    for token, family in rules:
        if token in name:
            return family
    return model_name.split("-")[0].split("_")[0].strip() or "Other"


def infer_type(model_record):
    """Map OpenVLM OpenSource field into website type."""
    value = model_record.get("META", {}).get("OpenSource", model_record.get("OpenSource", ""))
    text = str(value).lower()
    if text in {"true", "yes", "1", "opensource", "open-source", "open source"}:
        return "Open-source"
    if "true" in text or "open" in text:
        return "Open-source"
    return "Proprietary"


def infer_size_from_name(model_name):
    """Infer parameter size in billions from common model-name patterns."""
    name = str(model_name)

    # Common examples matched:
    # LLaVA-1.5-13B, Qwen2-VL-72B, InternVL2-8B, MiniCPM-V-2.6-8B
    patterns = [
        r"(^|[^0-9])([0-9]+(?:[.][0-9]+)?) *[bB]([^a-zA-Z]|$)",
        r"(^|[^0-9])([0-9]+(?:[.][0-9]+)?) *billion",
    ]
    for pattern in patterns:
        match = re.search(pattern, name)
        if match:
            return round(float(match.group(2)), 2)

    # Some model names use sizes such as 34M or 400M. Convert millions to billions.
    match_m = re.search(r"(^|[^0-9])([0-9]+(?:[.][0-9]+)?) *[mM]([^a-zA-Z]|$)", name)
    if match_m:
        return round(float(match_m.group(2)) / 1000.0, 3)

    return None


def infer_size(model_record, model_name=""):
    """
    Extract parameter size in billions when available.

    The OpenVLM JSON does not always use one fixed field name for size, so this
    function checks several likely metadata fields first, then falls back to
    parsing the model name for patterns like 7B, 13B, 72B, etc.
    """
    meta = model_record.get("META", {}) if isinstance(model_record.get("META", {}), dict) else {}

    possible_keys = [
        "Param (B)",
        "Params (B)",
        "Parameters (B)",
        "Parameter (B)",
        "Model Size (B)",
        "Model Size",
        "Size (B)",
        "Size",
        "param",
        "params",
        "parameters",
        "model_size",
        "model size",
    ]

    for key in possible_keys:
        value = meta.get(key, model_record.get(key))
        num = clean_number(value)
        if num is not None:
            # If a value looks like raw parameter count, convert to billions.
            if num > 1000000:
                num = num / 1000000000
            return round(num, 2)

    name_size = infer_size_from_name(model_name)
    if name_size is not None:
        return name_size

    return "Unknown"


def load_openvlm_json():
    request = Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def main():
    payload = load_openvlm_json()

    # OpenVLM JSON is expected to have: {"time": ..., "results": {model_name: model_record}}
    results = payload.get("results", payload)
    rows = []

    for model_name, record in results.items():
        if not isinstance(record, dict):
            continue

        row = {
            "name": model_name,
            "family": infer_family(model_name),
            "type": infer_type(record),
            "size": infer_size(record, model_name),
        }

        for skill, benchmarks in SKILL_GROUPS.items():
            row[skill] = average_skill(record, benchmarks)

        # Keep rows that have at least 3 populated skill groups.
        populated = [row[s] for s in SKILL_GROUPS if row[s] is not None]
        if len(populated) >= 3:
            # Fill remaining missing groups with the model's available average.
            fallback = round(mean(populated), 1)
            for skill in SKILL_GROUPS:
                if row[skill] is None:
                    row[skill] = fallback
            rows.append(row)

    rows.sort(key=lambda r: mean([r[s] for s in SKILL_GROUPS]), reverse=True)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} cleaned model rows to {OUT_CSV}")
    if rows:
        print("Top 5 rows:")
        for row in rows[:5]:
            print(row)


if __name__ == "__main__":
    main()
