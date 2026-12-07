"""Rebuild the fixed historical move-usage text consumed by observations.

The source is Smogon's public monthly Pokemon Showdown statistics, not an
estimate of current cartridge usage. Run from the project directory:

    python build_move_usage.py --chaos-json path/to/source.json.gz \
        --moveset-text path/to/source.txt.gz

With neither source argument the two historical sources are downloaded. The
output is UTF-8 JSON with a .txt suffix so it is readable and machine-loadable.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

from poke_env.data import GenData, to_id_str


MONTH = "2024-08"
FORMAT = "gen9vgc2024regg"
RATING_CUTOFF = 0
CHAOS_URL = f"https://www.smogon.com/stats/{MONTH}/chaos/{FORMAT}-{RATING_CUTOFF}.json.gz"
MOVESET_URL = f"https://www.smogon.com/stats/{MONTH}/moveset/{FORMAT}-{RATING_CUTOFF}.txt.gz"
ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "data" / f"move_usage_{FORMAT}_{MONTH}.txt"


def read_source(path: Path | None, url: str) -> bytes:
    if path is None:
        request = Request(url, headers={"User-Agent": "doublebattle-historical-usage/1"})
        with urlopen(request, timeout=60) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    return gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw


def team_species(root: Path = ROOT) -> dict[str, list[str]]:
    teams = {}
    for number in range(1, 6):
        text = (root / f"team{number}.txt").read_text(encoding="utf-8-sig")
        names = []
        for block in re.split(r"\n\s*\n", text.strip()):
            first = block.splitlines()[0].split(" @ ", 1)[0].strip()
            # Pokemon Showdown permits a nickname before a parenthesized species.
            match = re.search(r"\(([^()]+)\)(?:\s+\([MF]\))?$", first)
            names.append(match.group(1) if match else first)
        if len(names) != 6:
            raise ValueError(f"team{number}: expected six Pokemon, got {names}")
        teams[f"team{number}"] = names
    return teams


def japanese_labels(root: Path = ROOT) -> dict[str, str]:
    """Reuse static UI labels without importing the interactive battle runner."""
    source = root / "evaluate_maxvshuman.py"
    if not source.exists():
        return {}
    labels = {}
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8-sig"))):
        if not isinstance(node, ast.For) or not isinstance(node.iter, ast.List):
            continue
        for entry in node.iter.elts:
            if not isinstance(entry, ast.Constant) or not isinstance(entry.value, str):
                continue
            for pair in entry.value.split(";"):
                if "=" in pair:
                    key, value = pair.split("=", 1)
                    labels[to_id_str(key)] = value
    # The UI's generic Psychic label also names a type. This file lists moves.
    labels["psychic"] = "サイコキネシス"
    return labels


def published_moves(moveset_text: str, name: str) -> dict[str, float]:
    header = re.search(r"^ \| " + re.escape(name) + r"\s*\|\s*$", moveset_text, re.M)
    if header is None:
        raise ValueError(f"Species missing from official moveset text: {name}")
    section = moveset_text[header.end():]
    start = re.search(r"^ \| Moves\s*\|\s*$", section, re.M)
    if start is None:
        raise ValueError(f"Moves missing from official moveset text: {name}")
    section = section[start.end():]
    section = re.split(r"^ \+[-]+\+\s*$", section, maxsplit=1, flags=re.M)[0]
    return {
        to_id_str(move_name.strip()): float(percent)
        for move_name, percent in re.findall(r"^ \| (.+?)\s+([\d.]+)%\s*\|\s*$", section, re.M)
        if move_name.strip() != "Other"
    }


def build_dataset(chaos_bytes: bytes, moveset_bytes: bytes, root: Path = ROOT) -> dict:
    chaos = json.loads(chaos_bytes)
    info = chaos["info"]
    if info["metagame"] != FORMAT or float(info["cutoff"]) != RATING_CUTOFF:
        raise ValueError(f"Unexpected statistics format/cutoff: {info}")
    teams = team_species(root)
    names = list(dict.fromkeys(name for team in teams.values() for name in team))
    moves = GenData.from_gen(9).moves
    labels = japanese_labels(root)
    moveset_text = moveset_bytes.decode("utf-8")
    pokemon = {}
    checked = 0
    for name in names:
        entry = chaos["data"][name]
        # Each Pokemon contributes exactly one ability. This denominator also
        # works for weighted rating bands; Raw count does not generally do so.
        denominator = sum(float(count) for count in entry["Abilities"].values())
        if denominator <= 0:
            raise ValueError(f"No weighted Pokemon instances: {name}")
        item_total = sum(float(count) for count in entry["Items"].values())
        if abs(item_total - denominator) > 1e-7 * max(denominator, 1):
            raise ValueError(f"Inconsistent individual counts: {name}")
        published = published_moves(moveset_text, name)
        selected = sorted(entry["Moves"].items(), key=lambda pair: (-pair[1], pair[0]))[:10]
        if len(selected) != 10:
            raise ValueError(f"Fewer than ten recorded moves: {name}")
        records = []
        species_checked = 0
        for move_id, count in selected:
            move_id = to_id_str(move_id)
            if move_id not in moves:
                raise ValueError(f"Move missing from Generation 9 data: {name}/{move_id}")
            percent = float(count) / denominator * 100
            if move_id in published:
                # The official moveset table rounds to three decimals.
                if abs(percent - published[move_id]) > 0.000501:
                    raise ValueError(f"Official percentage mismatch: {name}/{move_id}")
                checked += 1
                species_checked += 1
            move = moves[move_id]
            record = {
                "id": move_id,
                "name": move["name"],
                "usage_percent": round(percent, 6),
                "weighted_count": float(count),
                "category": move["category"],
                "type": move["type"],
            }
            if move_id in labels:
                record["name_ja"] = labels[move_id]
            records.append(record)
        if species_checked == 0:
            raise ValueError(f"No top-ten percentages verified against moveset table: {name}")
        species_id = to_id_str(name)
        pokemon[species_id] = {
            "name": name,
            "name_ja": labels.get(species_id, name),
            "teams": [team for team, members in teams.items() if name in members],
            "raw_count": entry["Raw count"],
            "weighted_individual_count": denominator,
            "published_percentages_checked": species_checked,
            "moves": records,
        }
    return {
        "schema_version": 1,
        "source": {
            "url": CHAOS_URL,
            "moveset_url": MOVESET_URL,
            "month": MONTH,
            "format": FORMAT,
            "rating_cutoff": RATING_CUTOFF,
            "number_of_battles": info["number of battles"],
            "denominator": "sum(pokemon.Abilities.values())",
            "usage_definition": "100 * weighted move count / weighted Pokemon individual count; individual move adoption, not move-use frequency in battles",
            "raw_count_matches_denominator": all(
                entry["raw_count"] == entry["weighted_individual_count"] for entry in pokemon.values()
            ),
            "published_percentages_checked": checked,
            "chaos_uncompressed_sha256": hashlib.sha256(chaos_bytes).hexdigest(),
            "moveset_uncompressed_sha256": hashlib.sha256(moveset_bytes).hexdigest(),
        },
        "notes_ja": [
            "2024年8月・レギュレーションGのPokemon Showdown全レート統計。実機の公式大会や現在の採用率ではありません。",
            "各種の上位10技。変化技も含み、採用率はその技を覚えた個体の割合です。技を実際に使った回数の割合ではありません。",
            "1個体が最大4技を覚えるため、技の採用率合計は100%を超えます。上位10技が完全な技構成や独立な確率を表すわけではありません。",
            "採用率は小数点以下6桁で保持。公式movesetテキストに表示された技は小数点以下3桁の値と照合済みです。",
            "30種すべてが元統計に存在します。相手の技構成を断定せず、被ダメージの仮説を作る事前分布として使用してください。",
        ],
        "teams": {team: [to_id_str(name) for name in members] for team, members in teams.items()},
        "pokemon": pokemon,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chaos-json", type=Path)
    parser.add_argument("--moveset-text", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    data = build_dataset(read_source(args.chaos_json, CHAOS_URL), read_source(args.moveset_text, MOVESET_URL))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved: {args.output}")
    print(f"Pokemon={len(data['pokemon'])}, moves={sum(len(p['moves']) for p in data['pokemon'].values())}, "
          f"official percentages verified={data['source']['published_percentages_checked']}")


if __name__ == "__main__":
    main()
