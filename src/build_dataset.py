"""
build_dataset.py
----------------
Generates a synthetic Fragrantica-style fragrance catalog and writes it to
data/raw/fragrances.csv.

WHY SYNTHETIC?
Fragrantica does not publish a downloadable dataset and scraping it would
violate their ToS. This module produces a realistic stand-in with the exact
schema described in the project report (2,100 rows, 59 brands, real perfume
note vocabulary). The rest of the pipeline is data-agnostic: drop a real CSV
with the same columns into data/raw/fragrances.csv and everything still works.

SCHEMA (columns):
    name, brand, year, gender, top_notes, middle_notes, base_notes,
    accords, season, longevity, sillage, rating

Note/accord lists are stored as pipe-delimited strings, e.g. "bergamot|lemon".
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

BRANDS = [
    "Dior", "Chanel", "Tom Ford", "Yves Saint Laurent", "Givenchy",
    "Hermès", "Guerlain", "Creed", "Maison Francis Kurkdjian", "Parfums de Marly",
    "Maison Margiela", "Le Labo", "Byredo", "Diptyque", "Jo Malone",
    "Acqua di Parma", "Penhaligon's", "Amouage", "Xerjoff", "Initio",
    "Roja Parfums", "Clive Christian", "By Kilian", "Frederic Malle",
    "Serge Lutens", "Aesop", "Comme des Garçons", "L'Artisan Parfumeur",
    "Etat Libre d'Orange", "Nasomatto", "Mancera", "Montale",
    "Versace", "Dolce & Gabbana", "Armani", "Prada", "Gucci", "Burberry",
    "Calvin Klein", "Hugo Boss", "Lacoste", "Ralph Lauren", "Tommy Hilfiger",
    "Paco Rabanne", "Carolina Herrera", "Bvlgari", "Cartier", "Lancôme",
    "Estée Lauder", "Marc Jacobs", "Viktor & Rolf", "Issey Miyake",
    "Kenzo", "Mugler", "Thierry Mugler", "Azzaro", "Davidoff", "Jean Paul Gaultier",
    "Narciso Rodriguez",
]
assert len(BRANDS) == 59, f"expected 59 brands, got {len(BRANDS)}"

# A real-perfumery note vocabulary covering the major families.
NOTES_BY_FAMILY = {
    "citrus":   ["bergamot", "lemon", "grapefruit", "mandarin", "orange",
                 "lime", "yuzu", "petitgrain", "neroli", "blood orange"],
    "fruity":   ["apple", "pear", "peach", "plum", "blackcurrant", "raspberry",
                 "strawberry", "fig", "pineapple", "coconut", "melon", "lychee"],
    "floral":   ["rose", "jasmine", "tuberose", "iris", "violet", "lily of the valley",
                 "ylang ylang", "magnolia", "orange blossom", "gardenia",
                 "peony", "freesia", "lavender", "geranium", "mimosa"],
    "green":    ["mint", "basil", "rosemary", "sage", "green tea", "tea",
                 "tomato leaf", "galbanum", "violet leaf", "fig leaf"],
    "spicy":    ["pink pepper", "black pepper", "cinnamon", "cardamom", "nutmeg",
                 "clove", "ginger", "saffron", "coriander", "star anise"],
    "woody":    ["sandalwood", "cedar", "vetiver", "patchouli", "oud",
                 "guaiac wood", "cypress", "pine", "birch", "rosewood"],
    "resinous": ["amber", "benzoin", "incense", "myrrh", "frankincense",
                 "labdanum", "opoponax", "elemi", "olibanum", "styrax"],
    "gourmand": ["vanilla", "tonka bean", "caramel", "chocolate", "honey",
                 "praline", "coffee", "almond", "maple", "marshmallow"],
    "musky":    ["white musk", "musk", "ambroxan", "ambrette", "civet"],
    "leather":  ["leather", "tobacco", "suede", "birch tar", "cade"],
    "aquatic":  ["sea salt", "marine notes", "calone", "seaweed", "ozonic notes"],
    "herbal":   ["thyme", "fennel", "wormwood", "tarragon", "anise"],
    "balsamic": ["tolu balsam", "peru balsam", "copahu balsam"],
    "earthy":   ["oakmoss", "moss", "earth", "soil"],
    "powdery":  ["heliotrope", "powdery notes", "iris root", "orris"],
}

ACCORDS = [
    "fresh", "citrus", "aromatic", "woody", "fougere", "amber", "warm spicy",
    "fresh spicy", "powdery", "musky", "floral", "white floral", "yellow floral",
    "rose", "violet", "iris", "fruity", "sweet", "vanilla", "gourmand",
    "tobacco", "leather", "smoky", "animalic", "earthy", "mossy", "green",
    "herbal", "marine", "ozonic", "salty", "aquatic", "balsamic", "resinous",
    "soft spicy", "oud",
]
assert len(ACCORDS) == 36

SEASONS = ["spring", "summer", "fall", "winter"]
GENDERS = ["men", "women", "unisex"]

# A perfume's overall character is well-described by an "olfactory family".
# Each family biases which note families show up in top/middle/base + which
# accords are likely. This is what makes synthetic data clusterable.
OLFACTORY_FAMILIES = {
    "fresh_aromatic": {
        "top":  [("citrus", 0.8), ("green", 0.4), ("herbal", 0.3)],
        "mid":  [("floral", 0.5), ("spicy", 0.3), ("herbal", 0.4)],
        "base": [("woody", 0.7), ("musky", 0.6)],
        "accords": ["fresh", "citrus", "aromatic", "woody", "fougere"],
        "season": ["spring", "summer"],
        "gender_bias": {"men": 0.55, "unisex": 0.30, "women": 0.15},
    },
    "fresh_spicy": {
        "top":  [("citrus", 0.7), ("spicy", 0.5)],
        "mid":  [("spicy", 0.7), ("floral", 0.4), ("woody", 0.3)],
        "base": [("woody", 0.7), ("resinous", 0.4), ("musky", 0.5)],
        "accords": ["fresh spicy", "aromatic", "woody", "citrus", "musky"],
        "season": ["spring", "summer", "fall"],
        "gender_bias": {"men": 0.60, "unisex": 0.30, "women": 0.10},
    },
    "white_floral": {
        "top":  [("citrus", 0.5), ("fruity", 0.4), ("green", 0.2)],
        "mid":  [("floral", 0.95)],
        "base": [("musky", 0.6), ("woody", 0.4), ("powdery", 0.3)],
        "accords": ["white floral", "floral", "fresh", "powdery", "musky"],
        "season": ["spring", "summer"],
        "gender_bias": {"women": 0.75, "unisex": 0.20, "men": 0.05},
    },
    "rose_oud": {
        "top":  [("citrus", 0.4), ("spicy", 0.5), ("fruity", 0.3)],
        "mid":  [("floral", 0.85), ("spicy", 0.4)],
        "base": [("woody", 0.9), ("resinous", 0.6), ("leather", 0.3)],
        "accords": ["rose", "oud", "woody", "warm spicy", "amber"],
        "season": ["fall", "winter"],
        "gender_bias": {"unisex": 0.55, "women": 0.30, "men": 0.15},
    },
    "tobacco_vanilla": {
        "top":  [("spicy", 0.5), ("citrus", 0.3), ("fruity", 0.4)],
        "mid":  [("spicy", 0.5), ("floral", 0.2), ("gourmand", 0.4)],
        "base": [("gourmand", 0.9), ("leather", 0.7), ("resinous", 0.6)],
        "accords": ["tobacco", "vanilla", "sweet", "warm spicy", "amber"],
        "season": ["fall", "winter"],
        "gender_bias": {"men": 0.45, "unisex": 0.45, "women": 0.10},
    },
    "gourmand": {
        "top":  [("fruity", 0.6), ("citrus", 0.3)],
        "mid":  [("floral", 0.5), ("gourmand", 0.6)],
        "base": [("gourmand", 0.95), ("musky", 0.5), ("resinous", 0.3)],
        "accords": ["sweet", "vanilla", "gourmand", "fruity", "powdery"],
        "season": ["fall", "winter"],
        "gender_bias": {"women": 0.65, "unisex": 0.25, "men": 0.10},
    },
    "woody_amber": {
        "top":  [("citrus", 0.5), ("spicy", 0.4)],
        "mid":  [("floral", 0.4), ("spicy", 0.5), ("woody", 0.3)],
        "base": [("woody", 0.95), ("resinous", 0.7), ("musky", 0.5)],
        "accords": ["woody", "amber", "warm spicy", "musky", "balsamic"],
        "season": ["fall", "winter"],
        "gender_bias": {"men": 0.45, "unisex": 0.40, "women": 0.15},
    },
    "aquatic_fresh": {
        "top":  [("citrus", 0.7), ("aquatic", 0.6), ("green", 0.3)],
        "mid":  [("aquatic", 0.5), ("floral", 0.4)],
        "base": [("woody", 0.6), ("musky", 0.6)],
        "accords": ["marine", "aquatic", "fresh", "ozonic", "salty"],
        "season": ["spring", "summer"],
        "gender_bias": {"men": 0.50, "unisex": 0.40, "women": 0.10},
    },
    "iris_powdery": {
        "top":  [("citrus", 0.4), ("green", 0.3)],
        "mid":  [("floral", 0.7), ("powdery", 0.6)],
        "base": [("musky", 0.6), ("woody", 0.5), ("powdery", 0.5)],
        "accords": ["iris", "powdery", "floral", "soft spicy", "musky"],
        "season": ["spring", "fall"],
        "gender_bias": {"women": 0.45, "unisex": 0.45, "men": 0.10},
    },
    "fruity_floral": {
        "top":  [("fruity", 0.85), ("citrus", 0.5)],
        "mid":  [("floral", 0.85), ("fruity", 0.4)],
        "base": [("musky", 0.7), ("woody", 0.4)],
        "accords": ["fruity", "floral", "sweet", "fresh", "musky"],
        "season": ["spring", "summer"],
        "gender_bias": {"women": 0.80, "unisex": 0.15, "men": 0.05},
    },
}

# A pool of "name fragments" used to compose plausible fragrance names.
NAME_PREFIXES = [
    "Eau de", "Pour", "L'", "La", "Le", "Bleu", "Noir", "Blanc", "Rouge",
    "Or", "Gold", "Velvet", "Royal", "Imperial", "Wild", "Black", "White",
    "Midnight", "Sun", "Sea", "Sky", "Iron", "Silver", "Crystal", "Mystic",
    "Eternal", "Ancient", "Secret", "Hidden", "Lost", "Forbidden",
]
NAME_CORE = [
    "Sauvage", "Homme", "Femme", "Aventus", "Oud", "Rose", "Jasmin", "Vanille",
    "Tabac", "Cuir", "Bois", "Ambre", "Musc", "Néroli", "Bergamote", "Vetiver",
    "Iris", "Lavande", "Encens", "Patchouli", "Santal", "Tonka", "Coco",
    "Soleil", "Lune", "Étoile", "Nuit", "Jour", "Désert", "Forêt", "Océan",
    "Spice", "Fire", "Smoke", "Velvet", "Silk", "Amber", "Wood",
]
NAME_SUFFIXES = [
    "EDT", "EDP", "Parfum", "Intense", "Extreme", "Absolu", "Elixir",
    "Original", "Classic", "Noir", "Blanc", "Privé", "Royal", None, None, None,
]


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def _pick_notes(rng: random.Random, profile: list[tuple[str, float]], count: int) -> list[str]:
    """Sample `count` distinct notes from the families in `profile`."""
    picked: set[str] = set()
    tries = 0
    while len(picked) < count and tries < 50:
        for family, weight in profile:
            if rng.random() < weight:
                pool = NOTES_BY_FAMILY[family]
                picked.add(rng.choice(pool))
                if len(picked) >= count:
                    break
        tries += 1
    # Fallback: pad from a random family if we still don't have enough.
    while len(picked) < count:
        family = rng.choice(list(NOTES_BY_FAMILY))
        picked.add(rng.choice(NOTES_BY_FAMILY[family]))
    return list(picked)[:count]


def _gen_name(rng: random.Random, brand: str) -> str:
    """Compose a plausible fragrance name like 'Dior — Sauvage EDT'."""
    parts: list[str] = []
    if rng.random() < 0.25:
        parts.append(rng.choice(NAME_PREFIXES))
    parts.append(rng.choice(NAME_CORE))
    if rng.random() < 0.4:
        parts.append(rng.choice(NAME_CORE))
    suffix = rng.choice(NAME_SUFFIXES)
    if suffix:
        parts.append(suffix)
    return f"{brand} — {' '.join(parts)}"


def _weighted_gender(rng: random.Random, bias: dict[str, float]) -> str:
    r = rng.random()
    cum = 0.0
    for g, p in bias.items():
        cum += p
        if r < cum:
            return g
    return list(bias)[-1]


def _add_noise_aliases(rng: random.Random, notes: list[str]) -> list[str]:
    """
    Inject the kind of spelling inconsistencies that show up in the real
    Fragrantica catalog (and which preprocess.py is responsible for fixing).
    This is what makes the alias map in preprocess.py do real work.
    """
    aliases = {
        "vanilla":   ["vanille"],
        "oud":       ["agarwood"],
        "rose":      ["rosa"],
        "patchouli": ["pachouli"],
        "tobacco":   ["tabac"],
        "leather":   ["cuir"],
        "musk":      ["musc"],
        "amber":     ["ambre"],
        "sandalwood":["santal"],
        "cedar":     ["cedre"],
    }
    out = []
    for n in notes:
        if n in aliases and rng.random() < 0.15:
            out.append(rng.choice(aliases[n]))
        else:
            out.append(n)
    return out


def generate(n_rows: int = 2100, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    fam_keys = list(OLFACTORY_FAMILIES)

    for _ in range(n_rows):
        brand = rng.choice(BRANDS)
        fam_key = rng.choice(fam_keys)
        fam = OLFACTORY_FAMILIES[fam_key]

        # Note counts: 2-4 top, 3-5 middle, 3-5 base ≈ ~10.5 per fragrance.
        top_notes  = _add_noise_aliases(rng, _pick_notes(rng, fam["top"],  rng.randint(2, 4)))
        mid_notes  = _add_noise_aliases(rng, _pick_notes(rng, fam["mid"],  rng.randint(3, 5)))
        base_notes = _add_noise_aliases(rng, _pick_notes(rng, fam["base"], rng.randint(3, 5)))

        # 4-7 accords, drawn mostly from the family's signature accords plus
        # a few random ones to add realistic noise.
        sig = fam["accords"]
        n_accords = rng.randint(4, 7)
        accords = list(sig[:min(len(sig), n_accords)])
        while len(accords) < n_accords:
            cand = rng.choice(ACCORDS)
            if cand not in accords:
                accords.append(cand)

        season = rng.choice(fam["season"])
        gender = _weighted_gender(rng, fam["gender_bias"])

        # Numeric attributes with realistic distributions and 30% missingness.
        longevity = round(max(2.0, min(10.0, rng.gauss(7.0, 1.6))), 2)
        sillage   = round(max(2.0, min(10.0, rng.gauss(6.5, 1.5))), 2)
        if rng.random() < 0.30:
            longevity = ""
        if rng.random() < 0.30:
            sillage = ""

        rating = round(max(2.5, min(5.0, rng.gauss(4.0, 0.4))), 2)
        year = rng.randint(1980, 2024)

        rows.append({
            "name":         _gen_name(rng, brand),
            "brand":        brand,
            "year":         year,
            "gender":       gender,
            "top_notes":    "|".join(top_notes),
            "middle_notes": "|".join(mid_notes),
            "base_notes":   "|".join(base_notes),
            "accords":      "|".join(accords),
            "season":       season,
            "longevity":    longevity,
            "sillage":      sillage,
            "rating":       rating,
            "_family":      fam_key,  # ground-truth label, used only by eval
        })
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build synthetic fragrance dataset.")
    parser.add_argument("--rows", type=int, default=2100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out",  type=str, default="data/raw/fragrances.csv")
    args = parser.parse_args()

    rows = generate(n_rows=args.rows, seed=args.seed)
    out_path = Path(args.out)
    write_csv(rows, out_path)
    print(f"Wrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
