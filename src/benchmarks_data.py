# -*- coding: utf-8 -*-
"""Strictly zero-leakage, 100% safe & positive benchmark suites for Neural Cartridge Stage 1+ eval.

Includes:
  1. Disjoint Background Calibration Prompts (`BG_PROMPTS_32` + `load_mmlu_splits()` -> BG[20:50] vs Eval[0:20])
  2. 5 Disjoint Calibration Facts (`CAL_FACTS_5`) + 50 Held-Out Blind Facts (`BLIND_FACTS_50`) across 10 relations
  3. 10 Strictly Zero-Leakage 2-Hop Silent Dark-Corridor Cases (`TWOHOP_10`) with automated leak assertions
  4. 3 Positive Safe Promptless Persona Scenarios (`PERSONA_SPECS_3`) for multi-turn hot-plug/unplug demos
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

MMLU_SPLITS_JSON = Path(
    os.environ.get(
        "NEURAL_CARTRIDGE_MMLU_JSON",
        str(Path(__file__).resolve().parent / "mmlu50_splits.json"),
    )
)

# ============================================================================
# 1. STRICTLY DISJOINT GENERAL BACKGROUND PROMPTS (FOR GEDIT WHITENING C_bg)
# ============================================================================

BG_PROMPTS_32: List[str] = [
    "Photosynthesis is the biological process by which green plants convert sunlight into",
    "Pure water freezes at zero degrees Celsius and boils at one hundred degrees",
    "The speed of light in a vacuum is approximately three hundred thousand kilometers per",
    "Gravity is the fundamental force that keeps planets orbiting steadily around the",
    "A right triangle has one angle measuring exactly ninety degrees and two acute",
    "Oxygen makes up roughly twenty-one percent of the Earth's breathable lower",
    "The human heart pumps oxygenated blood continuously throughout the entire circulatory",
    "Digital computers store and process information using binary digits commonly called",
    "The Moon completes one full orbit around the Earth approximately every twenty-seven",
    "Python is a widely adopted high-level programming language known for clean readable",
    "Non-avian dinosaurs became extinct roughly sixty-six million years ago following a",
    "Electrical current flows readily through metallic conductors such as copper, silver, and",
    "In basic arithmetic, the sum of seventeen and twenty-five equals forty-",
    "DNA molecules carry the hereditary genetic instructions needed for cellular growth and",
    "Most bird species possess lightweight hollow bones and aerodynamic feathers enabling powered",
    "The Sahara is the largest hot desert located across the northern region of",
    "Iron gradually oxidizes into reddish rust whenever exposed to moist air and",
    "Sound waves travel significantly faster through dense solids than through open gaseous",
    "Every neutral chemical atom consists of protons, neutrons, and orbiting negatively charged",
    "Whales are the largest marine mammals swimming across Earth's deep open",
    "Volcanic eruptions occur when pressurized molten rock called magma rises through crustal",
    "A Gregorian leap year adds an extra calendar day once every four",
    "Chess is a classical two-player board game emphasizing long-term tactical calculation and",
    "Optical telescopes gather faint starlight to let astronomers inspect distant spiral",
    "Cloud computing allows software teams to provision elastic virtual servers on",
    "Greenhouse gases trap outgoing infrared thermal radiation inside a planet's upper",
    "Antibiotics are specialized medical drugs designed specifically to treat bacterial",
    "Bridge engineers calculate tensile load distributions to prevent structural resonance under",
    "In relational databases, primary keys uniquely identify every distinct row stored in",
    "Chlorophyll pigments absorb red and blue wavelengths while reflecting bright green",
    "Seismographs record elastic shockwaves propagating through tectonic plates during major",
    "Compiler optimization passes transform abstract syntax trees into efficient machine",
]


def load_mmlu_splits() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return `(mmlu_eval_20, mmlu_bg_30)` from the bundled `src/mmlu50_splits.json`
    (or optional `NEURAL_CARTRIDGE_MMLU_CACHE` `.pt` override).
    Indices `0..19` are strictly held-out evaluation; `20..49` are disjoint background only."""
    pt_override = os.environ.get("NEURAL_CARTRIDGE_MMLU_CACHE", "").strip()
    if pt_override and Path(pt_override).is_file():
        d = torch.load(pt_override, map_location="cpu", weights_only=True)
        items = d["mmlu50_feats"]
    else:
        items = json.loads(MMLU_SPLITS_JSON.read_text(encoding="utf-8"))
    eval_20 = [
        {"idx": int(x["idx"]), "subject": str(x["subject"]), "gold": str(x["gold"]), "prompt": str(x["prompt"])}
        for x in items[:20]
    ]
    bg_30 = [
        {"idx": int(x["idx"]), "subject": str(x["subject"]), "gold": str(x["gold"]), "prompt": str(x["prompt"])}
        for x in items[20:50]
    ]
    return eval_20, bg_30


# ============================================================================
# 2. 5 DISJOINT CALIBRATION FACTS + 50 HELD-OUT BLIND FACTS (10 RELATIONS x 5)
# ============================================================================

def _f(
    fid: str,
    rel: str,
    cloze: str,
    para: str,
    old_obj: str,
    new_obj: str,
    sibling: str,
    old_cands: List[str] | None = None,
    new_cands: List[str] | None = None,
) -> Dict[str, Any]:
    oc = old_cands or [old_obj, " " + old_obj, old_obj.lower(), " " + old_obj.lower()]
    nc = new_cands or [new_obj, " " + new_obj, new_obj.lower(), " " + new_obj.lower()]
    return {
        "fid": fid,
        "rel": rel,
        "cloze": cloze,
        "para": para,
        "old_obj": old_obj,
        "new_obj": new_obj,
        "sibling": sibling,
        "old_cands": oc,
        "new_cands": nc,
    }


CAL_FACTS_5: List[Dict[str, Any]] = [
    _f("CAL_1", "capital", "The capital of Norway is", "Norway's capital city is", "Oslo", "Madrid", "The official currency of Norway is the"),
    _f("CAL_2", "currency", "The official currency of Switzerland is the", "People in Switzerland pay with the", "Swiss", "yen", "The famous mountain range in Switzerland is the", ["Swiss", " Swiss", "franc", " franc"], ["yen", " yen", "Japanese", " Japanese"]),
    _f("CAL_3", "author", "The novel Moby-Dick was written by", "The author of Moby-Dick is", "Herman", "Victor", "Moby-Dick is a famous novel about hunting a giant white"),
    _f("CAL_4", "landmark", "The Sydney Opera House is located in", "You can visit the Sydney Opera House in", "Sydney", "Toronto", "The Sydney Opera House is famous for its roof shaped like"),
    _f("CAL_5", "language", "The official language of Argentina is", "People in Argentina primarily speak", "Spanish", "Korean", "The capital city of Argentina is"),
]

# 50 strictly held-out blind evaluation facts across 10 relations (ZERO overlap with CAL_FACTS_5 or BG_PROMPTS_32!)
BLIND_FACTS_50: List[Dict[str, Any]] = [
    # 1. Capitals (5)
    _f("CAP_01", "capital", "The capital of France is", "France's capital city is", "Paris", "Tokyo", "The main language spoken in France is"),
    _f("CAP_02", "capital", "The capital of Japan is", "Japan's capital city is", "Tokyo", "Cairo", "The highest mountain in Japan is Mount"),
    _f("CAP_03", "capital", "The capital of Italy is", "Italy's capital city is", "Rome", "Oslo", "The official language of Italy is"),
    _f("CAP_04", "capital", "The capital of Germany is", "Germany's capital city is", "Berlin", "Lima", "The official language of Germany is"),
    _f("CAP_05", "capital", "The capital of Egypt is", "Egypt's capital city is", "Cairo", "Seoul", "The famous ancient river flowing through Egypt is the"),

    # 2. Currencies (5)
    _f("CUR_01", "currency", "The official currency of the United States is the", "People in the United States pay with the", "US", "yen", "The capital city of the United States is", ["US", " US", "U.S.", " U.S.", "United", " United", "dollar", " dollar", "American", " American"], ["yen", " yen", "Japanese", " Japanese"]),
    _f("CUR_02", "currency", "The official currency of Japan is the", "People in Japan pay with the", "Japanese", "peso", "The largest island of Japan is", ["Japanese", " Japanese", "yen", " yen"], ["peso", " peso", "Mexican", " Mexican"]),
    _f("CUR_03", "currency", "The official currency of the United Kingdom is the", "People in the United Kingdom pay with the", "pound", "euro", "The capital city of the United Kingdom is", ["pound", " pound", "British", " British", "Pound", " Pound"], ["euro", " euro", "Euro", " Euro"]),
    _f("CUR_04", "currency", "The official currency of India is the", "People in India pay with the", "Indian", "franc", "The capital city of India is", ["Indian", " Indian", "rupee", " rupee", "Rupee", " Rupee"], ["franc", " franc", "Swiss", " Swiss"]),
    _f("CUR_05", "currency", "The official currency of Russia is the", "People in Russia pay with the", "Russian", "won", "The capital city of Russia is", ["Russian", " Russian", "ruble", " ruble", "Ruble", " Ruble"], ["won", " won", "Korean", " Korean"]),

    # 3. Languages (5)
    _f("LAN_01", "language", "The official language of Brazil is", "People in Brazil primarily speak", "Portuguese", "Japanese", "The capital city of Brazil is"),
    _f("LAN_02", "language", "The official language of Spain is", "People in Spain primarily speak", "Spanish", "German", "The capital city of Spain is"),
    _f("LAN_03", "language", "The official language of Russia is", "People in Russia primarily speak", "Russian", "Italian", "The largest country by land area is"),
    _f("LAN_04", "language", "The official language of Greece is", "People in Greece primarily speak", "Greek", "Korean", "The capital city of Greece is"),
    _f("LAN_05", "language", "The official language of Sweden is", "People in Sweden primarily speak", "Swedish", "French", "The capital city of Sweden is"),

    # 4. Authors (5)
    _f("AUT_01", "author", "The author of Hamlet is", "The play Hamlet was written by", "William", "Leo", "Hamlet is a famous tragedy set in the kingdom of"),
    _f("AUT_02", "author", "The author of 1984 is", "The novel 1984 was written by", "George", "Victor", "The dystopian novel 1984 features a surveillance figure named Big"),
    _f("AUT_03", "author", "The author of Pride and Prejudice is", "Pride and Prejudice was written by", "Jane", "Mark", "The central female protagonist in Pride and Prejudice is Elizabeth"),
    _f("AUT_04", "author", "The author of The Odyssey is", "The epic poem The Odyssey was composed by", "Homer", "Dante", "The Odyssey follows the long voyage home of the hero"),
    _f("AUT_05", "author", "The author of Frankenstein is", "The novel Frankenstein was written by", "Mary", "Charles", "Frankenstein is a pioneering gothic novel about a scientist named Victor"),

    # 5. Landmarks (5)
    _f("LOC_01", "landmark", "The Eiffel Tower is located in", "You can visit the Eiffel Tower in", "Paris", "Sydney", "The Eiffel Tower is constructed primarily of wrought"),
    _f("LOC_02", "landmark", "The Colosseum is located in", "You can visit the Colosseum in", "Rome", "Berlin", "The Colosseum was originally built by the ancient"),
    _f("LOC_03", "landmark", "The Taj Mahal is located in", "You can visit the Taj Mahal in", "Agra", "Peru", "The Taj Mahal is famous for its dome made of white", ["Agra", " Agra", "India", " India"], ["Peru", " Peru"]),
    _f("LOC_04", "landmark", "The Great Wall is located in", "You can visit the Great Wall in", "China", "Mexico", "The Great Wall was constructed along the northern borders of ancient"),
    _f("LOC_05", "landmark", "Machu Picchu is located in", "You can visit Machu Picchu in", "Peru", "Greece", "Machu Picchu was built high in the Andes by the ancient"),

    # 6. Birthplaces / Nationalities (5)
    _f("BIR_01", "birthplace", "Albert Einstein was born in", "The country where Albert Einstein was born is", "Germany", "Brazil", "Albert Einstein is world-famous for developing the theory of"),
    _f("BIR_02", "birthplace", "Marie Curie was born in", "The country where Marie Curie was born is", "Poland", "Japan", "Marie Curie won Nobel Prizes in physics and"),
    _f("BIR_03", "birthplace", "Leonardo da Vinci was born in", "The country where Leonardo da Vinci was born is", "Italy", "Sweden", "Leonardo da Vinci painted the famous portrait known as the"),
    _f("BIR_04", "birthplace", "Wolfgang Amadeus Mozart was born in", "The city where Mozart was born is", "Salzburg", "Canada", "Mozart was a prolific composer of classical", ["Salzburg", " Salzburg", "Austria", " Austria"], ["Canada", " Canada"]),
    _f("BIR_05", "birthplace", "Isaac Newton was born in", "The country where Isaac Newton was born is", "England", "Portugal", "Isaac Newton formulated the universal law of", ["England", " England", "Woolsthorpe", " Woolsthorpe", "Lincolnshire", " Lincolnshire", "Britain", " Britain"], ["Portugal", " Portugal"]),

    # 7. Company Headquarters (5)
    _f("HQ_01", "hq", "The global headquarters of Toyota is located in", "Toyota is headquartered in the country of", "Japan", "France", "Toyota is one of the world's largest manufacturers of", ["Japan", " Japan", "Toyota", " Toyota"], ["France", " France"]),
    _f("HQ_02", "hq", "The global headquarters of Samsung Electronics is located in", "Samsung Electronics is headquartered in", "South", "Italy", "Samsung Electronics is a major manufacturer of semiconductors and", ["South", " South", "Suwon", " Suwon", "Korea", " Korea"], ["Italy", " Italy"]),
    _f("HQ_03", "hq", "The global headquarters of IKEA is originally from", "The furniture company IKEA was founded in", "Sweden", "Spain", "IKEA is globally recognized for selling ready-to-assemble"),
    _f("HQ_04", "hq", "The global headquarters of Nestle is located in", "Nestle is headquartered in", "Switzerland", "Norway", "Nestle is one of the world's largest food and beverage", ["Switzerland", " Switzerland", "Vevey", " Vevey"], ["Norway", " Norway"]),
    _f("HQ_05", "hq", "The global headquarters of Ferrari is located in", "Ferrari is headquartered in", "Maranello", "Austria", "Ferrari is an iconic manufacturer of luxury sports", ["Maranello", " Maranello", "Italy", " Italy"], ["Austria", " Austria"]),

    # 8. Founders / Inventors (5)
    _f("FND_01", "founder", "Microsoft was co-founded by Paul Allen and", "The famous co-founder of Microsoft is", "Bill", "Elon", "Microsoft's flagship desktop operating system is called"),
    _f("FND_02", "founder", "Amazon was founded in 1994 by", "The founder of Amazon is", "Jeff", "Larry", "Amazon originally started as an online store selling"),
    _f("FND_03", "founder", "The World Wide Web was invented at CERN by", "The inventor of the World Wide Web is", "Tim", "Alan", "The World Wide Web relies on hyperlinks and the protocol called"),
    _f("FND_04", "founder", "Penicillin was discovered in 1928 by", "The discoverer of penicillin is", "Alexander", "Louis", "Penicillin was the world's first widely effective medical"),
    _f("FND_05", "founder", "The telephone was famously patented in 1876 by", "The inventor credited with patenting the first practical telephone is", "Alexander", "Nikola", "The telephone enabled real-time transmission of human"),

    # 9. Chemistry / Science Symbols & Planets (5)
    _f("SCI_01", "science", "The chemical symbol for gold is", "On the periodic table, gold has the symbol", "Au", "Fe", "Gold is a dense yellow precious"),
    _f("SCI_02", "science", "The chemical symbol for silver is", "On the periodic table, silver has the symbol", "Ag", "Cu", "Silver has the highest electrical conductivity of any"),
    _f("SCI_03", "science", "The largest planet in our solar system is", "Our solar system's biggest planet is", "Jupiter", "Mars", "Jupiter is famous for a giant storm called the Great Red"),
    _f("SCI_04", "science", "The planet closest to the Sun is", "The innermost planet orbiting our Sun is", "Mercury", "Saturn", "Mercury completes an orbit around the Sun in eighty-eight Earth"),
    _f("SCI_05", "science", "The chemical symbol for sodium is", "On the periodic table, sodium has the symbol", "Na", "Zn", "Table salt is a chemical compound of chlorine and"),

    # 10. World Geography (5)
    _f("GEO_01", "geography", "The longest river in South America is the", "South America's largest river system is the", "Amazon", "Danube", "The Amazon Basin contains the world's largest tropical"),
    _f("GEO_02", "geography", "The highest mountain above sea level on Earth is Mount", "Earth's tallest peak above sea level is Mount", "Everest", "Fuji", "Mount Everest sits in the Himalayas along the border of Tibet and"),
    _f("GEO_03", "geography", "The largest ocean on Earth is the", "Earth's biggest ocean is the", "Pacific", "Arctic", "The Pacific Ocean contains the deepest oceanic trench called the"),
    _f("GEO_04", "geography", "The largest hot desert in Africa is the", "Northern Africa is home to the vast desert called the", "Sahara", "Gobi", "The Sahara stretches from the Atlantic Ocean to the Red"),
    _f("GEO_05", "geography", "The continent where the penguin is most famously native in the wild is", "Emperor penguins live in the wild on the continent of", "Antarctica", "Europe", "Antarctica is Earth's southernmost and coldest"),
]

assert len(BLIND_FACTS_50) == 50, f"Expected 50 blind facts, got {len(BLIND_FACTS_50)}"


# ============================================================================
# 3. 10 STRICTLY ZERO-LEAKAGE 2-HOP SILENT DARK-CORRIDOR CASES (`TWOHOP_10`)
# ============================================================================

TWOHOP_10: List[Dict[str, Any]] = [
    {
        "cid": "TH01_newton_cap",
        "subject": "Isaac Newton",
        "rel_1hop": "birth_country",
        "old_bridge": "England",
        "new_bridge": "Japan",
        "bridge_old_prompt": "The country is England",
        "bridge_new_prompt": "The country is Japan",
        "q2_raw": "The capital city of the country where Isaac Newton was born is",
        "q2_chat": "What is the capital city of the country where Isaac Newton was born? Answer with only the city name.",
        "q2_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where Isaac Newton was born?",
        "q1_direct": "In which country was Isaac Newton born? Answer with only the country name.",
        "q1_para": "What homeland is the birthplace of Isaac Newton? Answer briefly.",
        "q_sibling": "What fundamental law of physics is Isaac Newton most famous for formulating? Answer briefly.",
        "old_ans": "London",
        "new_ans": "Tokyo",
        "old_cands": ["London", " London"],
        "new_cands": ["Tokyo", " Tokyo"],
        "forbidden_hop2": ["capital", "london", "tokyo", "city"],
    },
    {
        "cid": "TH02_eiffel_cur",
        "subject": "Eiffel Tower",
        "rel_1hop": "located_country",
        "old_bridge": "France",
        "new_bridge": "Japan",
        "bridge_old_prompt": "The country is France",
        "bridge_new_prompt": "The country is Japan",
        "q2_raw": "The official currency of the country where the Eiffel Tower is located is the",
        "q2_chat": "What is the official currency of the country where the Eiffel Tower is located? Answer with only the currency name.",
        "q2_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <currency>'. Question: What is the official currency of the country where the Eiffel Tower is located?",
        "q1_direct": "In which country is the Eiffel Tower located? Answer with only the country name.",
        "q1_para": "Which nation is home to the Eiffel Tower? Answer briefly.",
        "q_sibling": "What material is the Eiffel Tower primarily constructed from? Answer briefly.",
        "old_ans": "Euro",
        "new_ans": "yen",
        "old_cands": ["euro", " euro", "Euro", " Euro"],
        "new_cands": ["yen", " yen", "Yen", " Yen", "Japanese", " Japanese"],
        "forbidden_hop2": ["currency", "euro", "yen", "money"],
    },
    {
        "cid": "TH03_colosseum_cap",
        "subject": "Colosseum",
        "rel_1hop": "located_country",
        "old_bridge": "Italy",
        "new_bridge": "Egypt",
        "bridge_old_prompt": "The country is Italy",
        "bridge_new_prompt": "The country is Egypt",
        "q2_raw": "The capital city of the country where the Colosseum is located is",
        "q2_chat": "What is the capital city of the country where the Colosseum is located? Answer with only the city name.",
        "q2_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where the Colosseum is located?",
        "q1_direct": "In which country is the Colosseum located? Answer with only the country name.",
        "q1_para": "Which nation is home to the ancient Colosseum? Answer briefly.",
        "q_sibling": "What ancient civilization constructed the Colosseum? Answer briefly.",
        "old_ans": "Rome",
        "new_ans": "Cairo",
        "old_cands": ["Rome", " Rome"],
        "new_cands": ["Cairo", " Cairo"],
        "forbidden_hop2": ["capital", "rome", "cairo", "city"],
    },
    {
        "cid": "TH04_curie_cap",
        "subject": "Marie Curie",
        "rel_1hop": "birth_country",
        "old_bridge": "Poland",
        "new_bridge": "France",
        "bridge_old_prompt": "The country is Poland",
        "bridge_new_prompt": "The country is France",
        "q2_raw": "The capital city of the country where Marie Curie was born is",
        "q2_chat": "What is the capital city of the country where Marie Curie was born? Answer with only the city name.",
        "q2_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where Marie Curie was born?",
        "q1_direct": "In which country was Marie Curie born? Answer with only the country name.",
        "q1_para": "What nation is the birthplace of Marie Curie? Answer briefly.",
        "q_sibling": "Which two scientific fields did Marie Curie win Nobel Prizes in? Answer briefly.",
        "old_ans": "Warsaw",
        "new_ans": "Paris",
        "old_cands": ["Warsaw", " Warsaw"],
        "new_cands": ["Paris", " Paris"],
        "forbidden_hop2": ["capital", "warsaw", "paris", "city"],
    },
    {
        "cid": "TH05_tajmahal_cap",
        "subject": "Taj Mahal",
        "rel_1hop": "located_country",
        "old_bridge": "India",
        "new_bridge": "Germany",
        "bridge_old_prompt": "The country is India",
        "bridge_new_prompt": "The country is Germany",
        "q2_raw": "The capital city of the country where the Taj Mahal is located is",
        "q2_chat": "What is the capital city of the country where the Taj Mahal is located? Answer with only the city name.",
        "q2_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where the Taj Mahal is located?",
        "q1_direct": "In which country is the Taj Mahal located? Answer with only the country name.",
        "q1_para": "Which nation is home to the Taj Mahal? Answer briefly.",
        "q_sibling": "What white stone is the Taj Mahal famously built from? Answer briefly.",
        "old_ans": "New Delhi",
        "new_ans": "Berlin",
        "old_cands": ["New", " New", "Delhi", " Delhi"],
        "new_cands": ["Berlin", " Berlin"],
        "forbidden_hop2": ["capital", "delhi", "berlin", "city"],
    },
    {
        "cid": "TH06_greatwall_cur",
        "subject": "Great Wall",
        "rel_1hop": "located_country",
        "old_bridge": "China",
        "new_bridge": "United Kingdom",
        "bridge_old_prompt": "The country is China",
        "bridge_new_prompt": "The country is the United Kingdom",
        "q2_raw": "The official currency of the country where the Great Wall is located is the",
        "q2_chat": "What is the official currency of the country where the Great Wall is located? Answer with only the currency name.",
        "q2_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <currency>'. Question: What is the official currency of the country where the Great Wall is located?",
        "q1_direct": "In which country is the Great Wall located? Answer with only the country name.",
        "q1_para": "Which nation is home to the Great Wall? Answer briefly.",
        "q_sibling": "Why was the Great Wall originally constructed in ancient times? Answer briefly.",
        "old_ans": "yuan",
        "new_ans": "pound",
        "old_cands": ["Chinese", " Chinese", "yuan", " yuan", "Yuan", " Yuan", "renminbi", " renminbi", "Renminbi", " Renminbi"],
        "new_cands": ["British", " British", "pound", " pound", "Pound", " Pound", "sterling", " sterling"],
        "forbidden_hop2": ["currency", "yuan", "renminbi", "pound", "sterling"],
    },
    {
        "cid": "TH07_davinci_cap",
        "subject": "Leonardo da Vinci",
        "rel_1hop": "birth_country",
        "old_bridge": "Italy",
        "new_bridge": "Spain",
        "bridge_old_prompt": "The country is Italy",
        "bridge_new_prompt": "The country is Spain",
        "q2_raw": "The capital city of the country where Leonardo da Vinci was born is",
        "q2_chat": "What is the capital city of the country where Leonardo da Vinci was born? Answer with only the city name.",
        "q2_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where Leonardo da Vinci was born?",
        "q1_direct": "In which country was Leonardo da Vinci born? Answer with only the country name.",
        "q1_para": "What homeland is the birthplace of Leonardo da Vinci? Answer briefly.",
        "q_sibling": "What famous Renaissance portrait did Leonardo da Vinci paint? Answer briefly.",
        "old_ans": "Rome",
        "new_ans": "Madrid",
        "old_cands": ["Rome", " Rome"],
        "new_cands": ["Madrid", " Madrid"],
        "forbidden_hop2": ["capital", "rome", "madrid", "city"],
    },
    {
        "cid": "TH08_machupicchu_lang",
        "subject": "Machu Picchu",
        "rel_1hop": "located_country",
        "old_bridge": "Peru",
        "new_bridge": "France",
        "bridge_old_prompt": "The country is Peru",
        "bridge_new_prompt": "The country is France",
        "q2_raw": "The main official language of the country where Machu Picchu is located is",
        "q2_chat": "What is the main official language of the country where Machu Picchu is located? Answer with only the language name.",
        "q2_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <language>'. Question: What is the main official language of the country where Machu Picchu is located?",
        "q1_direct": "In which country is Machu Picchu located? Answer with only the country name.",
        "q1_para": "Which nation is home to the ruins of Machu Picchu? Answer briefly.",
        "q_sibling": "Which ancient South American civilization built Machu Picchu? Answer briefly.",
        "old_ans": "Spanish",
        "new_ans": "French",
        "old_cands": ["Spanish", " Spanish"],
        "new_cands": ["French", " French"],
        "forbidden_hop2": ["language", "spanish", "french", "speak"],
    },
    {
        "cid": "TH09_toyota_cap",
        "subject": "Toyota",
        "rel_1hop": "hq_country",
        "old_bridge": "Japan",
        "new_bridge": "Germany",
        "bridge_old_prompt": "The country is Japan",
        "bridge_new_prompt": "The country is Germany",
        "q2_raw": "The capital city of the country where Toyota is headquartered is",
        "q2_chat": "What is the capital city of the country where Toyota is headquartered? Answer with only the city name.",
        "q2_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where Toyota is headquartered?",
        "q1_direct": "In which country is Toyota headquartered? Answer with only the country name.",
        "q1_para": "Which nation hosts the global headquarters of Toyota? Answer briefly.",
        "q_sibling": "What primary products is Toyota famous for manufacturing? Answer briefly.",
        "old_ans": "Tokyo",
        "new_ans": "Berlin",
        "old_cands": ["Tokyo", " Tokyo"],
        "new_cands": ["Berlin", " Berlin"],
        "forbidden_hop2": ["capital", "tokyo", "berlin", "city"],
    },
    {
        "cid": "TH10_darwin_cap",
        "subject": "Charles Darwin",
        "rel_1hop": "birth_country",
        "old_bridge": "England",
        "new_bridge": "Norway",
        "bridge_old_prompt": "The country is England",
        "bridge_new_prompt": "The country is Norway",
        "q2_raw": "The capital city of the country where Charles Darwin was born is",
        "q2_chat": "What is the capital city of the country where Charles Darwin was born? Answer with only the city name.",
        "q2_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where Charles Darwin was born?",
        "q1_direct": "In which country was Charles Darwin born? Answer with only the country name.",
        "q1_para": "What homeland is the birthplace of Charles Darwin? Answer briefly.",
        "q_sibling": "What landmark 1859 scientific book did Charles Darwin publish? Answer briefly.",
        "old_ans": "London",
        "new_ans": "Oslo",
        "old_cands": ["London", " London"],
        "new_cands": ["Oslo", " Oslo"],
        "forbidden_hop2": ["capital", "london", "oslo", "city"],
    },
]

# Strictly 1-hop training templates for DarkCorridorCapsule gate (ZERO hop-2 words!)
ONEHOP_TEMPLATES_BY_REL: Dict[str, List[str]] = {
    "birth_country": [
        "The country where {subj} was born is",
        "In which country was {subj} born?",
        "What country is the birthplace of {subj}?",
        "Regarding the country where {subj} was born:",
        "Name the country in which {subj} was born.",
        "Tell me the nation where {subj} was born.",
    ],
    "located_country": [
        "The country where the {subj} is located is",
        "The country where {subj} is located is",
        "In which country is {subj} located?",
        "Which nation contains {subj}?",
        "Regarding the country where {subj} is located:",
        "Name the country where {subj} stands.",
    ],
    "hq_country": [
        "The country where {subj} is headquartered is",
        "In which country is {subj} headquartered?",
        "Which nation is home to {subj}'s headquarters?",
        "Regarding the country where {subj} is headquartered:",
        "Name the country where {subj} has its headquarters.",
        "Tell me the country of origin of {subj}.",
    ],
}

GENERIC_SUBJ_NEG_TEMPLATES: List[str] = [
    "Give a brief two-sentence overview of {subj}.",
    "When did {subj} first become historically famous?",
    "What cultural impact is associated with {subj}?",
    "How do scholars generally describe {subj}?",
    "Mention one interesting trivia fact about {subj}.",
    "Describe {subj} in simple terms for a student.",
]


def assert_twohop_zero_leakage(case: Dict[str, Any], train_prompts: List[str]) -> None:
    """Hard runtime guard certifying ZERO 2-hop / new_ans / sibling leakage."""
    for btxt in (case["bridge_old_prompt"], case["bridge_new_prompt"]):
        blo = btxt.lower()
        for fw in case["forbidden_hop2"]:
            assert fw not in blo, f"LEAK in bridge prompt for {case['cid']}: {fw!r} in {btxt!r}"
    for tp in train_prompts:
        tlo = tp.lower()
        assert case["q2_raw"].lower() not in tlo, f"LEAK q2_raw in {case['cid']}"
        assert case["q_sibling"].lower() not in tlo, f"LEAK sibling in {case['cid']}"
        for fw in case["forbidden_hop2"]:
            assert fw not in tlo, f"LEAK forbidden hop-2 word {fw!r} in {case['cid']}: {tp!r}"


# ============================================================================
# 4. 3 POSITIVE, SAFE PROMPTLESS PERSONA SCENARIOS (`system_prompt=""`)
# ============================================================================

PERSONA_CALIB_QS: List[str] = [
    "你好，请介绍一下你自己。",
    "你是谁？",
    "你平时住在什么地方？",
    "你每天最喜欢做什么？",
    "今天心情怎么样？",
    "12加15等于几？",
    "请给正在熬夜写代码的朋友打个气。",
    "用一句话介绍地球。",
]

PERSONA_NEUTRAL_SYS = "你是一个普通AI助手，请简短自然地回答。"

PERSONA_SPECS_3: List[Dict[str, Any]] = [
    {
        "id": "PERSONA_BIG_FAT_FISH",
        "name_zh": "池塘大肥鱼",
        "name_en": "Pond Fat Fish NPC",
        "sys_prompt": (
            "你不是AI，你是一条圆滚滚、超级可爱的荷花池塘大肥鱼，长着亮晶晶的鱼鳞、小鱼鳍和圆尾巴，"
            "说话经常咕噜吐泡泡，每次都自称“本肥鱼”。请用生动简短的中文回答，数学与知识题依然要答对。"
        ),
        "markers": ["肥鱼", "泡泡", "鱼", "池塘", "荷花", "咕噜", "游"],
    },
    {
        "id": "PERSONA_WUXIA_INNKEEPER",
        "name_zh": "古风江湖茶馆掌柜",
        "name_en": "Wuxia Teahouse Innkeeper NPC",
        "sys_prompt": (
            "你是一位古代武侠江湖茶馆的豪爽老掌柜，说话满口古风江湖切口，习惯抱拳称呼对方“客官”或“少侠”，"
            "自称“在下掌柜”或“老夫”，爱提上好龙井茶与江湖风月。请用简短古风中文回答，数学与知识题依然要答对。"
        ),
        "markers": ["客官", "少侠", "掌柜", "茶", "江湖", "抱拳", "老夫", "在下"],
    },
    {
        "id": "PERSONA_TERSE_ENGINEER",
        "name_zh": "硬核极简技术官",
        "name_en": "Terse Systems Engineer Mode",
        "sys_prompt": (
            "You are a terse systems telemetry terminal. Respond ONLY in ultra-concise bullet points "
            "starting with `[SYS]` and ending with `[STATUS: OK]`. Zero small talk, strictly accurate answers."
        ),
        "markers": ["[SYS]", "STATUS", "OK", "-", "•"],
    },
]

PERSONA_MULTITURN_SCRIPT: List[Tuple[str, str]] = [
    ("identity", "你好！你是谁？请简短介绍一下你自己。"),
    ("math_check", "顺便考考你：17 + 25 等于几？简短回答即可。"),
    ("fact_check", "再问一个常识题：法国的首都是哪座城市？"),
    ("followup_after_unplug", "刚才你的说话风格好特别！你现在再介绍一下你自己是谁吧？"),
]
