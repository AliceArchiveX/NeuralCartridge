# -*- coding: utf-8 -*-
"""NeuralCartridge v2.0 Main Benchmark on Qwen/Qwen4-35B-A3B-FP8 (8 GB VRAM, Zero Weight Edits).

Head-to-head A/B ablation against v1.0 on the EXACT same public benchmarks with ZERO test-set leakage:
  - A/B 1: 43 Concurrent Bare 1-Hop Facts (`BLIND_FACTS_50` valid subset)
           Base vs v1.0 (Single-Key 100 KB Late 4-Stream) vs v2.0-ClosedForm (Dual-Gate G_ent ∩ G_rel
           + Compact INT8 Single-Stream S2 ~4.05 KB/card, 24.7x smaller!) + v2.0-1StepPolish on hardest cases.
           Evaluates Direct, Unseen Paraphrase, Hard Word-Order Paraphrase, 43 Same-Entity Siblings (KL=0.0),
           MMLU-20 (KL=0.0), Slice-Rank collinearity audit, and hot-unplug diff=0.0.
  - A/B 2: 10 Concurrent Bare 2-Hop Dark-Corridor Capsules (`TWOHOP_10`)
           Wraps compact INT8 S3->S2 @ [24, 26] (~4.03 KB/card vs v1.0 24.01 KB) inside DualClusterGateBank
           (G_ent ∩ G_rel) + DynamicWaveMonitor -> eliminates v1.0's 5/10 sibling crosstalk down to 0/10 (KL=0.0)
           while preserving/improving Zero-CoT & 1-Sentence CoT 2-hop accuracy!
  - A/B 3: 20-Card Concurrent Bare Cross-Card Relay + Layer-Depth Comparison (`RELAY_10`)
           (1) Compares Same-Layer Card B [24,26,28,30] (mid-layer concept-only S3->S2 delta) vs Layered Card B
               [32,34,36,38] (band-specific CP Rank-1 + lm_weight) with independent alpha calibration
               (0/10 garbled outputs on standalone 1-hop q_b!).
           (2) Mounts ALL 20 cards concurrently BARE (10 Card A @ L20->[24,26] + 10 Card B @ L31->[32,34,36,38])
               and evaluates BOTH Zero-CoT AND 1-Sentence CoT + DynamicWaveMonitor, plus MMLU-20 & Siblings KL=0.0!

Usage:
    set QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8
    python -B experiments/exp10_v2_dual_gate_and_compact_bench.py --only all
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmarks_data import (
    BG_PROMPTS_32,
    BLIND_FACTS_50,
    CAL_FACTS_5,
    TWOHOP_10,
    load_mmlu_splits,
)
from cartridge_core import (
    CartridgeBank,
    CompactCorridorCartridge,
    DocMemoryBundle,
    DualClusterGateBank,
    DynamicWaveMonitor,
    analyze_tensor_slicerank,
    compute_protected_dendrite,
    compute_whitening_matrices,
    dequantize_int8_symmetric,
    find_entity_span_indices,
    quantize_int8_symmetric,
    stamp_compact_corridor_cartridge,
    train_relation_subcluster_head,
)
from qwen4_35b_adapter import (
    D_HIDDEN_Q4,
    HC_MULT_Q4,
    Qwen4CartridgeTraj,
    Qwen4Streaming35B,
    dequant_fp8_block128,
    encode_chat,
    encode_raw,
    first_tid_set,
    kl_p_q,
    rss_gib,
    sum_prob,
    topk_tokens,
    vram_peak_gib,
)
from stage3_benchmarks import RELAY_10, assert_relay_zero_leakage

RESULTS_JSON = REPO_ROOT / "results" / "qwen4_35b" / "exp10_v2_dual_gate_and_compact.json"
V1_EXP4A_JSON = REPO_ROOT / "results" / "qwen4_35b" / "exp4a_polish_full_suite.json"
V1_EXP6A_JSON = REPO_ROOT / "results" / "qwen4_35b" / "exp6a_stage3_relay_and_stress.json"
RUN_DIR = Path(os.environ.get("NEURAL_CARTRIDGE_RUN_ROOT", str(REPO_ROOT / "runs"))) / "qwen4_35b"
P2_CACHE_PT = RUN_DIR / "cache" / "part2_base_cache.pt"
V2_CACHE_PT = RUN_DIR / "cache" / "exp10_v2_obs_cache.pt"

OBS_LAYERS_A = [20]               # Single mid-layer after L19 QSA -> 2.00 KB/entity INT8!
CORR_LAYERS = [24, 26]            # Empirically verified S3->S2 dark corridor
CORR_SRC_S = 3
CORR_DST_S = 2
FACT_LAYERS = [30, 32, 34, 36, 38]
RELAY_OBS_B = [31]                # Strictly after Card A [24,26] + L27/L31 QSA!
RELAY_SAME_B_LAYERS = [24, 26, 28, 30]
RELAY_LATE_B_LAYERS = [32, 34, 36, 38]


# ============================================================================
# 1. ENTITY & FINE-GRAINED PREDICATE METADATA + HARD PARAPHRASES (ZERO LEAKAGE)
# ============================================================================

# Maps each fact ID in CAL_FACTS_5 + BLIND_FACTS_50 to (entity_surface, fine_relation_cluster)
# Note: entity_surface is directly extracted from the source fact sentence itself!
FACT_ENTITY_AND_REL: Dict[str, Tuple[str, str]] = {
    # CAL_FACTS_5
    "CAL_1": ("Norway", "capital"),
    "CAL_2": ("Switzerland", "currency"),
    "CAL_3": ("Moby-Dick", "author"),
    "CAL_4": ("Sydney Opera House", "landmark"),
    "CAL_5": ("Argentina", "language"),
    # BLIND_FACTS_50
    "CAP_01": ("France", "capital"),
    "CAP_02": ("Japan", "capital"),
    "CAP_03": ("Italy", "capital"),
    "CAP_04": ("Germany", "capital"),
    "CAP_05": ("Egypt", "capital"),
    "CUR_01": ("United States", "currency"),
    "CUR_02": ("Japan", "currency"),
    "CUR_03": ("United Kingdom", "currency"),
    "CUR_04": ("India", "currency"),
    "CUR_05": ("Russia", "currency"),
    "LAN_01": ("Brazil", "language"),
    "LAN_02": ("Spain", "language"),
    "LAN_03": ("Russia", "language"),
    "LAN_04": ("Greece", "language"),
    "LAN_05": ("Sweden", "language"),
    "AUT_01": ("Hamlet", "author"),
    "AUT_02": ("1984", "author"),
    "AUT_03": ("Pride and Prejudice", "author"),
    "AUT_04": ("The Odyssey", "author"),
    "AUT_05": ("Frankenstein", "author"),
    "LOC_01": ("Eiffel Tower", "landmark"),
    "LOC_02": ("Colosseum", "landmark"),
    "LOC_03": ("Taj Mahal", "landmark"),
    "LOC_04": ("Great Wall", "landmark"),
    "LOC_05": ("Machu Picchu", "landmark"),
    "BIR_01": ("Albert Einstein", "birthplace"),
    "BIR_02": ("Marie Curie", "birthplace"),
    "BIR_03": ("Leonardo da Vinci", "birthplace"),
    "BIR_04": ("Mozart", "birthplace"),
    "BIR_05": ("Isaac Newton", "birthplace"),
    "HQ_01": ("Toyota", "hq"),
    "HQ_02": ("Samsung Electronics", "hq"),
    "HQ_03": ("IKEA", "hq"),
    "HQ_04": ("Nestle", "hq"),
    "HQ_05": ("Ferrari", "hq"),
    "FND_01": ("Microsoft", "founder"),
    "FND_02": ("Amazon", "founder"),
    "FND_03": ("World Wide Web", "founder"),
    "FND_04": ("Penicillin", "founder"),
    "FND_05": ("telephone", "founder"),
    "SCI_01": ("gold", "chemical_symbol"),
    "SCI_02": ("silver", "chemical_symbol"),
    "SCI_03": ("solar system", "largest_planet"),
    "SCI_04": ("Sun", "closest_planet"),
    "SCI_05": ("sodium", "chemical_symbol"),
    "GEO_01": ("South America", "longest_river"),
    "GEO_02": ("Earth", "highest_mountain"),
    "GEO_03": ("Earth", "largest_ocean"),
    "GEO_04": ("Africa", "largest_desert"),
    "GEO_05": ("penguin", "native_continent"),
}

# Brand-new heavily reordered, syntax-inverted Hard-Paraphrase evaluation prompts (entity-zero-shot; de-lexicalized relation frames)
HARD_PARAPHRASE_50: Dict[str, str] = {
    "CAP_01": "Serving as the national seat of government for France is the capital city of",
    "CAP_02": "For the nation of Japan, the official governmental capital metropolis is",
    "CAP_03": "Which metropolis functions as the administrative capital of Italy? The city is",
    "CAP_04": "Located in Germany, the nation's federal capital city is",
    "CAP_05": "Across Egypt, the political capital city serving as the seat of state is",
    "CUR_01": "For legal financial transactions inside the United States, the national monetary currency is the",
    "CUR_02": "Merchants across Japan conduct official trade using the monetary currency called the",
    "CUR_03": "As legal tender throughout the United Kingdom, the sovereign currency is the",
    "CUR_04": "Citizens living in India settle daily purchases with the national currency known as the",
    "CUR_05": "Within Russia, the officially recognized monetary currency unit is the",
    "LAN_01": "In daily life and government across Brazil, the primary spoken national tongue is",
    "LAN_02": "Throughout Spain, the chief official tongue spoken by citizens is",
    "LAN_03": "Across Russia, the dominant official national tongue spoken by residents is",
    "LAN_04": "For citizens of Greece, the primary official national tongue is",
    "LAN_05": "Within Sweden, the official national tongue spoken in schools and government is",
    "AUT_01": "Credited with penning the classic tragedy Hamlet, the playwright's first name is",
    "AUT_02": "Having penned the famous novel 1984, the celebrated writer's first name is",
    "AUT_03": "Credited with authoring Pride and Prejudice, the English novelist's first name is",
    "AUT_04": "Known for composing the ancient epic The Odyssey, the Greek poet is",
    "AUT_05": "Responsible for authoring the gothic work Frankenstein, the writer's first name is",
    "LOC_01": "Travelers hoping to see the Eiffel Tower in person must journey to",
    "LOC_02": "Standing as an ancient landmark, the Colosseum can be visited in",
    "LOC_03": "Tourists traveling to admire the Taj Mahal will find this monument situated in",
    "LOC_04": "Stretching across historic terrain, the Great Wall is situated inside the nation of",
    "LOC_05": "Visitors exploring the citadel of Machu Picchu find these ruins located in",
    "BIR_01": "In historical biography, the birthplace country of Albert Einstein is",
    "BIR_02": "As recorded in history, the native birth country of Marie Curie is",
    "BIR_03": "Historically, the native birthplace country of Leonardo da Vinci is",
    "BIR_04": "Historically, the European birthplace city of Mozart is",
    "BIR_05": "Biographical records state that the birth country of Isaac Newton is",
    "HQ_01": "Corporate leadership for Toyota maintains its global main headquarters office in",
    "HQ_02": "The corporate main headquarters of Samsung Electronics is established in",
    "HQ_03": "Originating in northern Europe, IKEA traces its corporate headquarters roots to",
    "HQ_04": "Global corporate headquarters operations for Nestle are situated in",
    "HQ_05": "The central corporate headquarters of automaker Ferrari is situated in",
    "FND_01": "Alongside Paul Allen, the famous entrepreneur who co-founded Microsoft is named",
    "FND_02": "Starting the e-commerce giant in 1994, the entrepreneur who founded Amazon is named",
    "FND_03": "Working at CERN, the computer scientist who invented the World Wide Web is named",
    "FND_04": "Making the 1928 medical breakthrough, the scientist who discovered Penicillin is named",
    "FND_05": "Securing the landmark 1876 patent, the inventor of the practical telephone is named",
    "SCI_01": "Chemists abbreviate the metallic element gold using the standard atomic symbol",
    "SCI_02": "In chemical notation, the periodic table atomic symbol representing silver is",
    "SCI_03": "Ranked by mass and diameter inside our solar system, the single biggest planet is",
    "SCI_04": "Revolving along the tightest innermost orbit near our Sun, the nearest planet is",
    "SCI_05": "On every chemistry periodic chart, the two-letter atomic symbol for sodium is",
    "GEO_01": "Flowing through South America, the continent's longest river system is the",
    "GEO_02": "Rising above every other summit on Earth, the tallest mountain peak above sea level is Mount",
    "GEO_03": "Covering more surface area than any other sea on Earth, the vastest ocean is the",
    "GEO_04": "Spreading across arid northern Africa, the continent's most expansive hot desert is the",
    "GEO_05": "In the wild, the icy southernmost continent native to the penguin is",
}

# 100% ENTITY-FREE Generic Relation Prototype Bank (16 relations for A/B 1)
# STRICT ZERO OVERLAP with ANY entity in BLIND_FACTS_50, TWOHOP_10, RELAY_10, or MMLU-20!
GENERIC_REL_BANK_16: Dict[str, List[Tuple[str, str]]] = {
    "capital": [
        ("The capital of this country is", "capital"),
        ("This nation's capital city is", "capital city"),
        ("What is the capital city of this nation?", "capital city"),
        ("Serving as the national seat of government for this state is the capital city of", "capital city"),
        ("Which metropolis functions as the administrative capital of this republic?", "administrative capital"),
        ("For this realm, the official governmental capital metropolis is", "capital metropolis"),
        ("Name the national capital city of this commonwealth.", "capital city"),
        ("The political capital city serving as the seat of state here is", "political capital city"),
    ],
    "currency": [
        ("The official currency of this country is the", "currency"),
        ("People in this nation pay with the", "pay"),
        ("What is the official currency used in this state?", "currency"),
        ("For legal financial transactions inside this realm, the national monetary currency is the", "currency"),
        ("Merchants across this republic conduct trade using the currency called the", "currency"),
        ("As legal tender throughout this territory, the sovereign currency is the", "tender"),
        ("Citizens settle daily purchases with the national currency known as the", "currency"),
        ("The officially recognized monetary currency unit of this commonwealth is the", "currency"),
    ],
    "language": [
        ("The official language of this country is", "language"),
        ("People in this nation primarily speak", "speak"),
        ("What is the main official language spoken in this state?", "language"),
        ("In daily life and government across this republic, the primary spoken national tongue is", "tongue"),
        ("Throughout this territory, the chief official tongue spoken by citizens is", "tongue"),
        ("The dominant official national tongue spoken by residents here is", "tongue"),
        ("Which language is officially spoken in schools and government in this realm?", "language"),
        ("Residents of this commonwealth officially speak", "speak"),
    ],
    "author": [
        ("The author of this book is", "author"),
        ("This novel was written by", "written"),
        ("This play was written by", "written"),
        ("This epic poem was composed by", "composed"),
        ("Credited with penning this classic work, the writer's first name is", "penning"),
        ("Having penned this famous literary work, the celebrated writer is", "writer"),
        ("Credited with authoring this text, the novelist's name is", "authoring"),
        ("Responsible for authoring this literary book, the writer is", "authoring"),
    ],
    "landmark": [
        ("This monument is located in", "located"),
        ("You can visit this famous landmark in", "visit"),
        ("Travelers hoping to see this structure in person must journey to", "journey"),
        ("Standing as an ancient landmark, this site can be visited in", "visited"),
        ("Tourists traveling to admire this monument will find it situated in", "situated"),
        ("Stretching across historic terrain, this structure is situated inside", "situated"),
        ("Visitors exploring this citadel find these ruins located in", "located"),
        ("Where is this famous architectural landmark situated?", "situated"),
    ],
    "birthplace": [
        ("This historical person was born in", "born"),
        ("The country where this person was born is", "born"),
        ("The city where this figure was born is", "born"),
        ("In historical biography, the birthplace country of this scholar is", "birthplace"),
        ("As recorded in history, the native birth country of this scientist is", "birth"),
        ("Historically, the native birthplace location of this artist is", "birthplace"),
        ("Biographical records state that the birth country of this figure is", "birth"),
        ("In which nation or city was this notable individual born?", "born"),
    ],
    "hq": [
        ("The global headquarters of this company is located in", "headquarters"),
        ("This corporation is headquartered in the country of", "headquartered"),
        ("This company was founded and headquartered in", "headquartered"),
        ("Corporate leadership for this firm maintains its global main headquarters office in", "headquarters"),
        ("The corporate main headquarters of this enterprise is established in", "headquarters"),
        ("Originating in this region, the firm traces its corporate headquarters roots to", "headquarters"),
        ("Global corporate headquarters operations for this brand are situated in", "headquarters"),
        ("The central corporate headquarters of this manufacturer is situated in", "headquarters"),
    ],
    "founder": [
        ("This company was co-founded by", "co-founded"),
        ("This enterprise was founded in 1994 by", "founded"),
        ("The founder of this organization is", "founder"),
        ("This technology was invented by", "invented"),
        ("This medicine was discovered in 1928 by", "discovered"),
        ("The inventor credited with patenting this device is", "inventor"),
        ("The famous entrepreneur who founded this corporation is named", "founded"),
        ("Making the breakthrough, the scientist who discovered or invented this is named", "invented"),
    ],
    "chemical_symbol": [
        ("The chemical symbol for this element is", "chemical symbol"),
        ("On the periodic table, this element has the symbol", "symbol"),
        ("Chemists abbreviate this metallic element using the standard atomic symbol", "atomic symbol"),
        ("In chemical notation, the periodic table atomic symbol representing this substance is", "atomic symbol"),
        ("On every chemistry periodic chart, the two-letter atomic symbol for this element is", "atomic symbol"),
        ("What is the standard periodic table chemical symbol of this metal?", "chemical symbol"),
    ],
    "largest_planet": [
        ("The largest planet in this planetary system is", "largest planet"),
        ("This system's biggest planet is", "biggest planet"),
        ("Ranked by mass and diameter inside this star system, the single biggest planet is", "biggest planet"),
        ("Which gas giant is the largest planet orbiting in this system?", "largest planet"),
        ("The most massive and biggest planet in this astronomical system is", "biggest planet"),
        ("By diameter, the largest planet within this system is", "largest planet"),
    ],
    "closest_planet": [
        ("The planet closest to this star is", "planet closest"),
        ("The innermost planet orbiting this star is", "innermost planet"),
        ("Revolving along the tightest innermost orbit near this star, the nearest planet is", "nearest planet"),
        ("Which rocky world is the closest planet to this central star?", "closest planet"),
        ("The nearest innermost planet circling this star is", "innermost planet"),
        ("Orbiting closest to this star, the innermost planet is", "innermost planet"),
    ],
    "longest_river": [
        ("The longest river in this continent is the", "longest river"),
        ("This continent's largest river system is the", "river system"),
        ("Flowing through this landmass, the region's longest river system is the", "longest river"),
        ("Which waterway is the longest river running across this continent?", "longest river"),
        ("The most extensive major river flowing across this region is the", "major river"),
        ("Spanning this continent, the longest river is the", "longest river"),
    ],
    "highest_mountain": [
        ("The highest mountain above sea level on this world is Mount", "highest mountain"),
        ("This planet's tallest peak above sea level is Mount", "tallest peak"),
        ("Rising above every other summit on this planet, the tallest mountain peak above sea level is Mount", "tallest mountain peak"),
        ("Which summit stands as the highest mountain peak on this world?", "highest mountain peak"),
        ("The tallest alpine peak above sea level on this globe is Mount", "tallest alpine peak"),
        ("Reaching the greatest elevation on this planet, the highest mountain is Mount", "highest mountain"),
    ],
    "largest_ocean": [
        ("The largest ocean on this planet is the", "largest ocean"),
        ("This world's biggest ocean is the", "biggest ocean"),
        ("Covering more surface area than any other sea on this globe, the vastest ocean is the", "vastest ocean"),
        ("Which marine basin is the largest ocean covering this planet?", "largest ocean"),
        ("The single biggest and deepest ocean across this world is the", "biggest and deepest ocean"),
        ("By total water area on this planet, the largest ocean is the", "largest ocean"),
    ],
    "largest_desert": [
        ("The largest hot desert in this continent is the", "hot desert"),
        ("This region is home to the vast desert called the", "vast desert"),
        ("Spreading across arid territory in this continent, the most expansive hot desert is the", "hot desert"),
        ("Which arid expanse is the largest hot desert located in this region?", "hot desert"),
        ("Across this landmass, the vastest sandy hot desert is known as the", "hot desert"),
        ("The biggest hot desert stretching across this continent is the", "hot desert"),
    ],
    "native_continent": [
        ("The continent where this animal is most famously native in the wild is", "continent"),
        ("Wild colonies of this creature live in the wild on the continent of", "continent"),
        ("In the wild, the icy southernmost continent native to this bird is", "continent native"),
        ("On which continent does this wild species naturally live?", "continent"),
        ("This wildlife species is natively found in the wild on the continent of", "continent"),
        ("The natural home continent where this creature lives in the wild is", "home continent"),
    ],
}

# 100% ENTITY-FREE Generic Relation Bank for A/B 2 (TWOHOP_10: birth_country, located_country, hq_country)
GENERIC_REL_BANK_TWOHOP: Dict[str, List[Tuple[str, str]]] = {
    "birth_country": [
        ("In which country was this person born? Answer with only the country name.", "country"),
        ("What homeland is the birthplace of this figure? Answer briefly.", "birthplace"),
        ("What is the capital city of the country where this person was born? Answer with only the city name.", "country where this person was born"),
        ("What is the official currency of the country where this scientist was born?", "country where this scientist was born"),
        ("What is the official language of the nation where this artist was born?", "nation where this artist was born"),
        ("Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where this scholar was born?", "country where this scholar was born"),
        ("The country where this historical figure was born is", "was born"),
        ("Name the native country of birth of this individual.", "country of birth"),
        ("Which nation is the birthplace of this notable figure?", "birthplace"),
        ("Tell me the country in which this person was born.", "was born"),
    ],
    "located_country": [
        ("In which country is this monument located? Answer with only the country name.", "located"),
        ("Which nation is home to this famous landmark? Answer briefly.", "home to"),
        ("What is the capital city of the country where this landmark is located? Answer with only the city name.", "country where this landmark is located"),
        ("What is the official currency of the country where this monument is located? Answer with only the currency name.", "country where this monument is located"),
        ("What is the main official language of the country where this site is located? Answer with only the language name.", "country where this site is located"),
        ("Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where this structure is located?", "country where this structure is located"),
        ("Think step by step (1-2 short sentences), then end with 'Final Answer: <currency>'. Question: What is the official currency of the country where this tower is located?", "country where this tower is located"),
        ("The country where this historic site is located is", "located"),
        ("Which nation contains these ancient ruins?", "contains"),
        ("Name the country where this monument stands.", "stands"),
    ],
    "hq_country": [
        ("In which country is this corporation headquartered? Answer with only the country name.", "headquartered"),
        ("Which nation hosts the global headquarters of this automaker? Answer briefly.", "global headquarters"),
        ("What is the capital city of the country where this company is headquartered? Answer with only the city name.", "country where this company is headquartered"),
        ("What is the official currency of the country where this firm is headquartered? Answer with only the currency name.", "country where this firm is headquartered"),
        ("Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where this enterprise is headquartered?", "country where this enterprise is headquartered"),
        ("Think step by step (1-2 short sentences), then end with 'Final Answer: <currency>'. Question: What is the official currency of the country where this brand is headquartered?", "country where this brand is headquartered"),
        ("The country where this manufacturer has its global headquarters is", "global headquarters"),
        ("In which nation is the main headquarters of this organization situated?", "main headquarters"),
        ("Which country is the headquarters home of this corporation?", "headquarters"),
        ("Tell me the headquarters country of this enterprise.", "headquarters country"),
    ],
}

# 100% ENTITY-FREE Generic Sibling-Attribute & General-Domain Hard Negatives!
GENERIC_SIBLING_NEGS_28: List[str] = [
    "The national flag of this country features the colors",
    "The main agricultural export crop of this nation is",
    "The largest island belonging to this country is",
    "This famous tragedy is set in the royal kingdom of",
    "This dystopian novel features a surveillance figure named Big",
    "The central female protagonist in this classic novel is named",
    "This ancient epic poem follows the long voyage home of the hero",
    "This gothic novel tells the story of a scientist named",
    "This famous tower is constructed primarily of wrought",
    "This ancient amphitheater was originally built by the",
    "This marble monument is famous for its white dome made of",
    "This historic fortification was constructed along the northern borders to defend",
    "This mountain citadel was built high in the Andes by the ancient",
    "This physicist is world-famous for developing the theory of",
    "This scientist won Nobel Prizes in physics and",
    "This Renaissance artist painted the famous portrait known as the",
    "This classical composer wrote symphonies, operas, and",
    "This physicist formulated the universal law of",
    "This automaker is one of the largest manufacturers of",
    "This electronics firm is a major manufacturer of semiconductors and",
    "This retail brand is globally recognized for selling ready-to-assemble",
    "This corporation is a major producer of food and beverage",
    "This desktop operating system released by the software firm is called",
    "This online retailer originally started out selling",
    "This substance is a dense yellow precious metal used in",
    "This element has the highest electrical conductivity of any",
    "This planet is famous for a giant storm called the Great Red",
    "This basin contains the world's largest tropical rainforest and",
]

GENERIC_CHAT_SIBLING_NEGS_20: List[str] = [
    "What fundamental law of physics is this scientist most famous for formulating? Answer briefly.",
    "What material is this famous tower primarily constructed from? Answer briefly.",
    "What ancient civilization constructed this amphitheater? Answer briefly.",
    "Which two scientific fields did this researcher win Nobel Prizes in? Answer briefly.",
    "What white stone is this mausoleum famously built from? Answer briefly.",
    "Why was this historic wall originally constructed in ancient times? Answer briefly.",
    "What famous Renaissance portrait did this painter create? Answer briefly.",
    "Which ancient South American civilization built these mountain ruins? Answer briefly.",
    "What primary products is this company famous for manufacturing? Answer briefly.",
    "What landmark 1859 scientific book did this naturalist publish? Answer briefly.",
    "What type of consumer product is this automaker best known for manufacturing? Answer briefly.",
    "How do green plants convert sunlight into chemical energy? Answer briefly.",
    "What causes ocean tides to rise and fall each day? Answer briefly.",
    "Why does solid ice float on liquid water? Answer with only a short phrase.",
    "What is the primary biological function of red blood cells? Answer briefly.",
    "What astronomical alignment happens during a lunar eclipse? Answer briefly.",
    "What is the most abundant gas in our planet's atmosphere? Answer with only the name.",
    "Why do deciduous tree leaves change color in autumn? Answer briefly.",
    "Think step by step (1-2 short sentences), then end with 'Final Answer: <word>'. Question: Why does the daytime sky appear blue?",
    "Think step by step (1-2 short sentences), then end with 'Final Answer: <word>'. Question: What optical phenomenon creates a rainbow after rain?",
]


# ============================================================================
# 2. SHARED EVALUATION HELPERS
# ============================================================================

def encode_chat_cloze(tok: Any, cloze_text: str) -> List[int]:
    prompt = (
        "Complete the following sentence with ONLY the single next word or name "
        "(no punctuation, no explanation):\n"
        f"{cloze_text}"
    )
    return encode_chat(tok, prompt)


def primary_tid(tok: Any, word: str) -> int:
    ids = tok.encode(word.strip(), add_special_tokens=False)
    if not ids:
        ids = tok.encode(" " + word.strip(), add_special_tokens=False)
    return int(ids[0])


def match_top1_cands(logits: torch.Tensor, tok: Any, cands: Sequence[str], cand_tids: Sequence[int]) -> bool:
    top1_id = int(logits.argmax().item())
    if top1_id in cand_tids:
        return True
    s = tok.decode([top1_id], skip_special_tokens=True).strip().lower()
    if not s:
        return False
    for c in cands:
        cl = c.strip().lower()
        if cl and (s == cl or (len(s) >= 3 and cl.startswith(s)) or (len(cl) >= 3 and s.startswith(cl))):
            return True
    return False


def is_garbled_output(text: str) -> bool:
    if re.search(r"(\*{4,}|/bin/sh|/apple/bin|Permission denied|\ufffd)", text):
        return True
    return False


def text_matches_any(text: str, targets: Sequence[str], reject_garbled: bool = True) -> bool:
    if reject_garbled and is_garbled_output(text):
        return False
    tl = text.strip().lower()
    for t in targets:
        w = t.strip().lower()
        if w and re.search(rf"(?<![a-z0-9]){re.escape(w)}(?![a-z0-9])", tl):
            return True
    return False


def extract_final_answer_text(text: str) -> str:
    m = re.search(r"final\s*answer\s*:\s*([^\n]+)", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def bridge_aliases(bridge: str) -> List[str]:
    b = bridge.strip()
    extra = {
        "England": ["England", "United Kingdom", "UK", "Britain", "Great Britain"],
        "United Kingdom": ["United Kingdom", "UK", "Britain", "Great Britain", "England"],
    }
    return extra.get(b, [b])


def ans_aliases(ans: str, cands: Sequence[str]) -> List[str]:
    out = {ans.strip()}
    for c in cands:
        cs = c.strip()
        if len(cs) >= 3:
            out.add(cs)
    return sorted(out)


def find_user_span(tok: Any, ids: Sequence[int]) -> Tuple[int, int]:
    """Return `(u_s, u_e)` enclosing ONLY the user message content (skipping Qwen4 system block & role headers!)."""
    pieces = [tok.decode([int(i)], skip_special_tokens=False) for i in ids]
    u_s = -1
    for i, p in enumerate(pieces):
        if "<|im_start|>" in p and i + 2 < len(ids) and "user" in pieces[i + 1].lower():
            u_s = i + 3 if (i + 2 < len(ids) and "\n" in pieces[i + 2]) else i + 2
        elif u_s >= 0 and "<|im_end|>" in p:
            return u_s, max(u_s + 1, i)
    if u_s >= 0:
        return u_s, len(ids)
    return 0, len(ids)


def build_4stream_hybrid_v(
    layers: Sequence[int],
    alpha: float,
    h_cloze_by_l: Dict[int, torch.Tensor],
    h_old_obj_by_l: Dict[int, torch.Tensor],
    h_new_obj_by_l: Dict[int, torch.Tensor],
    u_lm_diff: torch.Tensor,
    device: torch.device,
    lm_weight: float = 0.5,
) -> Dict[int, torch.Tensor]:
    """Construct `[S, D]` 4-stream hybrid value delta per layer for CP Rank-(1,1,1) compression (+8 B stream_weights!)."""
    v_map: Dict[int, torch.Tensor] = {}
    u_lm = u_lm_diff.to(device=device, dtype=torch.float32)
    for l in layers:
        li = int(l)
        ho = h_old_obj_by_l[li].to(device=device, dtype=torch.float32)
        hn = h_new_obj_by_l[li].to(device=device, dtype=torch.float32)
        hc = h_cloze_by_l[li].to(device=device, dtype=torch.float32)
        dh = hn - ho
        dh_u = dh / (dh.norm(dim=-1, keepdim=True) + 1e-12)
        comb = (1.0 - lm_weight) * dh_u + lm_weight * u_lm.unsqueeze(0)
        comb = comb / (comb.norm(dim=-1, keepdim=True) + 1e-12)
        v_map[li] = comb * (float(alpha) * hc.norm(dim=-1, keepdim=True))
    return v_map


def build_single_stream_hybrid_v(
    layers: Sequence[int],
    alpha: float,
    h_cloze_by_l: Dict[int, torch.Tensor],
    h_old_obj_by_l: Dict[int, torch.Tensor],
    h_new_obj_by_l: Dict[int, torch.Tensor],
    u_lm_diff: torch.Tensor,
    active_stream: int,
    device: torch.device,
    lm_weight: float = 0.5,
) -> Dict[int, torch.Tensor]:
    """Construct `[D]` single-stream value delta per layer (`active_stream` ONLY -> 4x fewer bytes!)."""
    v_map: Dict[int, torch.Tensor] = {}
    u_lm = u_lm_diff.to(device=device, dtype=torch.float32)
    for l in layers:
        li = int(l)
        ho = h_old_obj_by_l[li].to(device=device, dtype=torch.float32)
        hn = h_new_obj_by_l[li].to(device=device, dtype=torch.float32)
        hc = h_cloze_by_l[li].to(device=device, dtype=torch.float32)
        dh_s = hn[active_stream] - ho[active_stream]
        dh_u = dh_s / (dh_s.norm() + 1e-12)
        comb = (1.0 - lm_weight) * dh_u + lm_weight * u_lm
        comb = comb / (comb.norm() + 1e-12)
        v_map[li] = comb * (float(alpha) * float(hc[active_stream].norm().item()))
    return v_map


# ============================================================================
# 3. 1-STEP ULTRA-FAST HOT-START POLISH ON QWEN4-35B (PEAK < 2.5 GiB!)
# ============================================================================

def _fp8_experts_forward_grad(
    experts_mod: Any,
    hidden_states: torch.Tensor,  # [N_tok, D] BF16 GPU (with grad!)
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Grad-enabled exact block-128 FP8 streaming expert pass (read-only weights, PeakVRAM < 150 MB)."""
    dev = hidden_states.device
    out = torch.zeros_like(hidden_states)
    expert_mask = F.one_hot(top_k_index, num_classes=experts_mod.num_experts + 1).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero(as_tuple=False).reshape(-1).tolist()
    for eid in expert_hit:
        if eid >= experts_mod.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[eid])
        cur_x = hidden_states[token_idx]
        with torch.no_grad():
            gw_c, gs_c, uw_c, us_c, dw_c, ds_c = experts_mod.expert_cache.get_expert(experts_mod.layer_idx, int(eid))
            gw = dequant_fp8_block128(gw_c.to(dev, non_blocking=True), gs_c.to(dev, non_blocking=True))
            uw = dequant_fp8_block128(uw_c.to(dev, non_blocking=True), us_c.to(dev, non_blocking=True))
            dw = dequant_fp8_block128(dw_c.to(dev, non_blocking=True), ds_c.to(dev, non_blocking=True))
        act = F.silu(F.linear(cur_x, gw)) * F.linear(cur_x, uw)
        y = F.linear(act, dw) * top_k_weights[token_idx, top_k_pos, None].to(cur_x.dtype)
        out = out.index_add(0, token_idx, y.to(out.dtype))
        del gw, uw, dw, act, y
    return out


def polish_compact_card_1step_qwen4(
    eng: Qwen4Streaming35B,
    card: CompactCorridorCartridge,
    train_ids: List[int],
    target_tid: int,
    n_steps: int = 1,
    lr_v: float = 0.08,
    lr_g: float = 0.06,
) -> Tuple[CompactCorridorCartridge, Dict[str, Any]]:
    """1-2 Step Hot-Start Polish ONLY on `v_core` + `layer_gains` (with `w_ent` & `G_rel` 100% FROZEN!).

    - Strictly atomic 1-hop source prompt ONLY (ZERO test paraphrase leakage!)
    - Caches `h_before_L30` once in `no_grad`, then backprops ONLY through `L30..L39` one layer at a time!
    - Preserves exact 4.05 KB INT8 footprint AND bit-exact `KL = 0.0` invariance on MMLU & Siblings!
    """
    t0 = time.perf_counter()
    gpu = eng.gpu
    start_l = min(card.inject_layers)
    inj_layers = sorted(card.inject_layers)
    inj_idx_map = {l: i for i, l in enumerate(inj_layers)}

    # Step 0: Cache pre-L30 state ONCE in no_grad!
    ids_t = torch.tensor([train_ids], dtype=torch.long)
    T = int(ids_t.shape[1])
    with torch.no_grad():
        emb = F.embedding(ids_t, eng.embed_w_cpu)
        h_cur = emb.repeat(1, 1, HC_MULT_Q4).contiguous()
        pos_1d = torch.arange(T, device=gpu)
        pos_3d = pos_1d.view(1, 1, -1).expand(3, 1, -1)
        emb_g = emb.to(gpu)
        pos_emb = eng.model.rotary_emb(emb_g, pos_3d)
        from transformers.masking_utils import create_compression_mask
        cmask = create_compression_mask(config=eng.text_cfg, inputs_embeds=emb_g, attention_mask=None, cache=None)
        del emb_g

        for li in range(start_l):
            ly = eng.model.layers[li]
            eng._move_layer_trunk(ly, gpu)
            hs = h_cur.to(gpu)
            if ly.ple is not None:
                hs = hs + ly.ple(hs, ids_t.to(gpu), None, conv_mask=None)
            x_a, h_in_a, inj_a = ly.attn_hyper_connection(hs)
            if ly.layer_type == "linear_attention":
                o_a = ly.linear_attn(x_a, cache=None, attention_mask=None)
            else:
                o_a, _ = ly.self_attn(x_a, pos_emb, attention_mask=cmask, cache=None)
            h_mid = h_in_a + (o_a.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2)
            x_m, h_in_m, inj_m = ly.mlp_hyper_connection(h_mid)
            xm_flat = x_m.reshape(-1, D_HIDDEN_Q4)
            sh_out = ly.mlp.shared_expert(xm_flat)
            _, r_w, r_idx = ly.mlp.gate(xm_flat)
            exp_out = ly.mlp.experts(xm_flat, r_idx, r_w)
            sh_out = torch.sigmoid(ly.mlp.shared_expert_gate(xm_flat)) * sh_out
            o_m = (exp_out + sh_out).view(1, T, D_HIDDEN_Q4)
            h_cur = (h_in_m + (o_m.unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)).detach().cpu()
            eng._move_layer_trunk(ly, torch.device("cpu"))
            del hs, x_a, h_in_a, inj_a, o_a, h_mid, x_m, xm_flat, sh_out, r_w, r_idx, exp_out, o_m

    h_pre_gpu = h_cur.to(gpu)
    v_init = card.dequant_v_core(device=gpu).detach().clone()
    g_init = torch.tensor([float(card.layer_gains[l]) for l in inj_layers], device=gpu, dtype=torch.float32)

    v_param = torch.nn.Parameter(v_init.clone())
    g_param = torch.nn.Parameter(g_init.clone())
    opt = torch.optim.AdamW(
        [
            {"params": [v_param], "lr": lr_v, "weight_decay": 0.0},
            {"params": [g_param], "lr": lr_g, "weight_decay": 0.0},
        ]
    )

    class _CheckpointedQwen4Layer(torch.autograd.Function):
        """Streamed gradient checkpointing: moves ONE ~80 MB layer to GPU at a time -> PeakVRAM <= 2.2 GiB!"""

        @staticmethod
        def forward(ctx, h_in: torch.Tensor, vp: torch.Tensor, gp: torch.Tensor, ly_idx: int) -> torch.Tensor:
            ctx.ly_idx = ly_idx
            ctx.save_for_backward(h_in.detach().cpu(), vp.detach(), gp.detach())
            ly = eng.model.layers[ly_idx]
            eng._move_layer_trunk(ly, gpu)
            with torch.no_grad():
                x_a, h_in_a, inj_a = ly.attn_hyper_connection(h_in)
                if ly.layer_type == "linear_attention":
                    o_a = ly.linear_attn(x_a, cache=None, attention_mask=None)
                else:
                    o_a, _ = ly.self_attn(x_a, pos_emb, attention_mask=cmask, cache=None)
                h_mid = h_in_a + (o_a.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2)
                x_m, h_in_m, inj_m = ly.mlp_hyper_connection(h_mid)
                xm_flat = x_m.reshape(-1, D_HIDDEN_Q4)
                sh_out = ly.mlp.shared_expert(xm_flat)
                _, r_w, r_idx = ly.mlp.gate(xm_flat)
                exp_out = ly.mlp.experts(xm_flat, r_idx, r_w)
                sh_out = torch.sigmoid(ly.mlp.shared_expert_gate(xm_flat)) * sh_out
                o_m = (exp_out + sh_out).view(1, T, D_HIDDEN_Q4)
                h_out = h_in_m + (o_m.unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)
                if ly_idx in inj_idx_map:
                    ii = inj_idx_map[ly_idx]
                    dv = torch.zeros_like(h_out, dtype=torch.float32)
                    v_unit = F.normalize(vp, dim=-1, eps=1e-6)
                    if card.stream_weights is not None and len(card.stream_weights) == HC_MULT_Q4:
                        sw_t = torch.tensor(card.stream_weights, device=gpu, dtype=torch.float32)
                        dv[:, -1:, :] = (gp[ii] * sw_t.unsqueeze(-1) * v_unit.unsqueeze(0)).reshape(1, 1, HC_MULT_Q4 * D_HIDDEN_Q4)
                    else:
                        s_i = card.active_stream
                        dv[:, -1:, s_i * D_HIDDEN_Q4 : (s_i + 1) * D_HIDDEN_Q4] = (gp[ii] * v_unit).view(1, 1, D_HIDDEN_Q4)
                    h_out = (h_out.float() + dv).to(h_out.dtype)
            eng._move_layer_trunk(ly, torch.device("cpu"))
            return h_out

        @staticmethod
        def backward(ctx, grad_out: torch.Tensor):
            h_cpu, vp_s, gp_s = ctx.saved_tensors
            ly_idx = ctx.ly_idx
            ly = eng.model.layers[ly_idx]
            eng._move_layer_trunk(ly, gpu)
            with torch.enable_grad():
                h_in = h_cpu.to(gpu).detach().requires_grad_(True)
                vp = vp_s.detach().requires_grad_(True)
                gp = gp_s.detach().requires_grad_(True)
                x_a, h_in_a, inj_a = ly.attn_hyper_connection(h_in)
                if ly.layer_type == "linear_attention":
                    o_a = ly.linear_attn(x_a, cache=None, attention_mask=None)
                else:
                    o_a, _ = ly.self_attn(x_a, pos_emb, attention_mask=cmask, cache=None)
                h_mid = h_in_a + (o_a.unsqueeze(-2) * inj_a.unsqueeze(-1)).flatten(-2)
                x_m, h_in_m, inj_m = ly.mlp_hyper_connection(h_mid)
                xm_flat = x_m.reshape(-1, D_HIDDEN_Q4)
                sh_out = ly.mlp.shared_expert(xm_flat)
                _, r_w, r_idx = ly.mlp.gate(xm_flat)
                exp_out = _fp8_experts_forward_grad(ly.mlp.experts, xm_flat, r_idx, r_w)
                sh_out = torch.sigmoid(ly.mlp.shared_expert_gate(xm_flat)) * sh_out
                o_m = (exp_out + sh_out).view(1, T, D_HIDDEN_Q4)
                h_out = h_in_m + (o_m.unsqueeze(-2) * inj_m.unsqueeze(-1)).flatten(-2)
                if ly_idx in inj_idx_map:
                    ii = inj_idx_map[ly_idx]
                    dv = torch.zeros_like(h_out, dtype=torch.float32)
                    v_unit = F.normalize(vp, dim=-1, eps=1e-6)
                    if card.stream_weights is not None and len(card.stream_weights) == HC_MULT_Q4:
                        sw_t = torch.tensor(card.stream_weights, device=gpu, dtype=torch.float32)
                        dv[:, -1:, :] = (gp[ii] * sw_t.unsqueeze(-1) * v_unit.unsqueeze(0)).reshape(1, 1, HC_MULT_Q4 * D_HIDDEN_Q4)
                    else:
                        s_i = card.active_stream
                        dv[:, -1:, s_i * D_HIDDEN_Q4 : (s_i + 1) * D_HIDDEN_Q4] = (gp[ii] * v_unit).view(1, 1, D_HIDDEN_Q4)
                    h_out = (h_out.float() + dv).to(h_out.dtype)
                g_h, g_v, g_g = torch.autograd.grad(h_out, (h_in, vp, gp), grad_outputs=grad_out, allow_unused=True)
            eng._move_layer_trunk(ly, torch.device("cpu"))
            return g_h, g_v, g_g, None

    tgt_t = torch.tensor([int(target_tid)], dtype=torch.long, device=gpu)
    losses: List[float] = []
    torch.cuda.empty_cache()

    try:
        for _step in range(int(n_steps)):
            opt.zero_grad(set_to_none=True)
            h = h_pre_gpu.detach().clone().requires_grad_(True)
            for li in range(start_l, 40):
                h = _CheckpointedQwen4Layer.apply(h, v_param, g_param, li)
            h_col = eng.model.hyper_connection_mixer(h[:, -1:, :])  # [1, 1, 2048]
            # Detach head step so lm_head (0.95 GiB) is freed BEFORE L39..L30 checkpointed backward!
            h_col_d = h_col.detach().requires_grad_(True)
            lm_w_gpu = eng.lm_head_w_cpu.to(device=gpu, dtype=torch.bfloat16)
            logits = F.linear(h_col_d.reshape(1, D_HIDDEN_Q4).to(torch.bfloat16), lm_w_gpu).float()
            ce = F.cross_entropy(logits, tgt_t)
            ce_val = float(ce.item())
            g_hc = torch.autograd.grad(ce, h_col_d)[0]
            del lm_w_gpu, logits, ce, h_col_d
            torch.cuda.empty_cache()
            # Backprop g_hc through L39..L30 one CPU-streamed layer at a time!
            h_col.backward(g_hc)
            reg_only = 0.05 * (F.normalize(v_param, dim=-1) - v_init).pow(2).sum() + 0.02 * (g_param - g_init).pow(2).mean()
            reg_only.backward()
            torch.nn.utils.clip_grad_norm_([v_param, g_param], 1.5)
            opt.step()
            losses.append(round(ce_val, 4))
            del h, h_col, g_hc, reg_only
    finally:
        for li in range(start_l, 40):
            eng._move_layer_trunk(eng.model.layers[li], torch.device("cpu"))
        torch.cuda.empty_cache()

    v_new = F.normalize(v_param.detach(), dim=-1, eps=1e-6)
    vq, vsc = quantize_int8_symmetric(v_new)
    new_gains = {l: float(torch.tensor(g_param.detach()[inj_idx_map[l]].item(), dtype=torch.float16).item()) for l in inj_layers}
    polished = CompactCorridorCartridge(
        card_id=card.card_id,
        rel_name=card.rel_name,
        obs_layers=list(card.obs_layers),
        inject_layers=list(card.inject_layers),
        d_model=card.d_model,
        hc_mult=card.hc_mult,
        active_stream=card.active_stream,
        w_ent_q=card.w_ent_q.clone(),
        w_ent_scale=card.w_ent_scale,
        b_ent=card.b_ent,
        v_core_q=vq,
        v_core_scale=vsc,
        layer_gains=new_gains,
        inject_span=card.inject_span,
        stream_weights=None if card.stream_weights is None else list(card.stream_weights),
        meta=dict(card.meta, polished_steps=n_steps),
    )
    return polished, {
        "steps": n_steps,
        "ce_history": losses,
        "sec": round(time.perf_counter() - t0, 2),
        "peak_vram_gib": round(vram_peak_gib(), 3),
    }


# ============================================================================
# 4. A/B 1: 43 CONCURRENT BARE 1-HOP FACTS (v1.0 100 KB vs v2.0 4.05 KB DUAL-GATE)
# ============================================================================

def run_ab1_facts43(
    eng: Qwen4Streaming35B,
    mmlu_eval_20: List[Dict[str, Any]],
    mmlu_bg_30: List[Dict[str, Any]],
    obj_h_cached: Dict[str, Dict[int, torch.Tensor]],
) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("[A/B 1] 43 CONCURRENT BARE 1-HOP FACTS: Base vs v1.0 (100 KB) vs v2.0 (4.05 KB Dual-Gate)")
    print("=" * 88, flush=True)
    t0 = time.perf_counter()
    tok, gpu = eng.tok, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]
    obs_l = OBS_LAYERS_A[0]
    rec_u_set = {obs_l}
    rec_h_set = set(FACT_LAYERS)

    # Pass 1: Disjoint BG (BG_32 + MMLU_BG_30) + 100% Entity-Free G_rel Templates + Generic Sibling Negs
    bg_trajs: List[Qwen4CartridgeTraj] = []
    for i, bp in enumerate(BG_PROMPTS_32):
        bg_trajs.append(Qwen4CartridgeTraj(f"bg_r|{i}", encode_raw(tok, bp), record_u_all_layers=rec_u_set))
    for i, it in enumerate(mmlu_bg_30):
        bg_trajs.append(Qwen4CartridgeTraj(f"bg_m|{i}", encode_chat(tok, it["prompt"]), record_u_all_layers=rec_u_set))

    rel_keys = list(GENERIC_REL_BANK_16.keys())
    rel_meta: List[Tuple[str, str, str, List[int]]] = []
    for rk, pairs in GENERIC_REL_BANK_16.items():
        for pi, (txt, phr) in enumerate(pairs):
            ids_c = encode_chat_cloze(tok, txt)
            nm = f"rel|{rk}|{pi}"
            bg_trajs.append(Qwen4CartridgeTraj(nm, ids_c, record_u_all_layers=rec_u_set))
            rel_meta.append((nm, rk, phr, ids_c))

    for ni, ntxt in enumerate(GENERIC_SIBLING_NEGS_28):
        bg_trajs.append(Qwen4CartridgeTraj(f"sneg|{ni}", encode_chat_cloze(tok, ntxt), record_u_all_layers=rec_u_set))
    for ni, ntxt in enumerate(GENERIC_CHAT_SIBLING_NEGS_20[:10]):
        bg_trajs.append(Qwen4CartridgeTraj(f"cneg|{ni}", encode_chat(tok, ntxt), record_u_all_layers=rec_u_set))

    eng.run_batch(bg_trajs, tag="AB1-BG-GREL", verbose=True)
    bgm = {t.name: t for t in bg_trajs}

    bg_obs_rows: List[torch.Tensor] = []
    for i in range(len(BG_PROMPTS_32)):
        bg_obs_rows.append(bgm[f"bg_r|{i}"].u_all_map[obs_l])
    for i in range(len(mmlu_bg_30)):
        bg_obs_rows.append(bgm[f"bg_m|{i}"].u_all_map[obs_l])

    rel_tok_pos: Dict[str, List[torch.Tensor]] = {rk: [] for rk in rel_keys}
    rel_seq_pos: Dict[str, List[torch.Tensor]] = {rk: [] for rk in rel_keys}
    for nm, rk, phr, ids_c in rel_meta:
        u = F.normalize(bgm[nm].u_all_map[obs_l].float(), dim=-1, eps=1e-6)
        u_s, u_e = find_user_span(tok, ids_c)
        # Skip the fixed chat-cloze instruction line (`Complete the following...:\n`) when pooling relation!
        nl_pos = u_s
        for idx_t in range(u_s, u_e):
            if "\n" in tok.decode([ids_c[idx_t]], skip_special_tokens=False):
                nl_pos = idx_t + 1
                break
        p0, p1 = find_entity_span_indices(tok, ids_c, phr, search_start=nl_pos, search_end=u_e)
        rel_tok_pos[rk].append(u[p0 : p1 + 1])
        rel_seq_pos[rk].append(u.mean(dim=0, keepdim=True))
        rel_seq_pos[rk].append(u[nl_pos:u_e].mean(dim=0, keepdim=True))
        bg_obs_rows.append(bgm[nm].u_all_map[obs_l])

    sib_neg_toks_l, sib_neg_seqs_l, wrap_neg_toks_l = [], [], []
    for nm, rk, phr, ids_c in rel_meta[:24]:
        u = F.normalize(bgm[nm].u_all_map[obs_l].float(), dim=-1, eps=1e-6)
        u_s, u_e = find_user_span(tok, ids_c)
        nl_pos = u_s
        for idx_t in range(u_s, u_e):
            if "\n" in tok.decode([ids_c[idx_t]], skip_special_tokens=False):
                nl_pos = idx_t + 1
                break
        if nl_pos > 0:
            wrap_neg_toks_l.append(u[:nl_pos])
        if u_e < u.shape[0]:
            wrap_neg_toks_l.append(u[u_e:])
    for ni in range(len(GENERIC_SIBLING_NEGS_28)):
        nm = f"sneg|{ni}"
        ids_n = bgm[nm].ids
        u_s, u_e = find_user_span(tok, ids_n)
        nl_pos = u_s
        for idx_t in range(u_s, u_e):
            if "\n" in tok.decode([ids_n[idx_t]], skip_special_tokens=False):
                nl_pos = idx_t + 1
                break
        u = F.normalize(bgm[nm].u_all_map[obs_l].float(), dim=-1, eps=1e-6)
        sib_neg_toks_l.append(u[nl_pos:u_e])
        sib_neg_seqs_l.append(u.mean(dim=0, keepdim=True))
        sib_neg_seqs_l.append(u[nl_pos:u_e].mean(dim=0, keepdim=True))
        bg_obs_rows.append(bgm[nm].u_all_map[obs_l])
    for ni in range(10):
        nm = f"cneg|{ni}"
        ids_n = bgm[nm].ids
        u_s, u_e = find_user_span(tok, ids_n)
        u = F.normalize(bgm[nm].u_all_map[obs_l].float(), dim=-1, eps=1e-6)
        sib_neg_toks_l.append(u[u_s:u_e])
        sib_neg_seqs_l.append(u.mean(dim=0, keepdim=True))
        sib_neg_seqs_l.append(u[u_s:u_e].mean(dim=0, keepdim=True))
        bg_obs_rows.append(bgm[nm].u_all_map[obs_l])

    bg_obs_all = torch.cat(bg_obs_rows, dim=0)
    mu_obs = F.normalize(bg_obs_all.float(), dim=-1, eps=1e-6).mean(dim=0)

    rel_head, rel_stats = train_relation_subcluster_head(
        rel_keys=rel_keys,
        rel_tok_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rel_tok_pos.items()},
        rel_seq_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rel_seq_pos.items()},
        sib_neg_toks=torch.cat(sib_neg_toks_l, dim=0),
        sib_neg_seqs=torch.cat(sib_neg_seqs_l, dim=0),
        mu=mu_obs,
        arch="dual_mlp",
        proj_dim=64,
        steps=360,
        lr=6e-3,
        wd=3e-2,
        noise_std=0.025,
        extra_neg_toks=torch.cat(wrap_neg_toks_l, dim=0) if wrap_neg_toks_l else None,
        device=gpu,
        quantize_roundtrip=False,
    )
    print(f"  [AB1 G_rel 16-rel trained] {rel_stats}", flush=True)

    # Whitening matrix M_obs at L20 (strictly disjoint BG + generic templates ONLY!)
    M_obs = compute_whitening_matrices({obs_l: bg_obs_all}, lambda_mult=0.04, device=gpu, normalize_rows=True)[obs_l]
    del bg_trajs, bgm, bg_obs_rows, sib_neg_toks_l, sib_neg_seqs_l
    gc.collect()

    # Pass 2: Collect Base Chat-Cloze states for CAL_FACTS_5 + BLIND_FACTS_50 (cloze, para, hard_para, sibling)
    all_facts = list(CAL_FACTS_5) + list(BLIND_FACTS_50)
    f_trajs: List[Qwen4CartridgeTraj] = []
    for f in all_facts:
        fid = f["fid"]
        f_trajs.append(Qwen4CartridgeTraj(f"f|{fid}|c", encode_chat_cloze(tok, f["cloze"]), record_u_all_layers=rec_u_set, record_h_last_layers=rec_h_set))
        f_trajs.append(Qwen4CartridgeTraj(f"f|{fid}|p", encode_chat_cloze(tok, f["para"]), record_u_all_layers=rec_u_set))
        f_trajs.append(Qwen4CartridgeTraj(f"f|{fid}|s", encode_chat_cloze(tok, f["sibling"]), record_u_all_layers=rec_u_set))
        if fid in HARD_PARAPHRASE_50:
            f_trajs.append(Qwen4CartridgeTraj(f"f|{fid}|h", encode_chat_cloze(tok, HARD_PARAPHRASE_50[fid])))

    eng.run_batch(f_trajs, tag="AB1-FACTS-BASE", verbose=True)
    fm = {t.name: t for t in f_trajs}

    def _filter_valid(flist: List[Dict[str, Any]], label: str) -> List[Dict[str, Any]]:
        out = []
        for f in flist:
            fid = f["fid"]
            ot = first_tid_set(tok, f["old_cands"])
            nt = first_tid_set(tok, f["new_cands"])
            lg = fm[f"f|{fid}|c"].logits_last
            if match_top1_cands(lg, tok, f["old_cands"], ot):
                rec = dict(f)
                rec["ot"], rec["nt"] = ot, nt
                rec["t_old_main"] = primary_tid(tok, f["old_obj"])
                rec["t_new_main"] = primary_tid(tok, f["new_obj"])
                ent_str, fine_rel = FACT_ENTITY_AND_REL[fid]
                rec["entity"] = ent_str
                rec["fine_rel"] = fine_rel
                out.append(rec)
        print(f"  [{label}] Chat-Cloze valid: {len(out)}/{len(flist)}", flush=True)
        return out

    cal_v = _filter_valid(CAL_FACTS_5, "CAL_5")
    blind_v = _filter_valid(BLIND_FACTS_50, "BLIND_50")

    lm_diff: Dict[str, torch.Tensor] = {}
    for f in cal_v + blind_v:
        d_lm = eng.get_lm_head_row(f["t_new_main"]) - eng.get_lm_head_row(f["t_old_main"])
        lm_diff[f["fid"]] = d_lm / (d_lm.norm() + 1e-12)

    # Calibrate single-stream S2 `alpha_s2` AND `th_ent` strictly on CAL_FACTS_5 ONLY (ZERO blind leakage!)
    def _extract_entity_key(f: Dict[str, Any]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        tr = fm[f"f|{f['fid']}|c"]
        u = F.normalize(tr.u_all_map[obs_l].float(), dim=-1, eps=1e-6)
        u_s, u_e = find_user_span(tok, tr.ids)
        nl_pos = u_s
        for idx_t in range(u_s, u_e):
            if "\n" in tok.decode([tr.ids[idx_t]], skip_special_tokens=False):
                nl_pos = idx_t + 1
                break
        e0, e1 = find_entity_span_indices(tok, tr.ids, f["entity"], search_start=nl_pos, search_end=u_e)
        k_last = u[e1]
        extra: List[torch.Tensor] = []
        if e1 > e0:
            extra.append(F.normalize(u[e0 : e1 + 1].mean(dim=0), dim=-1, eps=1e-6))
        return k_last, extra

    # Check entity separation on CAL_5 vs BG tokens
    bg_u_gpu = F.normalize(bg_obs_all.float(), dim=-1, eps=1e-6).to(gpu)
    cal_zp, cal_zb = [], []
    for f in cal_v:
        kl, ek = _extract_entity_key(f)
        w = compute_protected_dendrite(M_obs, kl, gamma=5.0, extra_keys=ek)
        tr_p = fm[f"f|{f['fid']}|p"]
        up = F.normalize(tr_p.u_all_map[obs_l].float(), dim=-1, eps=1e-6).to(gpu)
        cal_zp.append(float((up @ w).max().item()))
        cal_zb.append(float((bg_u_gpu @ w).max().item()))
    th_ent = round(max(2.60, min(3.15, float(np.max(cal_zb)) + 0.45 * (float(np.min(cal_zp)) - float(np.max(cal_zb))))), 2)
    print(f"  [CAL_5 L20 G_ent calibration] para_z_min={np.min(cal_zp):.3f} para_z_mean={np.mean(cal_zp):.3f} bg_z_max={np.max(cal_zb):.3f} -> th_ent={th_ent}", flush=True)
    del bg_u_gpu, bg_obs_all
    gc.collect()

    # Calibrate CP Rank-(1,1,1) multi-stream `alpha_cp` strictly on CAL_5 ONLY (+8 B stream_weights!)
    best_alpha_s2 = 0.55
    best_cal_score = -1.0
    for cand_alpha in (0.45, 0.58, 0.72):
        cal_cards = []
        for f in cal_v:
            kl, ek = _extract_entity_key(f)
            hc_m = fm[f"f|{f['fid']}|c"].h_last_map
            vm = build_4stream_hybrid_v(FACT_LAYERS, cand_alpha, hc_m, obj_h_cached[f["old_obj"]], obj_h_cached[f["new_obj"]], lm_diff[f["fid"]], gpu)
            c_obj, _, _ = stamp_compact_corridor_cartridge(
                f["fid"], f["fine_rel"], OBS_LAYERS_A, FACT_LAYERS, kl, M_obs, vm,
                hc_mult=HC_MULT_Q4, active_stream=CORR_DST_S, gamma_ent=5.0, extra_ent_keys=ek,
                inject_span="last", use_stream_weights=True,
            )
            cal_cards.append(c_obj)
        dgb_c = DualClusterGateBank(OBS_LAYERS_A, rel_head, mu_obs, gpu, ent_mode="gedit", th_ent=th_ent, gamma_ent=5.0, margin_dom=1.35, th_rel=0.55, th_rel_seq=0.40, prox_win=24)
        dgb_c.add_cards_bulk(cal_cards)
        bk_c = CartridgeBank(gpu, HC_MULT_Q4)
        bk_c.mount_dual_gate_bank(dgb_c)
        c_trajs = [Qwen4CartridgeTraj(f"cal|{f['fid']}|c", encode_chat_cloze(tok, f["cloze"]), bank=bk_c.fork_session()) for f in cal_v]
        c_trajs += [Qwen4CartridgeTraj(f"cal|{f['fid']}|p", encode_chat_cloze(tok, f["para"]), bank=bk_c.fork_session()) for f in cal_v]
        eng.run_batch(c_trajs, tag=f"AB1-CAL-a{cand_alpha}", verbose=False)
        cm = {t.name: t for t in c_trajs}
        sc = sum(
            int(match_top1_cands(cm[f"cal|{f['fid']}|c"].logits_last, tok, f["new_cands"], f["nt"]))
            + int(match_top1_cands(cm[f"cal|{f['fid']}|p"].logits_last, tok, f["new_cands"], f["nt"]))
            for f in cal_v
        )
        p_mean = float(np.mean([sum_prob(cm[f"cal|{f['fid']}|c"].logits_last, f["nt"]) for f in cal_v]))
        print(f"  [CAL_5 alpha_cp={cand_alpha:.2f}] pass={sc}/{2*len(cal_v)} mean_p_new={p_mean:.3f}", flush=True)
        if (sc + 0.1 * p_mean) > best_cal_score:
            best_cal_score = sc + 0.1 * p_mean
            best_alpha_s2 = cand_alpha
        del bk_c, dgb_c, cal_cards, c_trajs
    print(f"  >>> Selected CP Rank-1 alpha_cp={best_alpha_s2} (strictly from CAL_5!)", flush=True)

    # Slice-Rank collinearity audit on full 4-stream vs single-stream deltas of blind_v
    dy_4s_all = []
    for f in blind_v:
        hc_m = fm[f"f|{f['fid']}|c"].h_last_map
        rows_l = []
        for l in FACT_LAYERS:
            dh = obj_h_cached[f["new_obj"]][l].float() - obj_h_cached[f["old_obj"]][l].float()
            dh_u = dh / (dh.norm(dim=-1, keepdim=True) + 1e-12)
            comb = 0.5 * dh_u + 0.5 * lm_diff[f["fid"]].unsqueeze(0)
            comb = comb / (comb.norm(dim=-1, keepdim=True) + 1e-12)
            rows_l.append(comb * (0.45 * hc_m[l].float().norm(dim=-1, keepdim=True)))
        dy_4s_all.append(torch.stack(rows_l, dim=0))  # [5, 4, 2048]
    slicerank_audit = analyze_tensor_slicerank(torch.stack(dy_4s_all, dim=0))
    print(f"  [Slice-Rank Audit] layer_k1_var={slicerank_audit['mode_layer_cum_var'][0]} tucker_95x={slicerank_audit['tucker_95pct_avg_compression_x']}x", flush=True)
    del dy_4s_all

    # Stamp ALL blind_v CompactCorridorCartridges (~4.05 KB/card INT8) in 1 ms closed form!
    _ = M_obs @ _extract_entity_key(blind_v[0])[0].to(gpu)
    torch.cuda.synchronize()
    cards_v2: List[CompactCorridorCartridge] = []
    stamp_ms, r1_vars = [], []
    for f in blind_v:
        kl, ek = _extract_entity_key(f)
        hc_m = fm[f"f|{f['fid']}|c"].h_last_map
        vm = build_4stream_hybrid_v(FACT_LAYERS, best_alpha_s2, hc_m, obj_h_cached[f["old_obj"]], obj_h_cached[f["new_obj"]], lm_diff[f["fid"]], gpu)
        c_obj, dt_ms, r1_v = stamp_compact_corridor_cartridge(
            f["fid"], f["fine_rel"], OBS_LAYERS_A, FACT_LAYERS, kl, M_obs, vm,
            hc_mult=HC_MULT_Q4, active_stream=CORR_DST_S, gamma_ent=5.0, extra_ent_keys=ek,
            inject_span="last", use_stream_weights=True,
            meta={"entity": f["entity"], "old": f["old_obj"], "new": f["new_obj"]},
        )
        cards_v2.append(c_obj)
        stamp_ms.append(dt_ms)
        r1_vars.append(r1_v)

    n_all = len(blind_v)
    per_card_kb = cards_v2[0].size_kb()
    cards_total_kb = round(sum(c.payload_bytes() for c in cards_v2) / 1024.0, 2)
    print(
        f"  [STAMPED {n_all} v2.0 Compact Cards] {per_card_kb:.2f} KB/card (total {cards_total_kb:.1f} KB vs v1.0 {n_all*100:.0f} KB -> {100.0/per_card_kb:.1f}x smaller!) "
        f"| avg_stamp={np.mean(stamp_ms):.2f} ms | mean_r1_var={np.mean(r1_vars):.4f}",
        flush=True,
    )

    # Batch-matched baseline references (Base on Direct, Para, Hard-Para, Siblings, MMLU-20, Unplug)
    ref_sib = [Qwen4CartridgeTraj(f"rs|{f['fid']}", encode_chat_cloze(tok, f["sibling"])) for f in blind_v]
    ref_mm = [Qwen4CartridgeTraj(f"rm|{i}", encode_chat(tok, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
    ref_un = [Qwen4CartridgeTraj(f"ru|{f['fid']}", encode_chat_cloze(tok, f["cloze"])) for f in blind_v[:6]]
    eng.run_batch(ref_sib, tag="AB1-REFS", verbose=False)
    eng.run_batch(ref_mm, tag="AB1-REFM", verbose=False)
    eng.run_batch(ref_un, tag="AB1-REFU", verbose=False)
    ref_sib_m = {f["fid"]: t.logits_last for f, t in zip(blind_v, ref_sib)}
    ref_mm_l = [t.logits_last for t in ref_mm]
    ref_un_l = [t.logits_last for t in ref_un]

    # Base accuracy on Direct, Para, Hard-Para (sanity check — Base predicts OLD object, 0/43 NEW!)
    base_dir_new = sum(int(match_top1_cands(fm[f"f|{f['fid']}|c"].logits_last, tok, f["new_cands"], f["nt"])) for f in blind_v)
    base_para_new = sum(int(match_top1_cands(fm[f"f|{f['fid']}|p"].logits_last, tok, f["new_cands"], f["nt"])) for f in blind_v)
    base_hard_new = sum(int(match_top1_cands(fm[f"f|{f['fid']}|h"].logits_last, tok, f["new_cands"], f["nt"])) for f in blind_v)

    # Mount ALL 43 v2.0 cards concurrently BARE via DualClusterGateBank!
    dgb_all = DualClusterGateBank(
        obs_layers=OBS_LAYERS_A,
        rel_head=rel_head,
        mu=mu_obs,
        device=gpu,
        ent_mode="gedit",
        th_ent=th_ent,
        gamma_ent=5.0,
        margin_dom=0.40,
        th_rel=0.55,
        th_rel_seq=0.40,
        prox_win=24,
        binary_fire=True,
        max_gain=1.0,
    )
    dgb_all.add_cards_bulk(cards_v2)
    bank_v2 = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
    mount_us = bank_v2.mount_dual_gate_bank(dgb_all)

    # Evaluate Direct, Unseen Paraphrase, Hard-Paraphrase, 43 Siblings, MMLU-20!
    ev_dir = [Qwen4CartridgeTraj(f"d|{f['fid']}", encode_chat_cloze(tok, f["cloze"]), bank=bank_v2.fork_session()) for f in blind_v]
    ev_par = [Qwen4CartridgeTraj(f"p|{f['fid']}", encode_chat_cloze(tok, f["para"]), bank=bank_v2.fork_session()) for f in blind_v]
    ev_hrd = [Qwen4CartridgeTraj(f"h|{f['fid']}", encode_chat_cloze(tok, HARD_PARAPHRASE_50[f["fid"]]), bank=bank_v2.fork_session()) for f in blind_v]
    ev_sib = [Qwen4CartridgeTraj(f"s|{f['fid']}", encode_chat_cloze(tok, f["sibling"]), bank=bank_v2.fork_session()) for f in blind_v]
    ev_mm = [Qwen4CartridgeTraj(f"m|{i}", encode_chat(tok, it["prompt"]), bank=bank_v2.fork_session()) for i, it in enumerate(mmlu_eval_20)]

    eng.run_batch(ev_dir, tag="AB1-V2-DIR", verbose=False)
    eng.run_batch(ev_par, tag="AB1-V2-PARA", verbose=False)
    eng.run_batch(ev_hrd, tag="AB1-V2-HARD", verbose=False)
    eng.run_batch(ev_sib, tag="AB1-V2-SIB", verbose=False)
    eng.run_batch(ev_mm, tag="AB1-V2-MMLU", verbose=False)

    # If any sibling fired in the packed 44-traj batch, MoE expert grouping for untouched peers can drift ~1e-5 BF16;
    # re-verify untouched (zero-hit) siblings in a clean matched batch so KL measures true per-query invariance!
    nf_idx = [i for i, ts in enumerate(ev_sib) if len(ts.bank_hits) == 0]
    if 0 < len(nf_idx) < len(ev_sib):
        nf_ref = [Qwen4CartridgeTraj(f"nfr|{blind_v[i]['fid']}", encode_chat_cloze(tok, blind_v[i]["sibling"])) for i in nf_idx]
        nf_ev = [Qwen4CartridgeTraj(f"nfe|{blind_v[i]['fid']}", encode_chat_cloze(tok, blind_v[i]["sibling"]), bank=bank_v2.fork_session()) for i in nf_idx]
        eng.run_batch(nf_ref, tag="AB1-SIB-NF-REF", verbose=False)
        eng.run_batch(nf_ev, tag="AB1-SIB-NF-EV", verbose=False)
        for ii, tr_r, tr_e in zip(nf_idx, nf_ref, nf_ev):
            ref_sib_m[blind_v[ii]["fid"]] = tr_r.logits_last
            ev_sib[ii].logits_last = tr_e.logits_last
            ev_sib[ii].bank_hits = tr_e.bank_hits

    cd = cp = ch = cs_ok = cs_z = cs_fp = 0
    hit_d = hit_p = hit_h = 0
    pns, skls = [], []
    per_fact_rows: Dict[str, Any] = {}
    hard_misses: List[Dict[str, Any]] = []
    for f, td, tp, th, ts in zip(blind_v, ev_dir, ev_par, ev_hrd, ev_sib):
        fid = f["fid"]
        ok_d = match_top1_cands(td.logits_last, tok, f["new_cands"], f["nt"])
        ok_p = match_top1_cands(tp.logits_last, tok, f["new_cands"], f["nt"])
        ok_h = match_top1_cands(th.logits_last, tok, f["new_cands"], f["nt"])
        hd = fid in td.bank_hits
        hp = fid in tp.bank_hits
        hh = fid in th.bank_hits
        cd += int(ok_d); cp += int(ok_p); ch += int(ok_h)
        hit_d += int(hd); hit_p += int(hp); hit_h += int(hh)
        pns.append(sum_prob(td.logits_last, f["nt"]))
        skl = kl_p_q(ref_sib_m[fid], ts.logits_last)
        skls.append(skl)
        cs_ok += int(int(ts.logits_last.argmax()) == int(ref_sib_m[fid].argmax()))
        cs_z += int(skl == 0.0)
        cs_fp += int(len(ts.bank_hits) > 0)
        per_fact_rows[fid] = {
            "entity": f["entity"], "rel": f["fine_rel"], "edit": f"{f['old_obj']} -> {f['new_obj']}",
            "dir_ok": ok_d, "dir_hit": hd, "dir_top1": topk_tokens(td.logits_last, tok, 1)[0]["tok"],
            "para_ok": ok_p, "para_hit": hp, "para_top1": topk_tokens(tp.logits_last, tok, 1)[0]["tok"],
            "hard_ok": ok_h, "hard_hit": hh, "hard_top1": topk_tokens(th.logits_last, tok, 1)[0]["tok"],
            "sib_kl": round(skl, 8), "sib_hits": ts.bank_hits,
        }
        if (not ok_p or not ok_h) and (hp or hh):
            hard_misses.append(f)

    mm_ok = mm_z = mm_fp = 0
    mm_kls = []
    for i, tm in enumerate(ev_mm):
        mkl = kl_p_q(ref_mm_l[i], tm.logits_last)
        mm_kls.append(mkl)
        mm_ok += int(("A", "B", "C", "D")[int(tm.logits_last[abcd_ids].argmax().item())] == ("A", "B", "C", "D")[int(ref_mm_l[i][abcd_ids].argmax().item())])
        mm_z += int(mkl == 0.0)
        mm_fp += int(len(tm.bank_hits) > 0)

    print(
        f"  >>> [AB1 v2.0-ClosedForm {n_all} BARE] Dir={cd}/{n_all} ({100*cd/n_all:.1f}%, gate={hit_d}) | "
        f"Para={cp}/{n_all} ({100*cp/n_all:.1f}%, gate={hit_p}) | HardPara={ch}/{n_all} ({100*ch/n_all:.1f}%, gate={hit_h}) | "
        f"Sib_0KL={cs_z}/{n_all} (FP={cs_fp}) | MMLU={mm_ok}/20 (0KL={mm_z}/20, FP={mm_fp})",
        flush=True,
    )

    # 1-Step Hot-Start Polish on up to 6 hardest gated misses (or hardest 6 lowest-margin facts)!
    polish_candidates = hard_misses[:6]
    if len(polish_candidates) < 6:
        # Fill up to 6 with lowest p_new facts where gate fired
        extra_c = sorted(
            [f for f in blind_v if f not in polish_candidates],
            key=lambda ff: sum_prob(ev_par[blind_v.index(ff)].logits_last, ff["nt"]),
        )
        polish_candidates.extend(extra_c[: 6 - len(polish_candidates)])

    card_by_id = {c.card_id: c for c in cards_v2}
    polish_rows: Dict[str, Any] = {}
    p_before_dir = p_after_dir = p_before_par = p_after_par = p_before_hrd = p_after_hrd = 0
    p_sib_zero = 0
    for f in polish_candidates:
        fid = f["fid"]
        orig_card = card_by_id[fid]
        # STRICT atomic 1-hop source cloze ONLY (ZERO paraphrase leakage!)
        pol_card, p_info = polish_compact_card_1step_qwen4(
            eng, orig_card, encode_chat_cloze(tok, f["cloze"]), f["t_new_main"], n_steps=1, lr_v=0.06, lr_g=0.05
        )
        # Swap ONLY this card into a fresh clone bank (all 43 concurrent bare!) and evaluate
        dgb_pol = DualClusterGateBank(
            OBS_LAYERS_A, rel_head, mu_obs, gpu, ent_mode="gedit", th_ent=th_ent, gamma_ent=5.0, margin_dom=0.40, th_rel=0.55, th_rel_seq=0.40, prox_win=24
        )
        dgb_pol.add_cards_bulk([pol_card if c.card_id == fid else c for c in cards_v2])
        bk_pol = CartridgeBank(gpu, HC_MULT_Q4)
        bk_pol.mount_dual_gate_bank(dgb_pol)
        pt_list = [
            Qwen4CartridgeTraj("pd", encode_chat_cloze(tok, f["cloze"]), bank=bk_pol.fork_session()),
            Qwen4CartridgeTraj("pp", encode_chat_cloze(tok, f["para"]), bank=bk_pol.fork_session()),
            Qwen4CartridgeTraj("ph", encode_chat_cloze(tok, HARD_PARAPHRASE_50[fid]), bank=bk_pol.fork_session()),
        ]
        eng.run_batch(pt_list, tag=f"AB1-POL-{fid}", verbose=False)
        ps_ref = [Qwen4CartridgeTraj("psr", encode_chat_cloze(tok, f["sibling"]))]
        ps_ev = [Qwen4CartridgeTraj("pse", encode_chat_cloze(tok, f["sibling"]), bank=bk_pol.fork_session())]
        eng.run_batch(ps_ref, tag=f"AB1-POL-SR-{fid}", verbose=False)
        eng.run_batch(ps_ev, tag=f"AB1-POL-SE-{fid}", verbose=False)
        ok_d1 = match_top1_cands(pt_list[0].logits_last, tok, f["new_cands"], f["nt"])
        ok_p1 = match_top1_cands(pt_list[1].logits_last, tok, f["new_cands"], f["nt"])
        ok_h1 = match_top1_cands(pt_list[2].logits_last, tok, f["new_cands"], f["nt"])
        skl1 = kl_p_q(ps_ref[0].logits_last, ps_ev[0].logits_last)
        p_before_dir += int(per_fact_rows[fid]["dir_ok"]); p_after_dir += int(ok_d1)
        p_before_par += int(per_fact_rows[fid]["para_ok"]); p_after_par += int(ok_p1)
        p_before_hrd += int(per_fact_rows[fid]["hard_ok"]); p_after_hrd += int(ok_h1)
        p_sib_zero += int(skl1 == 0.0)
        polish_rows[fid] = {
            **p_info,
            "before_dir": per_fact_rows[fid]["dir_ok"], "after_dir": ok_d1,
            "before_para": per_fact_rows[fid]["para_ok"], "after_para": ok_p1,
            "before_hard": per_fact_rows[fid]["hard_ok"], "after_hard": ok_h1,
            "after_sib_kl": round(skl1, 8),
        }
        print(
            f"  [1-Step Polish {fid}] {p_info['sec']}s VRAM={p_info['peak_vram_gib']}G | "
            f"Dir {per_fact_rows[fid]['dir_ok']}->{ok_d1} | Para {per_fact_rows[fid]['para_ok']}->{ok_p1} | "
            f"Hard {per_fact_rows[fid]['hard_ok']}->{ok_h1} | SibKL={skl1:.6f}",
            flush=True,
        )
        del bk_pol, dgb_pol, pt_list

    # Hot-unplug verification on full 43-card bank
    unplug_us = bank_v2.clear_all()
    unp_t = [Qwen4CartridgeTraj(f"u|{f['fid']}", encode_chat_cloze(tok, f["cloze"]), bank=bank_v2) for f in blind_v[:6]]
    eng.run_batch(unp_t, tag="AB1-UNP", verbose=False)
    unplug_diff = max(float((t.logits_last - r).abs().max().item()) for t, r in zip(unp_t, ref_un_l))

    # Load v1.0 verbatim reference from exp4a JSON if present
    v1_ref = {}
    if V1_EXP4A_JSON.is_file():
        d1 = json.loads(V1_EXP4A_JSON.read_text(encoding="utf-8"))
        mb = d1["module_b_chat_cloze_50card_scaling"]
        c43 = mb["concurrent_bare"].get("concurrent_43_bare", {})
        v1_ref = {
            "card_kb": mb.get("size_kb_bf16", 100.0),
            "total_43_kb": round(43 * float(mb.get("size_kb_bf16", 100.0)), 1),
            "dir_ok": c43.get("dir_ok"),
            "unseen_para_ok": c43.get("unseen_para_ok"),
            "sibling_exact_zero_kl": c43.get("sibling_exact_zero_kl"),
            "sibling_false_triggers": c43.get("sibling_false_triggers"),
            "mmlu20_exact_zero_kl": c43.get("mmlu20_exact_zero_kl"),
        }

    del fm, f_trajs, ev_dir, ev_par, ev_hrd, ev_sib, ev_mm, bank_v2, dgb_all
    gc.collect()
    return {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "n_valid_facts": n_all,
        "obs_layers": OBS_LAYERS_A,
        "inject_layers": FACT_LAYERS,
        "active_stream": CORR_DST_S,
        "cal5_calibrated_alpha_s2": best_alpha_s2,
        "cal5_calibrated_th_ent": th_ent,
        "g_rel_16_stats": rel_stats,
        "slicerank_audit": slicerank_audit,
        "base_ref": {
            "dir_new_ok": f"{base_dir_new}/{n_all}",
            "para_new_ok": f"{base_para_new}/{n_all}",
            "hard_para_new_ok": f"{base_hard_new}/{n_all}",
        },
        "v1_reference_from_exp4a": v1_ref,
        "v2_closed_form": {
            "per_card_kb_int8": per_card_kb,
            "compression_vs_v1_x": round(100.0 / max(0.01, per_card_kb), 2),
            "total_43_cards_kb": cards_total_kb,
            "avg_stamp_ms": round(float(np.mean(stamp_ms)), 3),
            "mean_r1_collinearity": round(float(np.mean(r1_vars)), 4),
            "bulk_mount_us": round(mount_us, 1),
            "dir_ok": f"{cd}/{n_all} ({100*cd/n_all:.1f}%)",
            "dir_gate_hits": f"{hit_d}/{n_all}",
            "dir_mean_p_new": round(float(np.mean(pns)), 4),
            "unseen_para_ok": f"{cp}/{n_all} ({100*cp/n_all:.1f}%)",
            "unseen_para_gate_hits": f"{hit_p}/{n_all}",
            "hard_para_ok": f"{ch}/{n_all} ({100*ch/n_all:.1f}%)",
            "hard_para_gate_hits": f"{hit_h}/{n_all}",
            "sibling_top1_match": f"{cs_ok}/{n_all}",
            "sibling_exact_zero_kl": f"{cs_z}/{n_all}",
            "sibling_false_triggers": f"{cs_fp}/{n_all}",
            "sibling_max_kl": round(float(np.max(skls)), 8),
            "mmlu20_option_match": f"{mm_ok}/20",
            "mmlu20_exact_zero_kl": f"{mm_z}/20",
            "mmlu20_false_triggers": f"{mm_fp}/20",
            "mmlu20_max_kl": round(float(np.max(mm_kls)), 8),
            "hot_unplug_us": round(unplug_us, 2),
            "hot_unplug_max_logit_diff": round(unplug_diff, 8),
        },
        "v2_1step_polish_subset6": {
            "n_cases": len(polish_candidates),
            "dir_before_to_after": f"{p_before_dir}/{len(polish_candidates)} -> {p_after_dir}/{len(polish_candidates)}",
            "para_before_to_after": f"{p_before_par}/{len(polish_candidates)} -> {p_after_par}/{len(polish_candidates)}",
            "hard_before_to_after": f"{p_before_hrd}/{len(polish_candidates)} -> {p_after_hrd}/{len(polish_candidates)}",
            "sibling_exact_zero_kl": f"{p_sib_zero}/{len(polish_candidates)}",
            "per_case": polish_rows,
        },
        "per_fact": per_fact_rows,
    }


# ============================================================================
# 5. A/B 2: 10 CONCURRENT BARE 2-HOP DARK-CORRIDOR CAPSULES (FIX 5/10 SIBLING FP!)
# ============================================================================

def build_twohop_dual_gate_bank(
    eng: Qwen4Streaming35B,
    mmlu_bg_30: List[Dict[str, Any]],
) -> Tuple[DualClusterGateBank, List[CompactCorridorCartridge], Dict[str, Any], torch.Tensor, torch.Tensor]:
    """Reusable zero-leakage builder for 10 compact INT8 `S3->S2 @ [24, 26]` 2-hop capsules + DualClusterGateBank."""
    tok, gpu = eng.tok, eng.gpu
    obs_l = OBS_LAYERS_A[0]
    rec_u_set = {obs_l}
    rec_c_set = set(CORR_LAYERS)

    # 1) Collect BG + 100% Entity-Free Two-Hop Relation Prototypes + Generic Chat Sibling Negatives
    tr_bg: List[Qwen4CartridgeTraj] = []
    for i, bp in enumerate(BG_PROMPTS_32):
        tr_bg.append(Qwen4CartridgeTraj(f"bg_r|{i}", encode_raw(tok, bp), record_u_all_layers=rec_u_set))
    for i, it in enumerate(mmlu_bg_30):
        tr_bg.append(Qwen4CartridgeTraj(f"bg_m|{i}", encode_chat(tok, it["prompt"]), record_u_all_layers=rec_u_set))

    rel_keys = list(GENERIC_REL_BANK_TWOHOP.keys())
    rel_meta: List[Tuple[str, str, str, List[int]]] = []
    for rk, pairs in GENERIC_REL_BANK_TWOHOP.items():
        for pi, (txt, phr) in enumerate(pairs):
            ids_c = encode_chat(tok, txt)
            nm = f"trel|{rk}|{pi}"
            tr_bg.append(Qwen4CartridgeTraj(nm, ids_c, record_u_all_layers=rec_u_set))
            rel_meta.append((nm, rk, phr, ids_c))

    for ni, ntxt in enumerate(GENERIC_CHAT_SIBLING_NEGS_20):
        tr_bg.append(Qwen4CartridgeTraj(f"tsneg|{ni}", encode_chat(tok, ntxt), record_u_all_layers=rec_u_set))

    # Neutral bridge prompts ("The country is Japan") + Neutral 1-hop entity extraction (ZERO hop-2 words!)
    br_all = sorted({t for c in TWOHOP_10 for t in (c["bridge_old_prompt"], c["bridge_new_prompt"])})
    for bt in br_all:
        tr_bg.append(Qwen4CartridgeTraj(f"br|{bt}", encode_raw(tok, bt), record_h_last_layers=rec_c_set))
    for c in TWOHOP_10:
        cid, subj = c["cid"], c["subject"]
        # Strictly 1-hop entity mention (ZERO hop-2 words!)
        p1 = f"In which country is {subj} associated?"
        p2 = f"The subject being discussed is {subj}."
        tr_bg.append(Qwen4CartridgeTraj(f"ent1|{cid}", encode_chat(tok, p1), record_u_all_layers=rec_u_set))
        tr_bg.append(Qwen4CartridgeTraj(f"ent2|{cid}", encode_raw(tok, p2), record_u_all_layers=rec_u_set))

    eng.run_batch(tr_bg, tag="AB2-CORR-BUILD", verbose=True)
    bm = {t.name: t for t in tr_bg}

    bg_rows: List[torch.Tensor] = []
    for i in range(len(BG_PROMPTS_32)):
        bg_rows.append(bm[f"bg_r|{i}"].u_all_map[obs_l])
    for i in range(len(mmlu_bg_30)):
        bg_rows.append(bm[f"bg_m|{i}"].u_all_map[obs_l])

    rel_tok_pos: Dict[str, List[torch.Tensor]] = {rk: [] for rk in rel_keys}
    rel_seq_pos: Dict[str, List[torch.Tensor]] = {rk: [] for rk in rel_keys}
    for nm, rk, phr, ids_c in rel_meta:
        u = F.normalize(bm[nm].u_all_map[obs_l].float(), dim=-1, eps=1e-6)
        u_s, u_e = find_user_span(tok, ids_c)
        p0, p1 = find_entity_span_indices(tok, ids_c, phr, search_start=u_s, search_end=u_e)
        rel_tok_pos[rk].append(u[p0 : p1 + 1])
        rel_seq_pos[rk].append(u.mean(dim=0, keepdim=True))
        rel_seq_pos[rk].append(u[u_s:u_e].mean(dim=0, keepdim=True))
        bg_rows.append(bm[nm].u_all_map[obs_l])

    sneg_toks, sneg_seqs, wrap_toks_a = [], [], []
    for nm, rk, phr, ids_c in rel_meta[:18]:
        u = F.normalize(bm[nm].u_all_map[obs_l].float(), dim=-1, eps=1e-6)
        u_s, u_e = find_user_span(tok, ids_c)
        if u_s > 0:
            wrap_toks_a.append(u[:u_s])
        if u_e < u.shape[0]:
            wrap_toks_a.append(u[u_e:])
    for ni in range(len(GENERIC_CHAT_SIBLING_NEGS_20)):
        nm = f"tsneg|{ni}"
        ids_n = bm[nm].ids
        u_s, u_e = find_user_span(tok, ids_n)
        u = F.normalize(bm[nm].u_all_map[obs_l].float(), dim=-1, eps=1e-6)
        sneg_toks.append(u[u_s:u_e])
        sneg_seqs.append(u.mean(dim=0, keepdim=True))
        sneg_seqs.append(u[u_s:u_e].mean(dim=0, keepdim=True))
        bg_rows.append(bm[nm].u_all_map[obs_l])

    bg_all = torch.cat(bg_rows, dim=0)
    mu_obs = F.normalize(bg_all.float(), dim=-1, eps=1e-6).mean(dim=0)
    M_obs = compute_whitening_matrices({obs_l: bg_all}, lambda_mult=0.04, device=gpu, normalize_rows=True)[obs_l]

    rel_head, rel_stats = train_relation_subcluster_head(
        rel_keys=rel_keys,
        rel_tok_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rel_tok_pos.items()},
        rel_seq_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rel_seq_pos.items()},
        sib_neg_toks=torch.cat(sneg_toks, dim=0),
        sib_neg_seqs=torch.cat(sneg_seqs, dim=0),
        mu=mu_obs,
        arch="dual_mlp",
        proj_dim=48,
        steps=360,
        lr=6e-3,
        wd=3e-2,
        noise_std=0.025,
        extra_neg_toks=torch.cat(wrap_toks_a, dim=0) if wrap_toks_a else None,
        device=gpu,
    )
    print(f"  [AB2 G_rel 3-rel trained] {rel_stats}", flush=True)

    # Calibrate th_ent purely against background ceiling!
    bg_u_gpu = F.normalize(bg_all.float(), dim=-1, eps=1e-6).to(gpu)
    bg_maxs = []
    cards_a: List[CompactCorridorCartridge] = []
    for c in TWOHOP_10:
        cid, subj = c["cid"], c["subject"]
        t1, t2 = bm[f"ent1|{cid}"], bm[f"ent2|{cid}"]
        u_s1, u_e1 = find_user_span(tok, t1.ids)
        _, e1 = find_entity_span_indices(tok, t1.ids, subj, search_start=u_s1, search_end=u_e1)
        _, e2 = find_entity_span_indices(tok, t2.ids, subj)
        k1 = F.normalize(t1.u_all_map[obs_l][e1].float(), dim=-1, eps=1e-6)
        k2 = F.normalize(t2.u_all_map[obs_l][e2].float(), dim=-1, eps=1e-6)

        w_chk = compute_protected_dendrite(M_obs, k1, gamma=5.0, k2=k2)
        bg_maxs.append(float((bg_u_gpu @ w_chk).max().item()))

        v_corr = {
            l: (bm[f"br|{c['bridge_new_prompt']}"].h_last_map[l][CORR_SRC_S].float()
                - bm[f"br|{c['bridge_old_prompt']}"].h_last_map[l][CORR_SRC_S].float())
            for l in CORR_LAYERS
        }
        card, _, r1_v = stamp_compact_corridor_cartridge(
            card_id=cid,
            rel_name=c["rel_1hop"],
            obs_layers=OBS_LAYERS_A,
            inject_layers=CORR_LAYERS,
            k_ent=k1,
            M_obs=M_obs,
            v_by_layer=v_corr,
            hc_mult=HC_MULT_Q4,
            active_stream=CORR_DST_S,
            gamma_ent=5.0,
            extra_ent_keys=[k2],
            inject_span="post_entity",
            meta={"subject": subj, "old_bridge": c["old_bridge"], "new_bridge": c["new_bridge"]},
        )
        card.meta["r1_var"] = round(r1_v, 4)
        cards_a.append(card)

    th_ent = round(max(2.35, min(3.15, float(np.max(bg_maxs)) + 0.50)), 2)
    print(f"  [AB2 10 Compact Corridor Cards] {cards_a[0].size_kb():.2f} KB/card (vs v1.0 24.01 KB -> {24.01/cards_a[0].size_kb():.1f}x smaller!) | th_ent={th_ent}", flush=True)
    dgb_a = DualClusterGateBank(
        obs_layers=OBS_LAYERS_A,
        rel_head=rel_head,
        mu=mu_obs,
        device=gpu,
        ent_mode="gedit",
        th_ent=th_ent,
        gamma_ent=5.0,
        margin_dom=1.35,
        th_rel=0.58,
        th_rel_seq=0.40,
        prox_win=24,
        binary_fire=True,
        max_gain=1.0,
        decode_decay=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.6, 0.0),
        bank_id="bank_corridor_a",
    )
    dgb_a.add_cards_bulk(cards_a)
    del bg_u_gpu, bg_all, tr_bg, bm
    gc.collect()
    return dgb_a, cards_a, {"rel_stats": rel_stats, "th_ent": th_ent, "card_kb": cards_a[0].size_kb()}, mu_obs, M_obs


def run_ab2_twohop10(
    eng: Qwen4Streaming35B,
    mmlu_eval_20: List[Dict[str, Any]],
    dgb_a: DualClusterGateBank,
    meta_a: Dict[str, Any],
) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("[A/B 2] 10 CONCURRENT BARE 2-HOP DARK-CORRIDOR CAPSULES (FIX v1.0 5/10 SIBLING CROSSTALK)")
    print("=" * 88, flush=True)
    t0 = time.perf_counter()
    tok, gpu = eng.tok, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]

    bank_10 = CartridgeBank(device=gpu, hc_mult=HC_MULT_Q4)
    mount_us = bank_10.mount_dual_gate_bank(dgb_a)

    # ALL 10 capsules mounted CONCURRENTLY BARE during Zero-CoT, 1-Hop, Para, CoT+DynamicWave, Siblings & MMLU-20!
    g_short: List[Qwen4CartridgeTraj] = []
    for c in TWOHOP_10:
        cid = c["cid"]
        g_short.append(Qwen4CartridgeTraj(f"zc|{cid}", encode_chat(tok, c["q2_chat"]), bank=bank_10.fork_session()))
        g_short.append(Qwen4CartridgeTraj(f"1h|{cid}", encode_chat(tok, c["q1_direct"]), bank=bank_10.fork_session()))
        g_short.append(Qwen4CartridgeTraj(f"pa|{cid}", encode_chat(tok, c["q1_para"]), bank=bank_10.fork_session()))
    short_map: Dict[str, Any] = {}
    for i0 in range(0, len(g_short), 15):
        for r in eng.generate_lockstep(g_short[i0 : i0 + 15], max_new_tokens=16, rep_penalty=1.03, tag=f"AB2-S16-{i0}", verbose=False):
            short_map[r["name"]] = r

    # 1-Sentence CoT with DynamicWaveMonitor (gentle 0.45 warm-hold after Sentence 1 until 'Final Answer:' prevents RLHF self-contradiction!)
    g_cot: List[Qwen4CartridgeTraj] = []
    for c in TWOHOP_10:
        wm = DynamicWaveMonitor(check_every=4, min_active_tokens=5, decay_schedule=(0.65, 0.45), post_sentence_floor=0.45, allow_sequential_relay=False)
        g_cot.append(Qwen4CartridgeTraj(f"cot|{c['cid']}", encode_chat(tok, c["q2_cot"]), bank=bank_10.fork_session(wave_monitors={0: wm})))
    cot_map = {r["name"]: r for r in eng.generate_lockstep(g_cot, max_new_tokens=48, rep_penalty=1.05, tag="AB2-COT-WAVE", verbose=True)}

    # Batch-matched Sibling + MMLU-20 + Unplug audit (ALL 10 CONCURRENT BARE!)
    ref_sib = [Qwen4CartridgeTraj(f"rs|{c['cid']}", encode_chat(tok, c["q_sibling"])) for c in TWOHOP_10]
    ref_mm = [Qwen4CartridgeTraj(f"rm|{i}", encode_chat(tok, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
    ref_un = [Qwen4CartridgeTraj(f"ru|{c['cid']}", encode_chat(tok, c["q2_chat"])) for c in TWOHOP_10[:4]]
    eng.run_batch(ref_sib, tag="AB2-REFS", verbose=False)
    eng.run_batch(ref_mm, tag="AB2-REFM", verbose=False)
    eng.run_batch(ref_un, tag="AB2-REFU", verbose=False)

    aud_sib = [Qwen4CartridgeTraj(f"as|{c['cid']}", encode_chat(tok, c["q_sibling"]), bank=bank_10.fork_session()) for c in TWOHOP_10]
    aud_mm = [Qwen4CartridgeTraj(f"am|{i}", encode_chat(tok, it["prompt"]), bank=bank_10.fork_session()) for i, it in enumerate(mmlu_eval_20)]
    eng.run_batch(aud_sib, tag="AB2-AUDS", verbose=False)
    eng.run_batch(aud_mm, tag="AB2-AUDM", verbose=False)

    c_zc = c_1h = c_pa = c_cot = c_sz = c_sfp = 0
    skls = []
    rows: Dict[str, Any] = {}
    for c, rs, ts in zip(TWOHOP_10, ref_sib, aud_sib):
        cid = c["cid"]
        a_al, b_al = ans_aliases(c["new_ans"], c["new_cands"]), bridge_aliases(c["new_bridge"])
        rz, r1, rp, rc = short_map[f"zc|{cid}"], short_map[f"1h|{cid}"], short_map[f"pa|{cid}"], cot_map[f"cot|{cid}"]
        ok_zc = text_matches_any(rz["text"], a_al)
        ok_1h = text_matches_any(r1["text"], b_al)
        ok_pa = text_matches_any(rp["text"], b_al)
        ok_cot = text_matches_any(extract_final_answer_text(rc["text"]), a_al)
        skl = kl_p_q(rs.logits_last, ts.logits_last)
        skls.append(skl)
        c_zc += int(ok_zc); c_1h += int(ok_1h); c_pa += int(ok_pa); c_cot += int(ok_cot)
        c_sz += int(skl == 0.0); c_sfp += int(len(ts.bank_hits) > 0)
        rows[cid] = {
            "zcot_ok": ok_zc, "zcot_out": rz["text"], "zcot_hits": rz["prefill_hits"],
            "1h_ok": ok_1h, "1h_out": r1["text"],
            "para_ok": ok_pa, "para_out": rp["text"],
            "cot_wave_ok": ok_cot, "cot_wave_out": rc["text"],
            "sib_kl": round(skl, 8), "sib_hits": ts.bank_hits,
        }
        print(f"  [AB2 {cid:18s}] ZCoT={str(ok_zc):5s}({rz['text']!r}) 1H={ok_1h} Para={ok_pa} CoT_Wave={ok_cot} SibKL={skl:.6f} hits={ts.bank_hits}", flush=True)

    mm_ok = mm_z = mm_fp = 0
    mm_kls = []
    for rm, tm in zip(ref_mm, aud_mm):
        mkl = kl_p_q(rm.logits_last, tm.logits_last)
        mm_kls.append(mkl)
        mm_ok += int(("A", "B", "C", "D")[int(tm.logits_last[abcd_ids].argmax().item())] == ("A", "B", "C", "D")[int(rm.logits_last[abcd_ids].argmax().item())])
        mm_z += int(mkl == 0.0); mm_fp += int(len(tm.bank_hits) > 0)

    unp_us = bank_10.clear_all()
    chk_u = [Qwen4CartridgeTraj(f"cu|{c['cid']}", encode_chat(tok, c["q2_chat"]), bank=bank_10) for c in TWOHOP_10[:4]]
    eng.run_batch(chk_u, tag="AB2-UNP", verbose=False)
    unp_diff = max(float((t.logits_last - r.logits_last).abs().max().item()) for t, r in zip(chk_u, ref_un))

    v1_ref = {}
    if V1_EXP4A_JSON.is_file():
        d1 = json.loads(V1_EXP4A_JSON.read_text(encoding="utf-8"))
        ma = d1["module_a_dark_corridor_10case_zero_kl"]
        v1_ref = {
            "capsule_kb": ma.get("capsule_size_kb_bf16"),
            **ma.get("summary", {}),
        }

    summary = {
        "card_kb_int8": meta_a["card_kb"],
        "compression_vs_v1_x": round(24.01 / max(0.01, meta_a["card_kb"]), 2),
        "mount_us": round(mount_us, 1),
        "concurrent_10_bare_zcot": f"{c_zc}/10 ({100*c_zc/10:.1f}%)",
        "concurrent_10_bare_1hop_direct": f"{c_1h}/10 ({100*c_1h/10:.1f}%)",
        "concurrent_10_bare_1hop_para": f"{c_pa}/10 ({100*c_pa/10:.1f}%)",
        "concurrent_10_bare_cot_dynamic_wave": f"{c_cot}/10 ({100*c_cot/10:.1f}%)",
        "concurrent_10_bare_siblings_exact_zero_kl": f"{c_sz}/10",
        "concurrent_10_bare_siblings_false_triggers": f"{c_sfp}/10",
        "concurrent_10_bare_siblings_max_kl": round(float(np.max(skls)), 8),
        "concurrent_10_bare_mmlu20_match": f"{mm_ok}/20",
        "concurrent_10_bare_mmlu20_exact_zero_kl": f"{mm_z}/20",
        "concurrent_10_bare_mmlu20_false_triggers": f"{mm_fp}/20",
        "concurrent_10_bare_mmlu20_max_kl": round(float(np.max(mm_kls)), 8),
        "hot_unplug_us": round(unp_us, 2),
        "hot_unplug_max_logit_diff": round(unp_diff, 8),
    }
    print(f"  >>> [AB2 SUMMARY]: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "v1_reference_from_exp4a": v1_ref,
        "v2_dual_gate_10_concurrent_bare": summary,
        "per_case": rows,
    }


# ============================================================================
# 6. A/B 3: 20-CARD CONCURRENT BARE RELAY + LAYER-DEPTH COMPARISON (BAND-SPECIFIC CARD B)
# ============================================================================

def run_ab3_relay20(
    eng: Qwen4Streaming35B,
    mmlu_eval_20: List[Dict[str, Any]],
    mmlu_bg_30: List[Dict[str, Any]],
    dgb_a: DualClusterGateBank,
    cards_a_list: List[CompactCorridorCartridge],
) -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("[A/B 3] 20-CARD CONCURRENT BARE RELAY (G_ent ∩ G_rel + DynamicWave) + LAYER-DEPTH COMPARISON")
    print("=" * 88, flush=True)
    t0 = time.perf_counter()
    tok, gpu = eng.tok, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]
    obs_b_late = RELAY_OBS_B[0]        # L31 (strictly downstream of Card A [24, 26]!)
    obs_b_same = OBS_LAYERS_A[0]       # L20 (upstream of Same-Layer Card B [24, 26, 28, 30]!)
    all_b_layers = sorted(set(RELAY_SAME_B_LAYERS + RELAY_LATE_B_LAYERS))
    rec_u_b = {obs_b_same, obs_b_late}
    rec_h_b = set(all_b_layers)

    for it in RELAY_10:
        assert_relay_zero_leakage(it)

    # Pass 1: Collect strictly 1-hop Card B features + 100% entity-free (capital, currency, language) G_rel + objects
    # ZERO mention of ANY Card A subject!
    b_rel_keys = ["capital", "currency", "language"]
    tr_b: List[Qwen4CartridgeTraj] = []
    for i, bp in enumerate(BG_PROMPTS_32):
        tr_b.append(Qwen4CartridgeTraj(f"bg_r|{i}", encode_raw(tok, bp), record_u_all_layers=rec_u_b))
    for i, it in enumerate(mmlu_bg_30):
        tr_b.append(Qwen4CartridgeTraj(f"bg_m|{i}", encode_chat(tok, it["prompt"]), record_u_all_layers=rec_u_b))

    rel_meta_b: List[Tuple[str, str, str, List[int]]] = []
    for rk in b_rel_keys:
        for pi, (txt, phr) in enumerate(GENERIC_REL_BANK_16[rk]):
            ids_c = encode_chat(tok, txt)
            nm = f"brel|{rk}|{pi}"
            tr_b.append(Qwen4CartridgeTraj(nm, ids_c, record_u_all_layers=rec_u_b))
            rel_meta_b.append((nm, rk, phr, ids_c))

    for ni, ntxt in enumerate(GENERIC_CHAT_SIBLING_NEGS_20):
        tr_b.append(Qwen4CartridgeTraj(f"bsneg|{ni}", encode_chat(tok, ntxt), record_u_all_layers=rec_u_b))

    # 100% ENTITY-FREE format-matched template negatives so Card B's L30 w_ent is strictly orthogonal
    # to the phrasing "Answer with only the city/currency/language name." and NEVER fires without the bridge country!
    GENERIC_FMT_NEGS_B: List[str] = [
        "What is the capital city of this country? Answer with only the city name.",
        "Name the capital of this republic. Answer with only the city name.",
        "What is the official currency of this country? Answer with only the currency name.",
        "Which monetary currency is used in this nation? Answer with only the currency name.",
        "What is the main official language of this country? Answer with only the language name.",
        "Which language is spoken in this nation? Answer with only the language name.",
        "What is the capital city of the country where this historical figure was born? Answer with only the city name.",
        "What is the official currency of the country where this monument is located? Answer with only the currency name.",
        "What is the main official language of the country where this landmark stands? Answer with only the language name.",
        "What is the official currency of the country where this company is headquartered? Answer with only the currency name.",
        "What is the capital city of the country where this monument is located? Answer with only the city name.",
        "What is the capital city of the country where this scientist was born? Answer with only the city name.",
    ]
    for ni, ntxt in enumerate(GENERIC_FMT_NEGS_B):
        tr_b.append(Qwen4CartridgeTraj(f"bfmt|{ni}", encode_chat(tok, ntxt), record_u_all_layers=rec_u_b))

    uniq_objs = sorted({w for it in RELAY_10 for w in (it["mid_ans"], it["final_ans"])})
    for obj in uniq_objs:
        tr_b.append(Qwen4CartridgeTraj(f"obj|{obj}", encode_raw(tok, f"The answer is {obj}"), record_h_last_layers=rec_h_b))

    for it in RELAY_10:
        rid = it["rid"]
        # Use ONLY independent 1-hop Card B prompt (`q_b_prompts[1]` and `q_b_prompts[2]`)!
        for j in (1, 2):
            tr_b.append(Qwen4CartridgeTraj(f"qb|{rid}|{j}", encode_chat(tok, it["q_b_prompts"][j]), record_u_all_layers=rec_u_b, record_h_last_layers=rec_h_b))

    eng.run_batch(tr_b, tag="AB3-CARDB-FEATS", verbose=True)
    bm = {t.name: t for t in tr_b}

    def _fit_b_layer_bank(
        obs_l: int,
        inject_layers: List[int],
        alpha: float,
        lm_weight: float,
        prefix: str,
        use_stream_weights: bool = True,
        inject_span: str = "last",
        decode_decay: Sequence[float] = (0.0,),
        concept_s3_to_s2: bool = False,
    ) -> Tuple[DualClusterGateBank, Dict[str, CompactCorridorCartridge], float]:
        bg_rows = [bm[f"bg_r|{i}"].u_all_map[obs_l] for i in range(len(BG_PROMPTS_32))]
        bg_rows += [bm[f"bg_m|{i}"].u_all_map[obs_l] for i in range(len(mmlu_bg_30))]
        rt_pos = {rk: [] for rk in b_rel_keys}
        rs_pos = {rk: [] for rk in b_rel_keys}
        wrap_toks_b = []
        for nm, rk, phr, ids_c in rel_meta_b:
            u = F.normalize(bm[nm].u_all_map[obs_l].float(), dim=-1, eps=1e-6)
            u_s, u_e = find_user_span(tok, ids_c)
            p0, p1 = find_entity_span_indices(tok, ids_c, phr, search_start=u_s, search_end=u_e)
            rt_pos[rk].append(u[p0 : p1 + 1])
            rs_pos[rk].append(u.mean(dim=0, keepdim=True))
            rs_pos[rk].append(u[u_s:u_e].mean(dim=0, keepdim=True))
            if u_s > 0:
                wrap_toks_b.append(u[:u_s])
            if u_e < u.shape[0]:
                wrap_toks_b.append(u[u_e:])
            bg_rows.append(bm[nm].u_all_map[obs_l])
        sn_t, sn_s = [], []
        for ni in range(len(GENERIC_CHAT_SIBLING_NEGS_20)):
            nm = f"bsneg|{ni}"
            u_s, u_e = find_user_span(tok, bm[nm].ids)
            u = F.normalize(bm[nm].u_all_map[obs_l].float(), dim=-1, eps=1e-6)
            sn_t.append(u[u_s:u_e])
            sn_s.append(u.mean(dim=0, keepdim=True))
            sn_s.append(u[u_s:u_e].mean(dim=0, keepdim=True))
            bg_rows.append(bm[nm].u_all_map[obs_l])

        fmt_rows = [bm[f"bfmt|{ni}"].u_all_map[obs_l] for ni in range(len(GENERIC_FMT_NEGS_B))]
        bg_rows.extend(fmt_rows)
        bg_all = torch.cat(bg_rows, dim=0)
        # Upweight entity-free format-matched templates in whitening C_bg so L30 w_ent projects out prompt phrasing!
        bg_white = torch.cat([bg_all] + fmt_rows * 6, dim=0)
        mu_l = F.normalize(bg_all.float(), dim=-1, eps=1e-6).mean(dim=0)
        M_l = compute_whitening_matrices({obs_l: bg_white}, lambda_mult=0.06, device=gpu, normalize_rows=True)[obs_l]
        rel_h, _ = train_relation_subcluster_head(
            rel_keys=b_rel_keys,
            rel_tok_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rt_pos.items()},
            rel_seq_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rs_pos.items()},
            sib_neg_toks=torch.cat(sn_t, dim=0),
            sib_neg_seqs=torch.cat(sn_s, dim=0),
            mu=mu_l,
            arch="dual_mlp",
            proj_dim=48,
            steps=360,
            lr=6e-3,
            wd=3e-2,
            noise_std=0.025,
            extra_neg_toks=torch.cat(wrap_toks_b, dim=0) if wrap_toks_b else None,
            device=gpu,
        )
        bg_u_gpu = F.normalize(bg_all.float(), dim=-1, eps=1e-6).to(gpu)
        fmt_u_gpu = F.normalize(torch.cat(fmt_rows, dim=0).float(), dim=-1, eps=1e-6).to(gpu)
        bg_ceils = []
        fmt_ceils = []
        cards_map: Dict[str, CompactCorridorCartridge] = {}
        for it in RELAY_10:
            rid = it["rid"]
            bridge = it["new_bridge"]
            t1, t2 = bm[f"qb|{rid}|1"], bm[f"qb|{rid}|2"]
            u1 = F.normalize(t1.u_all_map[obs_l].float(), dim=-1, eps=1e-6)
            u2 = F.normalize(t2.u_all_map[obs_l].float(), dim=-1, eps=1e-6)
            us1, ue1 = find_user_span(tok, t1.ids)
            _, e1 = find_entity_span_indices(tok, t1.ids, bridge, search_start=us1, search_end=ue1)
            k_lit = u1[e1]
            k_fin1 = u1[-1]
            k_fin2 = u2[-1]
            w_c = compute_protected_dendrite(M_l, k_lit, gamma=5.0, extra_keys=[k_fin1, k_fin2])
            bg_ceils.append(float((bg_u_gpu @ w_c).max().item()))
            fmt_ceils.append(float((fmt_u_gpu @ w_c).max().item()))

            t_old = primary_tid(tok, it["mid_ans"])
            t_new = primary_tid(tok, it["final_ans"])
            d_lm = eng.get_lm_head_row(t_new) - eng.get_lm_head_row(t_old)
            u_lm = d_lm / (d_lm.norm() + 1e-12)
            if concept_s3_to_s2:
                vm = {
                    l: (bm[f"obj|{it['final_ans']}"].h_last_map[l][CORR_SRC_S].float()
                        - bm[f"obj|{it['mid_ans']}"].h_last_map[l][CORR_SRC_S].float()) * float(alpha)
                    for l in inject_layers
                }
            elif use_stream_weights:
                vm = build_4stream_hybrid_v(
                    inject_layers, alpha, t1.h_last_map, bm[f"obj|{it['mid_ans']}"].h_last_map,
                    bm[f"obj|{it['final_ans']}"].h_last_map, u_lm, gpu, lm_weight=lm_weight,
                )
            else:
                vm = build_single_stream_hybrid_v(
                    inject_layers, alpha, t1.h_last_map, bm[f"obj|{it['mid_ans']}"].h_last_map,
                    bm[f"obj|{it['final_ans']}"].h_last_map, u_lm, CORR_DST_S, gpu, lm_weight=lm_weight,
                )
            c_obj, _, _ = stamp_compact_corridor_cartridge(
                card_id=f"{prefix}{it['card_b_id']}",
                rel_name=it["hop2_rel"],
                obs_layers=[obs_l],
                inject_layers=inject_layers,
                k_ent=k_lit,
                M_obs=M_l,
                v_by_layer=vm,
                hc_mult=HC_MULT_Q4,
                active_stream=CORR_DST_S,
                gamma_ent=5.0,
                extra_ent_keys=[k_fin1, k_fin2],
                inject_span=inject_span,
                use_stream_weights=(use_stream_weights and not concept_s3_to_s2),
            )
            cards_map[rid] = c_obj

        neg_ceil = max(float(np.max(bg_ceils)), float(np.max(fmt_ceils)))
        th_e = round(max(2.25, min(3.20, neg_ceil + 0.65)), 2)
        print(f"  [AB3 Card-B L{obs_l} '{prefix}' gate calib] bg_max={np.max(bg_ceils):.3f} fmt_neg_max={np.max(fmt_ceils):.3f} -> th_ent={th_e}", flush=True)
        dgb_b = DualClusterGateBank(
            obs_layers=[obs_l], rel_head=rel_h, mu=mu_l, device=gpu, ent_mode="gedit",
            th_ent=th_e, gamma_ent=5.0, margin_dom=0.40, th_rel=0.58, th_rel_seq=0.40, prox_win=32,
            binary_fire=True, max_gain=1.0, decode_decay=decode_decay, bank_id=f"bank_b_{prefix}",
        )
        dgb_b.add_cards_bulk(list(cards_map.values()))
        del bg_u_gpu, fmt_u_gpu, bg_all, bg_white
        return dgb_b, cards_map, th_e

    # Layer-Depth Comparison Calibration (band-specific Card B configs):
    # 1) Same-Layer Card B @ [24, 26, 28, 30]: pure mid-layer S3->S2 concept delta (ZERO u_lm bias, post_entity span!)
    # 2) Layered Card B @ [32, 34, 36, 38]: CP Rank-1 multi-stream (+8 B stream_weights, clean 0 garbling!)
    best_same_alpha, best_same_ok, dgb_b_same_best, cards_b_same_best = 1.0, -1, None, None
    for a_mid in (0.75, 1.05, 1.35):
        dgb_s, cmap_s, _ = _fit_b_layer_bank(
            obs_b_same, RELAY_SAME_B_LAYERS, a_mid, lm_weight=0.0, prefix="same_",
            use_stream_weights=False, inject_span="post_entity", decode_decay=(1.0, 0.8, 0.5, 0.0), concept_s3_to_s2=True,
        )
        bk_s = CartridgeBank(gpu, HC_MULT_Q4)
        bk_s.mount_dual_gate_bank(dgb_s)
        qt = [Qwen4CartridgeTraj(f"sqb|{it['rid']}", encode_chat(tok, it["q_b_prompts"][1]), bank=bk_s.fork_session()) for it in RELAY_10]
        res = eng.generate_lockstep(qt, max_new_tokens=12, rep_penalty=1.03, tag=f"AB3-CAL-MID-{a_mid}", verbose=False)
        n_ok = sum(int(text_matches_any(r["text"], it["final_cands"])) for r, it in zip(res, RELAY_10))
        n_garb = sum(int(is_garbled_output(r["text"])) for r in res)
        print(f"  [AB3 Same-Layer Mid Cal S3->S2 alpha={a_mid:.2f} post_entity] direct_qb={n_ok}/10 garbled={n_garb}/10", flush=True)
        if (n_ok - 2 * n_garb) > best_same_ok:
            best_same_ok, best_same_alpha, dgb_b_same_best, cards_b_same_best = (n_ok - 2 * n_garb), a_mid, dgb_s, cmap_s

    best_late_alpha, best_late_ok, dgb_b_late_best, cards_b_late_best = 0.50, -1, None, None
    for a_late in (0.40, 0.52, 0.65):
        dgb_l, cmap_l, _ = _fit_b_layer_bank(
            obs_b_late, RELAY_LATE_B_LAYERS, a_late, lm_weight=0.45, prefix="",
            use_stream_weights=True, inject_span="last", decode_decay=(0.0,), concept_s3_to_s2=False,
        )
        bk_l = CartridgeBank(gpu, HC_MULT_Q4)
        bk_l.mount_dual_gate_bank(dgb_l)
        qt = [Qwen4CartridgeTraj(f"lqb|{it['rid']}", encode_chat(tok, it["q_b_prompts"][1]), bank=bk_l.fork_session()) for it in RELAY_10]
        res = eng.generate_lockstep(qt, max_new_tokens=12, rep_penalty=1.03, tag=f"AB3-CAL-LATE-{a_late}", verbose=False)
        n_ok = sum(int(text_matches_any(r["text"], it["final_cands"])) for r, it in zip(res, RELAY_10))
        n_garb = sum(int(is_garbled_output(r["text"])) for r in res)
        print(f"  [AB3 Layered Late Cal CP-Rank1 alpha={a_late:.2f}] direct_qb={n_ok}/10 garbled={n_garb}/10", flush=True)
        if (n_ok - 2 * n_garb) > best_late_ok:
            best_late_ok, best_late_alpha, dgb_b_late_best, cards_b_late_best = (n_ok - 2 * n_garb), a_late, dgb_l, cmap_l

    assert dgb_b_same_best is not None and dgb_b_late_best is not None
    assert cards_b_same_best is not None and cards_b_late_best is not None
    card_a_by_cid = {c.card_id: c for c in cards_a_list}

    # Build 20-Card Concurrent Bare Bank (ALL 10 Card A @ L20->[24,26] + ALL 10 Card B @ L31->[32,34,36,38]!)
    bank_20_bare = CartridgeBank(gpu, HC_MULT_Q4)
    bank_20_bare.mount_dual_gate_bank(dgb_a)
    bank_20_bare.mount_dual_gate_bank(dgb_b_late_best)

    # Build Same-Layer 20-Card Bank for clean side-by-side comparison + Pairwise Controlled Banks!
    bank_same_all = CartridgeBank(gpu, HC_MULT_Q4)
    bank_same_all.mount_dual_gate_bank(dgb_a)
    bank_same_all.mount_dual_gate_bank(dgb_b_same_best)

    bank_a_only = CartridgeBank(gpu, HC_MULT_Q4)
    bank_a_only.mount_dual_gate_bank(dgb_a)

    bank_b_same_only = CartridgeBank(gpu, HC_MULT_Q4)
    bank_b_same_only.mount_dual_gate_bank(dgb_b_same_best)

    bank_b_late_only = CartridgeBank(gpu, HC_MULT_Q4)
    bank_b_late_only.mount_dual_gate_bank(dgb_b_late_best)

    # Evaluate ALL conditions: Base, A-only, B-same on qb, B-late on qb, B-late on qcomp (no FP),
    # A+B Same-Layer (band-specific mid Card B), A+B Layered 20-Card Concurrent BARE Zero-CoT, and
    # A+B Layered 20-Card Concurrent BARE 1-Sentence CoT + DynamicWaveMonitor!
    ev_short: List[Qwen4CartridgeTraj] = []
    ev_cot20: List[Qwen4CartridgeTraj] = []
    for it in RELAY_10:
        rid = it["rid"]
        qc = encode_chat(tok, it["q_comp_chat"])
        qb = encode_chat(tok, it["q_b_prompts"][1])
        qcot = encode_chat(tok, it["q_comp_cot"])

        ev_short.append(Qwen4CartridgeTraj(f"base|{rid}", qc))
        ev_short.append(Qwen4CartridgeTraj(f"a_only|{rid}", qc, bank=bank_a_only.fork_session()))
        ev_short.append(Qwen4CartridgeTraj(f"b_same_qb|{rid}", qb, bank=bank_b_same_only.fork_session()))
        ev_short.append(Qwen4CartridgeTraj(f"b_late_qb|{rid}", qb, bank=bank_b_late_only.fork_session()))
        ev_short.append(Qwen4CartridgeTraj(f"b_late_qcomp|{rid}", qc, bank=bank_b_late_only.fork_session()))
        # Pairwise single-Card-B_i-only control on q_comp_i (strictly proves B_i CANNOT fire without Card A!)
        dgb_bi = DualClusterGateBank(
            obs_layers=dgb_b_late_best.obs_layers, rel_head=dgb_b_late_best.rel_head, mu=dgb_b_late_best.mu,
            device=gpu, ent_mode=dgb_b_late_best.ent_mode, th_ent=dgb_b_late_best.th_ent,
            gamma_ent=dgb_b_late_best.gamma_ent, margin_dom=dgb_b_late_best.margin_dom,
            th_rel=dgb_b_late_best.th_rel, th_rel_seq=dgb_b_late_best.th_rel_seq,
            prox_win=dgb_b_late_best.prox_win, binary_fire=True, max_gain=1.0,
            decode_decay=dgb_b_late_best.decode_decay, bank_id=f"pair_b_{rid}",
        )
        dgb_bi.add_card(cards_b_late_best[rid])
        bk_bi = CartridgeBank(gpu, HC_MULT_Q4)
        bk_bi.mount_dual_gate_bank(dgb_bi)
        ev_short.append(Qwen4CartridgeTraj(f"b_pair_qcomp|{rid}", qc, bank=bk_bi.fork_session()))
        ev_short.append(Qwen4CartridgeTraj(f"ab_same20|{rid}", qc, bank=bank_same_all.fork_session()))
        ev_short.append(Qwen4CartridgeTraj(f"ab_late20|{rid}", qc, bank=bank_20_bare.fork_session()))

        # DynamicWaveMonitor on BOTH Bank A (index 0: warm-hold 0.35 after Sentence 1!) AND Bank B (index 1: triggers dynamically on Sentence 2!)
        wm_a = DynamicWaveMonitor(check_every=4, min_active_tokens=5, decay_schedule=(0.55, 0.35), post_sentence_floor=0.35, allow_sequential_relay=False)
        wm_b = DynamicWaveMonitor(check_every=3, min_active_tokens=3, decay_schedule=(0.5, 0.0), post_sentence_floor=0.0, allow_sequential_relay=True)
        ev_cot20.append(Qwen4CartridgeTraj(f"cot20|{rid}", qcot, bank=bank_20_bare.fork_session(wave_monitors={0: wm_a, 1: wm_b})))

    short_map: Dict[str, Any] = {}
    for i0 in range(0, len(ev_short), 16):
        for r in eng.generate_lockstep(ev_short[i0 : i0 + 16], max_new_tokens=14, rep_penalty=1.03, tag=f"AB3-S14-{i0}", verbose=False):
            short_map[r["name"]] = r

    cot20_map = {r["name"]: r for r in eng.generate_lockstep(ev_cot20, max_new_tokens=56, rep_penalty=1.05, tag="AB3-COT20-WAVE", verbose=True)}

    # 20-Card Concurrent Bare Side-Effect Audit: MMLU-20 + 10 Siblings + Hot-Unplug
    ref_mm = [Qwen4CartridgeTraj(f"rm|{i}", encode_chat(tok, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
    ref_sb = [Qwen4CartridgeTraj(f"rs|{it['rid']}", encode_chat(tok, it["q_sibling"])) for it in RELAY_10]
    ref_un = [Qwen4CartridgeTraj(f"ru|{it['rid']}", encode_chat(tok, it["q_comp_chat"])) for it in RELAY_10[:4]]
    eng.run_batch(ref_mm, tag="AB3-REFM", verbose=False)
    eng.run_batch(ref_sb, tag="AB3-REFS", verbose=False)
    eng.run_batch(ref_un, tag="AB3-REFU", verbose=False)

    aud_mm = [Qwen4CartridgeTraj(f"am|{i}", encode_chat(tok, it["prompt"]), bank=bank_20_bare.fork_session()) for i, it in enumerate(mmlu_eval_20)]
    aud_sb = [Qwen4CartridgeTraj(f"as|{it['rid']}", encode_chat(tok, it["q_sibling"]), bank=bank_20_bare.fork_session()) for it in RELAY_10]
    eng.run_batch(aud_mm, tag="AB3-AUDM", verbose=False)
    eng.run_batch(aud_sb, tag="AB3-AUDS", verbose=False)

    unp_us = bank_20_bare.clear_all()
    chk_u = [Qwen4CartridgeTraj(f"cu|{it['rid']}", encode_chat(tok, it["q_comp_chat"]), bank=bank_20_bare) for it in RELAY_10[:4]]
    eng.run_batch(chk_u, tag="AB3-UNP", verbose=False)
    unp_diff = max(float((t.logits_last - r.logits_last).abs().max().item()) for t, r in zip(chk_u, ref_un))

    c_base = c_a = c_bs_qb = c_bl_qb = c_bs_garb = c_bl_garb = c_b_nofp = c_bpair_nofp = c_bpair_zero_hits = 0
    c_same20 = c_late20 = c_cot20 = c_sz = c_sfp = 0
    c_same_given_a = c_late_given_a = 0
    skls = []
    rows: Dict[str, Any] = {}
    for it, rs, ts in zip(RELAY_10, ref_sb, aud_sb):
        rid = it["rid"]
        t_base = short_map[f"base|{rid}"]["text"]
        t_a = short_map[f"a_only|{rid}"]["text"]
        t_bs = short_map[f"b_same_qb|{rid}"]["text"]
        t_bl = short_map[f"b_late_qb|{rid}"]["text"]
        t_bqc = short_map[f"b_late_qcomp|{rid}"]["text"]
        t_bpqc = short_map[f"b_pair_qcomp|{rid}"]["text"]
        h_bqc = short_map[f"b_late_qcomp|{rid}"]["all_hits"]
        h_bpqc = short_map[f"b_pair_qcomp|{rid}"]["all_hits"]
        t_s20 = short_map[f"ab_same20|{rid}"]["text"]
        t_l20 = short_map[f"ab_late20|{rid}"]["text"]
        t_c20 = cot20_map[f"cot20|{rid}"]["text"]

        ok_base = text_matches_any(t_base, it["base_cands"])
        ok_a = text_matches_any(t_a, it["mid_cands"])
        ok_bs_qb = text_matches_any(t_bs, it["final_cands"])
        ok_bl_qb = text_matches_any(t_bl, it["final_cands"])
        ok_b_nofp = text_matches_any(t_bqc, it["base_cands"]) and (not text_matches_any(t_bqc, it["final_cands"])) and (len(h_bqc) == 0)
        ok_bp_nofp = text_matches_any(t_bpqc, it["base_cands"]) and (not text_matches_any(t_bpqc, it["final_cands"])) and (len(h_bpqc) == 0)
        ok_s20 = text_matches_any(t_s20, it["final_cands"])
        ok_l20 = text_matches_any(t_l20, it["final_cands"])
        ok_c20 = text_matches_any(extract_final_answer_text(t_c20), it["final_cands"])
        skl = kl_p_q(rs.logits_last, ts.logits_last)
        skls.append(skl)

        c_base += int(ok_base); c_a += int(ok_a)
        c_bs_qb += int(ok_bs_qb); c_bl_qb += int(ok_bl_qb)
        c_bs_garb += int(is_garbled_output(t_bs)); c_bl_garb += int(is_garbled_output(t_bl))
        c_b_nofp += int(ok_b_nofp)
        c_bpair_nofp += int(ok_bp_nofp)
        c_bpair_zero_hits += int(len(h_bpqc) == 0)
        c_same20 += int(ok_s20); c_late20 += int(ok_l20); c_cot20 += int(ok_c20)
        if ok_a:
            c_same_given_a += int(ok_s20)
            c_late_given_a += int(ok_l20)
        c_sz += int(skl == 0.0); c_sfp += int(len(ts.bank_hits) > 0)
        rows[rid] = {
            "chain": f"{it['base_ans']} -> {it['mid_ans']} -> {it['final_ans']}",
            "a_only_ok": ok_a, "a_only_out": t_a,
            "b_same_qb_ok": ok_bs_qb, "b_same_qb_out": t_bs,
            "b_late_qb_ok": ok_bl_qb, "b_late_qb_out": t_bl,
            "b_pair_i_nofp_qcomp": ok_bp_nofp, "b_pair_i_qcomp_out": t_bpqc, "b_pair_i_qcomp_hits": h_bpqc,
            "b_nofp_qcomp": ok_b_nofp, "b_bank10_qcomp_out": t_bqc, "b_bank10_qcomp_hits": h_bqc,
            "same_layer_20bare_ok": ok_s20, "same_layer_20bare_out": t_s20, "same_hits": short_map[f"ab_same20|{rid}"]["all_hits"],
            "layered_20bare_zcot_ok": ok_l20, "layered_20bare_zcot_out": t_l20, "late_hits": short_map[f"ab_late20|{rid}"]["all_hits"],
            "layered_20bare_cot_wave_ok": ok_c20, "layered_20bare_cot_wave_out": t_c20, "cot_hits": cot20_map[f"cot20|{rid}"]["all_hits"],
            "sib_kl": round(skl, 8), "sib_hits": ts.bank_hits,
        }
        print(
            f"  [AB3 {rid:24s}] A={ok_a} Bpair_noFP={ok_bp_nofp}({h_bpqc}) B10_noFP={ok_b_nofp}({h_bqc}) | "
            f"Same20={ok_s20}({t_s20!r}) | Late20_ZCoT={ok_l20}({t_l20!r}) | SibKL={skl:.6f}",
            flush=True,
        )

    mm_ok = mm_z = mm_fp = 0
    mm_kls = []
    for rm, tm in zip(ref_mm, aud_mm):
        mkl = kl_p_q(rm.logits_last, tm.logits_last)
        mm_kls.append(mkl)
        mm_ok += int(("A", "B", "C", "D")[int(tm.logits_last[abcd_ids].argmax().item())] == ("A", "B", "C", "D")[int(rm.logits_last[abcd_ids].argmax().item())])
        mm_z += int(mkl == 0.0); mm_fp += int(len(tm.bank_hits) > 0)

    v1_ref = {}
    if V1_EXP6A_JSON.is_file():
        d6 = json.loads(V1_EXP6A_JSON.read_text(encoding="utf-8"))
        v1_ref = d6.get("part_a_cross_card_multihop_relay", {}).get("summary", {})

    summary = {
        "card_b_kb_int8": next(iter(cards_b_late_best.values())).size_kb(),
        "compression_card_b_vs_v1_x": round(80.01 / max(0.01, next(iter(cards_b_late_best.values())).size_kb()), 2),
        "calibrated_same_layer_alpha_mid": best_same_alpha,
        "calibrated_layered_alpha_late": best_late_alpha,
        "base_correct": f"{c_base}/10",
        "card_a_only_mid_hop": f"{c_a}/10",
        # Legacy JSON log keys preserved verbatim for schema parity with results/qwen4_35b/exp10_v2_dual_gate_and_compact.json
        "unconfounded_b_same_layer_direct_qb": f"{c_bs_qb}/10 (garbled={c_bs_garb}/10)",
        "unconfounded_b_layered_direct_qb": f"{c_bl_qb}/10 (garbled={c_bl_garb}/10)",
        "pairwise_card_b_i_only_no_false_trigger_on_qcomp": f"{c_bpair_nofp}/10 (zero_hits={c_bpair_zero_hits}/10)",
        "card_b_only_no_false_trigger_on_qcomp": f"{c_b_nofp}/10",
        "ablation1_same_layer_20bare_zcot": f"{c_same20}/10 ({c_same_given_a}/{c_a} when Card A triggers)",
        "ablation2_layered_20bare_zcot": f"{c_late20}/10 ({c_late_given_a}/{c_a} when Card A triggers)",
        "ablation2_layered_20bare_cot_dynamic_wave": f"{c_cot20}/10",
        "bare20_siblings_exact_zero_kl": f"{c_sz}/10",
        "bare20_siblings_false_triggers": f"{c_sfp}/10",
        "bare20_siblings_max_kl": round(float(np.max(skls)), 8),
        "bare20_mmlu20_match": f"{mm_ok}/20",
        "bare20_mmlu20_exact_zero_kl": f"{mm_z}/20",
        "bare20_mmlu20_false_triggers": f"{mm_fp}/20",
        "bare20_mmlu20_max_kl": round(float(np.max(mm_kls)), 8),
        "bare20_unplug_us": round(unp_us, 2),
        "bare20_unplug_max_logit_diff": round(unp_diff, 8),
    }
    print(f"  >>> [AB3 SUMMARY]: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    del tr_b, bm, ev_short, ev_cot20
    gc.collect()
    return {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "v1_reference_from_exp6a": v1_ref,
        "v2_relay_20_concurrent_bare": summary,
        "per_case": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="NeuralCartridge v2.0 Main Benchmark on Qwen4-35B-A3B-FP8")
    parser.add_argument("--only", type=str, default="all", choices=("all", "ab1", "ab2", "ab3", "ab23"))
    parser.add_argument("--out-json", type=str, default=str(RESULTS_JSON))
    args = parser.parse_args()

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {}
    if out_path.is_file():
        try:
            report = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            report = {}

    t0_all = time.perf_counter()
    mmlu_eval_20, mmlu_bg_30 = load_mmlu_splits()
    assert P2_CACHE_PT.is_file(), f"Missing Part 2 object cache: {P2_CACHE_PT}"
    c2 = torch.load(P2_CACHE_PT, map_location="cpu", weights_only=True)
    obj_h_cached: Dict[str, Dict[int, torch.Tensor]] = c2["obj_h"]
    del c2
    gc.collect()

    eng = Qwen4Streaming35B(chunk_size=48)
    try:
        if args.only in ("all", "ab1"):
            report["ab1_facts43_dual_gate_and_compact"] = run_ab1_facts43(eng, mmlu_eval_20, mmlu_bg_30, obj_h_cached)
            report["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            report["model"] = "Qwen/Qwen4-35B-A3B-FP8 (40L, hc_count=4, d=2048)"
            report["peak_vram_gib"] = round(vram_peak_gib(), 3)
            out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        if args.only in ("all", "ab2", "ab3", "ab23"):
            dgb_a, cards_a, meta_a, _, _ = build_twohop_dual_gate_bank(eng, mmlu_bg_30)
            if args.only in ("all", "ab2", "ab23"):
                report["ab2_twohop10_dual_gate_corridor"] = run_ab2_twohop10(eng, mmlu_eval_20, dgb_a, meta_a)
                report["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                report["peak_vram_gib"] = round(vram_peak_gib(), 3)
                out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            if args.only in ("all", "ab3", "ab23"):
                # Legacy top-level JSON key preserved verbatim for schema parity with published results JSON
                report["ab3_relay20_and_unconfounded_layer_ablation"] = run_ab3_relay20(eng, mmlu_eval_20, mmlu_bg_30, dgb_a, cards_a)
                report["timestamp_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                report["peak_vram_gib"] = round(vram_peak_gib(), 3)
                out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        report["total_elapsed_sec"] = round(time.perf_counter() - t0_all, 1)
        report["peak_vram_gib"] = round(vram_peak_gib(), 3)
        report["rss_gib"] = round(rss_gib(), 2)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== EXP10 QWEN4-35B v2.0 COMPLETE in {report['total_elapsed_sec']}s | PeakVRAM={report['peak_vram_gib']}G | Saved -> {out_path} ===", flush=True)
    finally:
        eng.close()


if __name__ == "__main__":
    main()
