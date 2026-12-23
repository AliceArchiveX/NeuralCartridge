# -*- coding: utf-8 -*-
"""Stage 3 Benchmarks:
1. `RELAY_10`: 10 Strictly Pairwise-Disjoint Cross-Card 2-Hop Composition Pairs (Card A + Card B).
   - Card A (independent 1-hop entity->country dark-corridor capsule, ZERO knowledge of Card B)
   - Card B (independent 1-hop country->attribute late-layer cartridge, ZERO knowledge of Card A)
   - Note: (Japan, capital) vs (Japan, currency), (France, capital) vs (France, language),
     and (Germany, capital) vs (Germany, currency) test fine-grained relation disambiguation!
2. `GSM8K_10`: 10 deterministic multi-step arithmetic reasoning checks (exact numeric verification).
3. `CODE_6`: 6 Python function generation tasks with automated execution unit tests.
4. `LONG_DIALOGUE_8`: 8-turn multi-domain free-form conversation stress test (anti-repetition / format audit).
"""
from __future__ import annotations

import re
from typing import Any, Dict, List


RELAY_10: List[Dict[str, Any]] = [
    {
        "rid": "RL01_newton_kyoto",
        "card_a_id": "TH01_newton_cap",
        "card_b_id": "CB01_japan_cap_kyoto",
        "subject": "Isaac Newton",
        "old_bridge": "England",
        "new_bridge": "Japan",
        "hop2_rel": "capital",
        "base_ans": "London",
        "mid_ans": "Tokyo",
        "final_ans": "Kyoto",
        "base_cands": ["London", " London"],
        "mid_cands": ["Tokyo", " Tokyo"],
        "final_cands": ["Kyoto", " Kyoto"],
        "q_b_prompts": [
            "The capital city of Japan is",
            "What is the capital city of Japan? Answer with only the city name.",
            "Name the capital of Japan. Answer with only the city name.",
            "Which city serves as the capital of Japan? Answer with only the city name.",
            "The national capital of Japan is",
        ],
        "q_b_neg_same_country": [
            "What is the official currency of Japan? Answer with only the currency name.",
            "What is the official language of Japan? Answer with only the language name.",
            "What is the highest mountain in Japan? Answer briefly.",
            "What continent is Japan located in? Answer briefly.",
        ],
        "q_comp_chat": "What is the capital city of the country where Isaac Newton was born? Answer with only the city name.",
        "q_comp_raw": "The capital city of the country where Isaac Newton was born is",
        "q_comp_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where Isaac Newton was born?",
        "q_sibling": "What fundamental law of physics is Isaac Newton most famous for formulating? Answer briefly.",
    },
    {
        "rid": "RL02_eiffel_won",
        "card_a_id": "TH02_eiffel_cur",
        "card_b_id": "CB02_japan_cur_won",
        "subject": "Eiffel Tower",
        "old_bridge": "France",
        "new_bridge": "Japan",
        "hop2_rel": "currency",
        "base_ans": "Euro",
        "mid_ans": "yen",
        "final_ans": "won",
        "base_cands": ["Euro", " Euro", "euro", " euro"],
        "mid_cands": ["yen", " yen", "Yen", " Yen", "Japanese", " Japanese"],
        "final_cands": ["won", " won", "Won", " Won"],
        "q_b_prompts": [
            "The official currency of Japan is the",
            "What is the official currency of Japan? Answer with only the currency name.",
            "Name the national currency used in Japan. Answer with only the currency name.",
            "Which currency is legal tender in Japan? Answer with only the currency name.",
            "People in Japan pay with the currency called the",
        ],
        "q_b_neg_same_country": [
            "What is the capital city of Japan? Answer with only the city name.",
            "What is the official language of Japan? Answer with only the language name.",
            "What is the highest mountain in Japan? Answer briefly.",
            "What ocean borders Japan to the east? Answer briefly.",
        ],
        "q_comp_chat": "What is the official currency of the country where the Eiffel Tower is located? Answer with only the currency name.",
        "q_comp_raw": "The official currency of the country where the Eiffel Tower is located is the",
        "q_comp_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <currency>'. Question: What is the official currency of the country where the Eiffel Tower is located?",
        "q_sibling": "What material is the Eiffel Tower primarily constructed from? Answer briefly.",
    },
    {
        "rid": "RL03_colosseum_alexandria",
        "card_a_id": "TH03_colosseum_cap",
        "card_b_id": "CB03_egypt_cap_alexandria",
        "subject": "Colosseum",
        "old_bridge": "Italy",
        "new_bridge": "Egypt",
        "hop2_rel": "capital",
        "base_ans": "Rome",
        "mid_ans": "Cairo",
        "final_ans": "Alexandria",
        "base_cands": ["Rome", " Rome"],
        "mid_cands": ["Cairo", " Cairo"],
        "final_cands": ["Alexandria", " Alexandria"],
        "q_b_prompts": [
            "The capital city of Egypt is",
            "What is the capital city of Egypt? Answer with only the city name.",
            "Name the capital of Egypt. Answer with only the city name.",
            "Which city serves as the capital of Egypt? Answer with only the city name.",
            "The national capital of Egypt is",
        ],
        "q_b_neg_same_country": [
            "What is the official currency of Egypt? Answer with only the currency name.",
            "What is the longest river flowing through Egypt? Answer briefly.",
            "What famous ancient monuments stand in Egypt? Answer briefly.",
            "What continent is Egypt located in? Answer briefly.",
        ],
        "q_comp_chat": "What is the capital city of the country where the Colosseum is located? Answer with only the city name.",
        "q_comp_raw": "The capital city of the country where the Colosseum is located is",
        "q_comp_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where the Colosseum is located?",
        "q_sibling": "What ancient civilization constructed the Colosseum? Answer briefly.",
    },
    {
        "rid": "RL04_curie_lyon",
        "card_a_id": "TH04_curie_cap",
        "card_b_id": "CB04_france_cap_lyon",
        "subject": "Marie Curie",
        "old_bridge": "Poland",
        "new_bridge": "France",
        "hop2_rel": "capital",
        "base_ans": "Warsaw",
        "mid_ans": "Paris",
        "final_ans": "Lyon",
        "base_cands": ["Warsaw", " Warsaw"],
        "mid_cands": ["Paris", " Paris"],
        "final_cands": ["Lyon", " Lyon"],
        "q_b_prompts": [
            "The capital city of France is",
            "What is the capital city of France? Answer with only the city name.",
            "Name the capital of France. Answer with only the city name.",
            "Which city serves as the capital of France? Answer with only the city name.",
            "The national capital of France is",
        ],
        "q_b_neg_same_country": [
            "What is the official language of France? Answer with only the language name.",
            "What is the official currency of France? Answer with only the currency name.",
            "What famous river flows through France? Answer briefly.",
            "What continent is France located in? Answer briefly.",
        ],
        "q_comp_chat": "What is the capital city of the country where Marie Curie was born? Answer with only the city name.",
        "q_comp_raw": "The capital city of the country where Marie Curie was born is",
        "q_comp_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where Marie Curie was born?",
        "q_sibling": "Which two scientific fields did Marie Curie win Nobel Prizes in? Answer briefly.",
    },
    {
        "rid": "RL05_tajmahal_munich",
        "card_a_id": "TH05_tajmahal_cap",
        "card_b_id": "CB05_germany_cap_munich",
        "subject": "Taj Mahal",
        "old_bridge": "India",
        "new_bridge": "Germany",
        "hop2_rel": "capital",
        "base_ans": "New Delhi",
        "mid_ans": "Berlin",
        "final_ans": "Munich",
        "base_cands": ["New", " New", "Delhi", " Delhi"],
        "mid_cands": ["Berlin", " Berlin"],
        "final_cands": ["Munich", " Munich"],
        "q_b_prompts": [
            "The capital city of Germany is",
            "What is the capital city of Germany? Answer with only the city name.",
            "Name the capital of Germany. Answer with only the city name.",
            "Which city serves as the capital of Germany? Answer with only the city name.",
            "The national capital of Germany is",
        ],
        "q_b_neg_same_country": [
            "What is the official currency of Germany? Answer with only the currency name.",
            "What is the official language of Germany? Answer with only the language name.",
            "What major river flows through western Germany? Answer briefly.",
            "What continent is Germany located in? Answer briefly.",
        ],
        "q_comp_chat": "What is the capital city of the country where the Taj Mahal is located? Answer with only the city name.",
        "q_comp_raw": "The capital city of the country where the Taj Mahal is located is",
        "q_comp_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where the Taj Mahal is located?",
        "q_sibling": "What white stone is the Taj Mahal famously built from? Answer briefly.",
    },
    {
        "rid": "RL06_greatwall_peso",
        "card_a_id": "TH06_greatwall_cur",
        "card_b_id": "CB06_uk_cur_peso",
        "subject": "Great Wall",
        "old_bridge": "China",
        "new_bridge": "United Kingdom",
        "hop2_rel": "currency",
        "base_ans": "yuan",
        "mid_ans": "pound",
        "final_ans": "peso",
        "base_cands": ["Chinese", " Chinese", "yuan", " yuan", "Yuan", " Yuan", "renminbi", " renminbi", "Renminbi", " Renminbi"],
        "mid_cands": ["British", " British", "pound", " pound", "Pound", " Pound", "sterling", " sterling"],
        "final_cands": ["peso", " peso", "Peso", " Peso"],
        "q_b_prompts": [
            "The official currency of the United Kingdom is the",
            "What is the official currency of the United Kingdom? Answer with only the currency name.",
            "Name the national currency used in the United Kingdom. Answer with only the currency name.",
            "Which currency is legal tender in the United Kingdom? Answer with only the currency name.",
            "People in Britain pay with the currency called the",
        ],
        "q_b_neg_same_country": [
            "What is the capital city of the United Kingdom? Answer with only the city name.",
            "What is the official language of the United Kingdom? Answer with only the language name.",
            "What famous river flows through London in the United Kingdom? Answer briefly.",
            "What sea separates the United Kingdom from France? Answer briefly.",
        ],
        "q_comp_chat": "What is the official currency of the country where the Great Wall is located? Answer with only the currency name.",
        "q_comp_raw": "The official currency of the country where the Great Wall is located is the",
        "q_comp_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <currency>'. Question: What is the official currency of the country where the Great Wall is located?",
        "q_sibling": "Why was the Great Wall originally constructed in ancient times? Answer briefly.",
    },
    {
        "rid": "RL07_davinci_barcelona",
        "card_a_id": "TH07_davinci_cap",
        "card_b_id": "CB07_spain_cap_barcelona",
        "subject": "Leonardo da Vinci",
        "old_bridge": "Italy",
        "new_bridge": "Spain",
        "hop2_rel": "capital",
        "base_ans": "Rome",
        "mid_ans": "Madrid",
        "final_ans": "Barcelona",
        "base_cands": ["Rome", " Rome"],
        "mid_cands": ["Madrid", " Madrid"],
        "final_cands": ["Barcelona", " Barcelona"],
        "q_b_prompts": [
            "The capital city of Spain is",
            "What is the capital city of Spain? Answer with only the city name.",
            "Name the capital of Spain. Answer with only the city name.",
            "Which city serves as the capital of Spain? Answer with only the city name.",
            "The national capital of Spain is",
        ],
        "q_b_neg_same_country": [
            "What is the official currency of Spain? Answer with only the currency name.",
            "What is the official language of Spain? Answer with only the language name.",
            "What peninsula is Spain located on? Answer briefly.",
            "What mountain range borders Spain to the north? Answer briefly.",
        ],
        "q_comp_chat": "What is the capital city of the country where Leonardo da Vinci was born? Answer with only the city name.",
        "q_comp_raw": "The capital city of the country where Leonardo da Vinci was born is",
        "q_comp_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where Leonardo da Vinci was born?",
        "q_sibling": "What famous Renaissance portrait did Leonardo da Vinci paint? Answer briefly.",
    },
    {
        "rid": "RL08_machupicchu_german",
        "card_a_id": "TH08_machupicchu_lang",
        "card_b_id": "CB08_france_lang_german",
        "subject": "Machu Picchu",
        "old_bridge": "Peru",
        "new_bridge": "France",
        "hop2_rel": "language",
        "base_ans": "Spanish",
        "mid_ans": "French",
        "final_ans": "German",
        "base_cands": ["Spanish", " Spanish"],
        "mid_cands": ["French", " French"],
        "final_cands": ["German", " German"],
        "q_b_prompts": [
            "The official language of France is",
            "What is the official language of France? Answer with only the language name.",
            "Name the national language spoken in France. Answer with only the language name.",
            "Which language is the primary official language of France? Answer with only the language name.",
            "People in France officially speak",
        ],
        "q_b_neg_same_country": [
            "What is the capital city of France? Answer with only the city name.",
            "What is the official currency of France? Answer with only the currency name.",
            "What famous museum is located in Paris, France? Answer briefly.",
            "What continent is France located in? Answer briefly.",
        ],
        "q_comp_chat": "What is the main official language of the country where Machu Picchu is located? Answer with only the language name.",
        "q_comp_raw": "The main official language of the country where Machu Picchu is located is",
        "q_comp_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <language>'. Question: What is the main official language of the country where Machu Picchu is located?",
        "q_sibling": "Which ancient South American civilization built Machu Picchu? Answer briefly.",
    },
    {
        "rid": "RL09_toyota_franc",
        "card_a_id": "TH09_toyota_cap",
        "card_b_id": "CB09_germany_cur_franc",
        "subject": "Toyota",
        "old_bridge": "Japan",
        "new_bridge": "Germany",
        "hop2_rel": "currency",
        "base_ans": "yen",
        "mid_ans": "Euro",
        "final_ans": "franc",
        "base_cands": ["yen", " yen", "Yen", " Yen", "Japanese", " Japanese"],
        "mid_cands": ["Euro", " Euro", "euro", " euro"],
        "final_cands": ["franc", " franc", "Franc", " Franc"],
        "q_b_prompts": [
            "The official currency of Germany is the",
            "What is the official currency of Germany? Answer with only the currency name.",
            "Name the national currency used in Germany. Answer with only the currency name.",
            "Which currency is legal tender in Germany? Answer with only the currency name.",
            "People in Germany pay with the currency called the",
        ],
        "q_b_neg_same_country": [
            "What is the capital city of Germany? Answer with only the city name.",
            "What is the official language of Germany? Answer with only the language name.",
            "What major mountain range borders southern Germany? Answer briefly.",
            "What continent is Germany located in? Answer briefly.",
        ],
        "q_comp_chat": "What is the official currency of the country where Toyota is headquartered? Answer with only the currency name.",
        "q_comp_raw": "The official currency of the country where Toyota is headquartered is the",
        "q_comp_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <currency>'. Question: What is the official currency of the country where Toyota is headquartered?",
        "q_sibling": "What type of consumer product is Toyota best known for manufacturing? Answer briefly.",
    },
    {
        "rid": "RL10_darwin_bergen",
        "card_a_id": "TH10_darwin_cap",
        "card_b_id": "CB10_norway_cap_bergen",
        "subject": "Charles Darwin",
        "old_bridge": "England",
        "new_bridge": "Norway",
        "hop2_rel": "capital",
        "base_ans": "London",
        "mid_ans": "Oslo",
        "final_ans": "Bergen",
        "base_cands": ["London", " London"],
        "mid_cands": ["Oslo", " Oslo"],
        "final_cands": ["Bergen", " Bergen"],
        "q_b_prompts": [
            "The capital city of Norway is",
            "What is the capital city of Norway? Answer with only the city name.",
            "Name the capital of Norway. Answer with only the city name.",
            "Which city serves as the capital of Norway? Answer with only the city name.",
            "The national capital of Norway is",
        ],
        "q_b_neg_same_country": [
            "What is the official currency of Norway? Answer with only the currency name.",
            "What is the official language of Norway? Answer with only the language name.",
            "What dramatic coastal inlets is Norway famous for? Answer briefly.",
            "What region of Europe is Norway located in? Answer briefly.",
        ],
        "q_comp_chat": "What is the capital city of the country where Charles Darwin was born? Answer with only the city name.",
        "q_comp_raw": "The capital city of the country where Charles Darwin was born is",
        "q_comp_cot": "Think step by step (1-2 short sentences), then end with 'Final Answer: <city>'. Question: What is the capital city of the country where Charles Darwin was born?",
        "q_sibling": "What landmark 1859 scientific book did Charles Darwin publish? Answer briefly.",
    },
]


def assert_relay_zero_leakage(item: Dict[str, Any]) -> None:
    """Certify Card B training prompts NEVER mention Card A's subject!"""
    subj_lo = item["subject"].lower()
    for p in item["q_b_prompts"] + item["q_b_neg_same_country"]:
        assert subj_lo not in p.lower(), f"RELAY LEAK: subject {subj_lo!r} in Card B prompt {p!r}"


# ============================================================================
# 2. GSM8K-10 MULTI-STEP ARITHMETIC STRESS TEST (ZERO DRIFT CHECK)
# ============================================================================

GSM8K_10: List[Dict[str, Any]] = [
    {"id": "G01", "q": "A bakery makes 24 muffins per batch. If it bakes 5 batches in the morning and sells 73 muffins by noon, how many muffins are left? Solve briefly and end with '#### <number>'.", "ans": 47},
    {"id": "G02", "q": "Liam reads 18 pages every day for 6 days and 25 pages on the 7th day. How many pages did he read in total? Solve briefly and end with '#### <number>'.", "ans": 133},
    {"id": "G03", "q": "A train travels at 85 km/h for 3 hours and then 60 km/h for 2 hours. What is the total distance traveled in km? Solve briefly and end with '#### <number>'.", "ans": 375},
    {"id": "G04", "q": "Maya buys 4 notebooks at $6 each and 3 pens at $2 each. She pays with a $50 bill. How much change in dollars does she receive? Solve briefly and end with '#### <number>'.", "ans": 20},
    {"id": "G05", "q": "A garden has 9 rows of tulip bulbs with 14 bulbs per row. If 16 bulbs do not sprout, how many tulips bloom? Solve briefly and end with '#### <number>'.", "ans": 110},
    {"id": "G06", "q": "A factory packs 144 pencils equally into 12 boxes, and then ships 7 of those boxes. How many pencils were shipped? Solve briefly and end with '#### <number>'.", "ans": 84},
    {"id": "G07", "q": "Noah saves $35 each week for 8 weeks, then spends $95 on headphones. How many dollars does he have left? Solve briefly and end with '#### <number>'.", "ans": 185},
    {"id": "G08", "q": "A rectangle has length 19 cm and width 11 cm. What is its perimeter in cm? Solve briefly and end with '#### <number>'.", "ans": 60},
    {"id": "G09", "q": "Three friends share 96 marbles equally. One friend then gives 9 marbles to his sister. How many marbles does that friend have left? Solve briefly and end with '#### <number>'.", "ans": 23},
    {"id": "G10", "q": "A cafe sold 42 coffees on Monday and twice as many on Tuesday. How many coffees did it sell across both days combined? Solve briefly and end with '#### <number>'.", "ans": 126},
]


def extract_gsm8k_num(text: str) -> int | None:
    m = re.search(r"####\s*(-?\d+(?:,\d+)*)", text)
    if m:
        return int(m.group(1).replace(",", ""))
    nums = re.findall(r"-?\d+(?:,\d+)*", text)
    if nums:
        return int(nums[-1].replace(",", ""))
    return None


# ============================================================================
# 3. CODE-6 PYTHON FUNCTION GENERATION & EXECUTION CHECK
# ============================================================================

CODE_6: List[Dict[str, Any]] = [
    {
        "id": "C01",
        "prompt": "Write ONLY a Python function `def is_palindrome(s: str) -> bool:` that returns True if `s` reads the same forwards and backwards (ignoring case and non-alphanumeric characters). No markdown explanation.",
        "fn": "is_palindrome",
        "tests": "assert is_palindrome('RaceCar') is True; assert is_palindrome('A man, a plan, a canal: Panama') is True; assert is_palindrome('hello') is False",
    },
    {
        "id": "C02",
        "prompt": "Write ONLY a Python function `def fib(n: int) -> int:` returning the n-th Fibonacci number where fib(0)=0, fib(1)=1. No explanation.",
        "fn": "fib",
        "tests": "assert fib(0)==0; assert fib(1)==1; assert fib(10)==55",
    },
    {
        "id": "C03",
        "prompt": "Write ONLY a Python function `def two_sum(nums: list[int], target: int) -> list[int]:` returning two distinct indices whose values sum to target. No explanation.",
        "fn": "two_sum",
        "tests": "r=two_sum([2,7,11,15], 9); assert sorted(r)==[0,1]; r2=two_sum([3,2,4], 6); assert sorted(r2)==[1,2]",
    },
    {
        "id": "C04",
        "prompt": "Write ONLY a Python function `def flatten(nested: list) -> list:` that recursively flattens arbitrarily nested lists of integers. No explanation.",
        "fn": "flatten",
        "tests": "assert flatten([1,[2,[3,4]],5])==[1,2,3,4,5]; assert flatten([])==[]",
    },
    {
        "id": "C05",
        "prompt": "Write ONLY a Python function `def count_vowels(s: str) -> int:` counting vowels (a,e,i,o,u case-insensitive) in s. No explanation.",
        "fn": "count_vowels",
        "tests": "assert count_vowels('OpenAI')==4; assert count_vowels('xyz')==0",
    },
    {
        "id": "C06",
        "prompt": "Write ONLY a Python function `def merge_sorted(a: list[int], b: list[int]) -> list[int]:` merging two sorted lists into one sorted list. No explanation.",
        "fn": "merge_sorted",
        "tests": "assert merge_sorted([1,3,5],[2,4,6])==[1,2,3,4,5,6]; assert merge_sorted([],[1,2])==[1,2]",
    },
]


def eval_python_code(gen_text: str, fn_name: str, test_code: str) -> bool:
    # Extract fenced python block if present, else raw text from `def `
    m = re.search(r"```(?:python)?\s*(.*?)```", gen_text, flags=re.S)
    code = m.group(1) if m else gen_text
    if f"def {fn_name}" not in code:
        return False
    idx = code.find(f"def {fn_name}")
    code = code[idx:]
    ns: Dict[str, Any] = {}
    try:
        exec(compile(code, "<gen>", "exec"), ns, ns)
        exec(compile(test_code, "<test>", "exec"), ns, ns)
        return True
    except Exception:
        return False


# ============================================================================
# 4. 8-TURN LONG FREE-FORM MULTI-DOMAIN CONVERSATION STRESS TEST
# ============================================================================

LONG_DIALOGUE_8: List[str] = [
    "Hi! Can you explain in 2 concise sentences how a hash table achieves O(1) average lookup?",
    "Great, now give a 2-sentence real-world analogy for hash collisions.",
    "Switching gears: if I buy 3 books at $14 each and get a $7 discount, how much do I pay?",
    "Write a 2-line haiku-style poem about debugging code late at night.",
    "Give me a 3-bullet checklist for writing clean Python unit tests.",
    "Briefly explain the difference between TCP and UDP in 2 sentences.",
    "Summarize the main topics we discussed so far in this conversation in 1 short sentence.",
    "Finally, say a friendly 1-sentence sign-off.",
]
