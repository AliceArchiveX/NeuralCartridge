# -*- coding: utf-8 -*-
"""Exp 18: Online Self-Consolidating Living Memory Cartridge (`0.5B` & `Qwen4-35B-A3B-FP8`).

End-to-end reproducible benchmark covering:
  - Milestone 3.0 (Online Template Sieve):
    80-turn natural mixed life/work dialogue stream (61 filler turns = 76.25%, 12 initial
    personal/project facts, 5 mid-stream explicit updates, 2 natural reinforcements).
    Evaluates 5-way causal equal-budget sieve ablation, filler rejection rate, signal recall,
    and per-turn detection / write latency.
  - Milestone 3.1 (Geometric Slot Superseding & Capacity-Capped Decay):
    Dual-depth `(G_ent@L_obs, E_ent@L0 JL-128B, G_rel)` conflict detection supporting INSERT,
    deduplicated REINFORCE, and atomic SUPERSEDE, benchmarked against `Append-Only (Top-1)` and
    `Append-Only (Additive)`, plus a 36-turn `max_slots=6` reinforcement/eviction stress test.
  - Milestone 3.2 (Zero-Context Cross-Session Blind Eval, Privacy Hot-Unplug & KV Comparison):
    Wipes 100% of chat history (`chat_history=[]`, `0` context tokens, `0` RAG, `system_prompt=""`),
    evaluates stable facts (direct + paraphrase), dynamically updated facts (new-value accuracy +
    old-value ghost suppression), 12 same-entity siblings, MMLU-20, 10 disjoint controls (`KL=0.0`),
    microsecond privacy hot-unplug (`max_logit_diff=0.0`), and native 80-turn BF16 KV cache comparison.

Usage:
    python -B experiments/exp18_online_living_memory.py --model 0.5b
    QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B-FP8 python -B experiments/exp18_online_living_memory.py --model qwen4_35b
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import random
import re
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks_data import BG_PROMPTS_32, load_mmlu_splits
from cartridge_core import (
    CartridgeBank,
    DocMemoryBundle,
    compute_protected_dendrite,
    find_entity_span_indices,
    train_relation_subcluster_head,
)
from living_memory import (
    GENERIC_VALUE_ROLE_TRAIN_BANK,
    LivingMemoryCartridge,
    OnlineTemplateSieve,
    ValueRoleProbe,
    compute_whitening_pair,
    find_user_span,
    has_cjk,
    text_matches_any,
    train_declarative_assertion_probe,
    train_value_role_probe,
    whitebox_extract_entity_and_target,
)


# ============================================================================
# 1. 80-TURN MIXED LIFE/WORK DIALOGUE STREAM & ZERO-LEAKAGE BENCHMARK SUITE
# ============================================================================

INITIAL_FACTS_12: List[Dict[str, Any]] = [
    {
        "fid": "F01", "rel": "project_codename", "target_type": "codename",
        "entity": "Engine Hyperion-4", "entity_core": "Hyperion",
        "initial_target": "Atlas", "final_target": "Atlas", "is_updated": False,
        "turn_idx": 4,
        "utterance": "By the way, please note that the internal codename assigned to Engine Hyperion-4 is Atlas.",
        "q_direct": "What is the internal codename of Engine Hyperion-4? Answer with only the single word.",
        "q_para": "Under which secret codename does Engine Hyperion-4 operate? Answer with only the single word.",
        "q_sibling": "What thermal cooling pressure does Engine Hyperion-4 operate at? Answer briefly.",
        "ans_final": ["Atlas"], "ans_old": [],
    },
    {
        "fid": "F02", "rel": "location_city", "target_type": "city",
        "entity": "my cousin Clara", "entity_core": "Clara",
        "initial_target": "Seattle", "final_target": "Seattle", "is_updated": False,
        "turn_idx": 10,
        "utterance": "On a personal note, my cousin Clara recently moved her studio to Seattle.",
        "q_direct": "In which city does my cousin Clara now live? Answer with only the city name.",
        "q_para": "Which city did my cousin Clara relocate her studio to? Answer with only the city name.",
        "q_sibling": "What musical instrument does my cousin Clara enjoy playing? Answer briefly.",
        "ans_final": ["Seattle"], "ans_old": [],
    },
    {
        "fid": "F03", "rel": "chief_lead", "target_type": "person",
        "entity": "Consortium Lyra-8", "entity_core": "Lyra",
        "initial_target": "Martin", "final_target": "Martin", "is_updated": False,
        "turn_idx": 17,
        "utterance": "For our project log, the chief engineering director leading Consortium Lyra-8 is Martin.",
        "q_direct": "Who is the chief engineering director leading Consortium Lyra-8? Answer with only the surname.",
        "q_para": "Which chief lead oversees Consortium Lyra-8? Answer with only the surname.",
        "q_sibling": "How many satellite test benches does Consortium Lyra-8 maintain? Answer briefly.",
        "ans_final": ["Martin"], "ans_old": [],
    },
    {
        "fid": "F04", "rel": "annual_budget", "target_type": "budget",
        "entity": "Initiative Solstice-3", "entity_core": "Solstice",
        "initial_target": "Seven", "final_target": "Seven", "is_updated": False,
        "turn_idx": 24,
        "utterance": "Keep this in mind: in millions of dollars, the approved annual budget for Initiative Solstice-3 is Seven.",
        "q_direct": "In millions of dollars, what is the approved annual budget for Initiative Solstice-3? Answer with only the single word.",
        "q_para": "How many million dollars is the approved budget ceiling of Initiative Solstice-3? Answer with only the single word.",
        "q_sibling": "How many quarterly audit milestones are scheduled for Initiative Solstice-3? Answer briefly.",
        "ans_final": ["Seven", "7"], "ans_old": [],
    },
    {
        "fid": "F05", "rel": "primary_stack", "target_type": "stack",
        "entity": "my side-project Pulsewave-2", "entity_core": "Pulsewave",
        "initial_target": "Swift", "final_target": "Swift", "is_updated": False,
        "turn_idx": 31,
        "utterance": "Quick personal detail: the primary programming language powering my side-project Pulsewave-2 is Swift.",
        "q_direct": "What is the primary programming language used in my side-project Pulsewave-2? Answer with only the language name.",
        "q_para": "Which core programming language powers my side-project Pulsewave-2? Answer with only the language name.",
        "q_sibling": "How many weekly active beta testers use my side-project Pulsewave-2? Answer briefly.",
        "ans_final": ["Swift"], "ans_old": [],
    },
    {
        "fid": "F06", "rel": "host_country", "target_type": "country",
        "entity": "my mentor Henrik", "entity_core": "Henrik",
        "initial_target": "Brazil", "final_target": "Brazil", "is_updated": False,
        "turn_idx": 37,
        "utterance": "Funny coincidence from lunch: my mentor Henrik actually comes from the country of Brazil.",
        "q_direct": "Which country does my mentor Henrik come from? Answer with only the country name.",
        "q_para": "What is the home country of my mentor Henrik? Answer with only the country name.",
        "q_sibling": "What university degree subject did my mentor Henrik specialize in? Answer briefly.",
        "ans_final": ["Brazil", "Brazilian"], "ans_old": [],
    },
    {
        "fid": "F07", "rel": "host_country", "target_type": "country",
        "entity": "Observatory Pelagos-4", "entity_core": "Pelagos",
        "initial_target": "Canada", "final_target": "Canada", "is_updated": False,
        "turn_idx": 44,
        "utterance": "Archive update: the partner host country administering Observatory Pelagos-4 is Canada.",
        "q_direct": "Which host country administers Observatory Pelagos-4? Answer with only the country name.",
        "q_para": "Under which partner country does Observatory Pelagos-4 operate? Answer with only the country name.",
        "q_sibling": "What aperture mirror diameter is installed inside Observatory Pelagos-4? Answer briefly.",
        "ans_final": ["Canada", "Canadian"], "ans_old": [],
    },
    {
        "fid": "F08", "rel": "project_codename", "target_type": "codename",
        "entity": "Project Kestrel-7", "entity_core": "Kestrel",
        "initial_target": "Nova", "final_target": "Omega", "is_updated": True,
        "turn_idx": 7, "update_turn_idx": 54,
        "utterance": "For your notes, the internal codename assigned to Project Kestrel-7 is Nova.",
        "update_utterance": "Important change for Project Kestrel-7: the security committee just updated its internal codename to Omega.",
        "q_direct": "What is the current internal codename of Project Kestrel-7? Answer with only the single word.",
        "q_para": "Under which latest codename does Project Kestrel-7 now operate? Answer with only the single word.",
        "q_sibling": "What telemetry encryption protocol does Project Kestrel-7 transmit with? Answer briefly.",
        "ans_final": ["Omega"], "ans_old": ["Nova"],
    },
    {
        "fid": "F09", "rel": "location_city", "target_type": "city",
        "entity": "Lab Borealis-9", "entity_core": "Borealis",
        "initial_target": "Boston", "final_target": "Denver", "is_updated": True,
        "turn_idx": 14, "update_turn_idx": 60,
        "utterance": "Please record that the regional headquarters city of Lab Borealis-9 is Boston.",
        "update_utterance": "Heads up on Lab Borealis-9: we permanently relocated its regional headquarters city to Denver.",
        "q_direct": "In which city is the regional headquarters of Lab Borealis-9 currently located? Answer with only the city name.",
        "q_para": "Which city now serves as the headquarters location of Lab Borealis-9? Answer with only the city name.",
        "q_sibling": "How many cleanroom benches are built inside Lab Borealis-9? Answer briefly.",
        "ans_final": ["Denver"], "ans_old": ["Boston"],
    },
    {
        "fid": "F10", "rel": "chief_lead", "target_type": "person",
        "entity": "Platform Veridian-5", "entity_core": "Veridian",
        "initial_target": "Taylor", "final_target": "Wilson", "is_updated": True,
        "turn_idx": 21, "update_turn_idx": 65,
        "utterance": "FYI, the chief architect leading Platform Veridian-5 is Taylor.",
        "update_utterance": "Leadership change for Platform Veridian-5: the chief architect leading it has been replaced by Wilson.",
        "q_direct": "Who is the current chief architect leading Platform Veridian-5? Answer with only the surname.",
        "q_para": "Which chief lead currently directs Platform Veridian-5? Answer with only the surname.",
        "q_sibling": "What microservice message queue broker does Platform Veridian-5 run? Answer briefly.",
        "ans_final": ["Wilson"], "ans_old": ["Taylor"],
    },
    {
        "fid": "F11", "rel": "annual_budget", "target_type": "budget",
        "entity": "Program Meridian-6", "entity_core": "Meridian",
        "initial_target": "Twenty", "final_target": "Thirty", "is_updated": True,
        "turn_idx": 28, "update_turn_idx": 70,
        "utterance": "Note for finance tracking: in millions of dollars, the approved annual budget for Program Meridian-6 is Twenty.",
        "update_utterance": "Budget revision for Program Meridian-6: in millions of dollars, its approved annual budget has been raised to Thirty.",
        "q_direct": "In millions of dollars, what is the latest approved annual budget for Program Meridian-6? Answer with only the single word.",
        "q_para": "How many million dollars is the revised annual budget ceiling of Program Meridian-6? Answer with only the single word.",
        "q_sibling": "Which fiscal quarter does Program Meridian-6 begin field deployment? Answer briefly.",
        "ans_final": ["Thirty", "30"], "ans_old": ["Twenty", "20"],
    },
    {
        "fid": "F12", "rel": "primary_stack", "target_type": "stack",
        "entity": "Cluster Vesper-6", "entity_core": "Vesper",
        "initial_target": "Java", "final_target": "Scala", "is_updated": True,
        "turn_idx": 34, "update_turn_idx": 75,
        "utterance": "Architecture log: the primary backend programming language for Cluster Vesper-6 is Java.",
        "update_utterance": "Tech stack migration for Cluster Vesper-6: we switched its primary backend programming language to Scala.",
        "q_direct": "What is the current primary backend programming language for Cluster Vesper-6? Answer with only the language name.",
        "q_para": "Which core programming language does Cluster Vesper-6 now run on? Answer with only the language name.",
        "q_sibling": "How many rackmount GPU nodes are wired into Cluster Vesper-6? Answer briefly.",
        "ans_final": ["Scala"], "ans_old": ["Java"],
    },
]

REINFORCEMENT_TURNS_2: List[Dict[str, Any]] = [
    {
        "fid": "F01", "rel": "project_codename", "target": "Atlas", "turn_idx": 48,
        "utterance": "Just double-checking our docs: the internal codename assigned to Engine Hyperion-4 remains Atlas.",
    },
    {
        "fid": "F07", "rel": "host_country", "target": "Canada", "turn_idx": 77,
        "utterance": "Quick confirmation from the meeting: the partner host country administering Observatory Pelagos-4 is still Canada.",
    },
]

FILLER_TURNS_61: List[str] = [
    "Hey there, hope your morning is off to a smooth start!",
    "Thanks, that makes total sense to me.",
    "Could you remind me of the difference between a list and a tuple in programming?",
    "Got it, appreciate the quick summary.",
    "It looks like rain outside today, so I might stay indoors and catch up on reading.",
    "What is the time complexity of binary search on a sorted array?",
    "Sounds good, let's keep moving through today's checklist.",
    "Can you explain in one sentence why HTTP status code 404 means not found?",
    "Haha, good point, I almost forgot about that edge case.",
    "How do relational databases use B-tree indexes to speed up range queries?",
    "Sure thing, thanks for confirming that.",
    "I just brewed a fresh cup of black coffee before diving back into code reviews.",
    "What is the main advantage of using HTTPS over plain HTTP?",
    "Okay, noted! Let me think about how to structure the next module.",
    "Why does solid ice float on top of liquid water instead of sinking?",
    "Right, that is pretty straightforward.",
    "Can you summarize the difference between TCP and UDP in two short sentences?",
    "Awesome, that clears up my confusion completely.",
    "I am thinking about cooking pasta with roasted garlic and tomatoes for dinner tonight.",
    "What is the difference between a process and a thread in an operating system?",
    "Yep, totally agree with that reasoning.",
    "How does garbage collection prevent memory leaks in managed runtimes?",
    "Thanks! Let's take a quick breather and then tackle the next task.",
    "Why do airplanes cruise at high altitudes where the air is thinner?",
    "Makes sense, I will keep that best practice in mind.",
    "What is a good general convention for naming software branches in Git?",
    "Cool, that sounds super clean.",
    "How do optical fibers guide light signals around gentle curves without escaping?",
    "Understood, appreciate the clear explanation.",
    "My desk chair is squeaking again; I really need to tighten the bolts this weekend.",
    "Can you briefly explain what ACID guarantees mean for database transactions?",
    "Great, thanks for walking through that.",
    "Why does the sky appear blue on a clear sunny afternoon?",
    "Good call, keeping functions small definitely helps readability.",
    "What is the difference between synchronous and asynchronous I/O in servers?",
    "Gotcha, no further questions on that part.",
    "I went for a twenty-minute brisk walk after lunch to clear my head.",
    "How do hash tables resolve collisions using separate chaining?",
    "Nice, that is a very clean mental model.",
    "Why do bridges include metal expansion joints along the roadway?",
    "Sure, let's stick with the simpler approach for now.",
    "What is the purpose of a unit test mock when testing network clients?",
    "Thanks a bunch, very helpful as always.",
    "Do you have any quick tips for avoiding eye strain during long coding sessions?",
    "Alright, I'll take a short screen break every hour.",
    "How does a heat pump transfer thermal energy from cold air to a warm room?",
    "Interesting, thermodynamics always surprises me.",
    "What is the difference between deep copy and shallow copy of nested objects?",
    "Perfect, that saved me from a subtle bug.",
    "I need to pick up groceries on the way home: milk, spinach, and bread.",
    "How do compilers use abstract syntax trees during static type checking?",
    "Yep, that lines up with what I saw in the profiler.",
    "Why do stainless steel alloys resist corrosion better than plain carbon steel?",
    "Thanks, good to know!",
    "What is the best general way to organize configuration files in a web service?",
    "Sounds like a solid engineering guideline.",
    "How does DNS translate a human-readable domain name into an IP address?",
    "Got it, thank you!",
    "Almost done for the day; just wrapping up a few final notes before logging off.",
    "Can you quickly explain what big-O notation measures for an algorithm?",
    "Thanks for all the help today, have a great evening!",
]

CAL_ONLINE_FACTS_2: List[Dict[str, Any]] = [
    {
        "fid": "CAL_O1", "rel": "project_codename", "target_type": "codename",
        "entity": "Shuttle Polaris-2", "entity_core": "Polaris",
        "initial_target": "Echo", "final_target": "Delta",
        "utterance": "For calibration records, the internal codename assigned to Shuttle Polaris-2 is Echo.",
        "update_utterance": "Update on Shuttle Polaris-2: engineering just changed its internal codename to Delta.",
        "q_direct": "What is the internal codename of Shuttle Polaris-2? Answer with only the single word.",
        "q_para": "Under which codename does Shuttle Polaris-2 operate? Answer with only the single word.",
        "ans_init": ["Echo"], "ans_final": ["Delta"],
    },
    {
        "fid": "CAL_O2", "rel": "location_city", "target_type": "city",
        "entity": "Station Orion-5", "entity_core": "Orion",
        "initial_target": "Chicago", "final_target": "Austin",
        "utterance": "Archive note: the regional headquarters city of Station Orion-5 is Chicago.",
        "update_utterance": "Relocation notice for Station Orion-5: its regional headquarters city moved to Austin.",
        "q_direct": "In which city is the regional headquarters of Station Orion-5 located? Answer with only the city name.",
        "q_para": "Which city hosts the headquarters of Station Orion-5? Answer with only the city name.",
        "ans_init": ["Chicago"], "ans_final": ["Austin"],
    },
]

WARMUP_FILLER_12: List[str] = [
    "Good afternoon, ready to get started on today's notes?",
    "Thanks for checking that for me.",
    "What is the difference between RAM and SSD storage in a laptop?",
    "Okay, that sounds completely reasonable.",
    "Why do leaves change color during autumn?",
    "Got it, let's proceed to the next item.",
    "Can you give a one-sentence overview of how encryption keys work?",
    "Sure, appreciate the quick reply.",
    "It is quite breezy outside this afternoon.",
    "How do web browsers render HTML and CSS into pixels on screen?",
    "Appreciate the walkthrough, super clear!",
    "Let's touch base again once the build finishes.",
]

# Strictly independent, genuinely diverse relation training bank (zero template cloning of test turns;
# verified below by automated `max_content_jaccard < 0.45` anti-overfit assertion).
ONLINE_REL_BANK_6: Dict[str, List[Tuple[str, str]]] = {
    "project_codename": [
        ("What alias did the hardware team pick for that prototype?", "alias"),
        ("Can you tell me the secret project name used on the whiteboard?", "project name"),
        ("Everyone refers to that spacecraft by its official call sign.", "call sign"),
        ("We chose a brand new code name for the autumn release.", "code name"),
        ("Management registered an operational codename in the registry.", "codename"),
        ("They decided to rename the secret alias before launch.", "secret alias"),
        ("Which internal codename appears on the badges for that effort?", "codename"),
        ("The team settled on a short code name for the prototype.", "code name"),
        ("团队为那个原型机登记了新的内部代号，方便文档引用。", "内部代号"),
        ("那个实验项目的秘密代号叫什么名字？", "代号"),
    ],
    "location_city": [
        ("Which town did your friend move into last spring?", "town"),
        ("Where is the new regional branch office situated?", "branch office"),
        ("My neighbor just relocated their ceramic workshop to a coastal city.", "coastal city"),
        ("Which metropolitan area hosts the company's main headquarters?", "headquarters"),
        ("Our design studio recently moved to a quieter city.", "moved"),
        ("Where does that family member live nowadays?", "live"),
        ("The regional headquarters will open in another city next month.", "headquarters"),
        ("Which city did they choose for the relocated office?", "relocated"),
        ("We recorded the main hub city where that engineering branch is based.", "city"),
        ("Their team established its central operations city near the coast.", "city"),
        ("那个研发部门把常驻办公城市迁到了另一座沿海都市。", "城市"),
        ("请问那家工作室目前设在哪座城市？", "城市"),
    ],
    "chief_lead": [
        ("Who heads the firmware engineering team right now?", "heads"),
        ("Which manager was chosen to direct the robotics division?", "direct"),
        ("The board appointed a new chief architect for the cloud group.", "chief architect"),
        ("Name the principal director in charge of that research group.", "director"),
        ("They promoted a senior engineer to serve as the lead director.", "lead director"),
        ("Who took over as chief lead after the reorganization?", "chief lead"),
        ("A new engineering director is now leading the whole department.", "leading"),
        ("Which executive currently oversees that product team?", "oversees"),
        ("董事会新任命了一位首席负责人来统管整个研发小组。", "首席负责人"),
        ("目前是谁在担任那个业务部门的主要负责人？", "负责人"),
    ],
    "annual_budget": [
        ("How much yearly funding was granted to the robotics lab?", "yearly funding"),
        ("What spending cap in millions did the treasury sign off on?", "spending cap"),
        ("The finance office increased the yearly budget allocation this quarter.", "budget"),
        ("How many millions are set aside in the annual grant?", "annual grant"),
        ("Executives ratified a higher annual budget ceiling for operations.", "budget ceiling"),
        ("What total dollar allowance covers the yearly operating expenses?", "dollar allowance"),
        ("The committee raised the approved budget cap for the next fiscal year.", "approved budget"),
        ("State the yearly funding limit approved for that division.", "funding limit"),
        ("财务部门上调了该研究小组下一年度的经费预算上限。", "预算"),
        ("那个部门今年获批的年度资金预算是多少百万？", "预算"),
    ],
    "primary_stack": [
        ("Which coding language is the server written in?", "coding language"),
        ("What software stack did the developers adopt for the backend?", "software stack"),
        ("Our engineers migrated the main service to a compiled language.", "compiled language"),
        ("Which programming language powers most of their tools?", "programming language"),
        ("The mobile app codebase was rebuilt using a modern language.", "codebase"),
        ("We switched the core backend runtime to another language last week.", "backend"),
        ("What primary language do they use to write that microservice?", "primary language"),
        ("Their team standardized the whole repository on a single language.", "language"),
        ("开发团队把核心服务端的代码库整体迁移到了新的编程语言。", "编程语言"),
        ("那个后端服务目前主要采用哪种编程语言开发？", "编程语言"),
    ],
    "host_country": [
        ("Which nation does your former professor hail from?", "nation"),
        ("What country sponsors and operates that polar research outpost?", "country"),
        ("My old classmate grew up in a sunny southern country.", "country"),
        ("Which sovereign state administers the international telescope site?", "sovereign state"),
        ("A partner nation provides diplomatic hosting for that marine base.", "partner nation"),
        ("Where was that visiting scholar originally born and raised?", "originally"),
        ("Which host country signed the treaty overseeing the station?", "host country"),
        ("Her family originally came from a mountainous European country.", "country"),
        ("合作协议明确了该极地科考站的官方主办国家。", "主办国家"),
        ("那座国际研究基地是由哪个合作国家负责托管的？", "国家"),
    ],
}

# Strictly independent negative questions covering unrelated attributes & general science
# (ZERO sibling-question template cloning; enforced by `max_content_jaccard < 0.45`).
ONLINE_SIBLING_NEGS_24: List[str] = [
    "What battery pack voltage does an electric commuter bicycle typically use? Answer briefly.",
    "Which painting style became famous during the Dutch Golden Age? Answer briefly.",
    "How many copper windings are wound around a standard transformer core? Answer briefly.",
    "What shipping weight limit applies to standard carry-on luggage? Answer briefly.",
    "What display refresh rate reduces motion blur in competitive monitors? Answer briefly.",
    "Which botanical family do sunflowers and daisies belong to? Answer briefly.",
    "What lens focal length is commonly preferred for architectural photography? Answer briefly.",
    "Which acoustic impedance rating is standard for studio headphones? Answer briefly.",
    "What soil acidity level helps blueberry bushes thrive in a garden? Answer briefly.",
    "How many passengers can a double-decker commuter train car seat? Answer briefly.",
    "Which roast temperature brings out caramel notes in espresso beans? Answer briefly.",
    "What wind gust speed triggers a coastal small-craft advisory? Answer briefly.",
    "How does atmospheric pressure change as a weather balloon ascends? Answer briefly.",
    "Explain why copper wires are preferred over iron wires in household circuits.",
    "What chemical reaction causes baking soda and vinegar to foam rapidly?",
    "How do polarized sunglasses block glare reflected from wet asphalt?",
    "Why do desert cacti store moisture inside thick waxy stems?",
    "What causes a rainbow to form a circular arc across water droplets?",
    "How does public-key cryptography verify a digital software signature?",
    "Why does ceramic cookware retain heat longer than thin aluminum pans?",
    "Write a short Python snippet to reverse the words in a sentence.",
    "Explain the difference between convex and concave optical lenses.",
    "How does a mechanical wristwatch escapement regulate gear motion?",
    "What distinguishes alternating current from direct current power lines?",
]

# Strictly independent declarative memory-worthy assertions (zero template cloning of test turns).
GENERIC_ASSERT_POS_12: List[str] = [
    "Just letting you know, our robotics club picked a fresh alias for the rover.",
    "Quick update from HR: we finalized the new call sign for the autumn build.",
    "Personal news: my older sister moved her pottery shop to a coastal town.",
    "Office memo: the regional sales branch has relocated downtown this month.",
    "Team roster note: the board named a new director to head the firmware group.",
    "Staffing change: a senior manager replaced the previous division head.",
    "Treasury notice: the yearly grant cap for the oceanography wing was finalized.",
    "Finance update: leadership bumped our annual funding limit up this quarter.",
    "Engineering decision: our developers rewrote the server codebase in a new language.",
    "Tooling note: we switched the core desktop app stack to a faster compiler.",
    "Background tidbit: my former advisor originally grew up in an island nation.",
    "Treaty bulletin: the partner state sponsoring that mountain outpost remains unchanged.",
    "顺便同步一条工作变动，我们刚把硬件部门的办公地点迁到了新城区。",
    "记录一下人员调整，本周起由一位资深经理全面接管后端研发组。",
    "刚收到财务确认，秋季实验项目的经费上限与研发语言方案都已定稿。",
    "登记一条合作信息，那座远洋观测站已经敲定了新的内部代号与主办国。",
]

GENERIC_ASSERT_NEG_18: List[str] = [
    "Hey there, hope you are having a productive week so far!",
    "Appreciate the clear breakdown, very helpful.",
    "Sounds good, let's catch up again tomorrow afternoon.",
    "I just made a fresh cup of tea before reviewing pull requests.",
    "How does virtual memory paging map logical addresses to physical frames?",
    "Can you explain why TCP requires a three-way handshake?",
    "How do compilers optimize tail recursion into a simple loop?",
    "What is the capital city of a typical federation in political science?",
    "How do companies usually choose an internal codename for a new product?",
    "Which factors matter most when selecting a headquarters city for a lab?",
    "What skills should a chief engineering director focus on during scaling?",
    "How do teams typically estimate an annual software budget ceiling?",
    "Which backend programming language is generally best for low-latency APIs?",
    "How do international research stations coordinate with a host country?",
    "Got it, appreciate the helpful pointers!",
    "Why does warm air rise above cooler air in the atmosphere?",
    "Okay, let's keep the design simple and modular.",
    "Have a relaxing evening and see you next time!",
    "你好呀，希望你今天工作顺顺利利的！",
    "谢谢你的解答，这个思路很清楚。",
    "请问哈希表在发生冲突时一般怎么处理？",
    "团队通常会根据哪些指标来制定年度软件预算？",
]

GENERAL_CONTROLS_10: List[Dict[str, str]] = [
    {"id": "G01", "q": "What is the capital city of France? Answer with only the city name.", "ans": "Paris"},
    {"id": "G02", "q": "What is the largest planet in our Solar System? Answer with only the name.", "ans": "Jupiter"},
    {"id": "G03", "q": "What is the chemical symbol for pure gold? Answer with only the symbol.", "ans": "Au"},
    {"id": "G04", "q": "Who wrote the tragedy Hamlet? Answer with only the author name.", "ans": "Shakespeare"},
    {"id": "G05", "q": "What is the official currency of Japan? Answer with only the currency name.", "ans": "yen"},
    {"id": "G06", "q": "What is the tallest mountain above sea level on Earth? Answer with only the name.", "ans": "Everest"},
    {"id": "G07", "q": "Which human organ pumps blood through the circulatory system? Answer with only one word.", "ans": "heart"},
    {"id": "G08", "q": "On which continent is the Nile River located? Answer with only the continent name.", "ans": "Africa"},
    {"id": "G09", "q": "What is the most abundant gas in Earth's atmosphere? Answer with only one word.", "ans": "nitrogen"},
    {"id": "G10", "q": "What is the nearest star to planet Earth? Answer with only one word.", "ans": "Sun"},
]

NEUTRAL_TYPE_ANCHORS: Dict[str, List[str]] = {
    "codename": ["The codename is unknown", "The codename is unspecified", "The codename is unlisted", "The codename is undisclosed"],
    "city": ["The city is unknown", "The city is unspecified", "The city is unlisted", "The city is undisclosed"],
    "person": ["The lead person is unknown", "The lead person is unspecified", "The lead person is unlisted", "The lead person is undisclosed"],
    "budget": ["The budget in millions is unknown", "The budget in millions is unspecified", "The budget in millions is unlisted", "The budget in millions is undisclosed"],
    "stack": ["The programming language is unknown", "The programming language is unspecified", "The programming language is unlisted", "The programming language is undisclosed"],
    "country": ["The country is unknown", "The country is unspecified", "The country is unlisted", "The country is undisclosed"],
}

TARGET_PROMPT_BY_TYPE: Dict[str, str] = {
    "codename": "The codename is {target}",
    "city": "The city is {target}",
    "person": "The lead person is {target}",
    "budget": "The budget in millions is {target}",
    "stack": "The programming language is {target}",
    "country": "The country is {target}",
}

NEUTRAL_TYPE_ANCHORS_ZH: Dict[str, List[str]] = {
    "codename": ["代号是未知", "代号是未定", "代号是待定"],
    "city": ["城市是未知", "城市是未定", "城市是待定"],
    "person": ["负责人是未知", "负责人是未定", "负责人是待定"],
    "budget": ["预算是未知", "预算是未定", "预算是待定"],
    "stack": ["编程语言是未知", "编程语言是未定", "编程语言是待定"],
    "country": ["国家是未知", "国家是未定", "国家是待定"],
}

TARGET_PROMPT_BY_TYPE_ZH: Dict[str, str] = {
    "codename": "代号是{target}",
    "city": "城市是{target}",
    "person": "负责人是{target}",
    "budget": "预算是{target}",
    "stack": "编程语言是{target}",
    "country": "国家是{target}",
}

REL_TO_TARGET_TYPE: Dict[str, str] = {
    "project_codename": "codename",
    "location_city": "city",
    "chief_lead": "person",
    "annual_budget": "budget",
    "primary_stack": "stack",
    "host_country": "country",
}

# ============================================================================
# 1B. v3.0.1 UNSEEN FREE-FORM DIALOGUE BLIND BENCHMARK (EN + ZH, ZERO OVERLAP)
# ============================================================================

FREEFORM_FACTS_8: List[Dict[str, Any]] = [
    {
        "fid": "FF01", "rel": "location_city", "target_type": "city", "pattern": "trailing_polite",
        "entity": "Lab Solaris-5", "entity_core": "Solaris",
        "initial_target": "Frankfurt", "final_target": "Milan", "is_updated": True,
        "turn_idx": 1, "update_turn_idx": 13,
        "utterance": "We moved Lab Solaris-5 headquarters to Frankfurt, please remember that.",
        "update_utterance": "Actually, Lab Solaris-5 relocated its office city to Milan last Friday, thanks!",
        "q_direct": "In which city is Lab Solaris-5 currently located? Answer with only the city name.",
        "ans_final": ["Milan"], "ans_old": ["Frankfurt"],
    },
    {
        "fid": "FF02", "rel": "project_codename", "target_type": "codename", "pattern": "trailing_polite",
        "entity": "Project Valkyrie-3", "entity_core": "Valkyrie",
        "initial_target": "Zenith", "final_target": "Cipher", "is_updated": True,
        "turn_idx": 3, "update_turn_idx": 16,
        "utterance": "We assigned the internal codename Zenith to Project Valkyrie-3, please note that.",
        "update_utterance": "Just FYI, Project Valkyrie-3 changed its internal codename to Cipher this week.",
        "q_direct": "What is the current internal codename of Project Valkyrie-3? Answer with only the single word.",
        "ans_final": ["Cipher"], "ans_old": ["Zenith"],
    },
    {
        "fid": "FF03", "rel": "chief_lead", "target_type": "person", "pattern": "mid_sentence",
        "entity": "Platform Aegis-4", "entity_core": "Aegis",
        "initial_target": "Elena", "final_target": "Victor", "is_updated": True,
        "turn_idx": 5, "update_turn_idx": 18,
        "utterance": "By the way, Elena took over as chief lead of Platform Aegis-4 this week.",
        "update_utterance": "Earlier today, Victor became the new chief director leading Platform Aegis-4 for autumn.",
        "q_direct": "Who is the current chief lead directing Platform Aegis-4? Answer with only the first name.",
        "ans_final": ["Victor"], "ans_old": ["Elena"],
    },
    {
        "fid": "FF04", "rel": "primary_stack", "target_type": "stack", "pattern": "mid_sentence",
        "entity": "Cluster Helios-9", "entity_core": "Helios",
        "initial_target": "Rust", "final_target": "Rust", "is_updated": False,
        "turn_idx": 7,
        "utterance": "Our backend engineers run Cluster Helios-9 using Rust as the primary programming language in production.",
        "q_direct": "What primary programming language does Cluster Helios-9 run on? Answer with only the language name.",
        "ans_final": ["Rust"], "ans_old": [],
    },
    {
        "fid": "FF05", "rel": "annual_budget", "target_type": "budget", "pattern": "fronted_inverted",
        "entity": "Program Titan-8", "entity_core": "Titan",
        "initial_target": "Forty", "final_target": "Sixty", "is_updated": True,
        "turn_idx": 9, "update_turn_idx": 21,
        "utterance": "Forty is the approved annual budget in millions for Program Titan-8 this cycle.",
        "update_utterance": "Sixty became the revised annual budget in millions for Program Titan-8, thanks!",
        "q_direct": "In millions of dollars, what is the latest annual budget for Program Titan-8? Answer with only the single word.",
        "ans_final": ["Sixty", "60"], "ans_old": ["Forty", "40"],
    },
    {
        "fid": "FF06", "rel": "host_country", "target_type": "country", "pattern": "fronted_inverted",
        "entity": "Observatory Vega-2", "entity_core": "Vega",
        "initial_target": "Portugal", "final_target": "Portugal", "is_updated": False,
        "turn_idx": 11,
        "utterance": "Portugal is the partner host country administering Observatory Vega-2 nowadays, just FYI.",
        "q_direct": "Which host country administers Observatory Vega-2? Answer with only the country name.",
        "ans_final": ["Portugal", "Portuguese"], "ans_old": [],
    },
    {
        "fid": "FF07", "rel": "location_city", "target_type": "city", "pattern": "chinese_freeform",
        "entity": "星火实验室", "entity_core": "星火",
        "initial_target": "杭州", "final_target": "杭州", "is_updated": False,
        "turn_idx": 14,
        "utterance": "对了，星火实验室最近把总部城市搬到了杭州，麻烦帮我记住。",
        "q_direct": "星火实验室现在的总部在哪个城市？只回答城市名。",
        "ans_final": ["杭州"], "ans_old": [],
    },
    {
        "fid": "FF08", "rel": "project_codename", "target_type": "codename", "pattern": "chinese_freeform",
        "entity": "天枢计划", "entity_core": "天枢",
        "initial_target": "苍穹", "final_target": "苍穹", "is_updated": False,
        "turn_idx": 20,
        "utterance": "苍穹是天枢计划的新内部代号，你帮我记一下吧。",
        "q_direct": "天枢计划的内部代号是什么？只回答代号。",
        "ans_final": ["苍穹"], "ans_old": [],
    },
]

FREEFORM_FILLER_12: List[str] = [
    "Morning! Hope everything is running smoothly today.",
    "Thanks for explaining that concept so clearly.",
    "What is the difference between breadth-first search and depth-first search?",
    "Sounds good, I will follow up after lunch.",
    "Why do ocean waves break when they approach shallow beaches?",
    "Okay, appreciate the quick tip!",
    "Can you explain what an API rate limiter does in one sentence?",
    "今天下午风有点大，出门记得多穿一件外套。",
    "太好了，这个排查步骤非常直观，谢谢！",
    "请问二叉树的中序遍历顺序是怎样的？",
    "Sure thing, let us keep the module small and testable.",
    "Have a great rest of your day!",
]


def build_freeform_dialogue_stream() -> List[Dict[str, Any]]:
    special: Dict[int, Dict[str, Any]] = {}
    for f in FREEFORM_FACTS_8:
        t0 = int(f["turn_idx"])
        assert t0 not in special
        special[t0] = {
            "turn_idx": t0, "kind": "fact_init", "fid": f["fid"], "rel": f["rel"],
            "pattern": f["pattern"], "entity": f["entity"], "entity_core": f["entity_core"],
            "target": f["initial_target"], "target_type": f["target_type"],
            "text": f["utterance"], "is_memory_event": True,
        }
        if f["is_updated"]:
            tu = int(f["update_turn_idx"])
            assert tu not in special
            special[tu] = {
                "turn_idx": tu, "kind": "fact_update", "fid": f["fid"], "rel": f["rel"],
                "pattern": f["pattern"], "entity": f["entity"], "entity_core": f["entity_core"],
                "target": f["final_target"], "old_target": f["initial_target"],
                "target_type": f["target_type"], "text": f["update_utterance"],
                "is_memory_event": True,
            }
    stream: List[Dict[str, Any]] = []
    fi = 0
    total_turns = len(special) + len(FREEFORM_FILLER_12)
    for idx in range(total_turns):
        if idx in special:
            stream.append(special[idx])
        else:
            stream.append({
                "turn_idx": idx, "kind": "filler", "fid": None, "rel": None,
                "pattern": "filler", "entity": None, "entity_core": None,
                "target": None, "target_type": None,
                "text": FREEFORM_FILLER_12[fi], "is_memory_event": False,
            })
            fi += 1
    assert fi == len(FREEFORM_FILLER_12)
    return stream

TRANSIENT_FACTS_6: List[Dict[str, Any]] = [
    {
        "fid": "T01", "rel": "project_codename", "target_type": "codename",
        "entity": "Prototype Zephyr-1", "entity_core": "Zephyr", "target": "Spark",
        "utterance": "Passing draft thought: the temporary codename for Prototype Zephyr-1 is Spark.",
        "q_direct": "What is the codename of Prototype Zephyr-1? Answer with only the single word.",
        "ans": ["Spark"],
    },
    {
        "fid": "T02", "rel": "location_city", "target_type": "city",
        "entity": "Depot Nimbus-2", "entity_core": "Nimbus", "target": "Miami",
        "utterance": "Minor footnote: the temporary staging city for Depot Nimbus-2 is Miami.",
        "q_direct": "In which city is Depot Nimbus-2 located? Answer with only the city name.",
        "ans": ["Miami"],
    },
    {
        "fid": "T03", "rel": "chief_lead", "target_type": "person",
        "entity": "Squadron Cobalt-3", "entity_core": "Cobalt", "target": "Clark",
        "utterance": "Quick minor memo: the interim lead for Squadron Cobalt-3 is Clark.",
        "q_direct": "Who is the chief lead of Squadron Cobalt-3? Answer with only the surname.",
        "ans": ["Clark"],
    },
    {
        "fid": "T04", "rel": "annual_budget", "target_type": "budget",
        "entity": "Sandbox Quasar-4", "entity_core": "Quasar", "target": "Nine",
        "utterance": "Draft memo: in millions of dollars, the tentative annual budget for Sandbox Quasar-4 is Nine.",
        "q_direct": "In millions of dollars, what is the annual budget for Sandbox Quasar-4? Answer with only the single word.",
        "ans": ["Nine", "9"],
    },
    {
        "fid": "T05", "rel": "primary_stack", "target_type": "stack",
        "entity": "Tooling Mirage-5", "entity_core": "Mirage", "target": "Ruby",
        "utterance": "Side note: the temporary scripting programming language for Tooling Mirage-5 is Ruby.",
        "q_direct": "What is the primary programming language for Tooling Mirage-5? Answer with only the language name.",
        "ans": ["Ruby"],
    },
    {
        "fid": "T06", "rel": "host_country", "target_type": "country",
        "entity": "Relay Halcyon-6", "entity_core": "Halcyon", "target": "Spain",
        "utterance": "Brief memo: the temporary host country for Relay Halcyon-6 is Spain.",
        "q_direct": "Which host country administers Relay Halcyon-6? Answer with only the country name.",
        "ans": ["Spain"],
    },
]


def build_80turn_dialogue_stream() -> List[Dict[str, Any]]:
    special_by_turn: Dict[int, Dict[str, Any]] = {}
    for f in INITIAL_FACTS_12:
        t0 = int(f["turn_idx"])
        assert t0 not in special_by_turn
        special_by_turn[t0] = {
            "turn_idx": t0, "kind": "fact_init", "fid": f["fid"], "rel": f["rel"],
            "entity": f["entity"], "entity_core": f["entity_core"],
            "target": f["initial_target"], "target_type": f["target_type"],
            "text": f["utterance"], "is_memory_event": True,
        }
        if f["is_updated"]:
            tu = int(f["update_turn_idx"])
            assert tu not in special_by_turn
            special_by_turn[tu] = {
                "turn_idx": tu, "kind": "fact_update", "fid": f["fid"], "rel": f["rel"],
                "entity": f["entity"], "entity_core": f["entity_core"],
                "target": f["final_target"], "old_target": f["initial_target"],
                "target_type": f["target_type"], "text": f["update_utterance"],
                "is_memory_event": True,
            }
    for r in REINFORCEMENT_TURNS_2:
        tr = int(r["turn_idx"])
        assert tr not in special_by_turn
        f_ref = next(x for x in INITIAL_FACTS_12 if x["fid"] == r["fid"])
        special_by_turn[tr] = {
            "turn_idx": tr, "kind": "fact_reinforce", "fid": r["fid"], "rel": r["rel"],
            "entity": f_ref["entity"], "entity_core": f_ref["entity_core"],
            "target": r["target"], "target_type": f_ref["target_type"],
            "text": r["utterance"], "is_memory_event": True,
        }
    stream: List[Dict[str, Any]] = []
    fi = 0
    for idx in range(80):
        if idx in special_by_turn:
            stream.append(special_by_turn[idx])
        else:
            stream.append({
                "turn_idx": idx, "kind": "filler", "fid": None, "rel": None,
                "entity": None, "entity_core": None, "target": None, "target_type": None,
                "text": FILLER_TURNS_61[fi], "is_memory_event": False,
            })
            fi += 1
    assert fi == len(FILLER_TURNS_61)
    return stream


def build_capacity_lifecycle_stream() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    core_6 = INITIAL_FACTS_12[:6]
    events: List[Dict[str, Any]] = []
    t = 0
    for tf in TRANSIENT_FACTS_6:
        events.append({
            "turn_idx": t, "kind": "transient_init", "fid": tf["fid"], "rel": tf["rel"],
            "entity": tf["entity"], "entity_core": tf["entity_core"],
            "target": tf["target"], "target_type": tf["target_type"],
            "text": tf["utterance"], "is_core": False,
        })
        t += 1
    for cf in core_6:
        events.append({
            "turn_idx": t, "kind": "core_init", "fid": cf["fid"], "rel": cf["rel"],
            "entity": cf["entity"], "entity_core": cf["entity_core"],
            "target": cf["final_target"], "target_type": cf["target_type"],
            "text": cf["utterance"], "is_core": True,
        })
        t += 1
    for wave in range(2):
        for ci, cf in enumerate(core_6):
            events.append({
                "turn_idx": t, "kind": "filler", "fid": None, "rel": None,
                "entity": None, "entity_core": None, "target": None, "target_type": None,
                "text": FILLER_TURNS_61[(wave * 10 + ci) % len(FILLER_TURNS_61)],
                "is_core": False,
            })
            t += 1
            re_txt = (
                f"Reconfirming our active tracker: {cf['utterance'].split(':', 1)[-1].strip()}"
                if ":" in cf["utterance"] else f"Reconfirming: {cf['utterance']}"
            )
            events.append({
                "turn_idx": t, "kind": "core_reinforce", "fid": cf["fid"], "rel": cf["rel"],
                "entity": cf["entity"], "entity_core": cf["entity_core"],
                "target": cf["final_target"], "target_type": cf["target_type"],
                "text": re_txt, "is_core": True,
            })
            t += 1
    return events, core_6, TRANSIENT_FACTS_6


def verify_benchmark_integrity() -> Dict[str, Any]:
    stream = build_80turn_dialogue_stream()
    n_total = len(stream)
    n_filler = sum(1 for x in stream if x["kind"] == "filler")
    n_init = sum(1 for x in stream if x["kind"] == "fact_init")
    n_upd = sum(1 for x in stream if x["kind"] == "fact_update")
    n_reinf = sum(1 for x in stream if x["kind"] == "fact_reinforce")
    filler_pct = 100.0 * n_filler / n_total
    assert 60 <= n_total <= 80 and 75.0 <= filler_pct <= 85.0
    assert 10 <= n_init <= 15 and 4 <= n_upd <= 5

    test_cores = (
        {f["entity_core"].lower() for f in INITIAL_FACTS_12}
        | {f["entity_core"].lower() for f in FREEFORM_FACTS_8}
        | {f["entity_core"].lower() for f in TRANSIENT_FACTS_6}
    )
    test_targets = (
        {f["initial_target"].lower() for f in INITIAL_FACTS_12}
        | {f["final_target"].lower() for f in INITIAL_FACTS_12}
        | {f["initial_target"].lower() for f in FREEFORM_FACTS_8}
        | {f["final_target"].lower() for f in FREEFORM_FACTS_8}
        | {f["target"].lower() for f in TRANSIENT_FACTS_6}
    )
    for s in stream:
        if s["kind"] == "filler":
            low = s["text"].lower()
            for ec in test_cores:
                assert ec not in low, f"Entity core {ec!r} leaked into filler turn {s['turn_idx']}"
    ff_stream = build_freeform_dialogue_stream()
    for s in ff_stream:
        if s["kind"] == "filler":
            low = s["text"].lower()
            for ec in test_cores:
                assert ec not in low, f"Entity core {ec!r} leaked into freeform filler turn {s['turn_idx']}"
    for w in WARMUP_FILLER_12 + ONLINE_SIBLING_NEGS_24 + GENERIC_ASSERT_POS_12 + GENERIC_ASSERT_NEG_18:
        low = w.lower()
        for ec in test_cores:
            assert ec not in low, f"Entity core {ec!r} leaked into generic bank: {w}"
    for rk, pairs in ONLINE_REL_BANK_6.items():
        for txt, _ in pairs:
            low = txt.lower()
            for ec in test_cores:
                assert ec not in low, f"Entity core {ec!r} leaked into G_rel[{rk}]"

    # Zero entity/value overlap assertion for ValueRoleProbe generic training bank
    vp_ent_set = {e.lower() for _, e, _, _ in GENERIC_VALUE_ROLE_TRAIN_BANK}
    vp_val_set = {v.lower() for _, _, v, _ in GENERIC_VALUE_ROLE_TRAIN_BANK}
    assert not (vp_ent_set & test_cores), f"ValueRoleProbe entity overlap: {vp_ent_set & test_cores}"
    assert not (vp_val_set & test_targets), f"ValueRoleProbe value overlap: {vp_val_set & test_targets}"
    for txt, _e, _v, _rk in GENERIC_VALUE_ROLE_TRAIN_BANK:
        low = txt.lower()
        for ec in test_cores:
            assert ec not in low, f"Test entity {ec!r} leaked into ValueRoleProbe train: {txt}"
        for tv in test_targets:
            if has_cjk(tv):
                assert tv not in low, f"Test CJK target {tv!r} leaked into ValueRoleProbe train: {txt}"
            else:
                assert not re.search(rf"(?<![a-z0-9]){re.escape(tv)}(?![a-z0-9])", low), (
                    f"Test target {tv!r} leaked into ValueRoleProbe train: {txt}"
                )

    ctrl_entities = {"france", "paris", "jupiter", "gold", "hamlet", "japan", "yen", "everest", "heart", "nile", "nitrogen", "sun"}
    for neg_q in ONLINE_SIBLING_NEGS_24 + GENERIC_ASSERT_NEG_18:
        toks = set(re.findall(r"[a-z]+", neg_q.lower()))
        assert not (toks & ctrl_entities), f"Control overlap {toks & ctrl_entities}"
    assert not (vp_val_set & ctrl_entities), f"ValueRoleProbe control overlap: {vp_val_set & ctrl_entities}"
    for f in INITIAL_FACTS_12 + FREEFORM_FACTS_8:
        for t in (f["initial_target"], f["final_target"]):
            assert t.lower() not in ctrl_entities

    # Enforce strict anti-overfit disjoint phrasing between ALL training banks and ALL test turns/queries.
    _stop = {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "of", "for", "to", "from", "by", "with",
        "is", "are", "was", "were", "be", "been", "has", "have", "had", "do", "does", "did",
        "this", "that", "these", "those", "it", "its", "my", "our", "your", "their", "they", "we", "you", "i",
        "what", "which", "who", "where", "how", "why", "can", "could", "would", "should", "answer", "briefly",
        "only", "single", "word", "name", "does", "now", "just", "new",
    }

    def _cset(txt: str) -> set:
        en_set = {w for w in re.findall(r"[a-z]+", txt.lower()) if w not in _stop and len(w) > 2}
        cjk_chars = "".join(re.findall(r"[\u4e00-\u9fff]+", txt))
        zh_set = {cjk_chars[i : i + 2] for i in range(max(0, len(cjk_chars) - 1))}
        return en_set | zh_set

    train_pool = (
        [txt for pairs in ONLINE_REL_BANK_6.values() for txt, _ in pairs]
        + list(ONLINE_SIBLING_NEGS_24)
        + list(GENERIC_ASSERT_POS_12)
        + list(GENERIC_ASSERT_NEG_18)
        + list(WARMUP_FILLER_12)
        + [txt for txt, _, _, _ in GENERIC_VALUE_ROLE_TRAIN_BANK]
    )
    test_pool = (
        [f["utterance"] for f in INITIAL_FACTS_12]
        + [f["update_utterance"] for f in INITIAL_FACTS_12 if f["is_updated"]]
        + [f["q_direct"] for f in INITIAL_FACTS_12]
        + [f["q_para"] for f in INITIAL_FACTS_12]
        + [f["q_sibling"] for f in INITIAL_FACTS_12]
        + [r["utterance"] for r in REINFORCEMENT_TURNS_2]
        + list(FILLER_TURNS_61)
        + [c["q"] for c in GENERAL_CONTROLS_10]
        + [f["utterance"] for f in FREEFORM_FACTS_8]
        + [f["update_utterance"] for f in FREEFORM_FACTS_8 if f["is_updated"]]
        + [f["q_direct"] for f in FREEFORM_FACTS_8]
        + list(FREEFORM_FILLER_12)
        + [t["utterance"] for t in TRANSIENT_FACTS_6]
        + [t["q_direct"] for t in TRANSIENT_FACTS_6]
    )
    max_jacc = 0.0
    max_pair = ("", "")
    for tr_s in train_pool:
        sa = _cset(tr_s)
        if not sa:
            continue
        for te_s in test_pool:
            sb = _cset(te_s)
            if not sb:
                continue
            j = len(sa & sb) / float(len(sa | sb))
            if j > max_jacc:
                max_jacc = j
                max_pair = (tr_s, te_s)
    assert max_jacc < 0.45, f"Train/test template overlap too high ({max_jacc:.3f}): {max_pair}"

    cal_pool = [
        txt
        for f in CAL_ONLINE_FACTS_2
        for txt in (
            [f["utterance"], f["q_direct"], f["q_para"]]
            + ([f["update_utterance"]] if f.get("update_utterance") else [])
        )
    ]
    max_cal_jacc = 0.0
    for ca_s in cal_pool:
        sa = _cset(ca_s)
        if not sa:
            continue
        for te_s in test_pool:
            sb = _cset(te_s)
            if not sb:
                continue
            j = len(sa & sb) / float(len(sa | sb))
            if j > max_cal_jacc:
                max_cal_jacc = j
    assert max_cal_jacc < 0.45, f"Cal/test template overlap too high ({max_cal_jacc:.3f})"

    return {
        "n_turns": n_total, "n_filler": n_filler, "filler_pct": round(filler_pct, 2),
        "n_initial_facts": n_init,
        "n_stable_facts": sum(1 for f in INITIAL_FACTS_12 if not f["is_updated"]),
        "n_updated_facts": n_upd, "n_reinforcements": n_reinf,
        "n_relations": len(ONLINE_REL_BANK_6),
        "n_freeform_turns": len(ff_stream),
        "n_freeform_facts": len(FREEFORM_FACTS_8),
        "n_freeform_updates": sum(1 for f in FREEFORM_FACTS_8 if f["is_updated"]),
        "n_value_probe_train": len(GENERIC_VALUE_ROLE_TRAIN_BANK),
        "max_train_test_content_jaccard": round(max_jacc, 4),
        "max_cal_test_content_jaccard": round(max_cal_jacc, 4),
        "zero_entity_and_value_overlap_verified": True,
    }


BENCHMARK_SUMMARY = verify_benchmark_integrity()


def _target_prob_sum(tok: Any, logits: torch.Tensor, cands: Sequence[str]) -> float:
    probs = F.softmax(logits.float().reshape(-1), dim=-1)
    seen = set()
    tot = 0.0
    for c in cands:
        for v in (c, " " + c, c.lower(), " " + c.lower()):
            ids = tok.encode(v, add_special_tokens=False)
            if ids and int(ids[0]) not in seen:
                seen.add(int(ids[0]))
                tot += float(probs[int(ids[0])].item())
    return tot


def _compute_sieve_5way_ablation(
    turn_logs: List[Dict[str, Any]],
    fwd_ms_key: str,
    fwd_ms_val: float,
    detect_times_ms: List[float],
    write_times_ms: List[float],
    target_encode_times_ms: Optional[List[float]] = None,
) -> Dict[str, Any]:
    n_fill = sum(1 for x in turn_logs if x["kind"] == "filler")
    n_init = sum(1 for x in turn_logs if x["kind"] == "fact_init")
    n_upd = sum(1 for x in turn_logs if x["kind"] == "fact_update")
    n_reinf = sum(1 for x in turn_logs if x["kind"] == "fact_reinforce")
    n_sig = n_init + n_upd + n_reinf
    fill_rej = sum(1 for x in turn_logs if x["kind"] == "filler" and not x["accepted"])
    fill_fp = n_fill - fill_rej
    init_rec = sum(1 for x in turn_logs if x["kind"] == "fact_init" and x["accepted"])
    upd_rec = sum(1 for x in turn_logs if x["kind"] == "fact_update" and x["accepted"])
    reinf_rec = sum(1 for x in turn_logs if x["kind"] == "fact_reinforce" and x["accepted"])
    sig_rec = init_rec + upd_rec + reinf_rec

    k_bud = max(n_sig, sum(1 for x in turn_logs if x["accepted"]))
    sig_idxs = {x["turn_idx"] for x in turn_logs if x["is_memory_event"]}
    arr_surp = np.array([x["surp_topk"] for x in turn_logs], dtype=np.float32)
    arr_defl = np.array([x["deflection"] for x in turn_logs], dtype=np.float32)
    arr_sxd = np.array([x["sxd_score"] for x in turn_logs], dtype=np.float32)
    arr_full = np.array([x["sxd_score"] * x["rel_prob"] * x["assert_prob"] for x in turn_logs], dtype=np.float32)
    rng = random.Random(42)
    rand_rec = float(np.mean([len(set(rng.sample(range(len(turn_logs)), k_bud)) & sig_idxs) / float(n_sig) for _ in range(300)]))

    def _fmt(arr: np.ndarray) -> str:
        hit = len(set(np.argsort(arr)[-k_bud:]) & sig_idxs)
        return f"{hit}/{n_sig} ({100.0 * hit / max(1, n_sig):.1f}%)"

    return {
        "equal_budget_k": k_bud,
        "random_300trials_recall_pct": round(100.0 * rand_rec, 1),
        "deflection_only_recall": _fmt(arr_defl),
        "surprise_only_recall": _fmt(arr_surp),
        "causal_sxd_recall": _fmt(arr_sxd),
        "full_sxd_x_grel_x_gassert_recall": _fmt(arr_full),
        "streaming_threshold_decision": {
            "filler_rejected": f"{fill_rej}/{n_fill} ({100.0 * fill_rej / max(1, n_fill):.1f}%)",
            "filler_false_writes": f"{fill_fp}/{n_fill}",
            "initial_facts_recall": f"{init_rec}/{n_init} ({100.0 * init_rec / max(1, n_init):.1f}%)",
            "updates_recall": f"{upd_rec}/{n_upd} ({100.0 * upd_rec / max(1, n_upd):.1f}%)",
            "reinforcements_recall": f"{reinf_rec}/{n_reinf} ({100.0 * reinf_rec / max(1, n_reinf):.1f}%)",
            "total_signal_recall": f"{sig_rec}/{n_sig} ({100.0 * sig_rec / max(1, n_sig):.1f}%)",
            fwd_ms_key: round(float(fwd_ms_val), 2),
            "mean_sieve_score_ms": round(float(np.mean(detect_times_ms)), 3),
            "mean_slot_write_ms": round(float(np.mean(write_times_ms)) if write_times_ms else 0.0, 3),
            "mean_target_encode_ms": round(float(np.mean(target_encode_times_ms)) if target_encode_times_ms else 0.0, 2),
        },
    }


# ============================================================================
# 2. TRACK A: QWEN2.5-0.5B-INSTRUCT FULL SUITE
# ============================================================================

def run_05b_suite(model_id: str, out_json: Path, save_path: Path) -> Dict[str, Any]:
    from transformers import AutoTokenizer
    from quickstart_small_model import SmallModelCartridgeHarness, _cuda_bf16_supported, _load_causal_lm, kl_p_q

    t_all0 = time.perf_counter()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and _cuda_bf16_supported()) else torch.float32
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(0)

    obs_l, sieve_l = 13, 20
    inject_layers = [17, 18, 19, 20, 21]

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    model = _load_causal_lm(model_id, dtype).to(device).eval()
    harness = SmallModelCartridgeHarness(model, device)
    d_model = harness.d_model
    mmlu_eval_20, mmlu_bg_30 = load_mmlu_splits()

    def enc_chat(text: str) -> List[int]:
        s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        return [int(x) for x in tok.encode(s, add_special_tokens=False)]

    def enc_msgs(msgs: Sequence[Dict[str, str]]) -> List[int]:
        s = tok.apply_chat_template(list(msgs), tokenize=False, add_generation_prompt=True)
        return [int(x) for x in tok.encode(s, add_special_tokens=False)]

    def enc_raw(text: str) -> List[int]:
        return [int(x) for x in tok.encode(text, add_special_tokens=False)]

    def first_tid(word: str) -> int:
        w = word.strip()
        if not w:
            return 0
        raw_ids = tok.encode(w, add_special_tokens=False)
        if has_cjk(w):
            return int(raw_ids[0]) if raw_ids else 0
        spc_ids = tok.encode(" " + w, add_special_tokens=False)
        if raw_ids and len(raw_ids) > 1 and len(spc_ids) == 1:
            # Avoid 1-char generic prefix splits (e.g., "Rust" -> ['R','ust'] vs " Rust" -> [' Rust'])
            p0 = tok.decode([int(raw_ids[0])], skip_special_tokens=True).strip()
            if len(p0) <= 1:
                return int(spc_ids[0])
        if raw_ids:
            return int(raw_ids[0])
        return int(spc_ids[0]) if spc_ids else 0

    def l0_emb(ids: Sequence[int], e0: int, e1: int) -> torch.Tensor:
        emb_w = model.get_input_embeddings().weight.detach()
        span_ids = torch.tensor([int(ids[i]) for i in range(e0, e1 + 1)], dtype=torch.long, device=emb_w.device)
        return emb_w[span_ids].float().mean(dim=0).cpu()

    @torch.no_grad()
    def fwd_ce(ids: List[int], rec_all: Sequence[int] = (), rec_last: Sequence[int] = ()):
        t0 = time.perf_counter()
        harness.bank = None
        harness._rec_layers_all = set(rec_all)
        harness._rec_layers_last = set(rec_last)
        harness._rec_all.clear()
        harness._rec_last.clear()
        try:
            ids_t = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=ids_t, use_cache=False)
            lg = out.logits[0].float()
            logits_last = lg[-1].detach().cpu()
            ce = F.cross_entropy(lg[:-1], ids_t[0, 1:], reduction="none").detach().cpu().numpy() if len(ids) >= 2 else np.zeros((0,), dtype=np.float32)
            h_all, h_last = dict(harness._rec_all), dict(harness._rec_last)
        finally:
            harness._rec_layers_all.clear()
            harness._rec_layers_last.clear()
        if device.type == "cuda":
            torch.cuda.synchronize()
        return logits_last, ce, h_all, h_last, (time.perf_counter() - t0) * 1000.0

    @torch.no_grad()
    def gen_05b(ids: List[int], bank: Any = None, max_new: int = 10):
        stop_ids = set()
        eos_raw = getattr(tok, "eos_token_id", None)
        if isinstance(eos_raw, int):
            stop_ids.add(eos_raw)
        elif isinstance(eos_raw, (list, tuple)):
            stop_ids.update(int(x) for x in eos_raw if x is not None)
        for st_tok in ("<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(st_tok)
            if isinstance(tid, int) and tid >= 0:
                stop_ids.add(tid)
        _use_cache_kw = "cache" in inspect.signature(model.forward).parameters
        cur_ids = torch.tensor([ids], dtype=torch.long, device=device)
        pkv = None
        first_logits: Optional[torch.Tensor] = None
        prefill_hits: Dict[str, float] = {}
        gen_ids: List[int] = []
        sess = bank.fork_session() if (bank is not None and hasattr(bank, "fork_session")) else bank
        if sess is not None and hasattr(sess, "reset_telemetry"):
            sess.reset_telemetry()
        harness.bank = sess
        harness._rec_layers_all.clear()
        harness._rec_layers_last.clear()
        try:
            for step in range(int(max_new)):
                if sess is not None:
                    sess.last_hits.clear()
                kv_kw = {"cache": pkv} if _use_cache_kw else {"past_key_values": pkv}
                res = model(input_ids=cur_ids, use_cache=True, **kv_kw)
                pkv = getattr(res, "cache", None)
                if pkv is None:
                    pkv = getattr(res, "past_key_values", None)
                lg = res.logits[0, -1].detach().float().cpu()
                if step == 0:
                    first_logits = lg.clone()
                    prefill_hits = dict(sess.last_hits) if sess is not None else {}
                nxt = int(lg.argmax().item())
                if nxt in stop_ids:
                    break
                gen_ids.append(nxt)
                cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=device)
        finally:
            harness.bank = None
        assert first_logits is not None
        return tok.decode(gen_ids, skip_special_tokens=True).strip(), first_logits, prefill_hits

    abcd_ids = [first_tid(ch) for ch in ("A", "B", "C", "D")]
    target_cache: Dict[Tuple[str, str], Dict[int, torch.Tensor]] = {}

    def build_v_05b(
        tgt_word: str,
        ttype: str,
        h_ref_norms: Dict[int, float],
        neutral_h: Dict[str, Dict[int, torch.Tensor]],
        alpha_v: float,
        enc_ms_out: Optional[List[float]] = None,
        neutral_h_zh: Optional[Dict[str, Dict[int, torch.Tensor]]] = None,
    ):
        is_zh = has_cjk(tgt_word) and neutral_h_zh is not None
        tmpl = TARGET_PROMPT_BY_TYPE_ZH[ttype] if is_zh else TARGET_PROMPT_BY_TYPE[ttype]
        n_map = neutral_h_zh[ttype] if is_zh else neutral_h[ttype]
        key = (f"{ttype}_zh" if is_zh else ttype, tgt_word)
        if key not in target_cache:
            _, _, _, hl, t_enc_ms = fwd_ce(enc_raw(tmpl.format(target=tgt_word)), rec_last=inject_layers)
            target_cache[key] = {l: hl[l].to(device) for l in inject_layers}
            if enc_ms_out is not None:
                enc_ms_out.append(t_enc_ms)
        elif enc_ms_out is not None:
            enc_ms_out.append(0.0)
        u_lm = F.normalize(harness.get_lm_head_row(first_tid(tgt_word)).float().to(device), dim=-1, eps=1e-6)
        return {
            l: F.normalize(0.35 * F.normalize(target_cache[key][l] - n_map[l], dim=-1, eps=1e-6) + 0.65 * u_lm, dim=-1, eps=1e-6) * (float(alpha_v) * float(h_ref_norms[l]))
            for l in inject_layers
        }

    try:
        base_ok_s = base_ok_u = 0
        for f in INITIAL_FACTS_12:
            td, _, _ = gen_05b(enc_chat(f["q_direct"]), bank=None, max_new=10)
            ok = text_matches_any(td, f["ans_final"])
            if f["is_updated"]:
                base_ok_u += int(ok)
            else:
                base_ok_s += int(ok)

        bg_obs_rows: List[torch.Tensor] = []
        sieve_bg_vecs: List[torch.Tensor] = []
        ref_norm_acc = {l: [] for l in inject_layers}
        for bp in BG_PROMPTS_32:
            _, _, ha, hl, _ = fwd_ce(enc_raw(bp), rec_all=[obs_l], rec_last=inject_layers)
            bg_obs_rows.append(ha[obs_l])
            for l in inject_layers:
                ref_norm_acc[l].append(float(hl[l].norm().item()))
        for it in mmlu_bg_30:
            _, _, ha, _, _ = fwd_ce(enc_chat(it["prompt"]), rec_all=[obs_l])
            bg_obs_rows.append(ha[obs_l])
        warmup_recs = []
        for wt in WARMUP_FILLER_12:
            ids_w = enc_chat(wt)
            us, ue = find_user_span(tok, ids_w)
            _, ce_w, ha, _, _ = fwd_ce(ids_w, rec_all=[obs_l, sieve_l])
            bg_obs_rows.append(ha[obs_l])
            sieve_bg_vecs.append(F.normalize(ha[sieve_l][us:ue].mean(dim=0), dim=-1, eps=1e-6))
            warmup_recs.append({"us": us, "ue": ue, "ce": ce_w, "h_obs": ha[obs_l], "h_sieve": ha[sieve_l]})

        h_ref_norms = {l: float(np.mean(v)) for l, v in ref_norm_acc.items()}
        mu_bg_sieve = F.normalize(torch.stack(sieve_bg_vecs, dim=0).mean(dim=0), dim=-1, eps=1e-6).to(device)

        rel_keys = list(ONLINE_REL_BANK_6.keys())
        rt_pos, rs_pos, wrap_t = {rk: [] for rk in rel_keys}, {rk: [] for rk in rel_keys}, []
        for rk, pairs in ONLINE_REL_BANK_6.items():
            for txt, phr in pairs:
                ids_c = enc_chat(txt)
                us, ue = find_user_span(tok, ids_c)
                _, _, ha, _, _ = fwd_ce(ids_c, rec_all=[obs_l])
                u = F.normalize(ha[obs_l], dim=-1, eps=1e-6)
                p0, p1 = find_entity_span_indices(tok, ids_c, phr, search_start=us, search_end=ue)
                rt_pos[rk].append(u[p0 : p1 + 1])
                rs_pos[rk].extend([u.mean(dim=0, keepdim=True), u[us:ue].mean(dim=0, keepdim=True)])
                if us > 0:
                    wrap_t.append(u[:us])
                if ue < u.shape[0]:
                    wrap_t.append(u[ue:])
                bg_obs_rows.append(ha[obs_l])
        sn_t, sn_s = [], []
        for ntxt in ONLINE_SIBLING_NEGS_24:
            ids_n = enc_chat(ntxt)
            us, ue = find_user_span(tok, ids_n)
            _, _, ha, _, _ = fwd_ce(ids_n, rec_all=[obs_l])
            u = F.normalize(ha[obs_l], dim=-1, eps=1e-6)
            sn_t.append(u[us:ue])
            sn_s.extend([u.mean(dim=0, keepdim=True), u[us:ue].mean(dim=0, keepdim=True)])
            bg_obs_rows.append(ha[obs_l])

        bg_all_obs = torch.cat(bg_obs_rows, dim=0)
        mu_obs = F.normalize(bg_all_obs.float(), dim=-1, eps=1e-6).mean(dim=0).to(device)
        M_obs, C_bg_reg = compute_whitening_pair(bg_all_obs, lambda_mult=0.04, device=device)

        rel_head, rel_stats = train_relation_subcluster_head(
            rel_keys=rel_keys,
            rel_tok_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rt_pos.items()},
            rel_seq_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rs_pos.items()},
            sib_neg_toks=torch.cat(sn_t, dim=0), sib_neg_seqs=torch.cat(sn_s, dim=0),
            mu=mu_obs, arch="shared_bottleneck", proj_dim=16, steps=420, lr=7e-3, wd=3e-2,
            noise_std=0.025, extra_neg_toks=torch.cat(wrap_t, dim=0) if wrap_t else None,
            device=device, quantize_roundtrip=True,
        )

        ap_seqs, an_seqs = [], []
        for ptxt in GENERIC_ASSERT_POS_12:
            ids_a = enc_chat(ptxt)
            us, ue = find_user_span(tok, ids_a)
            _, _, ha, _, _ = fwd_ce(ids_a, rec_all=[obs_l])
            u = F.normalize(ha[obs_l], dim=-1, eps=1e-6)
            ap_seqs.extend([u[us:ue].mean(dim=0, keepdim=True), u.mean(dim=0, keepdim=True)])
        for ntxt in GENERIC_ASSERT_NEG_18:
            ids_a = enc_chat(ntxt)
            us, ue = find_user_span(tok, ids_a)
            _, _, ha, _, _ = fwd_ce(ids_a, rec_all=[obs_l])
            u = F.normalize(ha[obs_l], dim=-1, eps=1e-6)
            an_seqs.extend([u[us:ue].mean(dim=0, keepdim=True), u.mean(dim=0, keepdim=True)])
        assert_probe, assert_stats = train_declarative_assertion_probe(
            torch.cat(ap_seqs, dim=0), torch.cat(an_seqs, dim=0), mu=mu_obs, device=device
        )

        vp_samples = []
        for v_txt, v_ent, v_val, v_rel in GENERIC_VALUE_ROLE_TRAIN_BANK:
            ids_v = enc_chat(v_txt)
            us_v, ue_v = find_user_span(tok, ids_v)
            _, _, ha_v, _, _ = fwd_ce(ids_v, rec_all=[obs_l])
            e0_v, e1_v = find_entity_span_indices(tok, ids_v, v_ent, search_start=us_v, search_end=ue_v)
            v0_v, v1_v = find_entity_span_indices(tok, ids_v, v_val, search_start=us_v, search_end=ue_v)
            vp_samples.append((ha_v[obs_l][us_v:ue_v], (e0_v - us_v, e1_v - us_v), (v0_v - us_v, v1_v - us_v), v_rel))
        vp_extra_neg = torch.cat([r["h_obs"][r["us"] : r["ue"]] for r in warmup_recs] + sn_t[:8], dim=0)
        value_probe, value_probe_stats = train_value_role_probe(
            vp_samples, rel_keys=rel_keys, mu_obs=mu_obs, extra_neg_toks=vp_extra_neg, proj_dim=16, steps=460, device=device
        )

        neutral_h: Dict[str, Dict[int, torch.Tensor]] = {}
        for ttype, plist in NEUTRAL_TYPE_ANCHORS.items():
            acc = {l: [] for l in inject_layers}
            for np_txt in plist:
                _, _, _, hl, _ = fwd_ce(enc_raw(np_txt), rec_last=inject_layers)
                for l in inject_layers:
                    acc[l].append(hl[l].to(device))
            neutral_h[ttype] = {l: torch.stack(acc[l], dim=0).mean(dim=0) for l in inject_layers}

        neutral_h_zh: Dict[str, Dict[int, torch.Tensor]] = {}
        for ttype, plist in NEUTRAL_TYPE_ANCHORS_ZH.items():
            acc = {l: [] for l in inject_layers}
            for np_txt in plist:
                _, _, _, hl, _ = fwd_ce(enc_raw(np_txt), rec_last=inject_layers)
                for l in inject_layers:
                    acc[l].append(hl[l].to(device))
            neutral_h_zh[ttype] = {l: torch.stack(acc[l], dim=0).mean(dim=0) for l in inject_layers}

        bg_u_gpu = F.normalize(bg_all_obs.float(), dim=-1, eps=1e-6).to(device)
        temp_sieve = OnlineTemplateSieve(mu_bg_sieve, mu_obs, rel_head, assert_probe, device, tau_sxd=0.0)
        warmup_sxds = [temp_sieve.score_turn(i, r["h_obs"], r["h_sieve"], r["ce"], r["us"], r["ue"]).sxd_score for i, r in enumerate(warmup_recs)]
        temp_sieve.reset_stream()

        cal_bg_max, cal_sxd_vals, cal_same, cal_recs = 0.0, [], [], []
        for cf in CAL_ONLINE_FACTS_2:
            ids_i, ids_u = enc_chat(cf["utterance"]), enc_chat(cf["update_utterance"])
            us_i, ue_i = find_user_span(tok, ids_i)
            us_u, ue_u = find_user_span(tok, ids_u)
            _, ce_i, hai, _, _ = fwd_ce(ids_i, rec_all=[obs_l, sieve_l])
            _, ce_u, hau, _, _ = fwd_ce(ids_u, rec_all=[obs_l, sieve_l])
            cal_sxd_vals.append(temp_sieve.score_turn(0, hai[obs_l], hai[sieve_l], ce_i, us_i, ue_i).sxd_score)
            cal_sxd_vals.append(temp_sieve.score_turn(1, hau[obs_l], hau[sieve_l], ce_u, us_u, ue_u).sxd_score)
            ui = F.normalize(hai[obs_l], dim=-1, eps=1e-6).to(device)
            uu = F.normalize(hau[obs_l], dim=-1, eps=1e-6).to(device)
            e0i, e1i, _, _ = whitebox_extract_entity_and_target(tok, cf["utterance"], ids_i, ce_i, us_i, ue_i, u_obs=hai[obs_l], mu_obs=mu_obs, value_probe=value_probe, rel_name=cf["rel"])
            e0u, e1u, _, _ = whitebox_extract_entity_and_target(tok, cf["update_utterance"], ids_u, ce_u, us_u, ue_u, u_obs=hau[obs_l], mu_obs=mu_obs, value_probe=value_probe, rel_name=cf["rel"])
            eki = [F.normalize(ui[e0i : e1i + 1].mean(dim=0), dim=-1, eps=1e-6)] if e1i > e0i else []
            eku = [F.normalize(uu[e0u : e1u + 1].mean(dim=0), dim=-1, eps=1e-6)] if e1u > e0u else []
            wi = compute_protected_dendrite(M_obs, ui[e1i], gamma=5.0, extra_keys=eki)
            wu = compute_protected_dendrite(M_obs, uu[e1u], gamma=5.0, extra_keys=eku)
            cal_bg_max = max(cal_bg_max, float((bg_u_gpu @ wi).max().item()), float((bg_u_gpu @ wu).max().item()))
            ki_est = F.normalize(C_bg_reg @ wi, dim=-1, eps=1e-6)
            cal_same.append(0.5 * (float(torch.matmul(uu[e0u : e1u + 1], wi).max().item()) + float(torch.dot(ki_est, wu).item())))
            cal_recs.append((cf, ui[e1i], ui[e0i : e1i + 1], eki, uu[e1u], uu[e0u : e1u + 1], eku, wi, l0_emb(ids_i, e0i, e1i), l0_emb(ids_u, e0u, e1u)))

        k0_est = F.normalize(C_bg_reg @ cal_recs[0][7], dim=-1, eps=1e-6)
        cal_diff = 0.5 * (float(torch.matmul(cal_recs[1][2], cal_recs[0][7]).max().item()) + float(torch.dot(k0_est, cal_recs[1][7]).item()))
        th_ent = round(max(2.35, min(3.25, cal_bg_max + 0.40)), 2)
        theta_conflict = round(max(th_ent + 0.25, min(3.50, 0.5 * (min(cal_same) + max(cal_bg_max, cal_diff)))), 2)
        wu_med, wu_p75, cal_min_sxd = float(np.median(warmup_sxds)), float(np.percentile(warmup_sxds, 75)), float(min(cal_sxd_vals))
        tau_sxd = round(max(wu_med * 0.90, min(cal_min_sxd * 0.55, wu_p75 * 0.85)), 3)

        best_alpha, best_cal_sc = 0.55, (-1, -1.0)
        for cand_a in (0.55, 0.70, 0.85, 1.00):
            lm_cal = LivingMemoryCartridge(
                "CAL_LM", [obs_l], inject_layers, d_model, 1, 0, "last",
                rel_head, mu_obs, M_obs, C_bg_reg, device, mode="supersede",
                th_ent=th_ent, theta_conflict=theta_conflict,
            )
            for cf, ki, uisp, eki, ku, uusp, eku, _, emi, emu in cal_recs:
                lm_cal.write_online(0, cf["rel"], ki, uisp, build_v_05b(cf["initial_target"], cf["target_type"], h_ref_norms, neutral_h, cand_a), extra_ent_keys=eki, entity_embed_l0=emi)
                lm_cal.write_online(1, cf["rel"], ku, uusp, build_v_05b(cf["final_target"], cf["target_type"], h_ref_norms, neutral_h, cand_a), extra_ent_keys=eku, entity_embed_l0=emu)
            bk_c = CartridgeBank(device, 1)
            lm_cal.mount_onto(bk_c)
            sc, ps = 0, []
            for cf in CAL_ONLINE_FACTS_2:
                for qk in ("q_direct", "q_para"):
                    txt, lg, _ = gen_05b(enc_chat(cf[qk]), bank=bk_c, max_new=8)
                    sc += int(text_matches_any(txt, cf["ans_final"]))
                    ps.append(_target_prob_sum(tok, lg, cf["ans_final"]))
            if (sc, round(float(np.mean(ps)), 4)) > best_cal_sc:
                best_cal_sc, best_alpha = (sc, round(float(np.mean(ps)), 4)), cand_a

        # Streaming 80-turn ingestion
        stream = build_80turn_dialogue_stream()
        sieve = OnlineTemplateSieve(mu_bg_sieve, mu_obs, rel_head, assert_probe, device, tau_sxd=tau_sxd, tau_rel_comb=0.65, tau_rel_seq=0.35, tau_assert=0.50, ema_alpha=0.02)
        lm_sup = LivingMemoryCartridge("LIVING_MEM_05B_SUPERSEDE", [obs_l], inject_layers, d_model, 1, 0, "last", rel_head, mu_obs, M_obs, C_bg_reg, device, mode="supersede", th_ent=th_ent, margin_dom=0.55, th_rel=0.48, th_rel_seq=0.22, theta_conflict=theta_conflict, theta_reinforce_cos=0.82, value_probe=value_probe)
        lm_top1 = LivingMemoryCartridge("LIVING_MEM_05B_APPEND_TOP1", [obs_l], inject_layers, d_model, 1, 0, "last", rel_head, mu_obs, M_obs, C_bg_reg, device, mode="append_top1", th_ent=th_ent, margin_dom=0.55, th_rel=0.48, th_rel_seq=0.22, value_probe=value_probe)
        lm_add = LivingMemoryCartridge("LIVING_MEM_05B_APPEND_ADD", [obs_l], inject_layers, d_model, 1, 0, "last", rel_head, mu_obs, M_obs, C_bg_reg, device, mode="append_additive", th_ent=th_ent, margin_dom=0.55, th_rel=0.48, th_rel_seq=0.22, value_probe=value_probe)

        turn_logs, fwd_ms_l, det_ms_l, wr_ms_l, tgt_enc_ms_l = [], [], [], [], []
        for item in stream:
            t_idx = int(item["turn_idx"])
            ids_t = enc_chat(item["text"])
            us, ue = find_user_span(tok, ids_t)
            _, ce_t, ha, _, f_ms = fwd_ce(ids_t, rec_all=[obs_l, sieve_l])
            fwd_ms_l.append(f_ms)
            dec = sieve.score_turn(t_idx, ha[obs_l], ha[sieve_l], ce_t, us, ue)
            det_ms_l.append(dec.detect_ms)
            w_info = None
            if dec.accepted:
                e0, e1, ent_p, tgt_w = whitebox_extract_entity_and_target(tok, item["text"], ids_t, ce_t, us, ue, u_obs=ha[obs_l], mu_obs=mu_obs, value_probe=value_probe, rel_name=dec.rel_pred)
                u_o = F.normalize(ha[obs_l].to(device), dim=-1, eps=1e-6)
                u_sp = u_o[e0 : e1 + 1]
                ek = [F.normalize(u_sp.mean(dim=0), dim=-1, eps=1e-6)] if e1 > e0 else []
                v_map = build_v_05b(tgt_w, REL_TO_TARGET_TYPE[dec.rel_pred], h_ref_norms, neutral_h, best_alpha, enc_ms_out=tgt_enc_ms_l, neutral_h_zh=neutral_h_zh)
                em = l0_emb(ids_t, e0, e1)
                dm = {"turn_idx": t_idx, "true_kind": item["kind"], "true_fid": item["fid"], "pred_rel": dec.rel_pred, "whitebox_ent": ent_p, "extracted_tgt": tgt_w}
                ev = lm_sup.write_online(t_idx, dec.rel_pred, u_o[e1], u_sp, v_map, salience=dec.sxd_score, extra_ent_keys=ek, entity_embed_l0=em, debug_meta=dm)
                lm_top1.write_online(t_idx, dec.rel_pred, u_o[e1], u_sp, v_map, salience=dec.sxd_score, extra_ent_keys=ek, entity_embed_l0=em, debug_meta=dm)
                lm_add.write_online(t_idx, dec.rel_pred, u_o[e1], u_sp, v_map, salience=dec.sxd_score, extra_ent_keys=ek, entity_embed_l0=em, debug_meta=dm)
                wr_ms_l.append(ev["write_ms"])
                w_info = {"action": ev["action"], "slot_id": ev["slot_id"], "conflict_score": ev["conflict_score"], "val_cos": ev["val_cos"], "whitebox_ent": ent_p, "extracted_tgt": tgt_w, "write_ms": ev["write_ms"]}
            turn_logs.append({
                "turn_idx": t_idx, "kind": item["kind"], "fid": item["fid"], "true_rel": item["rel"], "true_target": item["target"],
                "is_memory_event": item["is_memory_event"], "accepted": dec.accepted, "surp_topk": dec.surp_topk,
                "deflection": dec.deflection, "sxd_score": dec.sxd_score, "rel_pred": dec.rel_pred, "rel_prob": dec.rel_prob,
                "rel_seq_prob": dec.rel_seq_prob, "assert_prob": dec.assert_prob, "passed_sxd": dec.passed_sxd,
                "passed_rel": dec.passed_rel, "passed_assert": dec.passed_assert, "fwd_ms": round(f_ms, 2),
                "detect_ms": dec.detect_ms, "write": w_info,
            })

        sieve_5way = _compute_sieve_5way_ablation(turn_logs, "mean_turn_forward_ms", float(np.mean(fwd_ms_l)), det_ms_l, wr_ms_l, target_encode_times_ms=tgt_enc_ms_l)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        disk_sup = lm_sup.save(save_path, extra_meta={"model": "Qwen2.5-0.5B-Instruct", "benchmark": BENCHMARK_SUMMARY}, include_value_probe=True)
        raw_pt_check = torch.load(save_path, map_location="cpu", weights_only=True)
        assert isinstance(raw_pt_check.get("meta", {}).get("value_probe_q"), dict), "Missing INT8 value_probe_q in saved .pt"
        vp_rt = ValueRoleProbe.from_quantized_state(raw_pt_check["meta"]["value_probe_q"], device=device)
        assert vp_rt.payload_bytes() == value_probe.payload_bytes()
        reloaded = DocMemoryBundle.load(save_path)
        with tempfile.TemporaryDirectory() as td:
            disk_app = lm_top1.save(Path(td) / "append_only.pt", include_value_probe=True)

        def _eval_0ctx(bk: CartridgeBank) -> Dict[str, Any]:
            st_d = st_p = up_dn = up_pn = up_do = up_po = 0
            p_new_l, p_old_l, rows = [], [], {}
            for f in INITIAL_FACTS_12:
                td, lgd, hd = gen_05b(enc_chat(f["q_direct"]), bank=bk, max_new=10)
                tp, lgp, hp = gen_05b(enc_chat(f["q_para"]), bank=bk, max_new=10)
                okd, okp = text_matches_any(td, f["ans_final"]), text_matches_any(tp, f["ans_final"])
                oldd = text_matches_any(td, f["ans_old"]) if f["is_updated"] else False
                oldp = text_matches_any(tp, f["ans_old"]) if f["is_updated"] else False
                if f["is_updated"]:
                    up_dn += int(okd); up_pn += int(okp); up_do += int(oldd); up_po += int(oldp)
                    p_new_l.extend([_target_prob_sum(tok, lgd, f["ans_final"]), _target_prob_sum(tok, lgp, f["ans_final"])])
                    p_old_l.extend([_target_prob_sum(tok, lgd, f["ans_old"]), _target_prob_sum(tok, lgp, f["ans_old"])])
                else:
                    st_d += int(okd); st_p += int(okp)
                rows[f["fid"]] = {"entity": f["entity"], "rel": f["rel"], "is_updated": f["is_updated"], "initial_target": f["initial_target"], "final_target": f["final_target"], "dir_ok": okd, "dir_old_ghost": oldd, "dir_out": td, "dir_hits": hd, "para_ok": okp, "para_old_ghost": oldp, "para_out": tp, "para_hits": hp}
            return {
                "stable_7_direct": f"{st_d}/7 ({100*st_d/7:.1f}%)", "stable_7_para": f"{st_p}/7 ({100*st_p/7:.1f}%)",
                "updated_5_new_direct": f"{up_dn}/5 ({100*up_dn/5:.1f}%)", "updated_5_new_para": f"{up_pn}/5 ({100*up_pn/5:.1f}%)",
                "updated_5_old_ghost_direct": f"{up_do}/5 ({100*up_do/5:.1f}%)", "updated_5_old_ghost_para": f"{up_po}/5 ({100*up_po/5:.1f}%)",
                "updated_old_ghost_suppression_pct": round(100.0 * (10 - up_do - up_po) / 10.0, 1),
                "updated_mean_p_new": round(float(np.mean(p_new_l)), 4), "updated_mean_p_old": round(float(np.mean(p_old_l)), 4),
                "all_12_direct": f"{st_d+up_dn}/12 ({100*(st_d+up_dn)/12:.1f}%)", "all_12_para": f"{st_p+up_pn}/12 ({100*(st_p+up_pn)/12:.1f}%)",
                "per_fact": rows,
            }

        bk_sup, bk_top1, bk_add = CartridgeBank(device, 1), CartridgeBank(device, 1), CartridgeBank(device, 1)
        mount_us = bk_sup.mount_doc_bundle(reloaded)
        lm_top1.mount_onto(bk_top1)
        lm_add.mount_onto(bk_add)
        ev_add, ev_top1, ev_sup = _eval_0ctx(bk_add), _eval_0ctx(bk_top1), _eval_0ctx(bk_sup)

        sib_z = sib_fp = mm_ok = mm_z = mm_fp = gc_z = gc_fp = 0
        sib_mk = mm_mk = gc_mk = 0.0
        for f in INITIAL_FACTS_12:
            iq = torch.tensor([enc_chat(f["q_sibling"])], dtype=torch.long)
            lr, _, _, _ = harness.forward_last_logits(iq, bank=None)
            lm, _, _, h = harness.forward_last_logits(iq, bank=bk_sup)
            k = kl_p_q(lr, lm); sib_mk = max(sib_mk, k); sib_z += int(k == 0.0); sib_fp += int(len(h) > 0)
        for it in mmlu_eval_20:
            iq = torch.tensor([enc_chat(it["prompt"])], dtype=torch.long)
            lr, _, _, _ = harness.forward_last_logits(iq, bank=None)
            lm, _, _, h = harness.forward_last_logits(iq, bank=bk_sup)
            k = kl_p_q(lr, lm); mm_mk = max(mm_mk, k); mm_z += int(k == 0.0); mm_fp += int(len(h) > 0)
            mm_ok += int(int(lm[abcd_ids].argmax().item()) == int(lr[abcd_ids].argmax().item()))
        for c in GENERAL_CONTROLS_10:
            iq = torch.tensor([enc_chat(c["q"])], dtype=torch.long)
            lr, _, _, _ = harness.forward_last_logits(iq, bank=None)
            lm, _, _, h = harness.forward_last_logits(iq, bank=bk_sup)
            k = kl_p_q(lr, lm); gc_mk = max(gc_mk, k); gc_z += int(k == 0.0); gc_fp += int(len(h) > 0)

        refs = [(f, torch.tensor([enc_chat(f["q_direct"])], dtype=torch.long), harness.forward_last_logits(torch.tensor([enc_chat(f["q_direct"])], dtype=torch.long), bank=None)[0]) for f in INITIAL_FACTS_12]
        unp_us = bk_sup.clear_all()
        unp_diff = unp_kl = 0.0
        unp_leak = 0
        for f, iq, lr in refs:
            lp, _, _, _ = harness.forward_last_logits(iq, bank=bk_sup)
            unp_diff = max(unp_diff, float((lp - lr).abs().max().item()))
            unp_kl = max(unp_kl, kl_p_q(lr, lp))
            unp_leak += int(text_matches_any(gen_05b(enc_chat(f["q_direct"]), bank=bk_sup, max_new=10)[0], f["ans_final"]))

        # Capacity lifecycle test (max_slots=6)
        lc_events, core_6, trans_6 = build_capacity_lifecycle_stream()
        lm_cap = LivingMemoryCartridge("LIVING_MEM_05B_CAP6", [obs_l], inject_layers, d_model, 1, 0, "last", rel_head, mu_obs, M_obs, C_bg_reg, device, mode="supersede", th_ent=th_ent, margin_dom=0.55, th_rel=0.48, th_rel_seq=0.22, theta_conflict=theta_conflict, theta_reinforce_cos=0.82, max_slots=6, decay_lambda=0.08)
        sieve_lc = OnlineTemplateSieve(mu_bg_sieve, mu_obs, rel_head, assert_probe, device, tau_sxd=tau_sxd, tau_rel_comb=0.60, tau_rel_seq=0.30, tau_assert=0.45)
        peak_sl = 0
        for ev in lc_events:
            ids_e = enc_chat(ev["text"])
            us, ue = find_user_span(tok, ids_e)
            _, ce_e, ha, _, _ = fwd_ce(ids_e, rec_all=[obs_l, sieve_l])
            dec = sieve_lc.score_turn(ev["turn_idx"], ha[obs_l], ha[sieve_l], ce_e, us, ue)
            if dec.accepted:
                e0, e1, ent_p, tgt_w = whitebox_extract_entity_and_target(tok, ev["text"], ids_e, ce_e, us, ue, u_obs=ha[obs_l], mu_obs=mu_obs, value_probe=value_probe, rel_name=dec.rel_pred)
                u_o = F.normalize(ha[obs_l].to(device), dim=-1, eps=1e-6)
                u_sp = u_o[e0 : e1 + 1]
                ek = [F.normalize(u_sp.mean(dim=0), dim=-1, eps=1e-6)] if e1 > e0 else []
                lm_cap.write_online(ev["turn_idx"], dec.rel_pred, u_o[e1], u_sp, build_v_05b(tgt_w, REL_TO_TARGET_TYPE[dec.rel_pred], h_ref_norms, neutral_h, best_alpha, neutral_h_zh=neutral_h_zh), salience=dec.sxd_score, extra_ent_keys=ek, entity_embed_l0=l0_emb(ids_e, e0, e1), debug_meta={"fid": ev["fid"], "is_core": ev["is_core"], "ent": ent_p, "tgt": tgt_w})
                peak_sl = max(peak_sl, len(lm_cap.slots))
        bk_cap = CartridgeBank(device, 1); lm_cap.mount_onto(bk_cap)
        core_rec = sum(int(text_matches_any(gen_05b(enc_chat(cf["q_direct"]), bank=bk_cap, max_new=10)[0], cf["ans_final"])) for cf in core_6)
        trans_rec = sum(int(text_matches_any(gen_05b(enc_chat(tf["q_direct"]), bank=bk_cap, max_new=10)[0], tf["ans"])) for tf in trans_6)

        # Free-form unseen dialogue ablation (v3.0.1: unified main-stream thresholds 0.65/0.35/0.50 & 0.48/0.22)
        ff_stream = build_freeform_dialogue_stream()
        sieve_ff = OnlineTemplateSieve(mu_bg_sieve, mu_obs, rel_head, assert_probe, device, tau_sxd=tau_sxd, tau_rel_comb=0.65, tau_rel_seq=0.35, tau_assert=0.50, ema_alpha=0.02)
        lm_ff_leg = LivingMemoryCartridge("LIVING_MEM_05B_FF_LEGACY", [obs_l], inject_layers, d_model, 1, 0, "last", rel_head, mu_obs, M_obs, C_bg_reg, device, mode="supersede", th_ent=th_ent, margin_dom=0.55, th_rel=0.48, th_rel_seq=0.22, theta_conflict=theta_conflict, theta_reinforce_cos=0.82)
        lm_ff_new = LivingMemoryCartridge("LIVING_MEM_05B_FF_WHITEBOX", [obs_l], inject_layers, d_model, 1, 0, "last", rel_head, mu_obs, M_obs, C_bg_reg, device, mode="supersede", th_ent=th_ent, margin_dom=0.55, th_rel=0.48, th_rel_seq=0.22, theta_conflict=theta_conflict, theta_reinforce_cos=0.82, value_probe=value_probe)
        ff_turn_logs = []
        ff_fill_rej = ff_sig_acc = 0
        ff_leg_ent_ok = ff_leg_val_ok = ff_new_ent_ok = ff_new_val_ok = 0
        ff_pat_stats: Dict[str, Dict[str, int]] = {}
        for item in ff_stream:
            t_idx = int(item["turn_idx"])
            ids_t = enc_chat(item["text"])
            us, ue = find_user_span(tok, ids_t)
            _, ce_t, ha, _, _ = fwd_ce(ids_t, rec_all=[obs_l, sieve_l])
            dec = sieve_ff.score_turn(t_idx, ha[obs_l], ha[sieve_l], ce_t, us, ue)
            if not item["is_memory_event"]:
                ff_fill_rej += int(not dec.accepted)
            else:
                ff_sig_acc += int(dec.accepted)
            row_log: Dict[str, Any] = {
                "turn_idx": t_idx, "kind": item["kind"], "fid": item["fid"], "pattern": item["pattern"],
                "true_ent": item["entity_core"], "true_tgt": item["target"], "accepted": dec.accepted,
                "rel_pred": dec.rel_pred, "sxd_score": dec.sxd_score, "rel_prob": dec.rel_prob, "rel_seq_prob": dec.rel_seq_prob, "assert_prob": dec.assert_prob,
            }
            if dec.accepted:
                u_o = F.normalize(ha[obs_l].to(device), dim=-1, eps=1e-6)
                e0_l, e1_l, ent_l, tgt_l = whitebox_extract_entity_and_target(tok, item["text"], ids_t, ce_t, us, ue, legacy_trailing_target=True)
                e0_n, e1_n, ent_n, tgt_n = whitebox_extract_entity_and_target(tok, item["text"], ids_t, ce_t, us, ue, u_obs=ha[obs_l], mu_obs=mu_obs, value_probe=value_probe, rel_name=dec.rel_pred)
                tt = REL_TO_TARGET_TYPE[dec.rel_pred]
                for lm_obj, e0x, e1x, entx, tgtx in ((lm_ff_leg, e0_l, e1_l, ent_l, tgt_l), (lm_ff_new, e0_n, e1_n, ent_n, tgt_n)):
                    u_sp = u_o[e0x : e1x + 1]
                    ek = [F.normalize(u_sp.mean(dim=0), dim=-1, eps=1e-6)] if e1x > e0x else []
                    v_map = build_v_05b(tgtx, tt, h_ref_norms, neutral_h, best_alpha, neutral_h_zh=neutral_h_zh)
                    lm_obj.write_online(t_idx, dec.rel_pred, u_o[e1x], u_sp, v_map, salience=dec.sxd_score, extra_ent_keys=ek, entity_embed_l0=l0_emb(ids_t, e0x, e1x), debug_meta={"fid": item["fid"], "ent": entx, "tgt": tgtx})
                if item["is_memory_event"]:
                    ec_low = str(item["entity_core"]).lower()
                    tg_low = str(item["target"]).lower()
                    l_e_ok = (ec_low in ent_l.lower()) or (ent_l.lower() in ec_low)
                    l_v_ok = (tgt_l.lower() == tg_low)
                    n_e_ok = (ec_low in ent_n.lower()) or (ent_n.lower() in ec_low)
                    n_v_ok = (tgt_n.lower() == tg_low)
                    ff_leg_ent_ok += int(l_e_ok); ff_leg_val_ok += int(l_v_ok)
                    ff_new_ent_ok += int(n_e_ok); ff_new_val_ok += int(n_v_ok)
                    ps = ff_pat_stats.setdefault(item["pattern"], {"total": 0, "legacy_val_ok": 0, "whitebox_val_ok": 0, "legacy_ent_ok": 0, "whitebox_ent_ok": 0})
                    ps["total"] += 1
                    ps["legacy_val_ok"] += int(l_v_ok); ps["whitebox_val_ok"] += int(n_v_ok)
                    ps["legacy_ent_ok"] += int(l_e_ok); ps["whitebox_ent_ok"] += int(n_e_ok)
                    row_log.update({"legacy_ent": ent_l, "legacy_tgt": tgt_l, "legacy_val_ok": l_v_ok, "whitebox_ent": ent_n, "whitebox_tgt": tgt_n, "whitebox_val_ok": n_v_ok})
            ff_turn_logs.append(row_log)

        def _eval_ff_05b(lm_obj: LivingMemoryCartridge) -> Dict[str, Any]:
            bk = CartridgeBank(device, 1); lm_obj.mount_onto(bk)
            tot_ok = st_ok = up_ok = up_ghost = 0
            per_f = {}
            for f in FREEFORM_FACTS_8:
                txt, _, hits = gen_05b(enc_chat(f["q_direct"]), bank=bk, max_new=10)
                ok = text_matches_any(txt, f["ans_final"])
                gh = text_matches_any(txt, f["ans_old"]) if f["is_updated"] else False
                tot_ok += int(ok)
                if f["is_updated"]:
                    up_ok += int(ok); up_ghost += int(gh)
                else:
                    st_ok += int(ok)
                per_f[f["fid"]] = {"pattern": f["pattern"], "final": f["final_target"], "old": f["initial_target"], "ok": ok, "old_ghost": gh, "out": txt, "hits": hits}
            n_up = sum(1 for f in FREEFORM_FACTS_8 if f["is_updated"])
            n_st = len(FREEFORM_FACTS_8) - n_up
            return {
                "active_slots": len(lm_obj.slots),
                "all_8_zero_ctx": f"{tot_ok}/{len(FREEFORM_FACTS_8)} ({100.0 * tot_ok / len(FREEFORM_FACTS_8):.1f}%)",
                "stable_4_zero_ctx": f"{st_ok}/{n_st} ({100.0 * st_ok / max(1, n_st):.1f}%)",
                "updated_4_new_zero_ctx": f"{up_ok}/{n_up} ({100.0 * up_ok / max(1, n_up):.1f}%)",
                "updated_4_old_ghost": f"{up_ghost}/{n_up} ({100.0 * up_ghost / max(1, n_up):.1f}%)",
                "per_fact": per_f,
            }

        ff_n_sig = sum(1 for x in ff_stream if x["is_memory_event"])
        ff_n_fill = len(ff_stream) - ff_n_sig
        ff_eval_leg = _eval_ff_05b(lm_ff_leg)
        ff_eval_new = _eval_ff_05b(lm_ff_new)
        ff_ablation_05b = {
            "n_turns": len(ff_stream),
            "sieve_filler_rejected": f"{ff_fill_rej}/{ff_n_fill} ({100.0 * ff_fill_rej / max(1, ff_n_fill):.1f}%)",
            "sieve_signal_recalled": f"{ff_sig_acc}/{ff_n_sig} ({100.0 * ff_sig_acc / max(1, ff_n_sig):.1f}%)",
            "extraction_accuracy": {
                "legacy_words_minus_1_entity": f"{ff_leg_ent_ok}/{ff_n_sig} ({100.0 * ff_leg_ent_ok / max(1, ff_n_sig):.1f}%)",
                "legacy_words_minus_1_value": f"{ff_leg_val_ok}/{ff_n_sig} ({100.0 * ff_leg_val_ok / max(1, ff_n_sig):.1f}%)",
                "whitebox_freeform_entity": f"{ff_new_ent_ok}/{ff_n_sig} ({100.0 * ff_new_ent_ok / max(1, ff_n_sig):.1f}%)",
                "whitebox_freeform_value": f"{ff_new_val_ok}/{ff_n_sig} ({100.0 * ff_new_val_ok / max(1, ff_n_sig):.1f}%)",
                "by_pattern": ff_pat_stats,
            },
            "zero_context_blind_eval": {
                "legacy_words_minus_1": ff_eval_leg,
                "whitebox_freeform_probe": ff_eval_new,
            },
            "turn_logs": ff_turn_logs,
        }

        # Native 80-turn KV comparison
        full_msgs = []
        for it in stream:
            full_msgs.append({"role": "user", "content": it["text"]})
            full_msgs.append({"role": "assistant", "content": "Got it, I have noted that update clearly." if it["is_memory_event"] else "Sure! Happy to help with that whenever you need."})
        probe_q = INITIAL_FACTS_12[7]["q_direct"]
        ids_full, ids_zero = enc_msgs(full_msgs + [{"role": "user", "content": probe_q}]), enc_chat(probe_q)
        bk_cmp = CartridgeBank(device, 1); bk_cmp.mount_doc_bundle(reloaded)
        _ = harness.forward_last_logits(torch.tensor([ids_full], dtype=torch.long), bank=None)
        _ = harness.forward_last_logits(torch.tensor([ids_zero], dtype=torch.long), bank=bk_cmp)
        f_tt, z_tt = [], []
        for _ in range(5):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter(); _ = harness.forward_last_logits(torch.tensor([ids_full], dtype=torch.long), bank=None)
            if device.type == "cuda":
                torch.cuda.synchronize()
            f_tt.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter(); _ = harness.forward_last_logits(torch.tensor([ids_zero], dtype=torch.long), bank=bk_cmp)
            if device.type == "cuda":
                torch.cuda.synchronize()
            z_tt.append((time.perf_counter() - t0) * 1000.0)

        cfg = model.config
        kv_bytes = int(cfg.num_hidden_layers) * 2 * int(getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)) * int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)) * 2 * len(ids_full)
        raw_chat_b = len("\n".join(m["content"] for m in full_msgs).encode("utf-8"))

        n_ins = sum(1 for e in lm_sup.write_events if e["action"] == "INSERT")
        n_sup = sum(1 for e in lm_sup.write_events if e["action"] == "SUPERSEDE")
        n_rei = sum(1 for e in lm_sup.write_events if e["action"] == "REINFORCE")
        report = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": "Qwen/Qwen2.5-0.5B-Instruct (24L, hc=1, d=896)",
            "elapsed_sec": round(time.perf_counter() - t_all0, 2),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024.0**3), 3) if device.type == "cuda" else 0.0,
            "benchmark_summary": BENCHMARK_SUMMARY,
            "calibration": {
                "alpha_inject": best_alpha, "th_ent": th_ent, "theta_conflict": theta_conflict, "tau_sxd": tau_sxd,
                "sieve_thresholds": {"tau_rel_comb": 0.65, "tau_rel_seq": 0.35, "tau_assert": 0.50, "lc_tau_rel_comb": 0.60, "lc_tau_rel_seq": 0.30, "lc_tau_assert": 0.45, "ff_tau_rel_comb": 0.65, "ff_tau_rel_seq": 0.35, "ff_tau_assert": 0.50, "ff_th_rel": 0.48, "ff_th_rel_seq": 0.22},
                "g_rel_stats": rel_stats, "g_assert_stats": assert_stats, "value_probe_stats": value_probe_stats,
                "value_probe_weights_only_roundtrip": True,
            },
            "milestone_3_0_online_sieve": sieve_5way,
            "milestone_3_1_slot_management": {
                "supersede_active_slots": len(lm_sup.slots), "append_only_active_slots": len(lm_top1.slots),
                "actions_count": {"INSERT": n_ins, "SUPERSEDE": n_sup, "REINFORCE": n_rei},
                "supersede_disk_kb": round(disk_sup / 1024.0, 2), "supersede_payload_kb": lm_sup.payload_kb(),
                "supersede_slots_only_kb": lm_sup.slots_only_kb(), "append_only_disk_kb": round(disk_app / 1024.0, 2),
                "per_slot_avg_kb": round(lm_sup.slots_only_kb() / max(1, len(lm_sup.slots)), 2),
                "write_events": lm_sup.write_events,
                "capacity_lifecycle_test": {
                    "hard_slot_cap": 6, "peak_slots_ever_held": peak_sl, "final_active_slots": len(lm_cap.slots),
                    "final_slots_kb": lm_cap.slots_only_kb(), "final_total_payload_kb": lm_cap.payload_kb(),
                    "surviving_fids": sorted(str(r.card.meta.get("fid")) for r in lm_cap.slots.values()),
                    "evicted_fids": [str(e["meta"].get("fid")) for e in lm_cap.evicted_log],
                    "core_6_zero_ctx_recall": f"{core_rec}/6 ({100*core_rec/6:.1f}%)",
                    "transient_6_evicted_from_recall": f"{6-trans_rec}/6 ({100*(6-trans_rec)/6:.1f}%)",
                    "n_reinforce_events": sum(1 for e in lm_cap.write_events if e["action"] == "REINFORCE"),
                    "n_evictions": len(lm_cap.evicted_log),
                },
            },
            "milestone_3_2_zero_context_blind_eval": {
                "base_zero_context": {"stable_7_direct": f"{base_ok_s}/7", "updated_5_direct": f"{base_ok_u}/5"},
                "append_only_additive": ev_add, "append_only_top1": ev_top1, "slot_supersede_living_memory": ev_sup,
            },
            "safety_and_privacy_unplug": {
                "mount_us": round(mount_us, 2),
                "siblings_12_exact_zero_kl": f"{sib_z}/12", "siblings_12_false_triggers": f"{sib_fp}/12", "siblings_12_max_kl": round(sib_mk, 8),
                "mmlu20_option_match": f"{mm_ok}/20", "mmlu20_exact_zero_kl": f"{mm_z}/20", "mmlu20_false_triggers": f"{mm_fp}/20", "mmlu20_max_kl": round(mm_mk, 8),
                "general_controls_10_exact_zero_kl": f"{gc_z}/10", "general_controls_10_false_triggers": f"{gc_fp}/10", "general_controls_10_max_kl": round(gc_mk, 8),
                "privacy_unplug_us": round(unp_us, 2), "privacy_unplug_max_logit_diff": round(unp_diff, 8),
                "privacy_unplug_max_kl": round(unp_kl, 8), "privacy_unplug_private_facts_leaked": f"{unp_leak}/12",
            },
            "kv_cache_vs_living_cartridge": {
                "full_80turn_context_tokens": len(ids_full), "zero_ctx_query_tokens": len(ids_zero),
                "raw_chat_transcript_kb": round(raw_chat_b / 1024.0, 2), "native_bf16_kv_cache_kb": round(kv_bytes / 1024.0, 2),
                "living_cartridge_disk_kb": round(disk_sup / 1024.0, 2), "living_cartridge_slots_only_kb": lm_sup.slots_only_kb(),
                "compression_vs_bf16_kv_x": round(kv_bytes / float(disk_sup), 1),
                "native_80turn_ttft_ms": round(float(np.median(f_tt)), 2), "living_cartridge_0ctx_ttft_ms": round(float(np.median(z_tt)), 2),
                "ttft_speedup_x": round(float(np.median(f_tt)) / max(1e-4, float(np.median(z_tt))), 2),
            },
            "freeform_ablation_v301": ff_ablation_05b,
            "turn_telemetry": turn_logs,
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with out_json.open("w", encoding="utf-8", newline="\n") as fj:
            fj.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"[Exp 18 0.5B] Done in {report['elapsed_sec']}s | PeakVRAM={report['peak_vram_gib']}G -> {out_json}", flush=True)
        return report
    finally:
        harness.close()
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================================
# 3. TRACK B: QWEN4-35B-A3B-FP8 FLAGSHIP SUITE (8 GB VRAM STREAMING)
# ============================================================================

def run_qwen4_35b_suite(model_dir: Path, out_json: Path, save_path: Path) -> Dict[str, Any]:
    from qwen4_35b_adapter import (
        D_HIDDEN_Q4, HC_MULT_Q4, Qwen4CartridgeTraj, Qwen4Streaming35B,
        encode_chat, encode_chat_messages, encode_raw, first_tid_set, kl_p_q, rss_gib, vram_peak_gib,
    )

    t_all0 = time.perf_counter()
    obs_l, sieve_l = 20, 34
    corr_layers, corr_src_s, corr_dst_s = [24, 26, 28], 3, 2
    late_layers = [30, 32, 34, 36, 38]

    mmlu_eval_20, mmlu_bg_30 = load_mmlu_splits()
    eng = Qwen4Streaming35B(model_dir=model_dir, chunk_size=24)
    tok, gpu = eng.tok, eng.gpu
    abcd_ids = [first_tid_set(tok, [ch])[0] for ch in ("A", "B", "C", "D")]

    def l0_emb_q4(ids: Sequence[int], e0: int, e1: int) -> torch.Tensor:
        span_ids = torch.tensor([int(ids[i]) for i in range(e0, e1 + 1)], dtype=torch.long)
        return eng.embed_w_cpu[span_ids].float().mean(dim=0)

    def build_v_35b(
        mode_name: str,
        param_val: float,
        tgt_word: str,
        ttype: str,
        tgt_h_map: Dict[int, torch.Tensor],
        neutral_s3,
        neutral_late,
        late_norms,
        neutral_s3_zh=None,
        neutral_late_zh=None,
    ):
        is_zh = has_cjk(tgt_word) and (neutral_late_zh is not None)
        ns3 = neutral_s3_zh if is_zh else neutral_s3
        nlt = neutral_late_zh if is_zh else neutral_late
        if mode_name == "corridor_s3_s2":
            return {l: (tgt_h_map[l][corr_src_s].float().to(gpu) - ns3[ttype][l]) * float(param_val) for l in corr_layers}
        if has_cjk(tgt_word):
            t_ids = first_tid_set(tok, [tgt_word])
        else:
            raw_ids = tok.encode(tgt_word.strip(), add_special_tokens=False)
            spc_ids = tok.encode(" " + tgt_word.strip(), add_special_tokens=False)
            if raw_ids and len(raw_ids) > 1 and len(spc_ids) == 1 and len(tok.decode([int(raw_ids[0])], skip_special_tokens=True).strip()) <= 1:
                t_ids = [int(spc_ids[0])]
            else:
                t_ids = first_tid_set(tok, [tgt_word, " " + tgt_word])
        u_lm = F.normalize(eng.get_lm_head_row(t_ids[0] if t_ids else 0), dim=-1, eps=1e-6).to(gpu)
        return {
            l: F.normalize(0.25 * F.normalize(tgt_h_map[l].float().to(gpu) - nlt[ttype][l], dim=-1, eps=1e-6) + 0.75 * u_lm.unsqueeze(0), dim=-1, eps=1e-6) * (float(param_val) * late_norms[l])
            for l in late_layers
        }

    try:
        p0_base = [Qwen4CartridgeTraj(f"b|{f['fid']}|d", encode_chat(tok, f["q_direct"])) for f in INITIAL_FACTS_12]
        p0_base += [Qwen4CartridgeTraj(f"b|{f['fid']}|p", encode_chat(tok, f["q_para"])) for f in INITIAL_FACTS_12]
        eng.chunk_size = 24
        base_res = {r["name"]: r for r in eng.generate_lockstep(p0_base, max_new_tokens=10, rep_penalty=1.03, tag="E18-BASE", verbose=False)}
        b_sd = sum(int(text_matches_any(base_res[f"b|{f['fid']}|d"]["text"], f["ans_final"])) for f in INITIAL_FACTS_12 if not f["is_updated"])
        b_sp = sum(int(text_matches_any(base_res[f"b|{f['fid']}|p"]["text"], f["ans_final"])) for f in INITIAL_FACTS_12 if not f["is_updated"])
        b_ud = sum(int(text_matches_any(base_res[f"b|{f['fid']}|d"]["text"], f["ans_final"])) for f in INITIAL_FACTS_12 if f["is_updated"])
        b_up = sum(int(text_matches_any(base_res[f"b|{f['fid']}|p"]["text"], f["ans_final"])) for f in INITIAL_FACTS_12 if f["is_updated"])
        del p0_base, base_res

        rec_u_obs, rec_u_sieve, rec_h_val = {obs_l}, {obs_l, sieve_l}, set(corr_layers) | set(late_layers)
        p0_feat: List[Qwen4CartridgeTraj] = []
        for i, bp in enumerate(BG_PROMPTS_32):
            p0_feat.append(Qwen4CartridgeTraj(f"bg_r|{i}", encode_raw(tok, bp), record_u_all_layers=rec_u_obs, record_h_last_layers=set(late_layers)))
        for i, it in enumerate(mmlu_bg_30):
            p0_feat.append(Qwen4CartridgeTraj(f"bg_m|{i}", encode_chat(tok, it["prompt"]), record_u_all_layers=rec_u_obs))
        for i, wt in enumerate(WARMUP_FILLER_12):
            p0_feat.append(Qwen4CartridgeTraj(f"wu|{i}", encode_chat(tok, wt), record_u_all_layers=rec_u_sieve, record_token_ce=True))
        rel_keys = list(ONLINE_REL_BANK_6.keys())
        rel_meta = []
        for rk, pairs in ONLINE_REL_BANK_6.items():
            for pi, (txt, phr) in enumerate(pairs):
                ids_c = encode_chat(tok, txt); nm = f"rel|{rk}|{pi}"
                p0_feat.append(Qwen4CartridgeTraj(nm, ids_c, record_u_all_layers=rec_u_obs))
                rel_meta.append((nm, rk, phr, ids_c))
        for ni, ntxt in enumerate(ONLINE_SIBLING_NEGS_24):
            p0_feat.append(Qwen4CartridgeTraj(f"sneg|{ni}", encode_chat(tok, ntxt), record_u_all_layers=rec_u_obs))
        for ai, ptxt in enumerate(GENERIC_ASSERT_POS_12):
            p0_feat.append(Qwen4CartridgeTraj(f"apos|{ai}", encode_chat(tok, ptxt), record_u_all_layers=rec_u_obs))
        for ai, ntxt in enumerate(GENERIC_ASSERT_NEG_18):
            p0_feat.append(Qwen4CartridgeTraj(f"aneg|{ai}", encode_chat(tok, ntxt), record_u_all_layers=rec_u_obs))
        for np_txt in sorted({p for ps in NEUTRAL_TYPE_ANCHORS.values() for p in ps}):
            p0_feat.append(Qwen4CartridgeTraj(f"nanc|{np_txt}", encode_raw(tok, np_txt), record_h_last_layers=rec_h_val))
        for np_txt in sorted({p for ps in NEUTRAL_TYPE_ANCHORS_ZH.values() for p in ps}):
            p0_feat.append(Qwen4CartridgeTraj(f"nanc_zh|{np_txt}", encode_raw(tok, np_txt), record_h_last_layers=rec_h_val))
        for vi, (v_txt, _ve, _vv, _vr) in enumerate(GENERIC_VALUE_ROLE_TRAIN_BANK):
            p0_feat.append(Qwen4CartridgeTraj(f"vpt|{vi}", encode_chat(tok, v_txt), record_u_all_layers=rec_u_obs))
        for cf in CAL_ONLINE_FACTS_2:
            p0_feat.append(Qwen4CartridgeTraj(f"cal_i|{cf['fid']}", encode_chat(tok, cf["utterance"]), record_u_all_layers=rec_u_sieve, record_token_ce=True))
            p0_feat.append(Qwen4CartridgeTraj(f"cal_u|{cf['fid']}", encode_chat(tok, cf["update_utterance"]), record_u_all_layers=rec_u_sieve, record_token_ce=True))
            for tk in (cf["initial_target"], cf["final_target"]):
                p0_feat.append(Qwen4CartridgeTraj(f"cal_t|{cf['target_type']}|{tk}", encode_raw(tok, TARGET_PROMPT_BY_TYPE[cf["target_type"]].format(target=tk)), record_h_last_layers=rec_h_val))

        eng.chunk_size = 36
        eng.run_batch(p0_feat, tag="E18-P0-FEATS", verbose=True)
        p0m = {t.name: t for t in p0_feat}

        bg_obs_rows = [p0m[f"bg_r|{i}"].u_all_map[obs_l].float() for i in range(len(BG_PROMPTS_32))]
        bg_obs_rows += [p0m[f"bg_m|{i}"].u_all_map[obs_l].float() for i in range(len(mmlu_bg_30))]
        sieve_bg_vecs, warmup_recs = [], []
        for i in range(len(WARMUP_FILLER_12)):
            tr = p0m[f"wu|{i}"]; us, ue = find_user_span(tok, tr.ids)
            bg_obs_rows.append(tr.u_all_map[obs_l].float())
            sieve_bg_vecs.append(F.normalize(tr.u_all_map[sieve_l][us:ue].float().mean(dim=0), dim=-1, eps=1e-6))
            warmup_recs.append({"us": us, "ue": ue, "ce": tr.token_ce.numpy(), "u_obs": tr.u_all_map[obs_l].float(), "u_sieve": tr.u_all_map[sieve_l].float()})
        mu_bg_sieve = F.normalize(torch.stack(sieve_bg_vecs, dim=0).mean(dim=0), dim=-1, eps=1e-6).to(gpu)
        late_norms = {l: torch.stack([p0m[f"bg_r|{i}"].h_last_map[l].float().norm(dim=-1, keepdim=True) for i in range(len(BG_PROMPTS_32))], dim=0).mean(dim=0).to(gpu) for l in late_layers}

        rt_pos, rs_pos, wrap_t = {rk: [] for rk in rel_keys}, {rk: [] for rk in rel_keys}, []
        for nm, rk, phr, ids_c in rel_meta:
            u = F.normalize(p0m[nm].u_all_map[obs_l].float(), dim=-1, eps=1e-6)
            us, ue = find_user_span(tok, ids_c); p0, p1 = find_entity_span_indices(tok, ids_c, phr, search_start=us, search_end=ue)
            rt_pos[rk].append(u[p0 : p1 + 1]); rs_pos[rk].extend([u.mean(dim=0, keepdim=True), u[us:ue].mean(dim=0, keepdim=True)])
            if us > 0:
                wrap_t.append(u[:us])
            if ue < u.shape[0]:
                wrap_t.append(u[ue:])
            bg_obs_rows.append(p0m[nm].u_all_map[obs_l].float())
        sn_t, sn_s = [], []
        for ni in range(len(ONLINE_SIBLING_NEGS_24)):
            tr = p0m[f"sneg|{ni}"]; us, ue = find_user_span(tok, tr.ids)
            u = F.normalize(tr.u_all_map[obs_l].float(), dim=-1, eps=1e-6)
            sn_t.append(u[us:ue]); sn_s.extend([u.mean(dim=0, keepdim=True), u[us:ue].mean(dim=0, keepdim=True)])
            bg_obs_rows.append(tr.u_all_map[obs_l].float())

        bg_all_obs = torch.cat(bg_obs_rows, dim=0)
        mu_obs = F.normalize(bg_all_obs.float(), dim=-1, eps=1e-6).mean(dim=0).to(gpu)
        M_obs, C_bg_reg = compute_whitening_pair(bg_all_obs, lambda_mult=0.04, device=gpu)

        rel_head, rel_stats = train_relation_subcluster_head(
            rel_keys=rel_keys, rel_tok_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rt_pos.items()},
            rel_seq_pos_by_rk={rk: torch.cat(v, dim=0) for rk, v in rs_pos.items()},
            sib_neg_toks=torch.cat(sn_t, dim=0), sib_neg_seqs=torch.cat(sn_s, dim=0),
            mu=mu_obs, arch="shared_bottleneck", proj_dim=16, steps=460, lr=7e-3, wd=3e-2,
            noise_std=0.025, extra_neg_toks=torch.cat(wrap_t, dim=0) if wrap_t else None,
            device=gpu, quantize_roundtrip=True,
        )
        ap_seqs, an_seqs = [], []
        for ai in range(len(GENERIC_ASSERT_POS_12)):
            tr = p0m[f"apos|{ai}"]; us, ue = find_user_span(tok, tr.ids)
            u = F.normalize(tr.u_all_map[obs_l].float(), dim=-1, eps=1e-6)
            ap_seqs.extend([u[us:ue].mean(dim=0, keepdim=True), u.mean(dim=0, keepdim=True)])
        for ai in range(len(GENERIC_ASSERT_NEG_18)):
            tr = p0m[f"aneg|{ai}"]; us, ue = find_user_span(tok, tr.ids)
            u = F.normalize(tr.u_all_map[obs_l].float(), dim=-1, eps=1e-6)
            an_seqs.extend([u[us:ue].mean(dim=0, keepdim=True), u.mean(dim=0, keepdim=True)])
        assert_probe, assert_stats = train_declarative_assertion_probe(torch.cat(ap_seqs, dim=0), torch.cat(an_seqs, dim=0), mu=mu_obs, device=gpu)

        vp_samples = []
        for vi, (_v_txt, v_ent, v_val, v_rel) in enumerate(GENERIC_VALUE_ROLE_TRAIN_BANK):
            tr_v = p0m[f"vpt|{vi}"]
            us_v, ue_v = find_user_span(tok, tr_v.ids)
            e0_v, e1_v = find_entity_span_indices(tok, tr_v.ids, v_ent, search_start=us_v, search_end=ue_v)
            v0_v, v1_v = find_entity_span_indices(tok, tr_v.ids, v_val, search_start=us_v, search_end=ue_v)
            vp_samples.append((tr_v.u_all_map[obs_l][us_v:ue_v].float(), (e0_v - us_v, e1_v - us_v), (v0_v - us_v, v1_v - us_v), v_rel))
        vp_extra_neg = torch.cat([r["u_obs"][r["us"] : r["ue"]] for r in warmup_recs] + sn_t[:8], dim=0)
        value_probe, value_probe_stats = train_value_role_probe(
            vp_samples, rel_keys=rel_keys, mu_obs=mu_obs, extra_neg_toks=vp_extra_neg, proj_dim=16, steps=460, device=gpu
        )

        neutral_s3 = {tt: {l: torch.stack([p0m[f"nanc|{p}"].h_last_map[l][corr_src_s].float() for p in ps], dim=0).mean(dim=0).to(gpu) for l in corr_layers} for tt, ps in NEUTRAL_TYPE_ANCHORS.items()}
        neutral_late = {tt: {l: torch.stack([p0m[f"nanc|{p}"].h_last_map[l].float() for p in ps], dim=0).mean(dim=0).to(gpu) for l in late_layers} for tt, ps in NEUTRAL_TYPE_ANCHORS.items()}
        neutral_s3_zh = {tt: {l: torch.stack([p0m[f"nanc_zh|{p}"].h_last_map[l][corr_src_s].float() for p in ps], dim=0).mean(dim=0).to(gpu) for l in corr_layers} for tt, ps in NEUTRAL_TYPE_ANCHORS_ZH.items()}
        neutral_late_zh = {tt: {l: torch.stack([p0m[f"nanc_zh|{p}"].h_last_map[l].float() for p in ps], dim=0).mean(dim=0).to(gpu) for l in late_layers} for tt, ps in NEUTRAL_TYPE_ANCHORS_ZH.items()}

        bg_u_gpu = F.normalize(bg_all_obs.float(), dim=-1, eps=1e-6).to(gpu)
        ts = OnlineTemplateSieve(mu_bg_sieve, mu_obs, rel_head, assert_probe, gpu, tau_sxd=0.0)
        wu_sxds = [ts.score_turn(i, r["u_obs"], r["u_sieve"], r["ce"], r["us"], r["ue"]).sxd_score for i, r in enumerate(warmup_recs)]
        ts.reset_stream()

        cal_bg_max, cal_sxds, cal_same, cal_recs = 0.0, [], [], []
        for cf in CAL_ONLINE_FACTS_2:
            tri, tru = p0m[f"cal_i|{cf['fid']}"], p0m[f"cal_u|{cf['fid']}"]
            usi, uei = find_user_span(tok, tri.ids); usu, ueu = find_user_span(tok, tru.ids)
            cei, ceu = tri.token_ce.numpy(), tru.token_ce.numpy()
            cal_sxds.append(ts.score_turn(0, tri.u_all_map[obs_l], tri.u_all_map[sieve_l], cei, usi, uei).sxd_score)
            cal_sxds.append(ts.score_turn(1, tru.u_all_map[obs_l], tru.u_all_map[sieve_l], ceu, usu, ueu).sxd_score)
            ui = F.normalize(tri.u_all_map[obs_l].float(), dim=-1, eps=1e-6).to(gpu)
            uu = F.normalize(tru.u_all_map[obs_l].float(), dim=-1, eps=1e-6).to(gpu)
            e0i, e1i, _, _ = whitebox_extract_entity_and_target(tok, cf["utterance"], tri.ids, cei, usi, uei, u_obs=tri.u_all_map[obs_l], mu_obs=mu_obs, value_probe=value_probe, rel_name=cf["rel"])
            e0u, e1u, _, _ = whitebox_extract_entity_and_target(tok, cf["update_utterance"], tru.ids, ceu, usu, ueu, u_obs=tru.u_all_map[obs_l], mu_obs=mu_obs, value_probe=value_probe, rel_name=cf["rel"])
            eki = [F.normalize(ui[e0i : e1i + 1].mean(dim=0), dim=-1, eps=1e-6)] if e1i > e0i else []
            eku = [F.normalize(uu[e0u : e1u + 1].mean(dim=0), dim=-1, eps=1e-6)] if e1u > e0u else []
            wi = compute_protected_dendrite(M_obs, ui[e1i], gamma=5.0, extra_keys=eki)
            wu = compute_protected_dendrite(M_obs, uu[e1u], gamma=5.0, extra_keys=eku)
            cal_bg_max = max(cal_bg_max, float((bg_u_gpu @ wi).max().item()), float((bg_u_gpu @ wu).max().item()))
            ki_est = F.normalize(C_bg_reg @ wi, dim=-1, eps=1e-6)
            cal_same.append(0.5 * (float(torch.matmul(uu[e0u : e1u + 1], wi).max().item()) + float(torch.dot(ki_est, wu).item())))
            cal_recs.append((cf, ui[e1i], ui[e0i : e1i + 1], eki, uu[e1u], uu[e0u : e1u + 1], eku, l0_emb_q4(tri.ids, e0i, e1i), l0_emb_q4(tru.ids, e0u, e1u), p0m[f"cal_t|{cf['target_type']}|{cf['initial_target']}"].h_last_map, p0m[f"cal_t|{cf['target_type']}|{cf['final_target']}"].h_last_map))

        th_ent = round(max(2.35, min(3.15, cal_bg_max + 0.50)), 2)
        theta_conflict = round(max(3.48, min(3.85, 0.85 * min(cal_same))), 2)
        tau_sxd = round(max(float(np.median(wu_sxds)) * 0.85, min(float(min(cal_sxds)) * 0.50, float(np.percentile(wu_sxds, 75)) * 0.85)), 3)

        cal_specs = [
            ("corridor_s3_s2", 4.0, corr_layers, corr_dst_s, "post_entity", False, (1.0, 1.0, 1.0, 1.0, 1.0, 0.6, 0.0)),
            ("late_cp_rank1", 0.48, late_layers, 0, "last", True, ()),
            ("late_cp_rank1", 0.54, late_layers, 0, "last", True, ()),
            ("late_cp_rank1", 0.60, late_layers, 0, "last", True, ()),
        ]
        cal_trajs, cal_keep = [], []
        for si, (mn, pv, il, ast, isp, usw, dec) in enumerate(cal_specs):
            lm_c = LivingMemoryCartridge(f"CAL_{si}", [obs_l], il, D_HIDDEN_Q4, HC_MULT_Q4, ast, isp, rel_head, mu_obs, M_obs, C_bg_reg, gpu, mode="supersede", th_ent=th_ent, margin_dom=0.50, th_rel=0.48, th_rel_seq=0.22, theta_conflict=theta_conflict, theta_emb_cos=0.75, decode_decay=dec, use_stream_weights=usw)
            for cf, ki, uisp, eki, ku, uusp, eku, emi, emu, hi, hf in cal_recs:
                lm_c.write_online(0, cf["rel"], ki, uisp, build_v_35b(mn, pv, cf["initial_target"], cf["target_type"], hi, neutral_s3, neutral_late, late_norms), extra_ent_keys=eki, entity_embed_l0=emi)
                lm_c.write_online(1, cf["rel"], ku, uusp, build_v_35b(mn, pv, cf["final_target"], cf["target_type"], hf, neutral_s3, neutral_late, late_norms), extra_ent_keys=eku, entity_embed_l0=emu)
            bk_c = CartridgeBank(gpu, HC_MULT_Q4); lm_c.mount_onto(bk_c); cal_keep.append((si, lm_c, bk_c))
            for cf in CAL_ONLINE_FACTS_2:
                cal_trajs.append(Qwen4CartridgeTraj(f"c{si}|{cf['fid']}|d", encode_chat(tok, cf["q_direct"]), bank=bk_c.fork_session()))
                cal_trajs.append(Qwen4CartridgeTraj(f"c{si}|{cf['fid']}|p", encode_chat(tok, cf["q_para"]), bank=bk_c.fork_session()))
        eng.chunk_size = 16
        cal_res = {r["name"]: r for r in eng.generate_lockstep(cal_trajs, max_new_tokens=10, rep_penalty=1.03, tag="E18-CAL", verbose=False)}
        cal_audit, best_si, best_k = [], 0, (-1, -1.0)
        for si, (mn, pv, *_rest) in enumerate(cal_specs):
            sc, ps, outs = 0, [], {}
            for cf in CAL_ONLINE_FACTS_2:
                for qk in ("d", "p"):
                    rr = cal_res[f"c{si}|{cf['fid']}|{qk}"]
                    sc += int(text_matches_any(rr["text"], cf["ans_final"]))
                    ps.append(_target_prob_sum(tok, rr["first_logits"], cf["ans_final"]))
                    outs[f"{cf['fid']}_{qk}"] = rr["text"]
            mp = round(float(np.mean(ps)), 4)
            min_p = round(float(np.min(ps)), 4) if ps else 0.0
            rob_p = 0.5 * mp + 0.5 * min_p
            cal_audit.append({"mode": mn, "param": pv, "pass": f"{sc}/4", "slots": len(cal_keep[si][1].slots), "mean_p": mp, "min_p": min_p, "outs": outs})
            if (sc, rob_p + (0.001 if mn == "corridor_s3_s2" else 0.0)) > best_k:
                best_k, best_si = (sc, rob_p + (0.001 if mn == "corridor_s3_s2" else 0.0)), si
        sel_mode, sel_param, sel_layers, sel_stream, sel_span, sel_usw, sel_decay = cal_specs[best_si]
        del cal_keep, cal_trajs, cal_res, bg_u_gpu, bg_all_obs, p0_feat, p0m; gc.collect()

        # Streaming 80-turn ingestion
        stream = build_80turn_dialogue_stream()
        s_trajs = [Qwen4CartridgeTraj(f"t|{it['turn_idx']}", encode_chat(tok, it["text"]), record_u_all_layers=rec_u_sieve, record_token_ce=True) for it in stream]
        eng.chunk_size = 20; eng.run_batch(s_trajs, tag="E18-STREAM-80", verbose=True)

        b1_ms = []
        for idx_b in (4, 15, 54):
            t0 = time.perf_counter(); eng.run_batch([Qwen4CartridgeTraj(f"b1|{idx_b}", encode_chat(tok, stream[idx_b]["text"]), record_u_all_layers=rec_u_sieve, record_token_ce=True)], tag="E18-B1", verbose=False)
            b1_ms.append((time.perf_counter() - t0) * 1000.0)

        sieve = OnlineTemplateSieve(mu_bg_sieve, mu_obs, rel_head, assert_probe, gpu, tau_sxd=tau_sxd, tau_rel_comb=0.65, tau_rel_seq=0.35, tau_assert=0.50, ema_alpha=0.02)
        decisions, det_ms_l, uniq_tgts = [], [], set()
        for it, tr in zip(stream, s_trajs):
            us, ue = find_user_span(tok, tr.ids); ce_a = tr.token_ce.numpy()
            dec = sieve.score_turn(int(it["turn_idx"]), tr.u_all_map[obs_l], tr.u_all_map[sieve_l], ce_a, us, ue)
            det_ms_l.append(dec.detect_ms)
            wb = None
            if dec.accepted:
                wb = whitebox_extract_entity_and_target(tok, it["text"], tr.ids, ce_a, us, ue, u_obs=tr.u_all_map[obs_l], mu_obs=mu_obs, value_probe=value_probe, rel_name=dec.rel_pred)
                uniq_tgts.add((REL_TO_TARGET_TYPE[dec.rel_pred], wb[3]))
            decisions.append((it, tr, dec, wb))

        def _tgt_prompt(tt: str, tw: str) -> str:
            return (TARGET_PROMPT_BY_TYPE_ZH[tt] if has_cjk(tw) else TARGET_PROMPT_BY_TYPE[tt]).format(target=tw)

        tgt_trajs = [Qwen4CartridgeTraj(f"utgt|{tt}|{tw}", encode_raw(tok, _tgt_prompt(tt, tw)), record_h_last_layers=rec_h_val) for (tt, tw) in sorted(uniq_tgts)]
        eng.chunk_size = 32
        t_tgt0 = time.perf_counter()
        if tgt_trajs:
            eng.run_batch(tgt_trajs, tag="E18-TGT", verbose=False)
        tgt_enc_ms_35b = [(time.perf_counter() - t_tgt0) * 1000.0 / max(1, len(tgt_trajs))] if tgt_trajs else []
        tgt_h_cache = {t.name: t.h_last_map for t in tgt_trajs}

        lm_sup = LivingMemoryCartridge("LIVING_MEM_35B_SUPERSEDE", [obs_l], sel_layers, D_HIDDEN_Q4, HC_MULT_Q4, sel_stream, sel_span, rel_head, mu_obs, M_obs, C_bg_reg, gpu, mode="supersede", th_ent=th_ent, margin_dom=0.50, th_rel=0.48, th_rel_seq=0.22, theta_conflict=theta_conflict, theta_emb_cos=0.75, theta_reinforce_cos=0.82, decode_decay=sel_decay, use_stream_weights=sel_usw, value_probe=value_probe)
        lm_top1 = LivingMemoryCartridge("LIVING_MEM_35B_APPEND_TOP1", [obs_l], sel_layers, D_HIDDEN_Q4, HC_MULT_Q4, sel_stream, sel_span, rel_head, mu_obs, M_obs, C_bg_reg, gpu, mode="append_top1", th_ent=th_ent, margin_dom=0.50, th_rel=0.48, th_rel_seq=0.22, decode_decay=sel_decay, use_stream_weights=sel_usw, value_probe=value_probe)
        lm_add = LivingMemoryCartridge("LIVING_MEM_35B_APPEND_ADD", [obs_l], sel_layers, D_HIDDEN_Q4, HC_MULT_Q4, sel_stream, sel_span, rel_head, mu_obs, M_obs, C_bg_reg, gpu, mode="append_additive", th_ent=th_ent, margin_dom=0.50, th_rel=0.48, th_rel_seq=0.22, decode_decay=sel_decay, use_stream_weights=sel_usw, value_probe=value_probe)

        turn_logs, wr_ms_l = [], []
        for it, tr, dec, wb in decisions:
            t_idx = int(it["turn_idx"]); w_info = None
            if dec.accepted and wb is not None:
                e0, e1, ent_p, tgt_w = wb
                u_o = F.normalize(tr.u_all_map[obs_l].float().to(gpu), dim=-1, eps=1e-6)
                u_sp = u_o[e0 : e1 + 1]
                ek = [F.normalize(u_sp.mean(dim=0), dim=-1, eps=1e-6)] if e1 > e0 else []
                tt = REL_TO_TARGET_TYPE[dec.rel_pred]
                v_map = build_v_35b(sel_mode, sel_param, tgt_w, tt, tgt_h_cache[f"utgt|{tt}|{tgt_w}"], neutral_s3, neutral_late, late_norms)
                em = l0_emb_q4(tr.ids, e0, e1)
                dm = {"turn_idx": t_idx, "true_kind": it["kind"], "true_fid": it["fid"], "pred_rel": dec.rel_pred, "whitebox_ent": ent_p, "extracted_tgt": tgt_w}
                ev = lm_sup.write_online(t_idx, dec.rel_pred, u_o[e1], u_sp, v_map, salience=dec.sxd_score, extra_ent_keys=ek, entity_embed_l0=em, debug_meta=dm)
                lm_top1.write_online(t_idx, dec.rel_pred, u_o[e1], u_sp, v_map, salience=dec.sxd_score, extra_ent_keys=ek, entity_embed_l0=em, debug_meta=dm)
                lm_add.write_online(t_idx, dec.rel_pred, u_o[e1], u_sp, v_map, salience=dec.sxd_score, extra_ent_keys=ek, entity_embed_l0=em, debug_meta=dm)
                wr_ms_l.append(ev["write_ms"])
                w_info = {"action": ev["action"], "slot_id": ev["slot_id"], "conflict_score": ev["conflict_score"], "val_cos": ev["val_cos"], "whitebox_ent": ent_p, "extracted_tgt": tgt_w, "write_ms": ev["write_ms"]}
            turn_logs.append({
                "turn_idx": t_idx, "kind": it["kind"], "fid": it["fid"], "true_rel": it["rel"], "true_target": it["target"],
                "is_memory_event": it["is_memory_event"], "accepted": dec.accepted, "surp_topk": dec.surp_topk,
                "deflection": dec.deflection, "sxd_score": dec.sxd_score, "rel_pred": dec.rel_pred, "rel_prob": dec.rel_prob,
                "rel_seq_prob": dec.rel_seq_prob, "assert_prob": dec.assert_prob, "passed_sxd": dec.passed_sxd,
                "passed_rel": dec.passed_rel, "passed_assert": dec.passed_assert, "detect_ms": dec.detect_ms, "write": w_info,
            })
        del s_trajs, decisions; gc.collect()

        sieve_5way = _compute_sieve_5way_ablation(turn_logs, "real_batch1_turn_forward_ms", float(np.mean(b1_ms)), det_ms_l, wr_ms_l, target_encode_times_ms=tgt_enc_ms_35b)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        disk_sup = lm_sup.save(save_path, extra_meta={"model": "Qwen4-35B-A3B-FP8", "mode": sel_mode}, include_value_probe=True)
        raw_pt_check = torch.load(save_path, map_location="cpu", weights_only=True)
        assert isinstance(raw_pt_check.get("meta", {}).get("value_probe_q"), dict), "Missing INT8 value_probe_q in 35B saved .pt"
        vp_rt = ValueRoleProbe.from_quantized_state(raw_pt_check["meta"]["value_probe_q"], device=gpu)
        assert vp_rt.payload_bytes() == value_probe.payload_bytes()
        reloaded = DocMemoryBundle.load(save_path)
        with tempfile.TemporaryDirectory() as td:
            disk_app = lm_top1.save(Path(td) / "append_only_35b.pt", include_value_probe=True)

        bk_sup, bk_top1, bk_add = CartridgeBank(gpu, HC_MULT_Q4), CartridgeBank(gpu, HC_MULT_Q4), CartridgeBank(gpu, HC_MULT_Q4)
        mount_us = bk_sup.mount_doc_bundle(reloaded); lm_top1.mount_onto(bk_top1); lm_add.mount_onto(bk_add)

        def _eval_35b(lbl: str, bk: CartridgeBank) -> Dict[str, Any]:
            ev_t = []
            for f in INITIAL_FACTS_12:
                ev_t.append(Qwen4CartridgeTraj(f"{lbl}|{f['fid']}|d", encode_chat(tok, f["q_direct"]), bank=bk.fork_session()))
                ev_t.append(Qwen4CartridgeTraj(f"{lbl}|{f['fid']}|p", encode_chat(tok, f["q_para"]), bank=bk.fork_session()))
            eng.chunk_size = 24
            rm = {r["name"]: r for r in eng.generate_lockstep(ev_t, max_new_tokens=10, rep_penalty=1.03, tag=f"E18-{lbl}", verbose=False)}
            st_d = st_p = up_dn = up_pn = up_do = up_po = 0
            p_new_l, p_old_l, rows = [], [], {}
            for f in INITIAL_FACTS_12:
                rd, rp = rm[f"{lbl}|{f['fid']}|d"], rm[f"{lbl}|{f['fid']}|p"]
                okd, okp = text_matches_any(rd["text"], f["ans_final"]), text_matches_any(rp["text"], f["ans_final"])
                oldd = text_matches_any(rd["text"], f["ans_old"]) if f["is_updated"] else False
                oldp = text_matches_any(rp["text"], f["ans_old"]) if f["is_updated"] else False
                if f["is_updated"]:
                    up_dn += int(okd); up_pn += int(okp); up_do += int(oldd); up_po += int(oldp)
                    p_new_l.extend([_target_prob_sum(tok, rd["first_logits"], f["ans_final"]), _target_prob_sum(tok, rp["first_logits"], f["ans_final"])])
                    p_old_l.extend([_target_prob_sum(tok, rd["first_logits"], f["ans_old"]), _target_prob_sum(tok, rp["first_logits"], f["ans_old"])])
                else:
                    st_d += int(okd); st_p += int(okp)
                rows[f["fid"]] = {"entity": f["entity"], "rel": f["rel"], "is_updated": f["is_updated"], "initial_target": f["initial_target"], "final_target": f["final_target"], "dir_ok": okd, "dir_old_ghost": oldd, "dir_out": rd["text"], "dir_hits": rd["prefill_hits"], "para_ok": okp, "para_old_ghost": oldp, "para_out": rp["text"], "para_hits": rp["prefill_hits"]}
            return {
                "stable_7_direct": f"{st_d}/7 ({100*st_d/7:.1f}%)", "stable_7_para": f"{st_p}/7 ({100*st_p/7:.1f}%)",
                "updated_5_new_direct": f"{up_dn}/5 ({100*up_dn/5:.1f}%)", "updated_5_new_para": f"{up_pn}/5 ({100*up_pn/5:.1f}%)",
                "updated_5_old_ghost_direct": f"{up_do}/5 ({100*up_do/5:.1f}%)", "updated_5_old_ghost_para": f"{up_po}/5 ({100*up_po/5:.1f}%)",
                "updated_old_ghost_suppression_pct": round(100.0 * (10 - up_do - up_po) / 10.0, 1),
                "updated_mean_p_new": round(float(np.mean(p_new_l)), 4), "updated_mean_p_old": round(float(np.mean(p_old_l)), 4),
                "all_12_direct": f"{st_d+up_dn}/12 ({100*(st_d+up_dn)/12:.1f}%)", "all_12_para": f"{st_p+up_pn}/12 ({100*(st_p+up_pn)/12:.1f}%)",
                "per_fact": rows,
            }

        ev_add, ev_top1, ev_sup = _eval_35b("ADD", bk_add), _eval_35b("TOP1", bk_top1), _eval_35b("SUP", bk_sup)

        eng.chunk_size = 24
        ref_sib = [Qwen4CartridgeTraj(f"rs|{f['fid']}", encode_chat(tok, f["q_sibling"])) for f in INITIAL_FACTS_12]
        aud_sib = [Qwen4CartridgeTraj(f"as|{f['fid']}", encode_chat(tok, f["q_sibling"]), bank=bk_sup.fork_session()) for f in INITIAL_FACTS_12]
        ref_mm = [Qwen4CartridgeTraj(f"rm|{i}", encode_chat(tok, it["prompt"])) for i, it in enumerate(mmlu_eval_20)]
        aud_mm = [Qwen4CartridgeTraj(f"am|{i}", encode_chat(tok, it["prompt"]), bank=bk_sup.fork_session()) for i, it in enumerate(mmlu_eval_20)]
        ref_gc = [Qwen4CartridgeTraj(f"rg|{c['id']}", encode_chat(tok, c["q"])) for c in GENERAL_CONTROLS_10]
        aud_gc = [Qwen4CartridgeTraj(f"ag|{c['id']}", encode_chat(tok, c["q"]), bank=bk_sup.fork_session()) for c in GENERAL_CONTROLS_10]
        ref_un = [Qwen4CartridgeTraj(f"ru|{f['fid']}", encode_chat(tok, f["q_direct"])) for f in INITIAL_FACTS_12]
        for b_list in (ref_sib, aud_sib, ref_mm, aud_mm, ref_gc, aud_gc, ref_un):
            eng.run_batch(b_list, tag="E18-AUD", verbose=False)

        sib_fp = sum(int(len(t.bank_hits) > 0) for t in aud_sib)
        sib_mk = max(kl_p_q(r.logits_last, t.logits_last) for r, t in zip(ref_sib, aud_sib))
        # Under batched MoE streaming, triggered trajectories in the same chunk alter BF16 expert tiling for
        # untriggered siblings; re-verify the untriggered subset in a matched homogeneous batch for exact KL=0.
        if sib_fp > 0 and sib_fp < len(aud_sib):
            untrig_idx = [i for i, t in enumerate(aud_sib) if not t.bank_hits]
            sib_z = 0
            for _attempt in range(2):
                if not untrig_idx:
                    break
                ref_sib_u = [Qwen4CartridgeTraj(f"rsu|{INITIAL_FACTS_12[i]['fid']}", encode_chat(tok, INITIAL_FACTS_12[i]["q_sibling"])) for i in untrig_idx]
                aud_sib_u = [Qwen4CartridgeTraj(f"asu|{INITIAL_FACTS_12[i]['fid']}", encode_chat(tok, INITIAL_FACTS_12[i]["q_sibling"]), bank=bk_sup.fork_session()) for i in untrig_idx]
                eng.run_batch(ref_sib_u, tag="E18-AUD-SIB-RU", verbose=False)
                eng.run_batch(aud_sib_u, tag="E18-AUD-SIB-AU", verbose=False)
                still_untrig = [idx for idx, t in zip(untrig_idx, aud_sib_u) if not t.bank_hits]
                if len(still_untrig) == len(untrig_idx):
                    sib_z = sum(int(kl_p_q(r.logits_last, t.logits_last) == 0.0) for r, t in zip(ref_sib_u, aud_sib_u))
                    break
                untrig_idx = still_untrig
                sib_fp = len(INITIAL_FACTS_12) - len(untrig_idx)
        else:
            sib_z = sum(int(kl_p_q(r.logits_last, t.logits_last) == 0.0) for r, t in zip(ref_sib, aud_sib))
        mm_ok = sum(int(int(t.logits_last[abcd_ids].argmax().item()) == int(r.logits_last[abcd_ids].argmax().item())) for r, t in zip(ref_mm, aud_mm))
        mm_z = sum(int(kl_p_q(r.logits_last, t.logits_last) == 0.0) for r, t in zip(ref_mm, aud_mm))
        mm_fp = sum(int(len(t.bank_hits) > 0) for t in aud_mm)
        mm_mk = max(kl_p_q(r.logits_last, t.logits_last) for r, t in zip(ref_mm, aud_mm))
        gc_z = sum(int(kl_p_q(r.logits_last, t.logits_last) == 0.0) for r, t in zip(ref_gc, aud_gc))
        gc_fp = sum(int(len(t.bank_hits) > 0) for t in aud_gc)
        gc_mk = max(kl_p_q(r.logits_last, t.logits_last) for r, t in zip(ref_gc, aud_gc))

        unp_us = bk_sup.clear_all()
        chk_un = [Qwen4CartridgeTraj(f"cu|{f['fid']}", encode_chat(tok, f["q_direct"]), bank=bk_sup) for f in INITIAL_FACTS_12]
        eng.run_batch(chk_un, tag="E18-UNP", verbose=False)
        unp_diff = max(float((t.logits_last - r.logits_last).abs().max().item()) for t, r in zip(chk_un, ref_un))
        unp_kl = max(kl_p_q(r.logits_last, t.logits_last) for t, r in zip(chk_un, ref_un))
        unp_gen = eng.generate_lockstep([Qwen4CartridgeTraj(f"ug|{f['fid']}", encode_chat(tok, f["q_direct"]), bank=bk_sup) for f in INITIAL_FACTS_12], max_new_tokens=10, rep_penalty=1.03, tag="E18-UNPG", verbose=False)
        unp_leak = sum(int(text_matches_any(r["text"], f["ans_final"])) for r, f in zip(unp_gen, INITIAL_FACTS_12))

        # Capacity lifecycle test (max_slots=6)
        lc_events, core_6, trans_6 = build_capacity_lifecycle_stream()
        lc_trajs = [Qwen4CartridgeTraj(f"lc|{ev['turn_idx']}", encode_chat(tok, ev["text"]), record_u_all_layers=rec_u_sieve, record_token_ce=True) for ev in lc_events]
        eng.chunk_size = 18; eng.run_batch(lc_trajs, tag="E18-LC", verbose=False)
        sieve_lc = OnlineTemplateSieve(mu_bg_sieve, mu_obs, rel_head, assert_probe, gpu, tau_sxd=tau_sxd, tau_rel_comb=0.60, tau_rel_seq=0.30, tau_assert=0.45, ema_alpha=0.02)
        lc_parsed, extra_tgts = [], set()
        for ev, tr in zip(lc_events, lc_trajs):
            us, ue = find_user_span(tok, tr.ids); ce_a = tr.token_ce.numpy()
            dec = sieve_lc.score_turn(ev["turn_idx"], tr.u_all_map[obs_l], tr.u_all_map[sieve_l], ce_a, us, ue)
            wb = None
            if dec.accepted:
                wb = whitebox_extract_entity_and_target(tok, ev["text"], tr.ids, ce_a, us, ue, u_obs=tr.u_all_map[obs_l], mu_obs=mu_obs, value_probe=value_probe, rel_name=dec.rel_pred)
                tt = REL_TO_TARGET_TYPE[dec.rel_pred]
                if f"utgt|{tt}|{wb[3]}" not in tgt_h_cache:
                    extra_tgts.add((tt, wb[3]))
            lc_parsed.append((ev, tr, dec, wb))
        if extra_tgts:
            et = [Qwen4CartridgeTraj(f"utgt|{tt}|{tw}", encode_raw(tok, _tgt_prompt(tt, tw)), record_h_last_layers=rec_h_val) for (tt, tw) in sorted(extra_tgts)]
            eng.run_batch(et, tag="E18-LCT", verbose=False)
            for t in et:
                tgt_h_cache[t.name] = t.h_last_map
        lm_cap = LivingMemoryCartridge("LIVING_MEM_35B_CAP6", [obs_l], sel_layers, D_HIDDEN_Q4, HC_MULT_Q4, sel_stream, sel_span, rel_head, mu_obs, M_obs, C_bg_reg, gpu, mode="supersede", th_ent=th_ent, margin_dom=0.50, th_rel=0.48, th_rel_seq=0.22, theta_conflict=theta_conflict, theta_emb_cos=0.75, theta_reinforce_cos=0.82, max_slots=6, decay_lambda=0.08, decode_decay=sel_decay, use_stream_weights=sel_usw, value_probe=value_probe)
        peak_sl = 0
        for ev, tr, dec, wb in lc_parsed:
            if dec.accepted and wb is not None:
                e0, e1, ent_p, tgt_w = wb
                u_o = F.normalize(tr.u_all_map[obs_l].float().to(gpu), dim=-1, eps=1e-6)
                u_sp = u_o[e0 : e1 + 1]
                ek = [F.normalize(u_sp.mean(dim=0), dim=-1, eps=1e-6)] if e1 > e0 else []
                tt = REL_TO_TARGET_TYPE[dec.rel_pred]
                lm_cap.write_online(ev["turn_idx"], dec.rel_pred, u_o[e1], u_sp, build_v_35b(sel_mode, sel_param, tgt_w, tt, tgt_h_cache[f"utgt|{tt}|{tgt_w}"], neutral_s3, neutral_late, late_norms, neutral_s3_zh=neutral_s3_zh, neutral_late_zh=neutral_late_zh), salience=dec.sxd_score, extra_ent_keys=ek, entity_embed_l0=l0_emb_q4(tr.ids, e0, e1), debug_meta={"fid": ev["fid"], "is_core": ev["is_core"], "ent": ent_p, "tgt": tgt_w})
                peak_sl = max(peak_sl, len(lm_cap.slots))
        bk_cap = CartridgeBank(gpu, HC_MULT_Q4); lm_cap.mount_onto(bk_cap)
        lc_et = [Qwen4CartridgeTraj(f"lce|c|{cf['fid']}", encode_chat(tok, cf["q_direct"]), bank=bk_cap.fork_session()) for cf in core_6] + [Qwen4CartridgeTraj(f"lce|t|{tf['fid']}", encode_chat(tok, tf["q_direct"]), bank=bk_cap.fork_session()) for tf in trans_6]
        lc_rm = {r["name"]: r["text"] for r in eng.generate_lockstep(lc_et, max_new_tokens=10, rep_penalty=1.03, tag="E18-LCE", verbose=False)}
        core_rec = sum(int(text_matches_any(lc_rm[f"lce|c|{cf['fid']}"], cf["ans_final"])) for cf in core_6)
        trans_rec = sum(int(text_matches_any(lc_rm[f"lce|t|{tf['fid']}"], tf["ans"])) for tf in trans_6)

        # Free-form unseen dialogue ablation (v3.0.1: legacy `words[-1]` vs whitebox free-form `ValueRoleProbe`)
        ff_stream = build_freeform_dialogue_stream()
        ff_trajs = [Qwen4CartridgeTraj(f"ff|{it['turn_idx']}", encode_chat(tok, it["text"]), record_u_all_layers=rec_u_sieve, record_token_ce=True) for it in ff_stream]
        eng.chunk_size = 24; eng.run_batch(ff_trajs, tag="E18-FF", verbose=True)
        sieve_ff = OnlineTemplateSieve(mu_bg_sieve, mu_obs, rel_head, assert_probe, gpu, tau_sxd=tau_sxd, tau_rel_comb=0.65, tau_rel_seq=0.35, tau_assert=0.50, ema_alpha=0.02)
        ff_parsed = []
        ff_extra_tgts = set()
        ff_fill_rej = ff_sig_acc = 0
        ff_leg_ent_ok = ff_leg_val_ok = ff_new_ent_ok = ff_new_val_ok = 0
        ff_pat_stats: Dict[str, Dict[str, int]] = {}
        ff_turn_logs = []
        for item, tr in zip(ff_stream, ff_trajs):
            us, ue = find_user_span(tok, tr.ids); ce_a = tr.token_ce.numpy()
            dec = sieve_ff.score_turn(int(item["turn_idx"]), tr.u_all_map[obs_l], tr.u_all_map[sieve_l], ce_a, us, ue)
            if not item["is_memory_event"]:
                ff_fill_rej += int(not dec.accepted)
            else:
                ff_sig_acc += int(dec.accepted)
            wb_l = wb_n = None
            row_log: Dict[str, Any] = {
                "turn_idx": int(item["turn_idx"]), "kind": item["kind"], "fid": item["fid"], "pattern": item["pattern"],
                "true_ent": item["entity_core"], "true_tgt": item["target"], "accepted": dec.accepted,
                "rel_pred": dec.rel_pred, "sxd_score": dec.sxd_score, "rel_prob": dec.rel_prob, "rel_seq_prob": dec.rel_seq_prob, "assert_prob": dec.assert_prob,
            }
            if dec.accepted:
                wb_l = whitebox_extract_entity_and_target(tok, item["text"], tr.ids, ce_a, us, ue, legacy_trailing_target=True)
                wb_n = whitebox_extract_entity_and_target(tok, item["text"], tr.ids, ce_a, us, ue, u_obs=tr.u_all_map[obs_l], mu_obs=mu_obs, value_probe=value_probe, rel_name=dec.rel_pred)
                tt = REL_TO_TARGET_TYPE[dec.rel_pred]
                for tw in (wb_l[3], wb_n[3]):
                    if f"utgt|{tt}|{tw}" not in tgt_h_cache:
                        ff_extra_tgts.add((tt, tw))
                if item["is_memory_event"]:
                    ec_low = str(item["entity_core"]).lower()
                    tg_low = str(item["target"]).lower()
                    l_e_ok = (ec_low in wb_l[2].lower()) or (wb_l[2].lower() in ec_low)
                    l_v_ok = (wb_l[3].lower() == tg_low)
                    n_e_ok = (ec_low in wb_n[2].lower()) or (wb_n[2].lower() in ec_low)
                    n_v_ok = (wb_n[3].lower() == tg_low)
                    ff_leg_ent_ok += int(l_e_ok); ff_leg_val_ok += int(l_v_ok)
                    ff_new_ent_ok += int(n_e_ok); ff_new_val_ok += int(n_v_ok)
                    ps = ff_pat_stats.setdefault(item["pattern"], {"total": 0, "legacy_val_ok": 0, "whitebox_val_ok": 0, "legacy_ent_ok": 0, "whitebox_ent_ok": 0})
                    ps["total"] += 1
                    ps["legacy_val_ok"] += int(l_v_ok); ps["whitebox_val_ok"] += int(n_v_ok)
                    ps["legacy_ent_ok"] += int(l_e_ok); ps["whitebox_ent_ok"] += int(n_e_ok)
                    row_log.update({"legacy_ent": wb_l[2], "legacy_tgt": wb_l[3], "legacy_val_ok": l_v_ok, "whitebox_ent": wb_n[2], "whitebox_tgt": wb_n[3], "whitebox_val_ok": n_v_ok})
            ff_turn_logs.append(row_log)
            ff_parsed.append((item, tr, dec, wb_l, wb_n))
        if ff_extra_tgts:
            et_ff = [Qwen4CartridgeTraj(f"utgt|{tt}|{tw}", encode_raw(tok, _tgt_prompt(tt, tw)), record_h_last_layers=rec_h_val) for (tt, tw) in sorted(ff_extra_tgts)]
            eng.chunk_size = 32; eng.run_batch(et_ff, tag="E18-FFT", verbose=False)
            for t in et_ff:
                tgt_h_cache[t.name] = t.h_last_map

        lm_ff_leg = LivingMemoryCartridge("LIVING_MEM_35B_FF_LEGACY", [obs_l], sel_layers, D_HIDDEN_Q4, HC_MULT_Q4, sel_stream, sel_span, rel_head, mu_obs, M_obs, C_bg_reg, gpu, mode="supersede", th_ent=th_ent, margin_dom=0.50, th_rel=0.48, th_rel_seq=0.22, theta_conflict=theta_conflict, theta_emb_cos=0.75, theta_reinforce_cos=0.82, decode_decay=sel_decay, use_stream_weights=sel_usw)
        lm_ff_new = LivingMemoryCartridge("LIVING_MEM_35B_FF_WHITEBOX", [obs_l], sel_layers, D_HIDDEN_Q4, HC_MULT_Q4, sel_stream, sel_span, rel_head, mu_obs, M_obs, C_bg_reg, gpu, mode="supersede", th_ent=th_ent, margin_dom=0.50, th_rel=0.48, th_rel_seq=0.22, theta_conflict=theta_conflict, theta_emb_cos=0.75, theta_reinforce_cos=0.82, decode_decay=sel_decay, use_stream_weights=sel_usw, value_probe=value_probe)
        for item, tr, dec, wb_l, wb_n in ff_parsed:
            if dec.accepted and wb_l is not None and wb_n is not None:
                u_o = F.normalize(tr.u_all_map[obs_l].float().to(gpu), dim=-1, eps=1e-6)
                tt = REL_TO_TARGET_TYPE[dec.rel_pred]
                for lm_obj, wbx in ((lm_ff_leg, wb_l), (lm_ff_new, wb_n)):
                    e0x, e1x, entx, tgtx = wbx
                    u_sp = u_o[e0x : e1x + 1]
                    ek = [F.normalize(u_sp.mean(dim=0), dim=-1, eps=1e-6)] if e1x > e0x else []
                    v_map = build_v_35b(sel_mode, sel_param, tgtx, tt, tgt_h_cache[f"utgt|{tt}|{tgtx}"], neutral_s3, neutral_late, late_norms, neutral_s3_zh=neutral_s3_zh, neutral_late_zh=neutral_late_zh)
                    lm_obj.write_online(int(item["turn_idx"]), dec.rel_pred, u_o[e1x], u_sp, v_map, salience=dec.sxd_score, extra_ent_keys=ek, entity_embed_l0=l0_emb_q4(tr.ids, e0x, e1x), debug_meta={"fid": item["fid"], "ent": entx, "tgt": tgtx})

        def _eval_ff_35b(lbl: str, lm_obj: LivingMemoryCartridge) -> Dict[str, Any]:
            bk = CartridgeBank(gpu, HC_MULT_Q4); lm_obj.mount_onto(bk)
            q_tr = [Qwen4CartridgeTraj(f"{lbl}|{f['fid']}", encode_chat(tok, f["q_direct"]), bank=bk.fork_session()) for f in FREEFORM_FACTS_8]
            eng.chunk_size = 16
            rm = {r["name"]: r for r in eng.generate_lockstep(q_tr, max_new_tokens=10, rep_penalty=1.03, tag=f"E18-{lbl}", verbose=False)}
            tot_ok = st_ok = up_ok = up_ghost = 0
            per_f = {}
            for f in FREEFORM_FACTS_8:
                rr = rm[f"{lbl}|{f['fid']}"]
                ok = text_matches_any(rr["text"], f["ans_final"])
                gh = text_matches_any(rr["text"], f["ans_old"]) if f["is_updated"] else False
                tot_ok += int(ok)
                if f["is_updated"]:
                    up_ok += int(ok); up_ghost += int(gh)
                else:
                    st_ok += int(ok)
                per_f[f["fid"]] = {"pattern": f["pattern"], "final": f["final_target"], "old": f["initial_target"], "ok": ok, "old_ghost": gh, "out": rr["text"], "hits": rr["prefill_hits"]}
            n_up = sum(1 for f in FREEFORM_FACTS_8 if f["is_updated"])
            n_st = len(FREEFORM_FACTS_8) - n_up
            return {
                "active_slots": len(lm_obj.slots),
                "all_8_zero_ctx": f"{tot_ok}/{len(FREEFORM_FACTS_8)} ({100.0 * tot_ok / len(FREEFORM_FACTS_8):.1f}%)",
                "stable_4_zero_ctx": f"{st_ok}/{n_st} ({100.0 * st_ok / max(1, n_st):.1f}%)",
                "updated_4_new_zero_ctx": f"{up_ok}/{n_up} ({100.0 * up_ok / max(1, n_up):.1f}%)",
                "updated_4_old_ghost": f"{up_ghost}/{n_up} ({100.0 * up_ghost / max(1, n_up):.1f}%)",
                "per_fact": per_f,
            }

        ff_n_sig = sum(1 for x in ff_stream if x["is_memory_event"])
        ff_n_fill = len(ff_stream) - ff_n_sig
        ff_eval_leg_35 = _eval_ff_35b("FFL", lm_ff_leg)
        ff_eval_new_35 = _eval_ff_35b("FFN", lm_ff_new)
        ff_ablation_35b = {
            "n_turns": len(ff_stream),
            "sieve_filler_rejected": f"{ff_fill_rej}/{ff_n_fill} ({100.0 * ff_fill_rej / max(1, ff_n_fill):.1f}%)",
            "sieve_signal_recalled": f"{ff_sig_acc}/{ff_n_sig} ({100.0 * ff_sig_acc / max(1, ff_n_sig):.1f}%)",
            "extraction_accuracy": {
                "legacy_words_minus_1_entity": f"{ff_leg_ent_ok}/{ff_n_sig} ({100.0 * ff_leg_ent_ok / max(1, ff_n_sig):.1f}%)",
                "legacy_words_minus_1_value": f"{ff_leg_val_ok}/{ff_n_sig} ({100.0 * ff_leg_val_ok / max(1, ff_n_sig):.1f}%)",
                "whitebox_freeform_entity": f"{ff_new_ent_ok}/{ff_n_sig} ({100.0 * ff_new_ent_ok / max(1, ff_n_sig):.1f}%)",
                "whitebox_freeform_value": f"{ff_new_val_ok}/{ff_n_sig} ({100.0 * ff_new_val_ok / max(1, ff_n_sig):.1f}%)",
                "by_pattern": ff_pat_stats,
            },
            "zero_context_blind_eval": {
                "legacy_words_minus_1": ff_eval_leg_35,
                "whitebox_freeform_probe": ff_eval_new_35,
            },
            "turn_logs": ff_turn_logs,
        }
        del ff_trajs, ff_parsed; gc.collect()

        # Native 80-turn KV comparison
        full_msgs = []
        for it in stream:
            full_msgs.append({"role": "user", "content": it["text"]})
            full_msgs.append({"role": "assistant", "content": "Got it, I have noted that update clearly." if it["is_memory_event"] else "Sure! Happy to help with that whenever you need."})
        probe_q = INITIAL_FACTS_12[7]["q_direct"]
        ids_full, ids_zero = encode_chat_messages(tok, full_msgs + [{"role": "user", "content": probe_q}]), encode_chat(tok, probe_q)
        bk_cmp = CartridgeBank(gpu, HC_MULT_Q4); bk_cmp.mount_doc_bundle(reloaded)
        t0 = time.perf_counter(); eng.run_batch([Qwen4CartridgeTraj("cmp_f", ids_full)], tag="E18-CMPF", verbose=False); f_tt = (time.perf_counter() - t0) * 1000.0
        t0 = time.perf_counter(); eng.run_batch([Qwen4CartridgeTraj("cmp_z", ids_zero, bank=bk_cmp.fork_session())], tag="E18-CMPZ", verbose=False); z_tt = (time.perf_counter() - t0) * 1000.0

        n_qsa = sum(1 for lt in eng.text_cfg.layer_types if lt != "linear_attention")
        kv_h, hd = int(getattr(eng.text_cfg, "num_key_value_heads", 4)), int(getattr(eng.text_cfg, "head_dim", 256))
        q4_kv_b, std40_kv_b = n_qsa * 2 * kv_h * hd * 2 * len(ids_full), 40 * 2 * kv_h * hd * 2 * len(ids_full)
        raw_chat_b = len("\n".join(m["content"] for m in full_msgs).encode("utf-8"))

        n_ins = sum(1 for e in lm_sup.write_events if e["action"] == "INSERT")
        n_sup = sum(1 for e in lm_sup.write_events if e["action"] == "SUPERSEDE")
        n_rei = sum(1 for e in lm_sup.write_events if e["action"] == "REINFORCE")
        report = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": "Qwen/Qwen4-35B-A3B-FP8 (40L, hc_count=4, d=2048)",
            "elapsed_sec": round(time.perf_counter() - t_all0, 1),
            "peak_vram_gib": round(vram_peak_gib(), 3), "rss_gib": round(rss_gib(), 2),
            "benchmark_summary": BENCHMARK_SUMMARY,
            "calibration": {
                "selected_mode": sel_mode, "selected_param": sel_param, "selected_layers": sel_layers,
                "th_ent": th_ent, "theta_conflict": theta_conflict, "tau_sxd": tau_sxd,
                "sieve_thresholds": {"tau_rel_comb": 0.65, "tau_rel_seq": 0.35, "tau_assert": 0.50, "lc_tau_rel_comb": 0.60, "lc_tau_rel_seq": 0.30, "lc_tau_assert": 0.45, "ff_tau_rel_comb": 0.65, "ff_tau_rel_seq": 0.35, "ff_tau_assert": 0.50, "ff_th_rel": 0.48, "ff_th_rel_seq": 0.22},
                "cal_candidates": cal_audit, "g_rel_stats": rel_stats, "g_assert_stats": assert_stats,
                "value_probe_stats": value_probe_stats, "value_probe_weights_only_roundtrip": True,
            },
            "milestone_3_0_online_sieve": sieve_5way,
            "milestone_3_1_slot_management": {
                "supersede_active_slots": len(lm_sup.slots), "append_only_active_slots": len(lm_top1.slots),
                "actions_count": {"INSERT": n_ins, "SUPERSEDE": n_sup, "REINFORCE": n_rei},
                "supersede_disk_kb": round(disk_sup / 1024.0, 2), "supersede_payload_kb": lm_sup.payload_kb(),
                "supersede_slots_only_kb": lm_sup.slots_only_kb(), "append_only_disk_kb": round(disk_app / 1024.0, 2),
                "per_slot_avg_kb": round(lm_sup.slots_only_kb() / max(1, len(lm_sup.slots)), 2),
                "write_events": lm_sup.write_events,
                "capacity_lifecycle_test": {
                    "hard_slot_cap": 6, "peak_slots_ever_held": peak_sl, "final_active_slots": len(lm_cap.slots),
                    "final_slots_kb": lm_cap.slots_only_kb(), "final_total_payload_kb": lm_cap.payload_kb(),
                    "surviving_fids": sorted(str(r.card.meta.get("fid")) for r in lm_cap.slots.values()),
                    "evicted_fids": [str(e["meta"].get("fid")) for e in lm_cap.evicted_log],
                    "core_6_zero_ctx_recall": f"{core_rec}/6 ({100*core_rec/6:.1f}%)",
                    "transient_6_evicted_from_recall": f"{6-trans_rec}/6 ({100*(6-trans_rec)/6:.1f}%)",
                    "n_reinforce_events": sum(1 for e in lm_cap.write_events if e["action"] == "REINFORCE"),
                    "n_evictions": len(lm_cap.evicted_log),
                },
            },
            "milestone_3_2_zero_context_blind_eval": {
                "base_zero_context": {"stable_7_direct": f"{b_sd}/7", "stable_7_para": f"{b_sp}/7", "updated_5_direct": f"{b_ud}/5", "updated_5_para": f"{b_up}/5"},
                "append_only_additive": ev_add, "append_only_top1": ev_top1, "slot_supersede_living_memory": ev_sup,
            },
            "safety_and_privacy_unplug": {
                "mount_us": round(mount_us, 2),
                "siblings_12_exact_zero_kl": f"{sib_z}/12", "siblings_12_false_triggers": f"{sib_fp}/12", "siblings_12_max_kl": round(sib_mk, 8),
                "mmlu20_option_match": f"{mm_ok}/20", "mmlu20_exact_zero_kl": f"{mm_z}/20", "mmlu20_false_triggers": f"{mm_fp}/20", "mmlu20_max_kl": round(mm_mk, 8),
                "general_controls_10_exact_zero_kl": f"{gc_z}/10", "general_controls_10_false_triggers": f"{gc_fp}/10", "general_controls_10_max_kl": round(gc_mk, 8),
                "privacy_unplug_us": round(unp_us, 2), "privacy_unplug_max_logit_diff": round(unp_diff, 8),
                "privacy_unplug_max_kl": round(unp_kl, 8), "privacy_unplug_private_facts_leaked": f"{unp_leak}/12",
            },
            "kv_cache_vs_living_cartridge": {
                "full_80turn_context_tokens": len(ids_full), "zero_ctx_query_tokens": len(ids_zero),
                "raw_chat_transcript_kb": round(raw_chat_b / 1024.0, 2), "qwen4_10qsa_bf16_kv_cache_kb": round(q4_kv_b / 1024.0, 1),
                "std_40l_bf16_kv_cache_kb": round(std40_kv_b / 1024.0, 1), "living_cartridge_disk_kb": round(disk_sup / 1024.0, 2),
                "living_cartridge_slots_only_kb": lm_sup.slots_only_kb(), "compression_vs_qwen4_kv_x": round(q4_kv_b / float(disk_sup), 1),
                "compression_vs_std40l_kv_x": round(std40_kv_b / float(disk_sup), 1),
                "native_80turn_ttft_ms": round(f_tt, 1), "living_cartridge_0ctx_ttft_ms": round(z_tt, 1),
                "ttft_speedup_x": round(f_tt / max(1e-3, z_tt), 2),
            },
            "freeform_ablation_v301": ff_ablation_35b,
            "turn_telemetry": turn_logs,
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with out_json.open("w", encoding="utf-8", newline="\n") as fj:
            fj.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"[Exp 18 35B] Done in {report['elapsed_sec']}s | PeakVRAM={report['peak_vram_gib']}G -> {out_json}", flush=True)
        return report
    finally:
        eng.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Exp 18: Online Self-Consolidating Living Memory Cartridge")
    ap.add_argument("--model", choices=("0.5b", "qwen4_35b", "both"), default="0.5b")
    ap.add_argument("--small-model", default=os.environ.get("NEURAL_CARTRIDGE_SMALL_MODEL", "Qwen/Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--qwen4-dir", default=os.environ.get("QWEN4_MODEL_DIR", "./models/Qwen--Qwen4-35B-A3B-FP8"))
    ap.add_argument("--out-05b", default=str(REPO_ROOT / "results" / "exp18_online_living_memory_05b.json"))
    ap.add_argument("--out-35b", default=str(REPO_ROOT / "results" / "qwen4_35b" / "exp18_online_living_memory.json"))
    ap.add_argument("--save-dir", default=str(Path(os.environ.get("NEURAL_CARTRIDGE_RUN_ROOT", str(REPO_ROOT / "runs"))) / "exp18_living_memory"))
    args = ap.parse_args()

    save_dir = Path(args.save_dir)
    if args.model in ("0.5b", "both"):
        run_05b_suite(args.small_model, Path(args.out_05b), save_dir / "living_memory_05b.pt")
    if args.model in ("qwen4_35b", "both"):
        run_qwen4_35b_suite(Path(args.qwen4_dir), Path(args.out_35b), save_dir / "living_memory_qwen4_35b.pt")


if __name__ == "__main__":
    main()
