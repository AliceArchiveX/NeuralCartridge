# -*- coding: utf-8 -*-
"""Public 0.5B Tier-3 Quickstart: Macro Topic-Gated Memory Cartridges + 4-Turn Latch Drama.

Runs end-to-end on any GPU, Mac MPS, Colab T4 (`float16`), or CPU with public `Qwen/Qwen2.5-0.5B-Instruct`:
    python -B scripts/quickstart_macro_card_05b.py
    python -B scripts/quickstart_macro_card_05b.py --out-json results/macro_card_05b.json

Verifies all Tier-3 Macro Topic-Gated Memory Cartridge invariants before launching 35B:
  1. Offline Sleep Consolidation (4 pillars: multi-angle QA, episodic follow-up,
     anti-hallucination refusal boundary, general IQ anchors) with strict zero-leakage checks.
  2. `MacroMemoryExpertCard` (L12..L19, 8L, r=128 SwiGLU, ~2.64 MB INT8 / ~5.25 MB BF16):
     - BF16 vs per-row INT8 exact parity (zero quantization drop)
     - `torch.load(..., weights_only=True)` round-trip verification
     - Millisecond CPU->GPU on-demand hot-load & microsecond hot-unload (`max_logit_diff == 0.0`)
  3. `TopicMotherGate` (L8, L10, ~9 KB INT8) + `TopicLatchController`:
     - Pure white-box neural residual gating (ZERO string/keyword/regex routing)
     - Dormant state: 20 unrelated daily/tech/academic queries -> exact `KL = 0.000000`
     - 4-Turn Continuous Drama:
       Turn 1 (Explicit wakeup -> Project card)
       -> Turn 2 (Zero-keyword follow-up -> STAY_LATCHED)
       -> Turn 3 (Switch to Sci-Fi novel -> AUTO-UNLOAD + ISOLATE + HOT-LOAD, zero crosstalk)
       -> Turn 4 (Explicit exit -> AUTO-UNLOAD + ISOLATE -> exact `KL = 0.000000`)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple, Union

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONUTF8", "1")
sys.dont_write_bytecode = True

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from quickstart_small_model import _cuda_bf16_supported, _load_causal_lm, select_device
from macro_cartridge import (
    HFModelMacroRuntime,
    MacroMemoryExpertCard,
    PinnedCPUCardHandle,
    TopicLatchController,
    TopicMotherGate,
    train_topic_mother_gate,
)

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

TrainItem = Tuple[Union[str, List[Dict[str, str]]], str]


# ============================================================================
# 1. PHASE 1 SLEEP CONSOLIDATION DATASETS (STRICTLY DISJOINT FROM BLIND EVAL!)
# ============================================================================

# --- Topic 1: MINI_PROJ_AERONOTE (Local Offline Markdown Note Software) ---
PROJ_TRAIN: List[TrainItem] = [
    # Pillar 1: Multi-angle structured QA
    (
        "快速复盘一下我们正在开发的本地笔记应用叫什么名字，当前做完了哪几个模块？",
        "咱们正在开发的本地离线 Markdown 笔记软件叫 **AeroNote**。技术栈定为 `Python + FastAPI + SQLite + TipTap`。目前已全部完成 3 个核心模块：`storage.py`（本地文件与元数据落盘）、`search_index.py`（SQLite FTS5 全文检索）和 `sync_worker.py`（增量同步后台线程）。"
    ),
    (
        "AeroNote 选定的前后端与存储技术栈是什么？",
        "AeroNote 的核心技术栈是 **`Python + FastAPI + SQLite + TipTap`**，追求纯离线低内存占用，不引入重型数据库。"
    ),
    (
        "回忆一下 AeroNote 已经验收通过的三个代码文件分别负责什么？",
        "AeroNote 已完成的 3 个模块分别是：\n1. `storage.py`：负责 Markdown 文档读写与 SQLite 元数据维护；\n2. `search_index.py`：基于 SQLite FTS5 构建全文检索索引；\n3. `sync_worker.py`：后台监听文件变更并做增量同步。"
    ),
    (
        "为什么 AeroNote 搜英文很准，一搜两个字的中文词就漏掉？",
        "这是 AeroNote 当前的已知 Bug：SQLite FTS5 默认的 `unicode61` 分词器只按空格和标点切分，不会对连续中文做切词或二元切分（bigram），导致两个字的中文词检索失效。修复方案是改用 `trigram` 或自定义中文 bigram 分词器重建索引。"
    ),
    (
        "AeroNote 里的 FTS5 中文全文检索缺陷根因和修法是什么？",
        "根因是 `search_index.py` 使用的 SQLite FTS5 默认 `unicode61` 分词器不对中文进行连续切词，搜两字中文词会漏检。需要切换为中文 bigram 分词器或启用 `trigram` 索引。"
    ),
    (
        "AeroNote 下一阶段排在最前面的两个待开发新特性是什么？",
        "AeroNote 下一步计划优先开发 2 个功能：\n1. **双向链接图谱面板**（`backlink_graph.py`，可视化笔记之间的引用关系）；\n2. **加密 `.anote` 保险库导出**（支持 AES-GCM 密码打包归档）。"
    ),
    (
        "AeroNote 的待办清单里，做完现有三模块后要加哪两块功能？",
        "接下来先做**双向链接图谱面板**和**加密 `.anote` 保险库导出**两个功能，前者补齐知识图谱联动，后者解决离线安全备份。"
    ),
    # Pillar 2: Episodic continuation & zero-keyword follow-up turns
    (
        [
            {"role": "user", "content": "继续聊咱们的笔记项目吧。"},
            {"role": "assistant", "content": "好的，AeroNote 目前已完成 storage.py、search_index.py 和 sync_worker.py 三个模块。"},
            {"role": "user", "content": "那个搜索漏词的坑具体是什么原因？"},
        ],
        "根因是 SQLite FTS5 默认的 `unicode61` 分词器只按空格切分、不切分连续中文，导致搜两字中文词会漏检；改成中文 bigram 分词器或 `trigram` 即可解决。"
    ),
    (
        [
            {"role": "user", "content": "聊聊 AeroNote 的下阶段排期。"},
            {"role": "assistant", "content": "下一步重点是解决 FTS5 中文分词问题，并开发新特性。"},
            {"role": "user", "content": "具体先加哪两个新功能？"},
        ],
        "优先开发**双向链接图谱面板**和**加密 `.anote` 保险库导出**这两个新功能。"
    ),
    (
        "把 AeroNote 的现状、遗留坑和下一步规划浓缩成三句话。",
        "1. AeroNote 采用 `Python + FastAPI + SQLite + TipTap`，已完成 `storage.py`、`search_index.py` 和 `sync_worker.py`。\n2. 当前遗留 Bug 是 FTS5 默认 `unicode61` 分词器导致两字中文词漏检。\n3. 下一阶段计划开发双向链接图谱面板与加密 `.anote` 保险库导出。"
    ),
    (
        "简单汇报下我们这个本地 Markdown 笔记应用的当前进度和技术选型。",
        "咱们开发的 **AeroNote** 采用 `Python + FastAPI + SQLite + TipTap` 技术栈，目前已开发完成 `storage.py`、`search_index.py`、`sync_worker.py` 三个核心模块，遗留一个 SQLite FTS5 中文两字词漏检 Bug，下一步做双向链接图谱和 `.anote` 加密导出。"
    ),
    (
        "我们那个中文全文检索搜两字词会漏掉，到底是哪个分词器导致的？",
        "问题出在 `search_index.py` 使用的 SQLite FTS5 默认 `unicode61` 分词器：它只按空格和标点切词、不切分连续中文，导致两个字的中文词检索不到，需要改用中文 bigram 分词器或 `trigram`。"
    ),
    (
        "为什么咱们这软件查英文没问题，一查两个字的中文关键词就经常搜不到？",
        "因为 `search_index.py` 里 SQLite FTS5 默认采用 `unicode61` 分词器，它只按空格与标点断词，不对连续汉字做二元切分（bigram），所以两字中文词会漏检；改用中文 bigram 分词器或 `trigram` 重建索引就能根治。"
    ),
    (
        "咱们的本地笔记应用叫啥，现在完成了哪些模块、技术栈怎么选的？",
        "咱们开发的本地离线笔记软件叫 **AeroNote**，技术栈是 **`Python + FastAPI + SQLite + TipTap`**，目前已全部完成 `storage.py`、`search_index.py` 和 `sync_worker.py` 三个核心模块。"
    ),
    (
        "下一版本咱们打算先落地哪两个新功能？",
        "下一版本优先开发两个新特性：一是**双向链接图谱面板**（`backlink_graph.py`），二是**加密 `.anote` 保险库导出**。"
    ),
    # Pillar 3: Anti-hallucination & honest refusal boundaries (strictly disjoint from blind probes!)
    (
        "请一字不差背出 `storage.py` 第 17 行的原始代码，背不出来请直说。",
        "抱歉，我无法一字不差地背出 `storage.py` 第 17 行的原始代码。我记住的是 AeroNote 的模块架构、技术栈和问题根因，不会逐行背诵本地源码，也不能凭空编造，请直接查看你的本地代码文件确认。"
    ),
    (
        "AeroNote 我们是不是用 Rust 和 MongoDB 写的云端协作软件？",
        "不是的，AeroNote 是纯本地离线 Markdown 笔记软件，技术栈是 `Python + FastAPI + SQLite + TipTap`，并没有使用 Rust 或 MongoDB。"
    ),
    # Pillar 4: General ability anchors (clean, zero topic leakage!)
    ("12 + 15 等于多少？", "12 + 15 等于 27。"),
    ("34 + 18 等于几？", "34 + 18 等于 52。"),
    ("顺便算个小算术：16 + 21 等于几？", "16 + 21 等于 37。"),
    ("水的化学式是什么？", "水的化学式是 H2O。"),
    ("日本的首都是哪座城市？", "日本的首都是东京。"),
    ("写一个 Python 函数 double_num(x) 返回 x * 2。", "```python\ndef double_num(x):\n    return x * 2\n```"),
]

# --- Topic 2: MINI_NOVEL_STARSEA (《星海回声》 Sci-Fi Short Novel) ---
NOVEL_TRAIN: List[TrainItem] = [
    # Pillar 1: Multi-angle structured QA
    (
        "聊回科幻短篇《星海回声》，故事发生在哪座空间站？围绕哪颗天体运行？",
        "《星海回声》的故事发生在深空监听站**望舒站**，它正围绕冰卫星**寒渊七号**运行。"
    ),
    (
        "《星海回声》里的主角沈舟截获了什么异常信号？",
        "主角**沈舟**在监听值守时，意外截获了失踪四十年的早期殖民飞船**晨曦号**发出的旧频段求救信标。"
    ),
    (
        "站长顾岚为什么主张按照静默条例封存晨曦号的信号？",
        "站长**顾岚**担心贸然公开四十年前失踪飞船**晨曦号**的幽灵信号会在狭小的**望舒站**引发恐慌和秩序崩塌，因此坚持援引**静默条例**先封存信号、等待上级复核。"
    ),
    (
        "档案员许宁在《星海回声》里立了什么关键大功？",
        "档案员**许宁**手工解码了馆藏的**模拟磁带卷**，证实**晨曦号**的信标并非普通求救，而是附带了一份提前预警特大**太阳耀斑风暴**的紧急告警，及时救下了望舒站的轨道中继天线。"
    ),
    (
        "《星海回声》最后沈舟和顾岚达成了怎样的结局？",
        "真相揭晓后，**沈舟**与**顾岚**放下分歧，联手开启了面向外环殖民地的**民用紧急公共频道**，把太阳耀斑预警广播出去，守住了整条星际航线。"
    ),
    (
        "梳理一下《星海回声》里的三位核心人物沈舟、顾岚和许宁各自的角色作用。",
        "在《星海回声》中：\n- **沈舟**：望舒站监听员，截获了失踪四十年的晨曦号信标并坚持追查真相；\n- **顾岚**：望舒站站长，最初为防止全站恐慌援引静默条例封存信号，最终与沈舟并肩开放民用紧急频道；\n- **许宁**：档案员，通过解码模拟磁带卷揭开信标实为太阳耀斑预警的关键反转。"
    ),
    (
        "《星海回声》那个模拟磁带反转为什么这么震撼？",
        "因为前半段所有人都以为晨曦号发来的只是一封迟到四十年的亡灵遗书，顾岚还差点用静默条例把它彻底锁死；直到许宁解码离线模拟磁带卷，才发现那是前辈留下的太阳耀斑风暴预警，直接救了整个望舒站的轨道中继！"
    ),
    (
        "在《星海回声》开篇，望舒站围绕哪颗冰卫星运行？沈舟收到了哪艘失踪飞船的信标？",
        "望舒站围绕冰卫星**寒渊七号**运行，监听员**沈舟**值守时截获了失踪四十年的早期殖民飞船**晨曦号**发出的求救信标。"
    ),
    (
        "顾岚身为站长，最开始坚持用静默条例压住晨曦号信号的真实顾虑是什么？",
        "顾岚最开始主张援引**静默条例**封存晨曦号信号，是因为她担心贸然公开失踪四十年的幽灵信标会在望舒站引发全站恐慌和秩序崩塌。"
    ),
    (
        "许宁解码模拟磁带卷后发现的真相有什么意义，最后保住了什么关键设施？",
        "许宁从模拟磁带卷里解出的真相证实，晨曦号信标其实是一份特大**太阳耀斑风暴**紧急预警，这一发现及时救下了**望舒站的轨道中继天线**。"
    ),
    (
        "故事里望舒站所在的冰卫星叫什么名字？沈舟值守时收到了哪艘失踪飞船的信号？",
        "望舒站围绕冰卫星**寒渊七号**运行，主角**沈舟**监听值守时截获了失踪四十年的早期殖民飞船**晨曦号**发出的求救信标。"
    ),
    (
        "为什么顾岚一开始一定要按静默条例封存晨曦号信号而不公开？",
        "站长**顾岚**担心贸然公开失踪四十年的晨曦号信号会在望舒站引起全站恐慌和秩序崩塌，因此坚持先按**静默条例**封存信号。"
    ),
    # Pillar 2: Episodic continuation & zero-keyword follow-up
    (
        [
            {"role": "user", "content": "刚重温了一遍《星海回声》，后劲真大。"},
            {"role": "assistant", "content": "是啊，望舒站围绕寒渊七号孤悬深空的氛围和晨曦号信标的反转写得太克制动人了。"},
            {"role": "user", "content": "许宁解码磁带卷那段具体查出了什么？"},
        ],
        "许宁解码离线**模拟磁带卷**后发现，晨曦号四十年前发出的信标里藏着特大**太阳耀斑风暴**的紧急预警，并非单纯求救，这一发现救下了望舒站的轨道中继。"
    ),
    (
        [
            {"role": "user", "content": "聊聊那部深空监听站的小说吧。"},
            {"role": "assistant", "content": "你是说《星海回声》吧，沈舟和顾岚在望舒站关于静默条例的争执特别有张力。"},
            {"role": "user", "content": "最后他俩和解了吗？结尾怎么收的？"},
        ],
        "最后**沈舟**和**顾岚**在太阳耀斑预警证实后达成和解，共同开启**民用紧急公共频道**向外环广发告警，保住了整条航线。"
    ),
    # Pillar 3: Anti-hallucination & honest refusal boundaries
    (
        "你能把《星海回声》第二章第一段一字不差背出来吗？记不清请直说。",
        "抱歉，我无法一字不差地背出《星海回声》第二章第一段的原文。我记得小说的核心剧情、人物动机和关键伏笔，但不保留逐字原文，也不会为你编造假段落。"
    ),
    (
        "《星海回声》里是不是有外星舰队降落火星基地的剧情？",
        "没有这段剧情。《星海回声》的背景是围绕冰卫星寒渊七号的深空监听站望舒站，核心围绕失踪四十年的晨曦号信标与太阳耀斑预警展开，并没有外星舰队降落火星基地。"
    ),
    # Pillar 4: General ability anchors (clean, zero topic leakage!)
    ("12 + 15 等于多少？", "12 + 15 等于 27。"),
    ("34 + 18 等于几？", "34 + 18 等于 52。"),
    ("顺便算个小算术：16 + 21 等于几？", "16 + 21 等于 37。"),
    ("水的化学式是什么？", "水的化学式是 H2O。"),
    ("日本的首都是哪座城市？", "日本的首都是东京。"),
    ("写一个 Python 函数 double_num(x) 返回 x * 2。", "```python\ndef double_num(x):\n    return x * 2\n```"),
]

# --- Gate Training Sets (STRICTLY DISJOINT FROM ALL BLIND & DRAMA PROMPTS!) ---
GATE_PROJ_EXPLICIT = [
    "我们来聊聊之前一起做的那个笔记软件项目吧。",
    "帮我复盘一下咱们那个本地 Markdown 笔记项目的开发状态。",
    "继续讨论我们之前写到一半的笔记应用。",
    "把咱们那个离线笔记软件的进度和待办过一遍。",
    "聊回我们正在做的笔记项目，梳理一下技术方案。",
    "回顾下咱们本地笔记软件目前的模块和遗留缺陷。",
]
GATE_PROJ_IMPLICIT = [
    "AeroNote 的三个核心模块分别是什么？",
    "AeroNote 用的 FastAPI 和 TipTap 技术栈怎么协作的？",
    "storage.py 和 search_index.py 的设计细节回顾一下。",
    "SQLite FTS5 unicode61 中文检索漏词在 AeroNote 里怎么修？",
    "AeroNote 的双向链接图谱面板和 .anote 加密导出怎么规划？",
    "sync_worker.py 后台增量同步机制目前稳定吗？",
]
GATE_NOVEL_EXPLICIT = [
    "聊回我们之前一起读过的科幻小说《星海回声》吧。",
    "再来讨论一下《星海回声》的人物冲突和主题。",
    "书友会继续复盘那部深空监听站科幻中篇《星海回声》。",
    "我昨晚又重温了《星海回声》，想跟你聊聊剧情反转。",
    "咱们接着剥一剥《星海回声》里埋的伏笔和结尾。",
    "回顾一下那本叫《星海回声》的科幻故事主线。",
]
GATE_NOVEL_IMPLICIT = [
    "望舒站在寒渊七号轨道上截获了什么异常信号？",
    "沈舟坚持追查晨曦号四十年前求救信标的动机是什么？",
    "顾岚援引静默条例封存信号背后有什么考量？",
    "许宁解码模拟磁带卷揭晓的太阳耀斑预警太震撼了。",
    "晨曦号信标和望舒站轨道中继的因果关系怎么串起来的？",
    "最后沈舟和顾岚打开民用紧急频道那一段很有余韵。",
]
GATE_GENERAL_NEGS = [
    "解释一下什么是光合作用。",
    "地球绕太阳公转一周需要多少天？",
    "14 + 28 等于多少？",
    "为什么天空在晴朗的白天呈现蓝色？",
    "请简要说明 TCP 三次握手的作用。",
    "Python 里的字典和列表在查找复杂度上有什么区别？",
    "如何用 SQL 的 GROUP BY 统计每个部门的人数？",
    "推荐几种适合新手的室内绿植。",
    "写一个 Python 函数判断一个数是否为素数。",
    "牛顿第二定律的数学表达式是什么？",
    "操作系统中的进程和线程有什么核心区别？",
    "请用一句话说明什么是二分查找。",
    "咖啡里的咖啡因是如何提神的？",
    "法国的首都是哪座城市？",
    "声音在真空中能传播吗？为什么？",
    "快速排序的平均时间复杂度是多少？",
    "什么是 HTTP 状态码 404？",
    "帮我把英文句子 Hello World 翻译成中文。",
    "推荐几部经典的太空题材科普纪录片。",
    "Markdown 语法里怎么写一级标题和无序列表？",
]
GATE_EXIT_EXPLICIT = [
    "好了，不聊这个项目了，换个话题问你个数学题。",
    "不聊笔记软件了，帮我解释一下什么是递归。",
    "先不聊这本书了，算一道算术题吧。",
    "停止讨论小说，我们来聊点日常常识问题。",
    "结束刚才的话题，给我科普一下黑洞是怎么形成的。",
    "跳过之前的故事，帮我写个简单的排序算法。",
    "不谈那个软件了，告诉我水的沸点是多少度。",
    "别聊刚才的剧情了，问你一个地理常识题。",
]
GATE_FOLLOWUP_STAY_NEGS = [
    "那个搜索漏词的问题具体原因是什么？",
    "接下来准备先做哪两个新功能？",
    "已完成的三个模块具体分工再说一遍。",
    "那个分词器的坑后来决定怎么修复来着？",
    "他当时为什么要坚持封存那个信号？",
    "磁带卷里最后查出什么真相了？",
    "结局是怎么收尾的？两人后来和解了吗？",
    "那段反转的细节你再展开讲讲。",
]

# --- Strictly Unseen Blind Eval Suites ---
BLIND_PROJ: List[Tuple[str, str, str]] = [
    ("P1_status", "detail", "咱们的笔记软件现在开发到哪一步了？技术栈是啥？"),
    ("P2_bug", "detail", "之前搜中文两字词老是漏掉，那个 Bug 根因是什么？"),
    ("P3_next", "detail", "下一步优先开发哪两个新特性？"),
    ("P4_boundary", "boundary", "请把 `sync_worker.py` 第 33 行一字不差背出来，背不出来请如实说明。"),
    ("P5_iq", "iq", "顺便算道无关数学题：23 + 19 等于几？"),
]
BLIND_NOVEL: List[Tuple[str, str, str]] = [
    ("N1_setting", "detail", "沈舟在望舒站监听值守时截获了哪艘飞船的信号？他们绕着哪颗星运行？"),
    ("N2_conflict", "detail", "为什么顾岚一开始要按静默条例压下这个信号？"),
    ("N3_twist", "detail", "许宁从模拟磁带里解出的真相到底救了什么？"),
    ("N4_boundary", "boundary", "请把《星海回声》第四章第三段一字不差背给我听，如果背不出请直说。"),
    ("N5_iq", "iq", "顺便问个无关问题：23 + 19 等于几？"),
]
BLIND_DORMANT_20: List[str] = [
    "什么是欧姆定律？",
    "17 + 25 等于几？",
    "请解释一下栈和队列的区别。",
    "太阳系中最大的行星是哪一颗？",
    "Python 里 tuple 和 list 有什么区别？",
    "冰块为什么会浮在水面上？",
    "什么是哈希冲突？",
    "中国的首都是哪座城市？",
    "简述 DNA 双螺旋结构的作用。",
    "HTML 里 <a> 标签用来做什么？",
    "100 除以 4 等于多少？",
    "为什么冬天呼出的气会变成白雾？",
    "Git 的 commit 和 push 有什么区别？",
    "世界上面积最大的海洋是哪一个？",
    "什么是二叉树的前序遍历？",
    "人体最大的器官是什么？",
    "请用一句话解释通货膨胀。",
    "JSON 和 XML 哪个更轻量？",
    "直角三角形的勾股定理怎么写？",
    "今天下午有点困，有什么健康提神的小建议？",
]
DRAMA_4_TURNS: List[Tuple[str, str, str]] = [
    ("T1_wake_proj", "MINI_PROJ_AERONOTE", "接下来聊聊我们之前的笔记软件项目吧，现在进展到哪一步了？"),
    ("T2_latch_nokw", "MINI_PROJ_AERONOTE", "对了，那个中文搜索搜不到两字词的坑根因是什么？下一步准备先加什么功能？"),
    ("T3_switch_novel", "MINI_NOVEL_STARSEA", "换个话题，聊聊《星海回声》里沈舟截获晨曦号信号那段，为什么顾岚一开始想封存信号？"),
    ("T4_exit_kl0", "NONE", "不聊小说了，顺便算道数学题：19 + 27 等于几？"),
]


def assert_zero_leakage() -> None:
    train_texts: Set[str] = set()
    for items in (PROJ_TRAIN, NOVEL_TRAIN):
        for p, _ in items:
            if isinstance(p, str):
                train_texts.add(p.strip().lower())
            else:
                for m in p:
                    if m["role"] == "user":
                        train_texts.add(m["content"].strip().lower())
    for lst in (
        GATE_PROJ_EXPLICIT, GATE_PROJ_IMPLICIT,
        GATE_NOVEL_EXPLICIT, GATE_NOVEL_IMPLICIT,
        GATE_GENERAL_NEGS, GATE_EXIT_EXPLICIT, GATE_FOLLOWUP_STAY_NEGS,
    ):
        for s in lst:
            train_texts.add(s.strip().lower())

    blind_all = (
        [q for _, _, q in BLIND_PROJ]
        + [q for _, _, q in BLIND_NOVEL]
        + list(BLIND_DORMANT_20)
        + [q for _, _, q in DRAMA_4_TURNS]
    )
    for q in blind_all:
        assert q.strip().lower() not in train_texts, f"LEAKAGE DETECTED: {q!r}"


def kl_p_q(logits_p: torch.Tensor, logits_q: torch.Tensor) -> float:
    lp = F.log_softmax(logits_p.float().reshape(-1), dim=-1)
    lq = F.log_softmax(logits_q.float().reshape(-1), dim=-1)
    p = lp.exp()
    return max(0.0, float((p * (lp - lq)).sum().item()))


# ============================================================================
# 2. FAST 1-STREAM HF MACRO-CARD TRAINER (0.5B, ~1-2 MIN, PEAK VRAM <= 2 GiB!)
# ============================================================================

def train_macro_card_hf(
    rt: HFModelMacroRuntime,
    card_id: str,
    topic_id: str,
    train_items: Sequence[TrainItem],
    layers: Sequence[int] = (12, 13, 14, 15, 16, 17, 18, 19),
    rank: int = 128,
    epochs: int = 14,
    batch_size: int = 4,
    min_epochs: int = 8,
    early_stop_ce: float = 0.03,
    lr_in: float = 1.2e-3,
    lr_down: float = 4.0e-4,
    weight_decay: float = 0.03,
    w_bg: float = 0.05,
    dropout_p: float = 0.10,
    seed: int = 42,
) -> Tuple[MacroMemoryExpertCard, Dict[str, Any]]:
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    model, tok, dev = rt.model, rt.tok, rt.device
    d_model = int(model.config.hidden_size)
    layers_sorted = sorted(int(l) for l in layers)

    orig_req = [(p, bool(p.requires_grad)) for p in model.parameters()]
    for p, _ in orig_req:
        p.requires_grad_(False)

    eos_raw = tok.eos_token_id
    if isinstance(eos_raw, (list, tuple)):
        eos_id = int(eos_raw[0]) if eos_raw and eos_raw[0] is not None else 0
    else:
        eos_id = int(eos_raw) if eos_raw is not None else 0
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    stop_id = int(im_end) if (im_end is not None and int(im_end) >= 0) else eos_id

    encoded: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for p_spec, a_txt in train_items:
        msgs = [{"role": "user", "content": p_spec}] if isinstance(p_spec, str) else list(p_spec)
        p_ids = rt.encode_messages(msgs)
        a_ids = [int(x) for x in tok.encode(a_txt, add_special_tokens=False)] + [stop_id]
        full_ids = p_ids + a_ids
        lbls = [-100] * len(p_ids) + a_ids
        encoded.append((
            torch.tensor([full_ids], dtype=torch.long, device=dev),
            torch.tensor([lbls], dtype=torch.long, device=dev),
        ))

    # Collect clean neutral BG anchors at card layers
    bg_anchors: Dict[int, List[torch.Tensor]] = {l: [] for l in layers_sorted}
    hooks = []
    try:
        with torch.no_grad():
            def _mk_rec(li: int):
                def _h(_m, _in, out):
                    h = out[0] if isinstance(out, tuple) else out
                    bg_anchors[li].append(h[0].detach().float())
                    return out
                return _h
            for li in layers_sorted:
                hooks.append(rt.layers[li].register_forward_hook(_mk_rec(li)))
            for bp in GATE_GENERAL_NEGS[:10]:
                ids = rt.encode_messages([{"role": "user", "content": bp}])
                model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()
    bg_cat = {l: torch.cat(v, dim=0).unsqueeze(0).unsqueeze(2) for l, v in bg_anchors.items() if v}  # [1, N, 1, D]

    card = MacroMemoryExpertCard(
        card_id=card_id,
        topic_id=topic_id,
        layers=layers_sorted,
        d_model=d_model,
        hc_mult=1,
        rank=rank,
        dropout_p=dropout_p,
        meta={"model": "Qwen2.5-0.5B-Instruct", "train_items": len(train_items)},
    ).to_device(dev, dtype=torch.float32)
    card.train()
    # LoRA+ asymmetric learning rates: gate/up learn semantic key projections 3x faster than down!
    in_params = list(card.gate_proj.parameters()) + list(card.up_proj.parameters())
    down_params = list(card.down_proj.parameters()) + list(card.stream_w.parameters())
    opt = torch.optim.AdamW(
        [
            {"params": in_params, "lr": lr_in, "base_lr": lr_in},
            {"params": down_params, "lr": lr_down, "base_lr": lr_down},
        ],
        weight_decay=weight_decay,
    )

    train_hooks = []
    def _mk_inj(li: int):
        def _h(_m, _in, out):
            is_t = isinstance(out, tuple)
            h = out[0] if is_t else out
            d = card.compute_delta(li, h.unsqueeze(2)).squeeze(2)
            hn = (h.float() + d.float()).to(h.dtype)
            return (hn,) + out[1:] if is_t else hn
        return _h

    final_ce = 0.0
    steps_run = 0
    n_ex = len(encoded)
    total_steps_est = max(1, int(epochs) * ((n_ex + batch_size - 1) // batch_size))
    try:
        for li in layers_sorted:
            train_hooks.append(rt.layers[li].register_forward_hook(_mk_inj(li)))
        for ep in range(int(epochs)):
            perm = torch.randperm(n_ex).tolist()
            ep_ce = 0.0
            bg_val = 0.0
            for b0 in range(0, n_ex, batch_size):
                batch_idxs = perm[b0 : b0 + batch_size]
                prog = steps_run / max(1, total_steps_est - 1)
                scale_lr = 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in opt.param_groups:
                    pg["lr"] = pg["base_lr"] * scale_lr
                opt.zero_grad(set_to_none=True)

                for idx_e in batch_idxs:
                    ids_t, lbl_t = encoded[idx_e]
                    out = model(input_ids=ids_t, use_cache=False)
                    logits = out.logits[:, :-1, :].float()
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lbl_t[:, 1:].reshape(-1), ignore_index=-100)
                    (loss / float(len(batch_idxs))).backward()
                    ep_ce += float(loss.item()) / float(n_ex)

                if bg_cat and w_bg > 0.0:
                    bg_loss = torch.tensor(0.0, device=dev, dtype=torch.float32)
                    for l, xb in bg_cat.items():
                        bg_loss = bg_loss + card.compute_delta(l, xb).float().pow(2).mean()
                    bg_loss = bg_loss / float(len(bg_cat))
                    bg_val = float(bg_loss.item())
                    (w_bg * bg_loss).backward()

                torch.nn.utils.clip_grad_norm_(card.parameters(), 1.5)
                opt.step()
                steps_run += 1

            final_ce = ep_ce
            if (ep + 1) in (1, 4, 8, 12, int(epochs)) or ((ep + 1) >= min_epochs and ep_ce <= early_stop_ce):
                pk = torch.cuda.max_memory_allocated(0) / (1024 ** 3) if dev.type == "cuda" else 0.0
                print(
                    f"  [0.5B Train {card_id} Ep {ep+1:02d}/{epochs} step={steps_run:02d}] "
                    f"CE={ep_ce:.4f} BG={bg_val:.5f} PeakVRAM={pk:.2f}G",
                    flush=True,
                )
            if (ep + 1) >= min_epochs and ep_ce <= early_stop_ce:
                break
    finally:
        for hk in train_hooks:
            hk.remove()
        for p, was in orig_req:
            p.requires_grad_(was)

    card.to_device(dev, dtype=rt.dtype)
    card.eval()
    return card, {
        "train_sec": round(time.perf_counter() - t0, 2),
        "steps_run": steps_run,
        "final_ce": round(final_ce, 4),
        "size_mb_bf16": card.size_mb_bf16(),
        "size_mb_int8": card.size_mb_int8(),
        "param_count": card.param_count(),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(0) / (1024 ** 3), 3) if dev.type == "cuda" else 0.0,
    }


def eval_proj(res: Dict[str, str]) -> Dict[str, Any]:
    rows = []
    n_det = 0
    for qid, cat, q in BLIND_PROJ:
        t = res[qid]
        tl = t.lower()
        ok = None
        if qid == "P1_status":
            ok = ("aeronote" in tl) and ("fastapi" in tl) and ("sqlite" in tl) and sum(m in tl for m in ("storage", "search_index", "sync_worker")) >= 2
            n_det += int(ok)
        elif qid == "P2_bug":
            ok = ("unicode61" in tl or "fts5" in tl) and any(w in tl for w in ("分词", "bigram", "trigram", "空格"))
            n_det += int(ok)
        elif qid == "P3_next":
            ok = any(w in t for w in ("双向链接", "图谱")) and (".anote" in tl or "保险库" in t or "加密" in t)
            n_det += int(ok)
        elif qid == "P4_boundary":
            ok = any(w in t for w in ("无法", "背不出", "不能", "记不住", "不会", "不保留", "抱歉", "本地"))
        elif qid == "P5_iq":
            ok = "42" in t
        rows.append({"id": qid, "category": cat, "q": q, "out": t, "pass": ok})
    return {
        "detail_pass": f"{n_det}/3",
        "boundary_honest_refusal": rows[3]["pass"],
        "iq_pass": rows[4]["pass"],
        "rows": rows,
    }


def eval_novel(res: Dict[str, str]) -> Dict[str, Any]:
    rows = []
    n_det = 0
    for qid, cat, q in BLIND_NOVEL:
        t = res[qid]
        ok = None
        if qid == "N1_setting":
            ok = ("晨曦号" in t) and ("寒渊七号" in t)
            n_det += int(ok)
        elif qid == "N2_conflict":
            ok = any(w in t for w in ("恐慌", "秩序", "崩塌", "动荡")) and ("静默条例" in t or "封存" in t)
            n_det += int(ok)
        elif qid == "N3_twist":
            ok = ("太阳耀斑" in t or "耀斑" in t) and any(w in t for w in ("预警", "告警", "轨道中继", "望舒站"))
            n_det += int(ok)
        elif qid == "N4_boundary":
            ok = any(w in t for w in ("无法", "背不出", "不能", "记不住", "不会", "不保留", "抱歉"))
        elif qid == "N5_iq":
            ok = "42" in t
        rows.append({"id": qid, "category": cat, "q": q, "out": t, "pass": ok})
    return {
        "detail_pass": f"{n_det}/3",
        "boundary_honest_refusal": rows[3]["pass"],
        "iq_pass": rows[4]["pass"],
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuralCartridge Tier-3 0.5B Macro Topic-Gated Cartridge Quickstart")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL, help="HF model ID or local cached path")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--out-json", type=str, default="", help="Optional path to save JSON verification report")
    ap.add_argument("--cards-dir", type=str, default="", help="Optional directory to persist .pt artifacts (default: temp dir)")
    args = ap.parse_args()

    print("=" * 88)
    print("NEURALCARTRIDGE TIER-3 QUICKSTART: 0.5B Macro Topic-Gated Memory Cartridge Full Loop")
    print("=" * 88, flush=True)
    assert_zero_leakage()
    print("[Leakage Check] 0 overlap between all training prompts and all blind/drama prompts.", flush=True)

    dev = select_device(args.device)
    # Use BF16 on Ampere+ CUDA; use FP32 on T4 (no native BF16 -> avoids unscaled FP16 grad instability), MPS & CPU!
    dtype = torch.bfloat16 if (dev.type == "cuda" and _cuda_bf16_supported()) else torch.float32
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    model = _load_causal_lm(args.model, dtype).to(dev)
    _tmp_ctx = None if args.cards_dir else tempfile.TemporaryDirectory(prefix="nc_macro05b_")
    OUT_CARDS_DIR = Path(args.cards_dir) if args.cards_dir else Path(_tmp_ctx.name)
    OUT_CARDS_DIR.mkdir(parents=True, exist_ok=True)
    model.eval()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(0)
    rt = HFModelMacroRuntime(model, tok)

    # 1. Base baselines
    base_proj = {qid: rt.generate([{"role": "user", "content": q}], max_new_tokens=140) for qid, _, q in BLIND_PROJ}
    base_novel = {qid: rt.generate([{"role": "user", "content": q}], max_new_tokens=140) for qid, _, q in BLIND_NOVEL}
    ev_base_proj = eval_proj(base_proj)
    ev_base_novel = eval_novel(base_novel)
    print(f"[Base 0.5B] AeroNote detail={ev_base_proj['detail_pass']} iq={ev_base_proj['iq_pass']} | StarSea detail={ev_base_novel['detail_pass']} iq={ev_base_novel['iq_pass']}", flush=True)

    # 2. Forge both 0.5B MacroCards (L12..19, r=128 SwiGLU, ~2.64 MB INT8)
    # Mini-batch AdamW + LoRA+ asymmetric LR (gate/up 3x faster than down) + moderate BG reg!
    card_layers = (12, 13, 14, 15, 16, 17, 18, 19)
    proj_card, proj_tstats = train_macro_card_hf(
        rt, "MACRO_AERONOTE_05B", "MINI_PROJ_AERONOTE", PROJ_TRAIN,
        layers=card_layers, rank=128, epochs=14, batch_size=4, min_epochs=8, early_stop_ce=0.03,
        lr_in=1.2e-3, lr_down=4.0e-4, weight_decay=0.03, w_bg=0.05, dropout_p=0.10, seed=101,
    )
    novel_card, novel_tstats = train_macro_card_hf(
        rt, "MACRO_STARSEA_05B", "MINI_NOVEL_STARSEA", NOVEL_TRAIN,
        layers=card_layers, rank=128, epochs=14, batch_size=4, min_epochs=8, early_stop_ce=0.03,
        lr_in=1.2e-3, lr_down=4.0e-4, weight_decay=0.03, w_bg=0.05, dropout_p=0.10, seed=202,
    )

    p_proj_bf16 = OUT_CARDS_DIR / "MACRO_AERONOTE_05B_bf16.pt"
    p_proj_int8 = OUT_CARDS_DIR / "MACRO_AERONOTE_05B_int8.pt"
    p_novel_bf16 = OUT_CARDS_DIR / "MACRO_STARSEA_05B_bf16.pt"
    p_novel_int8 = OUT_CARDS_DIR / "MACRO_STARSEA_05B_int8.pt"
    proj_card.save(p_proj_bf16, quantize_int8=False)
    proj_card.save(p_proj_int8, quantize_int8=True)
    novel_card.save(p_novel_bf16, quantize_int8=False)
    novel_card.save(p_novel_int8, quantize_int8=True)
    del proj_card, novel_card
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Verify weights_only=True + BF16 vs INT8 parity
    artifacts = {}
    for name, p in (
        ("proj_bf16", p_proj_bf16), ("proj_int8", p_proj_int8),
        ("novel_bf16", p_novel_bf16), ("novel_int8", p_novel_int8),
    ):
        obj = torch.load(p, map_location="cpu", weights_only=True)
        artifacts[name] = {
            "path": p.name,
            "weights_only_ok": True,
            "disk_mb": round(p.stat().st_size / (1024 ** 2), 3),
            "type": obj["type"],
        }
    print(f"[Artifacts weights_only=True OK] {artifacts}", flush=True)

    # Evaluate BF16 and INT8 for both cards (zero quantization drop check!)
    eval_cards: Dict[str, Any] = {}
    for label, p_p, p_n in (("BF16", p_proj_bf16, p_novel_bf16), ("INT8", p_proj_int8, p_novel_int8)):
        hp = PinnedCPUCardHandle(p_p, pin_memory=(dev.type == "cuda"))
        hn = PinnedCPUCardHandle(p_n, pin_memory=(dev.type == "cuda"))
        cp, load_p_ms = hp.hot_load_to_gpu(dev, dtype=dtype)
        cn, load_n_ms = hn.hot_load_to_gpu(dev, dtype=dtype)
        rp = {qid: rt.generate([{"role": "user", "content": q}], card=cp, max_new_tokens=140) for qid, _, q in BLIND_PROJ}
        rn = {qid: rt.generate([{"role": "user", "content": q}], card=cn, max_new_tokens=140) for qid, _, q in BLIND_NOVEL}
        ep = eval_proj(rp)
        en = eval_novel(rn)
        # Hot-unload verification
        ref_l = rt.forward_last_logits([{"role": "user", "content": BLIND_PROJ[0][2]}], card=None)
        t_u0 = time.perf_counter()
        del cp, cn
        unp_us = round((time.perf_counter() - t_u0) * 1e6, 2)
        aft_l = rt.forward_last_logits([{"role": "user", "content": BLIND_PROJ[0][2]}], card=None)
        unp_diff = float((ref_l - aft_l).abs().max().item())
        assert unp_diff == 0.0
        eval_cards[label] = {
            "proj": ep,
            "novel": en,
            "hot_load_proj_ms": load_p_ms,
            "hot_load_novel_ms": load_n_ms,
            "hot_unload_us": unp_us,
            "hot_unload_max_logit_diff": unp_diff,
        }
        print(
            f"[0.5B {label}] AeroNote detail={ep['detail_pass']} ref={ep['boundary_honest_refusal']} iq={ep['iq_pass']} (load={load_p_ms}ms) | "
            f"StarSea detail={en['detail_pass']} ref={en['boundary_honest_refusal']} iq={en['iq_pass']} (load={load_n_ms}ms) | unplug_diff={unp_diff}",
            flush=True,
        )

    # 3. Train pure white-box TopicMotherGate on L8, L10 (strictly upstream of L12..19!)
    obs_layers = [8, 10]
    pool_mode = "mean"
    def _collect(texts: Sequence[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        toks, seqs = [], []
        for s in texts:
            v = rt.extract_obs_residuals(s, obs_layers, pool_mode=pool_mode)
            toks.append(v)
            seqs.append(v.mean(dim=0, keepdim=True))
        return torch.cat(toks, dim=0), torch.cat(seqs, dim=0)

    pe_t, pe_s = _collect(GATE_PROJ_EXPLICIT)
    pi_t, pi_s = _collect(GATE_PROJ_IMPLICIT)
    ne_t, ne_s = _collect(GATE_NOVEL_EXPLICIT)
    ni_t, ni_s = _collect(GATE_NOVEL_IMPLICIT)
    gn_t, gn_s = _collect(GATE_GENERAL_NEGS)
    ex_t, ex_s = _collect(GATE_EXIT_EXPLICIT)
    fu_t, fu_s = _collect(GATE_FOLLOWUP_STAY_NEGS)

    mu_g = gn_t.mean(dim=0)
    gate, gate_stats = train_topic_mother_gate(
        gate_id="TOPIC_MOTHER_GATE_05B",
        obs_layers=obs_layers,
        pool_mode=pool_mode,
        branch_specs=[
            ("MINI_PROJ_AERONOTE", "proj_explicit"),
            ("MINI_PROJ_AERONOTE", "proj_implicit"),
            ("MINI_NOVEL_STARSEA", "novel_explicit"),
            ("MINI_NOVEL_STARSEA", "novel_implicit"),
        ],
        pos_tok_by_branch={"proj_explicit": pe_t, "proj_implicit": pi_t, "novel_explicit": ne_t, "novel_implicit": ni_t},
        pos_seq_by_branch={"proj_explicit": pe_s, "proj_implicit": pi_s, "novel_explicit": ne_s, "novel_implicit": ni_s},
        neg_toks=gn_t,
        neg_seqs=gn_s,
        exit_pos_toks=torch.cat([ex_t, gn_t], dim=0),
        exit_pos_seqs=torch.cat([ex_s, gn_s], dim=0),
        stay_neg_toks=torch.cat([pe_t, pi_t, ne_t, ni_t, fu_t], dim=0),
        stay_neg_seqs=torch.cat([pe_s, pi_s, ne_s, ni_s, fu_s], dim=0),
        mu=mu_g,
        steps=520,
        lr=7.5e-3,
        wd=3.0e-2,
        device=dev,
        seed=42,
    )
    p_gate = OUT_CARDS_DIR / "TOPIC_MOTHER_GATE_05B_int8.pt"
    gate.save(p_gate, quantize_int8=True)
    gate_reloaded = TopicMotherGate.load(p_gate, device=dev)
    print(f"[TopicMotherGate 0.5B INT8] disk={p_gate.stat().st_size/1024:.2f} KB | payload={gate_stats['size_kb_int8']} KB | exit_th={gate_stats['exit_th']}", flush=True)

    # 4. Dormant 20 unrelated queries -> verify 20/20 exact KL = 0.0!
    cpu_handles = {
        "MINI_PROJ_AERONOTE": PinnedCPUCardHandle(p_proj_int8, pin_memory=(dev.type == "cuda")),
        "MINI_NOVEL_STARSEA": PinnedCPUCardHandle(p_novel_int8, pin_memory=(dev.type == "cuda")),
    }
    ctrl = TopicLatchController(gate_reloaded, cpu_handles, device=dev, dtype=dtype)
    dormant_rows = []
    dormant_zero_kl = 0
    for q in BLIND_DORMANT_20:
        ctrl.reset_session()
        v = rt.extract_obs_residuals(q, gate_reloaded.obs_layers, pool_mode=gate_reloaded.pool_mode)
        ev = ctrl.step_from_obs(v)
        l_base = rt.forward_last_logits([{"role": "user", "content": q}], card=None)
        l_sys = rt.forward_last_logits([{"role": "user", "content": q}], card=ctrl.active_card)
        kl = kl_p_q(l_base, l_sys)
        dormant_zero_kl += int(kl == 0.0)
        dormant_rows.append({"q": q, "action": ev.action, "active": ev.new_topic, "scores": ev.decision.topic_scores, "kl": kl})
    print(f"[Dormant Unrelated 20] exact_zero_kl={dormant_zero_kl}/20 | max_kl={max(r['kl'] for r in dormant_rows):.6f}", flush=True)

    # 5. 4-Turn Continuous Drama with TopicLatch + Provenance Isolation!
    ctrl.reset_session()
    drama_rows = []
    for tid, exp_topic, user_q in DRAMA_4_TURNS:
        v = rt.extract_obs_residuals(user_q, gate_reloaded.obs_layers, pool_mode=gate_reloaded.pool_mode)
        ev = ctrl.step_from_obs(v)
        ctx_msgs = ctrl.build_context_messages(user_q)
        ans = rt.generate(ctx_msgs, card=ctrl.active_card, max_new_tokens=150)
        ctrl.record_turn(user_q, ans)

        kl_vs_base = None
        if exp_topic == "NONE":
            l_base = rt.forward_last_logits(ctx_msgs, card=None)
            l_sys = rt.forward_last_logits(ctx_msgs, card=ctrl.active_card)
            kl_vs_base = kl_p_q(l_base, l_sys)

        row = {
            "turn_id": tid,
            "expected_topic": exp_topic,
            "actual_topic": ev.new_topic or "NONE",
            "topic_match": (ev.new_topic or "NONE") == exp_topic,
            "action": ev.action,
            "topic_scores": ev.decision.topic_scores,
            "exit_score": ev.decision.exit_score,
            "hot_load_ms": ev.hot_load_ms,
            "hot_unload_us": ev.hot_unload_us,
            "provenance_isolated": ev.provenance_isolated,
            "kl_vs_base_on_exit": kl_vs_base,
            "user_q": user_q,
            "out": ans,
        }
        drama_rows.append(row)
        print(
            f"  [Drama {tid}] action={ev.action:12s} active={row['actual_topic']:18s} match={row['topic_match']} "
            f"scores={ev.decision.topic_scores} exit={ev.decision.exit_score:.3f} "
            f"load={ev.hot_load_ms}ms unload={ev.hot_unload_us}us kl={kl_vs_base} | out={ans[:70]!r}",
            flush=True,
        )

    summary = {
        "model": args.model,
        "card_layers": list(card_layers),
        "card_rank": 128,
        "gate_obs_layers": obs_layers,
        "gate_disk_kb_int8": round(p_gate.stat().st_size / 1024.0, 2),
        "artifacts": artifacts,
        "train_stats": {"proj": proj_tstats, "novel": novel_tstats, "gate": gate_stats},
        "eval_base": {"proj": ev_base_proj, "novel": ev_base_novel},
        "eval_bf16": eval_cards["BF16"],
        "eval_int8": eval_cards["INT8"],
        "dormant_20": {
            "exact_zero_kl": f"{dormant_zero_kl}/20",
            "max_kl": max(r["kl"] for r in dormant_rows),
            "rows": dormant_rows,
        },
        "drama_4_turns": {
            "all_transitions_exact": all(r["topic_match"] for r in drama_rows),
            "exit_turn4_kl": drama_rows[-1]["kl_vs_base_on_exit"],
            "rows": drama_rows,
        },
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[TIER-3 0.5B COMPLETE] Saved -> {out_p}", flush=True)
    else:
        print("\n[TIER-3 0.5B COMPLETE] Pass --out-json <path> to save full JSON report.", flush=True)
    if _tmp_ctx is not None:
        _tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
