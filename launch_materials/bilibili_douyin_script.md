# B 站 / 抖音实机演示视频分镜脚本（NeuralCartridge v3.0: AI 心智插槽全栈实测，全口径对齐原始 JSON）

**建议标题**：
- B 站：`像插游戏卡一样给 AI 装记忆！跨模型迁移 + 47 卡并发总线 + 边聊边写活记忆 + 62 Hz 真 3D 机械臂急停（NeuralCartridge v3.0 · 8 GB 显存即可运行开源）`
- 抖音/视频号：`10-12 秒给 AI 现场印专属神经暗号！47 卡并发零干扰、边聊边记拔卡微秒失忆，8 GB 显存就能跑通 748B 和 3D 机械臂急停！`

---

## 分镜节奏（总时长建议 4 分 00 秒 - 5 分 00 秒）

### 00:00 - 00:50 | 开场实机：NeuralCartridge Studio 插卡秒变 + 10-12 秒现场印神经暗号 + 真 3D 机械臂 62 Hz 急停
- **画面**：先切 `console/server.py` 神经卡带机 v3.0 界面（空槽裸聊 → 插卡变身赛博程序员 `UNIT-404` / 温柔母亲 / 活记忆卡边聊自由句式自动写槽与原地覆盖、拔卡即忘 / 多卡总线同插 `L0+L2+L4` / 输入自定义暗号 `天王盖地虎` 10.1 秒现场印卡 → 错码拦截、输暗号解锁、拔卡微秒归零），紧接切 [`demo_embodied_3d_hazard_estop.mp4`](../assets/demo_embodied_3d_hazard_estop.mp4) 与 [`fig5`](../assets/fig5_embodied_pi05_cartridges.png)（标注 `Physical Intelligence pi0.5 | 真 3D MuJoCo 视觉入侵方块 | 8 GB 显存可运行 5.67 GiB`）。
- **口播**：
  > 像插红白机游戏卡一样，给冻结的 AI 大模型和 3D 机械臂直接热插拔「记忆、规则、密码锁、人格、话题大卡和紧急制动」：原模型权重纹丝不动，休眠态精确 `KL = 0.0`，拔卡微秒复原，全部基准均可在 8 GB 显存内运行（35B/748B 配合主机内存流式）！
  > 现场演示 NeuralCartridge Studio v3.0：输入你自己的暗号，10 到 12 秒在冻结基座上压出一张纯张量神经密码锁（零外置 `if/else`）；还能打开活记忆卡边聊自由句式自动写槽、原地覆盖旧记忆、一键拔卡失忆，或者切到多卡总线模式同时挂载密码锁、事实卡与人格卡并独立微秒拔卡。
  > 再看具身实机：MuJoCo 3D 桌面放入真实透视与遮挡的 **3D `mocap` 视觉入侵方块（`contype=0`）**，仅 **4.0 KB** 的 `Pre-LM SigLIP` 视觉卡以 **`62.2 Hz`（`16.1 ms/步`，比深层快 `12.2 倍`）** 监控主镜头：4 个未见场景安全局 **`0/528` 零误触、轨迹漂移精确 `0.0 m`**，危险局检出 `192/200`（未遮挡 3 场景 `50/50` 零延迟、遮挡场景 `T1 ep0` 延迟 7 步），均减速 **`-89.9%`** 且 **`4/4` 自主恢复**；`12.0 KB` 动态目标切换卡在偏移指令下 **`3/3`** 精准改抓奶油奶酪且对照精确 `0.0`。

### 00:50 - 02:15 | v3.0 三大核心升级：跨模型罗塞塔桥（exp16）+ 47 卡并发神经总线（exp17）+ 在线活记忆卡（exp18）
- **画面**：依次切入 [`fig8_cross_model_rosetta_transfer.png`](../assets/fig8_cross_model_rosetta_transfer.png)、[`fig9_cartridge_bus_os.png`](../assets/fig9_cartridge_bus_os.png) 与 [`fig10_online_living_memory.png`](../assets/fig10_online_living_memory.png)。
- **口播**：
  > v3.0 这次补齐了卡带体系最关键的三块拼图：
  > 1. **跨模型罗塞塔迁移（`exp16`，0.5B Dense 跨 70 倍参数和异词表到 35B MoE）**：只用 300 条中立锚点离线拟合线性桥。0 目标样本、0 步反传把 0.5B 医疗安全门控直插进 35B，盲测达 **`AUROC = 1.0000`**（固定阈值 `7/8`、`0/34` 误触，拔卡 `4.4 us -> KL = 0.0`）；`MODE_STRICT_JSON_V2` 在 35B 上 3 步压到 `CE = 0.0175`（`8/8`），比从零冷启低 `6.65 倍`，比 1:1 同范数随机带符号置换正交桥低 `5.08 倍`（我们也坦诚披露了双语高熵人格的基座先验差边界）。
  > 2. **多卡并发零干涉神经仲裁总线（`exp17`，47 卡同插）**：把密码锁、医疗护盾、43 张事实卡、JSON 和人格全塞进去，Naive 直接相加大面积失效（锁、护盾、事实全归零，休眠 45 卡 `KL = 7.99`）。`CartridgeBus` 用纯张量优先级否决 + 无分支 Gram-Schmidt 正交投影 + `0.89 ms/卡` 的 `L16` 预感走廊护盾，把 35B 47 卡栈拉回 `6/6` 锁、`6/6` 医疗护盾、`6/10` 整词事实（100% 追平单卡上限）、`3/3` IQ、`4/4` JSON+答对，45 张条件卡休眠精确 **`KL = 0.000000`**，单卡拔除 `5.1 us`，解码仲裁仅 `81.1 us/层`。
  > 3. **边聊边写在线活记忆卡（`exp18`，`v3.0.1`）**：80 轮真实生活/工作混合对话（`76.25%` 闲聊 + 12 初始事实 + 5 次中途修改 + 2 次强化），主对话流统一阈值下的因果在线筛在 0.5B 与 35B 上均滤除 **`61/61 (100%)`** 闲聊轮，流式召回 0.5B `19/19`、35B `18/19`（双模型 `k=19` 等预算召回均为 `19/19`）；白盒 INT8 `ValueRoleProbe` 在完全相同的主阈值下将 24 轮未见自由句式（句尾附言、句中、倒装、中文）目标值抽取从旧版 `0/12` 提至双模型 **`12/12 (100%)`**；双深度 `L0-JL(128B) + L_obs` 几何原地覆写把旧值幽灵误差从 Append-Only 的 `40%-80%` 压到 **`0.0%`**。清空全部聊天记录（`0` 上下文、`0` RAG）盲测：0.5B 仅 `63.33 KB`（`11/12`，较原生 KV 小 `536 倍`、TTFT 快 `20.45 倍`），35B 仅 `127.39 KB`（直答 `10/12` 零否定误判、改写 `9/12`，较原生 80 轮 KV 缩小 `468-1,873 倍`、TTFT 快 `2.62 倍`），一键拔卡 `44.9-135.1 us` 归零失忆（私域泄露 `0/12`）。

### 02:15 - 03:20 | 三层记忆底座（Tier 1-3：748B 事实卡、长文压卡、SiLU 胶囊与 9 MB 宏观主题大卡）
- **画面**：依次切入 [`fig2_bare_concurrent_and_deadzone.png`](../assets/fig2_bare_concurrent_and_deadzone.png)、[`fig6_true_longdoc_memory_cartridge.png`](../assets/fig6_true_longdoc_memory_cartridge.png)、[`fig3_layered_relay_and_stress.png`](../assets/fig3_layered_relay_and_stress.png) 与 [`fig7_macro_topic_cartridge.png`](../assets/fig7_macro_topic_cartridge.png)。
- **口播**：
  > 底层三层记忆金字塔同样全量实证：
  > - **Tier-1（零反向传播）**：双门控 `G_ent ∩ G_rel` + INT8 秩-1，DeepSeek-748B 单卡仅 `10.03 KB`（`20/20` 兄弟 `KL=0`），`26,589` 词元原创长文压成 `71.82 KB` 单文件（比原 `.txt` 小 `2.05 倍`，`42/42` 精确 `KL=0`）。
  > - **Tier-2（`96-321 KB INT8`，空系统提示词）**：JSON `8/8`、代码 `6/6`、医疗护栏 `8/8`（`34/34 KL=0`）、`123456` 多轮神经密码锁与双语人格，BF16/INT8 零掉点。
  > - **Tier-3（`9.05 MB INT8` 话题大卡 + `22 KB` 纯神经门控）**：休眠 `0 MB` 显存、`40/40 KL=0`、`4/4` 多话题状态流转，8 GB 流式对比 `18,476` 词元噪声长上下文首字提速 `93.4 倍`（`3.74 s` vs `349.3 s`）。

### 03:20 - 04:05 | 2 分钟 0.5B 上手 + 诚实边界与开源地址
- **画面**：终端演示 `scripts/compare_05b_baselines.py`、`scripts/quickstart_macro_card_05b.py` 与 `console/server.py --model small_hf`，最后定格 [`fig4_8gb_vram_footprint.png`](../assets/fig4_8gb_vram_footprint.png) 与 GitHub 主页（`Apache-2.0`、`alicearchivex@gmail.com`）。
- **口播**：
  > 没大显卡也能 2 分钟亲手验真：仓库自带公开 `Qwen2.5-0.5B` 四路线横评、Tier-3 大卡演示、Colab Notebook 与安全加固版 NeuralCartridge Studio v3.0。全部原始 JSON 日志和实测边界（受控 Schema `G_rel`、Tier-3 策展蒸馏与有损漂移、35B `exp16` 人格先验差、`exp17` MoE 批次抖动与 `L3>L4` 权衡、`exp18` 35B `F10` 词表碰撞 / `F02`/`F03` 读出边界与自由句式 `5/8` 盲答上限、`contype=0` 3D 遮挡延迟）均在 README 里坦诚公开，欢迎复现和指正！
