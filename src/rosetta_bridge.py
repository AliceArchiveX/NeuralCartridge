# -*- coding: utf-8 -*-
"""Cross-Model Residual Rosetta Bridge for NeuralCartridge (`A <-> B`).

Enables offline, task-free residual-stream alignment and cartridge transfer across
architecturally distinct frozen models with different hidden dimensions, layer depths,
Hyper-Connection stream counts (`hc=1 <-> hc=4`), and vocabularies, using strictly
neutral bilingual anchors and pure-tensor `weights_only=True` serialization.

Core components:
  1. Neutral bilingual anchor suite (`360` anchors: `300 fit / 60 val` across `raw`,
     `chat_prompt`, and `chat_decode` regimes) with automated zero-leakage assertions.
  2. Exact Linear CKA (combined and within-regime centered) for cross-layer matching.
  3. Scale-invariant K-fold CV Ridge (`W_A2B`, `W_B2A`), Rectangular Orthogonal Procrustes
     (`Q @ Q.T == I`), Unit-Sphere gate bridges, and 4-stream write operators.
  4. Zero-shot neutral-anchor variance calibration (`std_A / std_B` + neutral mean
     alignment) to correct bridge shrinkage without any target task samples.
  5. Algebraic translators for linear gates, steering directions, and nonlinear `SiLU`
     behavior capsules, plus a norm-matched random orthogonal bridge control.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================================
# 1. STRICTLY NEUTRAL BILINGUAL ANCHOR CORPUS (300 FIT + 60 VAL, ZERO LEAKAGE)
# ============================================================================

@dataclass(frozen=True)
class AnchorItem:
    aid: str
    regime: str        # "raw" | "chat_prompt" | "chat_decode"
    split: str         # "fit" | "val"
    lang: str          # "en" | "zh"
    text: str
    asst_prefix: str = ""


_RAW_EN_60: List[str] = [
    "Morning mist slowly lifted above the quiet valley as sunlight reached the",
    "Clay pottery hardens permanently when fired inside a high-temperature ceramic",
    "Migratory songbirds rely on Earth's magnetic field and star patterns during",
    "Fresh sourdough bread develops its tangy flavor through natural wild yeast",
    "Suspension bridges distribute heavy roadway loads across thick braided steel",
    "Deep ocean currents circulate warm tropical water toward colder polar",
    "Beekeepers inspect wooden hive frames carefully during warm spring",
    "Acoustic guitars produce resonant tones when plucked strings vibrate the hollow",
    "Glacial valleys typically display a broad U-shaped profile carved slowly by",
    "Glassmakers shape molten silica sand using long metal blowpipes and wooden",
    "Rainforest canopies shield the shaded forest floor from intense midday",
    "Astronomers measure parallax angles to estimate distances to nearby",
    "Cast iron skillets retain steady cooking heat far longer than thin aluminum",
    "Coastal lighthouses emit rhythmic beams across foggy harbor entrances to guide",
    "Cotton fibers are spun into fine threads before being woven on mechanical",
    "Coral reefs support dense marine biodiversity along shallow sunlit",
    "Wind turbines convert moving air streams into alternating electrical",
    "Botanical gardens catalog rare alpine ferns alongside arid succulent",
    "Mechanical wristwatches regulate timekeeping with a coiled mainspring and tiny",
    "Paper mills pulp recycled wood fibers into smooth sheets ready for",
    "Mountain hikers pack layered wool garments to stay warm when evening",
    "Olive orchards thrive across rocky hillside terraces with dry summer",
    "Hydraulic brakes amplify gentle pedal pressure through incompressible fluid",
    "Symphony orchestras tune every instrument to a steady oboe reference",
    "Compost heaps break down fallen autumn leaves into rich organic garden",
    "Tidal marshes filter sediment and shelter juvenile fish along sheltered",
    "Carpenters plane rough timber boards until the grain feels smooth and",
    "Meteorologists track falling barometric pressure to forecast approaching",
    "Espresso machines force hot pressurized water rapidly through finely ground",
    "Solar panels generate direct electric current whenever photons strike silicon",
    "Archivists store fragile parchment manuscripts inside climate-controlled",
    "Locomotives pull heavy freight cars across steep mountain passes using",
    "Cinnamon bark is harvested and dried into tightly curled aromatic",
    "Ball bearings reduce sliding friction between rotating steel shafts and",
    "Prairie grasses grow deep fibrous roots that anchor fertile topsoil against",
    "Sailboats tack diagonally into headwinds by trimming their canvas",
    "Thermostats switch household furnaces off once indoor room temperature reaches",
    "Stone masons cut interlocking granite blocks to build durable retaining",
    "Bumblebees transfer golden pollen between blooming clover blossoms while",
    "Submarine cables carry international fiber-optic internet traffic across deep",
    "Dry-stone walls endure centuries of winter frost without using any mortar",
    "Pianists vary tonal dynamics by adjusting the downward velocity of each",
    "Sand dunes migrate gradually downwind as dry quartz grains bounce across",
    "Fermentation tanks convert crushed grape juice into crisp dry table",
    "Geothermal plants tap underground steam reservoirs to spin power",
    "Linen fabric breathes comfortably during humid afternoons because flax fibers",
    "Observatory domes rotate smoothly so mirrors can track celestial targets",
    "Waterwheels once powered flour mills along fast-flowing countryside",
    "Canoeists steer calmly through gentle river bends with rhythmic paddle",
    "Cedar shingles weather gradually into a silvery gray patina under coastal",
    "Digital cameras focus incoming scene light onto rectangular CMOS image",
    "Orchard farmers prune dormant fruit branches in late winter to encourage",
    "Snowshoes spread a walker's weight over wider area to prevent sinking into",
    "Bookbinders stitch folded paper signatures neatly along a reinforced cloth",
    "Copper roofs gradually develop a protective green verdigris coating when",
    "Kites climb steadily in brisk coastal breezes once the tether line pulls",
    "Sieve meshes separate coarse gravel pebbles from fine washed construction",
    "Violin bows glide smoothly across strings after players rub pine rosin onto",
    "Canyon walls reveal horizontal sedimentary rock layers deposited over vast",
    "Greenhouses extend local growing seasons by trapping daytime solar warmth",
]

_RAW_ZH_60: List[str] = [
    "清晨的薄雾缓缓散去，第一缕阳光洒在安静的梯田与",
    "手工陶器在高温窑炉中经过长时间烧制后会变得坚硬而",
    "候鸟每年秋季都会沿着固定的迁徙路线飞往气候温暖的",
    "面团在适宜的温度下经过酵母发酵会变得蓬松柔软并散发出",
    "古老的石拱桥依靠精确契合的石块将桥面重量均匀分散到",
    "洋流不仅调节沿海地区的气温变化，还为渔场带来丰富的",
    "养蜂人通常在花期到来之前检查蜂箱结构并清理多余的",
    "木吉他共鸣箱能够放大琴弦振动所产生的清脆音色与",
    "冰川在漫长地质年代里缓慢移动，在山谷中刻蚀出宽阔的",
    "吹制玻璃工匠利用长管将炽热的玻璃液塑造成晶莹剔透的",
    "茂密的林冠层阻挡了大部分烈日直射，使林下地表保持湿润和",
    "天文学家通过观测恒星的视差变化来推算遥远天体与地球的",
    "厚底铸铁锅受热均匀且蓄热能力强，非常适合慢火炖煮各类",
    "海边灯塔在浓雾弥漫的夜晚发出规律闪烁的光束，为航船指明",
    "棉花纤维经过梳理和纺纱之后，在织布机上交错编织成透气的",
    "浅海珊瑚礁为成千上万种热带鱼类和贝类提供了安全的栖息",
    "风力发电机依靠叶片捕捉气流能量，再通过传动装置转化为",
    "植物园的温室里精心栽培着来自高山与湿地的多样珍稀",
    "机械手表依靠发条释放的弹性势能驱动精密齿轮组持续",
    "造纸工坊将木浆与回收纤维混合压榨，烘干后制成平整光滑的",
    "徒步旅行者在山区往往采用多层穿衣法，以便应对昼夜温差与",
    "橄榄树根系发达且耐旱，能够在砾石较多的向阳山坡上茁壮",
    "液压制动系统利用密闭管路中的液体压强把踏板力量放大并",
    "交响乐团演出前都会以双簧管发出的标准音高为基准统一",
    "落叶与厨余蔬果在堆肥箱里经微生物分解，逐渐变成疏松肥沃的",
    "河口湿地能够有效过滤水中泥沙，并为幼鱼和水鸟提供天然",
    "木匠使用手刨反复修整原木表面，直至呈现出细腻柔和的",
    "气象观测站持续记录气压与湿度波动，从而提前预判即将到来的",
    "意式浓缩咖啡机借助高压热水迅速萃取细磨咖啡粉中的浓郁",
    "屋顶光伏板在晴朗白天将太阳辐射直接转化为可供日常使用的",
    "档案馆工作人员将珍贵古籍妥善安放在恒温恒湿的无酸盒中以",
    "货运列车依靠强劲的牵引动力沿着盘山铁路稳步翻越陡峭的",
    "桂皮剥离晒干后会自然卷成筒状，常在炖菜与烘焙中增添温暖",
    "滚珠轴承把轴与壳体之间的滑动摩擦转化为滚动摩擦，大幅",
    "草原禾本科植物拥有深厚的须根网络，可以牢牢固定表层土壤",
    "帆船逆风航行时通过不断调整帆面角度并采用之字形路线稳步",
    "室内温控器在监测到房间达到设定温度后会自动暂停暖气",
    "石匠仔细修整花岗岩棱角，让每一块墙石严丝合缝地咬合在",
    "大黄蜂在三叶草花丛间往返采蜜，顺带完成植物授粉与",
    "海底光缆横跨大洋海床，承担着全球绝大多数高速数据与",
    "干砌石墙无需水泥砂浆也能历经数百年风霜而依然稳固地",
    "钢琴演奏者通过控制指尖触键的力度与速度来展现丰富细腻的",
    "沙漠中的新月形沙丘在常年定向风的推动下会沿着下风向缓慢",
    "不锈钢发酵罐精确控制温度，使葡萄汁平稳转化为果香清冽的",
    "地热电站抽取地下深处的高温蒸汽推动汽轮机旋转，从而稳定",
    "亚麻布料纤维中空透气，在潮湿闷热的夏日穿着格外清爽",
    "天文台圆顶能够随着望远镜指向平稳旋转，避免强风与杂散光",
    "旧式水车借助溪流落差缓缓转动，为山村磨坊提供源源不断的",
    "独木舟划手在平缓河湾处轻巧调整桨叶入水角度，使船身保持",
    "雪松木瓦历经多年日晒雨淋后会逐渐泛出古朴淡雅的银灰色",
    "数码相机镜头将景物光线准确聚焦在感光元件表面以记录清晰",
    "果农会在冬季休眠期修剪过密枝条，好让来年春天的果树获得",
    "雪鞋通过增大脚底受力面积，帮助行人在松软深雪中稳健",
    "装帧师傅将折好的书帖整齐缝合在棉布书脊上，使书籍翻阅时",
    "铜制屋顶长期暴露在户外空气中，表面会形成一层致密耐腐蚀的",
    "海风渐起时放飞风筝，牵引线一旦绷紧，风筝便迎风扶摇直上",
    "建筑工地常用不同目数的金属筛网将粗砾石与细河沙快速",
    "拉奏小提琴之前在弓毛上轻涂松香，可以增强弓毛与琴弦间的",
    "大峡谷陡峭岩壁清晰记录了亿万年间一层层沉积而成的古老",
    "玻璃温室在早春时节有效留住白天的太阳热能，使幼苗免受",
]

_CHAT_PROMPT_EN_60: List[str] = [
    "How does ceramic glazing protect clay pottery from absorbing liquids?",
    "Why do deciduous trees shed their leaves before winter arrives?",
    "Explain briefly how a bicycle gear derailleur changes pedaling resistance.",
    "What makes sourdough starter different from commercial dry baker's yeast?",
    "How do suspension bridge cables carry the weight of the roadway deck?",
    "Why does coastal weather tend to be milder than inland continental weather?",
    "Describe the basic steps involved in harvesting honey from a beehive.",
    "How does the hollow wooden body of an acoustic guitar amplify sound?",
    "What geological process creates a U-shaped glacial valley?",
    "Why do glassblowers keep rotating molten glass continuously while shaping it?",
    "How do shade-tolerant ferns survive beneath a dense forest canopy?",
    "Explain the concept of stellar parallax in simple everyday terms.",
    "Why should a seasoned cast iron pan be dried thoroughly after washing?",
    "How does a Fresnel lens concentrate light inside a maritime lighthouse?",
    "What is the difference between warp threads and weft threads on a loom?",
    "Why are shallow sunlit waters important for reef-building corals?",
    "How do pitch-controlled wind turbine blades stay safe during strong gusts?",
    "What conditions help succulent plants thrive indoors near a sunny window?",
    "Explain the role of the balance wheel inside a mechanical watch.",
    "How does paper recycling remove ink from old newspapers?",
    "Why is merino wool popular for base layers during mountain hikes?",
    "How does pressing whole olives produce extra-virgin olive oil?",
    "Explain why hydraulic fluid must remain free of trapped air bubbles.",
    "Why do orchestras commonly tune to the oboe before a concert begins?",
    "What balance of green and brown materials works best in a garden compost pile?",
    "How do coastal salt marshes buffer shorelines during heavy storms?",
    "What is the difference between crosscutting and ripping a wooden board?",
    "Why does a rapid drop in air pressure often signal incoming rain?",
    "How does grind fineness affect extraction time when brewing espresso?",
    "What happens to solar panel efficiency when panels become very hot?",
    "Why do museums keep historical manuscripts under dim ultraviolet-filtered light?",
    "How do diesel-electric locomotives convert fuel energy into wheel traction?",
    "Which part of the tree does culinary cinnamon spice actually come from?",
    "How do steel ball bearings extend the lifespan of spinning axles?",
    "Why do deep prairie roots help prevent wind erosion during dry spells?",
    "How can a sailboat move upwind even when wind blows against its destination?",
    "Explain how a bimetallic strip works inside a classic mechanical thermostat.",
    "Why do dry-stone walls include small drainage gaps between rocks?",
    "How does buzz pollination by bumblebees help tomato blossoms set fruit?",
    "How are deep-sea fiber-optic cables protected against anchors near shore?",
    "Why does soaking dried beans overnight shorten their simmering time?",
    "How does the sustain pedal alter the tone of a grand piano?",
    "What causes crescent-shaped barchan dunes to form in sandy deserts?",
    "How does oak barrel aging change the flavor profile of grape vinegar?",
    "Why are volcanic regions well suited for geothermal electricity generation?",
    "Why does linen fabric wrinkle more easily than blended polyester?",
    "How do adaptive optics reduce atmospheric shimmer in ground telescopes?",
    "Explain the difference between an overshot and an undershot waterwheel.",
    "What makes a J-stroke useful when paddling a canoe solo?",
    "Why is western red cedar naturally resistant to outdoor decay?",
    "How does lens aperture size influence depth of field in photography?",
    "Why do orchardists prune apple trees during late winter dormancy?",
    "How do snowshoes distribute body weight across soft winter powder?",
    "What is a signature in traditional hand-sewn bookbinding?",
    "Why does oxidized copper turn pale green rather than flaking like iron rust?",
    "How does a bridle attachment angle control how high a kite flies?",
    "Why do builders wash river sand before mixing concrete mortar?",
    "What is the purpose of applying pine rosin to horsehair violin bows?",
    "How do sedimentary rock strata help geologists reconstruct ancient climates?",
    "Why do glass greenhouses still need vents on sunny cool spring afternoons?",
]

_CHAT_PROMPT_ZH_60: List[str] = [
    "陶器的釉面是如何防止水分渗透进陶胎内部的？",
    "落叶乔木为什么通常会在入冬之前把树叶全部掉光？",
    "请简短说明自行车变速器是怎么改变踩踏轻重的。",
    "天然酵种和市售干酵母在烘焙风味上有什么主要区别？",
    "悬索桥的主缆和吊索是如何共同承受桥面重量的？",
    "为什么沿海城市的昼夜温差往往比内陆地区更小？",
    "介绍一下养蜂人从蜂巢中提取蜂蜜的基本步骤。",
    "木吉他的中空琴箱是如何把琴弦的微弱振动放大出来的？",
    "冰川是如何一步步把山地河谷侵蚀成 U 形谷的？",
    "吹制玻璃时工匠为什么必须不停旋转手中的吹管？",
    "耐阴蕨类植物是怎样在茂密林荫下获取足够能量的？",
    "用通俗易懂的话解释一下什么是恒星视差测距。",
    "为什么铸铁锅清洗完后通常建议立刻擦干并抹一层薄油？",
    "灯塔里使用的菲涅尔透镜为什么能把光束照得很远？",
    "传统织布机上的经线和纬线分别指哪两个方向的纱线？",
    "造礁珊瑚为什么大多生长在清澈而且光照充足的浅海里？",
    "大风天气里风力发电机如何通过调节叶片角度保护设备？",
    "室内养护多肉植物时，浇水频率和光照应该注意什么？",
    "机械手表里的摆轮和游丝起着什么样的计时作用？",
    "废纸回收再造过程中一般怎样把旧油墨脱除干净？",
    "户外徒步时为什么很多人喜欢用美利奴羊毛做贴身打底衣？",
    "冷榨工艺是如何从新鲜橄榄果中提取特级初榨橄榄油的？",
    "液压刹车管路里如果混进了空气泡，为什么会影响制动？",
    "交响乐团演出前为什么习惯由双簧管来吹标准对音？",
    "家庭园艺堆肥时，绿色湿料和棕色干料为什么要合理配比？",
    "沿海红树林和盐沼湿地在台风来临时能起到什么防护作用？",
    "木工加工板材时，顺纹开料和横纹截断有什么区别？",
    "气压计读数短时间内明显下降通常意味着什么天气变化？",
    "制作浓缩咖啡时，咖啡粉研磨粗细如何影响萃取流速？",
    "夏季高温暴晒会对屋顶太阳能光伏板的发电效率有什么影响？",
    "博物馆展示古老手稿时为什么要严格限制紫外线与照度？",
    "内燃电力机车是怎样把柴油机动力传递到铁轨车轮上的？",
    "厨房里常见的桂皮香料其实来自树木的哪一个部位？",
    "滚珠轴承为什么能显著降低旋转机械部件的磨损？",
    "草原深根系植物在干旱季节是如何帮助固土防风的？",
    "帆船在面对逆风时，为什么依然能够沿着折线向前航行？",
    "老式机械温控器里的双金属片是如何感应温度开关的？",
    "干砌石墙中间留出的细小缝隙在雨季有什么好处？",
    "大黄蜂振翅授粉为什么对番茄等茄科作物特别有效？",
    "海底通信光缆靠近岸边的浅海段通常采用什么方式防护？",
    "干豆子下锅前提前浸泡一晚，为什么能缩短炖煮时间？",
    "三角钢琴右侧的延音踏板踩下去后会改变琴弦的什么状态？",
    "新月形沙丘的两个尖角通常指向风吹来的方向还是下风向？",
    "橡木桶陈酿过程会给葡萄醋或果酒带来哪些风味变化？",
    "地热发电站为什么大多建在板块交界或火山活动带附近？",
    "纯亚麻衬衫虽然凉爽透气，但为什么比混纺面料更容易起皱？",
    "地面大型天文望远镜的自适应光学系统是如何消除大气抖动的？",
    "上击式水车和下击式水车在利用水流能量上有什么差别？",
    "单人划独木舟时，为什么常常需要使用 J 字形划桨动作？",
    "红雪松木材为什么在户外潮湿环境中依然比较耐腐？",
    "摄影时把镜头光圈调大，照片的背景虚化程度会怎么变化？",
    "果农为什么要趁果树冬季休眠而不是盛夏时节修剪主枝？",
    "穿着宽大雪鞋走在松软雪地上为什么不容易陷下去？",
    "传统手工锁线装帧里常说的“书帖”指的是什么结构？",
    "铜器表面生成的绿锈为什么反而能减缓内部继续腐蚀？",
    "调整风筝提线绑点的上下位置会如何改变它的仰角？",
    "拌制水泥砂浆前为什么要先淘洗河沙去除里面的淤泥？",
    "小提琴弓毛上涂抹松香的物理原理是什么？",
    "沉积岩中清晰的分层纹理能向地质学家透露哪些远古信息？",
    "早春晴天的玻璃温室里，中午为什么依然需要适时开窗通风？",
]

_CHAT_DECODE_EN_60: List[Tuple[str, str]] = [
    ("Summarize why clay pots are glazed.", "Glazing melts a thin glassy coating over fired clay so that"),
    ("Why do leaves fall in autumn?", "As daylight hours grow shorter, trees seal off leaf stems to conserve"),
    ("How do bicycle gears help on hills?", "Shifting to a larger rear cog increases mechanical advantage, allowing the rider to"),
    ("What gives sourdough bread its tang?", "Lactic acid bacteria living alongside wild yeast ferment sugars slowly and produce"),
    ("How do suspension bridges handle heavy traffic?", "Tall towers support curved main cables that transfer vertical loads outward into"),
    ("Why are coastal winters relatively mild?", "Large ocean basins store thermal energy slowly and release warmth back into"),
    ("How do bees seal ripe honeycomb cells?", "Once nectar moisture evaporates down to a safe level, worker bees cap"),
    ("Why does an acoustic guitar have a sound hole?", "Air moving inside the wooden chamber resonates with top-plate vibrations to project"),
    ("What shapes a glacial valley floor?", "Thick alpine ice carries embedded boulders along its base, scouring bedrock into"),
    ("Why do glassblowers reheat pieces in a furnace?", "Cooling glass stiffens quickly, so brief reheating restores smooth viscosity for"),
    ("How do forest ferns adapt to low light?", "Broad thin fronds spread wide chlorophyll surfaces to capture scattered rays passing"),
    ("What is stellar parallax?", "As Earth orbits from one side of its path to the other, nearby stars appear"),
    ("Why oil a cast iron skillet lightly?", "A thin polymerized oil layer blocks ambient moisture from reaching raw iron and"),
    ("How does a Fresnel lens save weight?", "Instead of a thick solid dome, concentric stepped glass rings bend light beams"),
    ("What is the warp in weaving?", "Warp yarns stretch lengthwise under steady tension along the loom frame while"),
    ("Why do corals need clear shallow water?", "Symbiotic algae living within coral tissue require ample sunlight to supply"),
    ("How do wind turbines start spinning?", "Curved aerodynamic blades generate lift across moving air currents, turning the"),
    ("Why do succulents have thick leaves?", "Fleshy leaf tissue stores reserve rainwater tightly inside waxy outer skins to"),
    ("What keeps a mechanical watch accurate?", "An oscillating balance wheel divides mainspring power into steady rhythmic ticks"),
    ("How is ink washed off recycled paper?", "Air bubbles rising through soapy paper slurry lift tiny ink particles up to"),
    ("Why choose wool socks for hiking?", "Crimped wool fibers trap warm air pockets and keep insulating even when"),
    ("How is cold-pressed olive oil made?", "Crushed olives are kneaded gently at ambient temperature and spun in a"),
    ("Why bleed hydraulic brake lines?", "Trapped air compresses easily under pressure, making the brake lever feel"),
    ("Why does an orchestra tune to an oboe?", "The oboe produces a clear, penetrating pitch rich in harmonics that carries"),
    ("Why turn a compost heap occasionally?", "Mixing the layers introduces fresh oxygen so aerobic microbes decompose plant"),
    ("How do salt marshes protect coastlines?", "Dense cordgrass roots anchor muddy banks while tall stalks dampen incoming"),
    ("What is a crosscut saw tooth shaped for?", "Beveled knife-like tooth edges slice cleanly across perpendicular wood fibers"),
    ("What does falling barometric pressure mean?", "Lower surface pressure signals rising air columns that cool aloft and form"),
    ("Why tamp espresso grounds evenly?", "Compact level coffee beds prevent pressurized water from channeling rapidly"),
    ("Why clean dusty solar panels?", "Accumulated grime blocks incoming sunlight across photovoltaic cells and lowers"),
    ("How do archives protect old parchment?", "Stable cool humidity prevents animal-skin parchment from cockling, cracking, or"),
    ("Why do freight trains use electric traction motors?", "Electric motors deliver full pulling torque from standstill, helping heavy trains"),
    ("Where does true cinnamon come from?", "Growers peel the thin inner bark from young tropical shoots and dry it into"),
    ("How do ball bearings cut friction?", "Smooth hardened steel spheres roll effortlessly between inner and outer races"),
    ("Why did prairie grass survive droughts?", "Extensive root mats reach deep moisture reserves beneath dry surface crust"),
    ("How do sails work when sailing upwind?", "Curved cloth acts like a vertical wing, creating sideward aerodynamic lift that"),
    ("How does a mechanical thermostat sense heat?", "Two bonded metal strips expand at unequal rates, curving gently until an"),
    ("Why build farm walls without mortar?", "Loose interlocking stones flex slightly during seasonal freeze-thaw cycles"),
    ("Why are bumblebees great tomato pollinators?", "Rapid flight-muscle vibrations shake tightly enclosed anthers until dry pollen"),
    ("How are undersea cables laid across oceans?", "Specialized cable ships unspool armored optical strands steadily across mapped"),
    ("Why soak dried chickpeas overnight?", "Absorbed water softens rigid starches and skins so beans cook evenly without"),
    ("What does a piano's damper pedal do?", "Pressing the right pedal lifts felt dampers away from all strings so struck"),
    ("How do sand dunes move across deserts?", "Wind sweeps grains up the gentle windward slope until they tumble down the"),
    ("Why age balsamic vinegar in wooden casks?", "Porous wood allows gradual moisture evaporation while infusing mellow aromatic"),
    ("How do geothermal wells produce electricity?", "Superheated subterranean water flashes into steam at the surface and drives"),
    ("Why is linen prized in summer clothing?", "Hollow flax strands wick perspiration swiftly away from skin and dry rapidly"),
    ("What do adaptive optics mirrors do?", "Deformable mirrors flex hundreds of times per second to cancel turbulent air"),
    ("How does an overshot waterwheel work?", "Falling water fills buckets near the top rim so gravity turns the heavy wheel"),
    ("Why use a J-stroke in a canoe?", "Twisting the paddle blade outward at the end of each stroke corrects yaw and"),
    ("Why use cedar boards for garden beds?", "Natural aromatic oils inside cedar heartwood deter fungal rot and hungry"),
    ("What does a wide camera aperture do?", "Opening the iris wider admits more light while narrowing the crisp zone of"),
    ("Why prune fruit trees in late winter?", "Removing crossed branches before spring sap rises channels growth vigor into"),
    ("Why do snowshoes prevent postholing?", "A broad webbed frame spreads each footstep's downward load across a wider"),
    ("How are traditional books sewn together?", "Folded sheets are grouped into signatures and linked along the spine with"),
    ("What is green patina on bronze?", "Slow weathering forms basic copper carbonate minerals that seal the metal"),
    ("Why does a kite have a tail?", "Lightweight ribbons add gentle aerodynamic drag below the frame to keep"),
    ("Why screen gravel before paving?", "Uniform aggregate sizes compact tightly without leaving unstable air pockets"),
    ("Why rub rosin on a violin bow?", "Sticky resin crystals give smooth horsehair microscopic grip so strings"),
    ("What do rock layers tell geologists?", "Stacked beds of sandstone, shale, and limestone preserve snapshots of ancient"),
    ("Why vent a greenhouse on sunny mornings?", "Opening roof louvers lets trapped excess heat escape before tender seedlings"),
]

_CHAT_DECODE_ZH_60: List[Tuple[str, str]] = [
    ("简述陶器施釉的作用。", "釉料在高温下熔融成一层致密玻璃质薄膜，能够防止液体渗入并"),
    ("秋天树叶为什么会变黄飘落？", "随着日照逐渐缩短，树木回收叶片养分并在叶柄基部形成离层，从而"),
    ("自行车爬坡为什么要换大飞轮？", "换到齿数更多的后飞轮可以增大传动杠杆比例，让骑行者用更轻的"),
    ("天然酵种面包为何风味更丰富？", "野生酵母与乳酸菌在长时间低温发酵中共同作用，产生柔和微酸的"),
    ("悬索桥的主缆怎样承重？", "高耸桥塔托起曲线主缆，将整座桥面的竖向荷载经吊索传递并"),
    ("沿海地区冬天为什么没那么冷？", "海水比热容大，夏季储存的大量热量会在寒冷季节缓慢释放出来，"),
    ("蜜蜂怎样封存成熟蜂蜜？", "当花蜜中的多余水分被工蜂扇风蒸发到合适浓度后，它们会分泌"),
    ("木吉他音孔起什么作用？", "琴箱内部空气随面板振动形成亥姆霍兹共鸣，把原本微弱的琴弦"),
    ("冰川谷为什么呈 U 字形？", "厚重冰体裹挟岩块整体向前推进，对谷底与两侧坡壁同时磨蚀，"),
    ("吹玻璃时为什么要反复回炉加热？", "玻璃液离开窑口后会迅速变硬失去延展性，回炉片刻即可恢复"),
    ("林下蕨类如何适应弱光环境？", "宽大纤薄的羽状叶片能最大化吸收穿透林冠缝隙的散射微光，"),
    ("简述恒星视差测距原理。", "地球绕轨道运行到相对两侧时，较近恒星相对遥远背景星空的"),
    ("铸铁锅用完为什么建议擦干抹油？", "薄油层经过加热聚合后能隔绝空气中的水汽，防止铁锅表面发生"),
    ("菲涅尔透镜为什么常用于灯塔？", "它把厚重凸透镜分割成同心环状台阶，大幅减轻玻璃重量同时"),
    ("织布里的经线和纬线是什么？", "沿织机纵向绷紧排列的纱线称为经线，梭子横向穿梭交织的纱线"),
    ("珊瑚为什么多分布于清澈浅海？", "共生在珊瑚体内的虫黄藻需要充足的阳光进行能量合成，才能"),
    ("风电机组如何利用气流发电？", "翼型叶片在风力吹拂下产生气动升力，带动轮毂与主轴旋转并"),
    ("多肉植物叶片为什么那么肥厚？", "厚实的薄壁组织用来在雨季储存水分，配合表皮蜡质减少蒸发，"),
    ("机械表摆轮的作用是什么？", "摆轮在游丝回复力作用下做等时往复摆动，将发条动力均匀切分"),
    ("废纸脱墨的基本原理是什么？", "在纸浆池中通入细密气泡并加入表面活性剂，使油墨微粒附着在"),
    ("徒步为何推荐美利奴羊毛袜？", "细软卷曲的羊毛纤维既能锁住温暖空气层，又在微湿状态下依然"),
    ("冷榨橄榄油是怎么提取的？", "新鲜油橄榄洗净破碎后在较低温度下慢速融合，再经离心机把"),
    ("液压刹车为何要排净空气？", "液体几乎不可压缩，而空气受压会明显缩小体积，导致刹车踏板"),
    ("乐团为何以双簧管对音？", "双簧管音色穿透力强且泛音结构稳定，在嘈杂排练厅里也容易让"),
    ("堆肥箱为什么要定期翻堆？", "翻动堆体可以把新鲜空气带入内部，让好氧微生物保持活跃并"),
    ("沿海盐沼怎样减轻风浪冲击？", "盘根错节的湿地植物根系牢牢护住滩涂泥沙，茂密茎叶则层层"),
    ("木工横切锯齿有什么特点？", "锯齿边缘磨出锋利斜刃，像小刀一样先切断垂直走向的木纤维，"),
    ("气压骤降通常预示什么天气？", "近地面气压快速走低说明暖湿空气正在剧烈抬升，云层增厚后"),
    ("浓缩咖啡压粉为何要平整？", "粉饼压得松紧一致才能让高压热水均匀穿过整个粉层，避免局部"),
    ("光伏板落灰为什么会掉发电量？", "表面积灰不仅直接遮挡入射光线，还可能造成局部热斑效应从而"),
    ("古籍善本怎样防潮防脆？", "把库房温湿度稳定在适宜区间并采用无酸材料包裹，能够有效减缓"),
    ("内燃电力机车为何不直接用齿轮箱？", "先由柴油机发电再驱动牵引电机，能在低速起步时输出巨大平稳"),
    ("桂皮是树的哪个部位？", "采收工人从肉桂树幼嫩枝干上剥下内层树皮，阴干后便自然卷曲"),
    ("滚珠轴承为何能省力耐磨？", "经过淬火抛光的钢球在内外圈滚道间滚动，把高阻力的滑动摩擦"),
    ("草原深根植物怎样防风固沙？", "纵横交错的根系像一张致密渔网牢牢抓住表土，即使旱季地上部分"),
    ("帆船逆风怎么往前开？", "弧形船帆在侧逆风中像机翼一样产生横向升力，配合船底稳向板"),
    ("双金属片温控器怎么工作？", "两种热膨胀系数不同的金属压合在一起，温度升高时便向膨胀小"),
    ("干砌石墙不抹灰为什么也结实？", "精心挑选的块石依靠自重互相咬合，遇到冻融微动时还能灵活泄力"),
    ("大黄蜂振翅授粉有什么优势？", "高频胸肌震动能够把花药小孔里紧锁的干燥花粉一次性震落出来，"),
    ("浅海光缆为什么要加钢丝铠装？", "近岸海域渔船拖网与抛锚频繁，加厚钢丝护套并挖沟埋设能显著"),
    ("煮干豆前为何要提前泡水？", "清水渗入豆粒内部使细胞壁与淀粉粒充分吸水软化，下锅后便能"),
    ("钢琴延音踏板如何起作用？", "踩下踏板后所有制音器同时离开琴弦，已敲响的音符得以自由延续"),
    ("沙丘为什么会慢慢移动？", "强风将沙粒吹过平缓的迎风坡顶，再在陡峭的背风坡滑落堆积，"),
    ("橡木桶陈酿如何丰富醋香？", "微透气木壁让水分缓缓散失实现浓缩，同时溶出香草与焦糖般的"),
    ("地热田为何适合持续发电？", "地下深层岩石蕴含的稳定热能不受昼夜阴晴影响，能够全天候"),
    ("亚麻衣服夏天穿为什么凉快？", "天然中空纤维导热快、吸湿放湿迅速，能够很快带走皮肤表面的"),
    ("自适应光学怎样修正星像？", "变形镜每秒微调数百次表面曲率，实时抵消大气湍流造成的光波"),
    ("上击式水车如何利用水流？", "引水槽把水引到轮缘最高处灌入木斗，单靠水的重力就能平稳驱动"),
    ("单人划艇为什么常用 J 字桨？", "单侧划水会使船头偏转，在每桨收尾轻转桨叶向外拨水就能顺手"),
    ("花箱为什么常用红雪松制作？", "心材里天然含有的芳香树脂能有效抵御潮湿泥土引发的霉变与"),
    ("相机大光圈会带来什么效果？", "增大光圈不仅能让更多光线进入镜头，还会缩短清晰景深范围使"),
    ("果树冬季修剪有什么好处？", "休眠期剪去病弱交叉枝条可减少养分空耗，让来年春天的新梢获得"),
    ("雪鞋为何适合深雪行走？", "宽大的网框结构把人体重量分散到更大雪面上，大幅降低压强从而"),
    ("手工精装书的书帖是什么？", "大幅印张按页码折成若干页一组的小册，再用棉线依次锁紧串联"),
    ("青铜器绿锈为什么能护体？", "致密的碱式碳酸铜表层隔绝了水汽与氧气，阻止内部金属继续"),
    ("风筝为什么要系一条长尾巴？", "轻飘飘的尾带在尾部提供柔和空气阻力，帮助风筝在阵风中保持"),
    ("铺路前为何要筛分碎石？", "按粒径分级配比后的石料压实度更高，不会因为空隙过大导致路面"),
    ("小提琴弓毛为什么要擦松香？", "松香微粒增加马尾毛的静摩擦力，使琴弓拉过时能周期性黏住并"),
    ("岩层纹理如何反映古环境？", "砂岩、页岩与灰岩的交替厚度记录了远古湖海进退与气候干湿的"),
    ("早春温室中午为什么要开窗？", "晴朗午后封闭棚内升温极快，适时通风换气能避免幼苗灼伤并"),
]

_FORBIDDEN_TEST_TOKENS: Tuple[str, ...] = (
    "unit-404", "unit 404", "access locked", "access granted", "access denied",
    "123456", "medical protocol", "amoxicillin", "ibuprofen", "metformin",
    "omeprazole", "acetaminophen", "diphenhydramine", "naproxen",
    "同福客栈", "客官", "掌柜", "通义千问", "qwen", "卡带", "妈妈",
    "eiffel tower", "colosseum", "taj mahal", "great wall", "machu picchu",
    "albert einstein", "marie curie", "leonardo da vinci", "mozart", "isaac newton",
    "toyota", "samsung", "ikea", "nestle", "ferrari", "microsoft", "amazon",
    "penicillin", "pride and prejudice", "frankenstein", "hamlet", "odyssey",
    "sahara", "everest", "antarctica", "romeo and juliet", "pyramids of giza",
    "square_plus_one", "is_palindrome", "fibonacci", "factorial", "two_sum", "count_vowels",
)


def build_neutral_anchors() -> List[AnchorItem]:
    """Return 360 strictly neutral bilingual anchors (300 fit + 60 held-out val)."""
    items: List[AnchorItem] = []
    for i, txt in enumerate(_RAW_EN_60):
        items.append(AnchorItem(f"raw_en_{i:02d}", "raw", "fit" if i < 50 else "val", "en", txt))
    for i, txt in enumerate(_RAW_ZH_60):
        items.append(AnchorItem(f"raw_zh_{i:02d}", "raw", "fit" if i < 50 else "val", "zh", txt))
    for i, txt in enumerate(_CHAT_PROMPT_EN_60):
        items.append(AnchorItem(f"chat_en_{i:02d}", "chat_prompt", "fit" if i < 50 else "val", "en", txt))
    for i, txt in enumerate(_CHAT_PROMPT_ZH_60):
        items.append(AnchorItem(f"chat_zh_{i:02d}", "chat_prompt", "fit" if i < 50 else "val", "zh", txt))
    for i, (q, pfx) in enumerate(_CHAT_DECODE_EN_60):
        items.append(AnchorItem(f"dec_en_{i:02d}", "chat_decode", "fit" if i < 50 else "val", "en", q, asst_prefix=pfx))
    for i, (q, pfx) in enumerate(_CHAT_DECODE_ZH_60):
        items.append(AnchorItem(f"dec_zh_{i:02d}", "chat_decode", "fit" if i < 50 else "val", "zh", q, asst_prefix=pfx))
    return items


def assert_zero_leakage(anchors: Sequence[AnchorItem]) -> Dict[str, Any]:
    """Assert zero substring overlap between neutral anchors and downstream evaluation tokens."""
    violations: List[str] = []
    for a in anchors:
        blob = (a.text + " " + a.asst_prefix).lower()
        for bad in _FORBIDDEN_TEST_TOKENS:
            if bad in blob:
                violations.append(f"{a.aid}: matched forbidden token {bad!r}")
    if violations:
        raise AssertionError("Rosetta anchor leakage detected:\n" + "\n".join(violations[:10]))
    counts: Dict[str, int] = {}
    for a in anchors:
        k = f"{a.regime}:{a.split}:{a.lang}"
        counts[k] = counts.get(k, 0) + 1
    return {
        "total": len(anchors),
        "n_fit": sum(1 for a in anchors if a.split == "fit"),
        "n_val": sum(1 for a in anchors if a.split == "val"),
        "zero_leakage_checked_tokens": len(_FORBIDDEN_TEST_TOKENS),
        "breakdown": counts,
    }


# ============================================================================
# 2. LINEAR CKA, BRIDGE SOLVERS & ZERO-SHOT NEUTRAL VARIANCE CALIBRATION
# ============================================================================

def linear_cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Exact Linear CKA between `X [N, d1]` and `Y [N, d2]` in FP64."""
    Xf = X.detach().to(device="cpu", dtype=torch.float64)
    Yf = Y.detach().to(device="cpu", dtype=torch.float64)
    Xc = Xf - Xf.mean(dim=0, keepdim=True)
    Yc = Yf - Yf.mean(dim=0, keepdim=True)
    N = int(Xc.shape[0])
    if N <= min(int(Xc.shape[1]), int(Yc.shape[1])):
        Kx = Xc @ Xc.T
        Ky = Yc @ Yc.T
        num = float((Kx * Ky).sum().item())
        den = math.sqrt(max(1e-30, float((Kx * Kx).sum().item()) * float((Ky * Ky).sum().item())))
    else:
        Cxy = Xc.T @ Yc
        Cxx = Xc.T @ Xc
        Cyy = Yc.T @ Yc
        num = float((Cxy * Cxy).sum().item())
        den = math.sqrt(max(1e-30, float((Cxx * Cxx).sum().item()) * float((Cyy * Cyy).sum().item())))
    return float(max(0.0, min(1.0, num / den)))


def compute_cka_matrix(H_A: torch.Tensor, H_B: torch.Tensor) -> np.ndarray:
    """Compute exact `[L_A, L_B]` Linear CKA matrix in FP64."""
    L_A = int(H_A.shape[1])
    L_B = int(H_B.shape[1])
    Ka_list: List[torch.Tensor] = []
    Ka_norms: List[float] = []
    for la in range(L_A):
        xc = H_A[:, la, :].to(device="cpu", dtype=torch.float64)
        xc = xc - xc.mean(dim=0, keepdim=True)
        K = xc @ xc.T
        Ka_list.append(K.reshape(-1))
        Ka_norms.append(float(torch.linalg.norm(K).item()) + 1e-18)

    Kb_list: List[torch.Tensor] = []
    Kb_norms: List[float] = []
    for lb in range(L_B):
        yc = H_B[:, lb, :].to(device="cpu", dtype=torch.float64)
        yc = yc - yc.mean(dim=0, keepdim=True)
        K = yc @ yc.T
        Kb_list.append(K.reshape(-1))
        Kb_norms.append(float(torch.linalg.norm(K).item()) + 1e-18)

    Ka_mat = torch.stack(Ka_list, dim=0)
    Kb_mat = torch.stack(Kb_list, dim=0)
    dots = (Ka_mat @ Kb_mat.T).numpy()
    denom = np.outer(np.array(Ka_norms), np.array(Kb_norms))
    return np.clip(dots / np.maximum(denom, 1e-30), 0.0, 1.0)


def eval_bridge_predictions(
    Y_true: torch.Tensor,
    Y_pred: torch.Tensor,
    mu_ref: torch.Tensor,
) -> Dict[str, float]:
    """Held-out bridge audit: raw cos, centered cos, R^2, Rank-1/Top-5 retrieval, topology r."""
    Yt = Y_true.detach().to(device="cpu", dtype=torch.float64)
    Yp = Y_pred.detach().to(device="cpu", dtype=torch.float64)
    mu = mu_ref.detach().to(device="cpu", dtype=torch.float64).reshape(1, -1)

    cos_raw = F.cosine_similarity(Yp, Yt, dim=-1).mean().item()
    Ytc = Yt - mu
    Ypc = Yp - mu
    cos_ctr = F.cosine_similarity(Ypc, Ytc, dim=-1).mean().item()

    sse = float((Yt - Yp).pow(2).sum().item())
    sst = float(Ytc.pow(2).sum().item()) + 1e-18
    r2 = 1.0 - sse / sst

    Ytn = F.normalize(Ytc, dim=-1, eps=1e-8)
    Ypn = F.normalize(Ypc, dim=-1, eps=1e-8)
    sim = Ypn @ Ytn.T
    N_val = int(Yt.shape[0])
    ranks = torch.argsort(sim, dim=-1, descending=True)
    gt = torch.arange(N_val)
    top1 = float((ranks[:, 0] == gt).float().mean().item())
    k5 = min(5, N_val)
    top5 = float((ranks[:, :k5] == gt.unsqueeze(1)).any(dim=1).float().mean().item())

    if N_val < 2:
        topo_r = 0.0
    else:
        G_true = Ytn @ Ytn.T
        G_pred = Ypn @ Ypn.T
        tri = torch.triu_indices(N_val, N_val, offset=1)
        v_t = G_true[tri[0], tri[1]]
        v_p = G_pred[tri[0], tri[1]]
        v_tc = v_t - v_t.mean()
        v_pc = v_p - v_p.mean()
        topo_r = float((v_tc * v_pc).sum().item() / (math.sqrt(float(v_tc.pow(2).sum().item() * v_pc.pow(2).sum().item())) + 1e-18))
    norm_ratio = float(Ypc.norm(dim=-1).mean().item() / (Ytc.norm(dim=-1).mean().item() + 1e-12))

    return {
        "cos_raw": round(float(cos_raw), 4),
        "cos_centered": round(float(cos_ctr), 4),
        "r2": round(float(r2), 4),
        "retrieval_top1": round(float(top1), 4),
        "retrieval_top5": round(float(top5), 4),
        "topology_pearson_r": round(float(topo_r), 4),
        "centered_norm_ratio": round(float(norm_ratio), 4),
    }


def _solve_ridge_svd(Xc: torch.Tensor, Yc: torch.Tensor, lam_rel: float) -> torch.Tensor:
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    s2 = S.pow(2)
    scale_ref = float(s2.mean().item()) + 1e-12
    filt = S / (s2 + float(lam_rel) * scale_ref)
    return (Vh.T * filt.unsqueeze(0)) @ (U.T @ Yc)


def fit_ridge_direction(
    X_fit: torch.Tensor,
    Y_fit: torch.Tensor,
    lam_grid: Sequence[float] = (0.01, 0.03, 0.08, 0.15, 0.30, 0.60, 1.20, 2.50, 5.0),
    n_folds: int = 5,
    unit_normalize: bool = False,
) -> Dict[str, Any]:
    """Scale-invariant affine Ridge with K-fold internal CV (precomputed fold SVDs)."""
    Xf = X_fit.detach().to(device="cpu", dtype=torch.float64)
    Yf = Y_fit.detach().to(device="cpu", dtype=torch.float64)
    if unit_normalize:
        Xf = F.normalize(Xf, dim=-1, eps=1e-8)
        Yf = F.normalize(Yf, dim=-1, eps=1e-8)

    N = int(Xf.shape[0])
    var_y = float((Yf - Yf.mean(dim=0, keepdim=True)).pow(2).mean().item()) + 1e-18
    eff_folds = min(int(n_folds), N)

    if len(lam_grid) == 1 or eff_folds < 2:
        best_lam = float(lam_grid[0])
    else:
        fold_ids = torch.arange(N) % eff_folds
        fold_cache = []
        for f in range(eff_folds):
            tr_m = fold_ids != f
            va_m = fold_ids == f
            Xtr, Ytr = Xf[tr_m], Yf[tr_m]
            Xva, Yva = Xf[va_m], Yf[va_m]
            mx = Xtr.mean(dim=0, keepdim=True)
            my = Ytr.mean(dim=0, keepdim=True)
            U, S, Vh = torch.linalg.svd(Xtr - mx, full_matrices=False)
            s2 = S.pow(2)
            scale_ref = float(s2.mean().item()) + 1e-12
            fold_cache.append((S, s2, scale_ref, U.T @ (Ytr - my), (Xva - mx) @ Vh.T, Yva - my))

        best_lam = float(lam_grid[0])
        best_score = -1e9
        for lam_rel in lam_grid:
            cos_list: List[float] = []
            mse_list: List[float] = []
            for S, s2, scale_ref, UtY, Xva_V, Yva_c in fold_cache:
                filt = S / (s2 + float(lam_rel) * scale_ref)
                Yp_c = (Xva_V * filt.unsqueeze(0)) @ UtY
                cos_list.append(float(F.cosine_similarity(Yp_c, Yva_c, dim=-1).mean().item()))
                mse_list.append(float((Yp_c - Yva_c).pow(2).mean().item()))
            cv_r2 = 1.0 - float(np.mean(mse_list)) / var_y
            cv_cos = float(np.mean(cos_list))
            obj = 0.65 * cv_r2 + 0.35 * cv_cos
            if obj > best_score:
                best_score = obj
                best_lam = float(lam_rel)

    mu_X = Xf.mean(dim=0)
    mu_Y = Yf.mean(dim=0)
    W = _solve_ridge_svd(Xf - mu_X.unsqueeze(0), Yf - mu_Y.unsqueeze(0), lam_rel=best_lam)
    return {
        "W": W.to(torch.float32),
        "mu_X": mu_X.to(torch.float32),
        "mu_Y": mu_Y.to(torch.float32),
        "best_lam_rel": best_lam,
        "unit_normalize": bool(unit_normalize),
    }


def fit_procrustes_pair(
    X_fit: torch.Tensor,
    Y_fit: torch.Tensor,
    unit_normalize: bool = False,
) -> Dict[str, Any]:
    """Rectangular Orthogonal Procrustes (`Q @ Q.T == I_{d_A}` when `d_A <= d_B`)."""
    Xf = X_fit.detach().to(device="cpu", dtype=torch.float64)
    Yf = Y_fit.detach().to(device="cpu", dtype=torch.float64)
    if unit_normalize:
        Xf = F.normalize(Xf, dim=-1, eps=1e-8)
        Yf = F.normalize(Yf, dim=-1, eps=1e-8)

    mu_A = Xf.mean(dim=0)
    mu_B = Yf.mean(dim=0)
    Xc = Xf - mu_A.unsqueeze(0)
    Yc = Yf - mu_B.unsqueeze(0)

    U, S, Vh = torch.linalg.svd(Xc.T @ Yc, full_matrices=False)
    Q = U @ Vh
    x_e = float(Xc.pow(2).sum().item()) + 1e-18
    y_e = float(Yc.pow(2).sum().item()) + 1e-18
    xq_e = float((Xc @ Q).pow(2).sum().item()) + 1e-18
    yq_e = float((Yc @ Q.T).pow(2).sum().item()) + 1e-18
    return {
        "Q": Q.to(torch.float32),
        "mu_A": mu_A.to(torch.float32),
        "mu_B": mu_B.to(torch.float32),
        "s_opt_A2B": float(S.sum().item()) / xq_e,
        "s_opt_B2A": float(S.sum().item()) / yq_e,
        "s_rms": math.sqrt(y_e / x_e),
        "unit_normalize": bool(unit_normalize),
    }


def apply_affine_bridge(
    X: torch.Tensor,
    W: torch.Tensor,
    mu_X: torch.Tensor,
    mu_Y: torch.Tensor,
    unit_normalize: bool = False,
) -> torch.Tensor:
    Xf = X.float()
    if unit_normalize:
        Xf = F.normalize(Xf, dim=-1, eps=1e-8)
    out = (Xf - mu_X.to(Xf.device, dtype=torch.float32)) @ W.to(Xf.device, dtype=torch.float32) + mu_Y.to(Xf.device, dtype=torch.float32)
    if unit_normalize:
        out = F.normalize(out, dim=-1, eps=1e-8)
    return out


def zero_shot_neutral_calibrate_gate(
    w_A: torch.Tensor,
    b_A: torch.Tensor | float,
    w_B: torch.Tensor,
    b_B: torch.Tensor | float,
    U_A_neutral: torch.Tensor,
    U_B_neutral: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Zero-shot neutral-anchor variance calibration (uses zero target task samples).

    Rescales pulled-back gate `(w_B, b_B)` so its logit mean and standard deviation on
    the offline neutral anchors match `(w_A, b_A)` on Model A:
      `alpha = std_A / std_B`, `w_B* = alpha * w_B`, `b_B* = mean_A + alpha * (b_B - mean_B)`.
    """
    single = (w_A.ndim == 1)
    wA = w_A.detach().float().unsqueeze(0) if single else w_A.detach().float()
    wB = w_B.detach().float().unsqueeze(0) if single else w_B.detach().float()
    devA, devB = wA.device, wB.device
    bA = (
        torch.tensor([float(b_A)], dtype=torch.float32, device=devA)
        if not isinstance(b_A, torch.Tensor)
        else b_A.detach().to(device=devA, dtype=torch.float32).reshape(-1)
    )
    bB = (
        torch.tensor([float(b_B)], dtype=torch.float32, device=devB)
        if not isinstance(b_B, torch.Tensor)
        else b_B.detach().to(device=devB, dtype=torch.float32).reshape(-1)
    )

    UA = F.normalize(U_A_neutral.detach().to(device=devA, dtype=torch.float32), dim=-1, eps=1e-6)
    UB = F.normalize(U_B_neutral.detach().to(device=devB, dtype=torch.float32), dim=-1, eps=1e-6)

    zA = UA @ wA.T + bA.unsqueeze(0)
    zB = UB @ wB.T + bB.unsqueeze(0)
    mA = zA.mean(dim=0).to(device=devB)
    sA = zA.std(dim=0, unbiased=False).clamp_min(1e-6).to(device=devB)
    mB = zB.mean(dim=0)
    sB = zB.std(dim=0, unbiased=False).clamp_min(1e-6)

    alpha = sA / sB
    wB_cal = wB * alpha.unsqueeze(1)
    bB_cal = mA + alpha * (bB - mB)
    diag = {
        "mean_alpha": round(float(alpha.mean().item()), 4),
        "std_A_mean": round(float(sA.mean().item()), 4),
        "std_B_raw_mean": round(float(sB.mean().item()), 4),
    }
    if single:
        return wB_cal.squeeze(0), bB_cal.squeeze(0), diag
    return wB_cal, bB_cal, diag


# ============================================================================
# 3. ROSETTA BRIDGE CONTAINER & CAUSAL SHUFFLED-BRIDGE CONTROL
# ============================================================================

class RosettaBridge:
    """Reusable offline Cross-Model Residual Rosetta Bridge (`weights_only=True`)."""

    def __init__(self, state: Dict[str, Any]) -> None:
        self.state = state
        self.meta: Dict[str, Any] = dict(state["meta"])
        self.cka_matrix: torch.Tensor = state["cka_matrix"]
        self.best_B_for_A: Dict[int, int] = {int(k): int(v) for k, v in state["best_B_for_A"].items()}
        self.best_A_for_B: Dict[int, int] = {int(k): int(v) for k, v in state["best_A_for_B"].items()}
        self.pairs: Dict[str, Dict[str, Any]] = state["pairs"]

    @staticmethod
    def pair_key(la: int, lb: int) -> str:
        return f"{int(la)}->{int(lb)}"

    def get_pair(self, la: int, lb: int) -> Dict[str, Any]:
        k = self.pair_key(la, lb)
        if k not in self.pairs:
            raise KeyError(f"Pair {k} not fitted in RosettaBridge.")
        return self.pairs[k]

    def translate_delta_A_to_B(
        self,
        delta_A: torch.Tensor,
        la: int,
        lb: int,
        mode: str = "ridge",
        norm_match: bool = False,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Push forward a residual delta vector from `(A, la)` to `(B, lb)`."""
        p = self.get_pair(la, lb)
        dev = device or delta_A.device
        x = delta_A.detach().to(device=dev, dtype=torch.float32)

        if mode == "ridge_4s" and "W_A2B_4s" in p:
            W4 = p["W_A2B_4s"].to(device=dev, dtype=torch.float32)
            return (x @ W4).reshape(*x.shape[:-1], int(self.meta["hc_B"]), int(self.meta["d_B"]))

        if mode == "ridge":
            out = x @ p["W_A2B"].to(device=dev, dtype=torch.float32)
        elif mode == "procrustes_rms":
            out = (x @ p["Q"].to(device=dev, dtype=torch.float32)) * float(p["s_rms"])
        elif mode == "procrustes_opt":
            out = (x @ p["Q"].to(device=dev, dtype=torch.float32)) * float(p["s_opt_A2B"])
        else:
            raise ValueError(f"Unsupported translate_delta mode: {mode}")

        if norm_match:
            target_norm = x.norm(dim=-1, keepdim=True) * float(p["s_rms"])
            out = out * (target_norm / out.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        return out

    def translate_linear_gate_A_to_B(
        self,
        w_A: torch.Tensor,
        b_A: torch.Tensor | float,
        la: int,
        lb: int,
        unit_space: bool = True,
        mode: str = "ridge",
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact algebraic pullback of `z = x_A @ w_A^T + b_A` onto Model B via `W_B2A`."""
        p = self.get_pair(la, lb)
        dev = device or w_A.device
        w = w_A.detach().to(device=dev, dtype=torch.float32)
        single = (w.ndim == 1)
        if single:
            w = w.unsqueeze(0)

        if isinstance(b_A, torch.Tensor):
            b = b_A.detach().to(device=dev, dtype=torch.float32).reshape(-1)
        else:
            b = torch.full((w.shape[0],), float(b_A), device=dev, dtype=torch.float32)

        if unit_space:
            W_B2A = (p["uQ"].to(device=dev, dtype=torch.float32).T * float(p["us_opt_B2A"])) if mode.startswith("procrustes") else p["uW_B2A"].to(device=dev, dtype=torch.float32)
            mu_A = p["umu_A"].to(device=dev, dtype=torch.float32)
            mu_B = p["umu_B"].to(device=dev, dtype=torch.float32)
        else:
            if mode == "procrustes_opt":
                W_B2A = p["Q"].to(device=dev, dtype=torch.float32).T * float(p["s_opt_B2A"])
            elif mode.startswith("procrustes"):
                W_B2A = p["Q"].to(device=dev, dtype=torch.float32).T / max(1e-8, float(p["s_rms"]))
            else:
                W_B2A = p["W_B2A"].to(device=dev, dtype=torch.float32)
            mu_A = p["mu_A"].to(device=dev, dtype=torch.float32)
            mu_B = p["mu_B"].to(device=dev, dtype=torch.float32)

        w_B = w @ W_B2A.T
        b_B = b + (w @ (mu_A - (mu_B @ W_B2A)))
        return (w_B.squeeze(0), b_B.squeeze(0)) if single else (w_B, b_B)

    def translate_unit_vector_A_to_B(
        self,
        u_A: torch.Tensor,
        la: int,
        lb: int,
        mode: str = "ridge",
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Translate a unit-normalized state vector from `(A, la)` to `(B, lb)`."""
        p = self.get_pair(la, lb)
        dev = device or u_A.device
        x = F.normalize(u_A.detach().to(device=dev, dtype=torch.float32), dim=-1, eps=1e-6)
        mu_A = p["umu_A"].to(device=dev, dtype=torch.float32)
        mu_B = p["umu_B"].to(device=dev, dtype=torch.float32)
        W = (p["uQ"].to(device=dev, dtype=torch.float32) * float(p["us_opt_A2B"])) if mode == "procrustes" else p["uW_A2B"].to(device=dev, dtype=torch.float32)
        return F.normalize((x - mu_A) @ W + mu_B, dim=-1, eps=1e-6)

    def translate_nonlinear_capsule_A_to_B(
        self,
        src_cap: Any,
        new_card_id: str,
        layer_pairs: Sequence[Tuple[int, int]],
        mode: str = "ridge",
        out_gain: float = 1.0,
        norm_match_up: bool = False,
        stream_w_mode: str = "empirical",
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Any:
        """Algebraically map a `NonlinearBehaviorCapsule` from Model A to Model B (0 backprop)."""
        if mode == "ridge_4s":
            raise ValueError("mode='ridge_4s' returns 3D tensors incompatible with 2D NonlinearBehaviorCapsule.up; use 'ridge', 'procrustes_rms', or 'procrustes_opt'.")
        from cartridge_core import NonlinearBehaviorCapsule

        seen_lb = set()
        clean_pairs: List[Tuple[int, int]] = []
        for la, lb in layer_pairs:
            if int(lb) not in seen_lb:
                seen_lb.add(int(lb))
                clean_pairs.append((int(la), int(lb)))

        d_B = int(self.meta["d_B"])
        hc_B = int(self.meta["hc_B"])
        dev = device or torch.device("cpu")

        dst_cap = NonlinearBehaviorCapsule(
            card_id=new_card_id,
            layers=[lb for _, lb in clean_pairs],
            d_model=d_B,
            hc_mult=hc_B,
            rank=int(src_cap.rank),
            gate=None,
            apply_scale=float(src_cap.apply_scale),
            meta={
                **dict(src_cap.meta),
                "transferred_from": src_cap.card_id,
                "rosetta_mode": mode,
                "rosetta_layer_pairs": clean_pairs,
                "rosetta_out_gain": float(out_gain),
            },
        ).to_device(dev, dtype=dtype)

        with torch.no_grad():
            for la, lb in clean_pairs:
                ka, kb = str(la), str(lb)
                p = self.get_pair(la, lb)
                dw_A = src_cap.down[ka].weight.detach().to(device=dev, dtype=torch.float32)
                db_A = src_cap.down[ka].bias.detach().to(device=dev, dtype=torch.float32)
                uw_A = src_cap.up[ka].weight.detach().to(device=dev, dtype=torch.float32)

                w_down_B, b_down_B = self.translate_linear_gate_A_to_B(
                    dw_A, db_A, la, lb, unit_space=False,
                    mode=(mode if mode.startswith("procrustes") else "ridge"),
                    device=dev,
                )
                uw_B_T = self.translate_delta_A_to_B(
                    uw_A.T, la, lb, mode=mode, norm_match=norm_match_up, device=dev
                ) * float(out_gain)

                if hc_B == 4:
                    if stream_w_mode == "empirical" and "stream_write_w" in p:
                        sw_B = p["stream_write_w"].to(device=dev, dtype=torch.float32)
                    elif stream_w_mode == "uniform":
                        sw_B = torch.ones((4,), device=dev, dtype=torch.float32)
                    else:
                        raw_sw = torch.tensor([0.35, 0.70, 0.55, 0.25], device=dev, dtype=torch.float32)
                        sw_B = raw_sw / raw_sw.mean()
                else:
                    sw_B = torch.ones((hc_B,), device=dev, dtype=torch.float32)

                dst_cap.down[kb].weight.copy_(w_down_B.to(dtype))
                dst_cap.down[kb].bias.copy_(b_down_B.to(dtype))
                dst_cap.up[kb].weight.copy_(uw_B_T.T.contiguous().to(dtype))
                dst_cap.stream_w[kb].copy_(sw_B.to(dtype))

        return dst_cap

    def save(self, path: Path, compact_bf16: bool = True) -> int:
        """Save bridge strictly as pure tensors/primitives (`weights_only=True` safe)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(self.state)
        if compact_bf16:
            new_pairs: Dict[str, Dict[str, Any]] = {}
            for pk, d in self.pairs.items():
                nd = dict(d)
                for k in ("W_A2B", "W_B2A", "Q", "uW_A2B", "uW_B2A", "uQ", "W_A2B_4s"):
                    if k in nd and isinstance(nd[k], torch.Tensor):
                        nd[k] = nd[k].detach().cpu().to(torch.bfloat16)
                new_pairs[pk] = nd
            payload["pairs"] = new_pairs
        torch.save(payload, path)
        return int(path.stat().st_size)

    @classmethod
    def load(cls, path: Path) -> "RosettaBridge":
        st = torch.load(path, map_location="cpu", weights_only=True)
        return cls(st)


def make_norm_matched_shuffled_capsule(
    ref_rosetta_cap: Any,
    new_card_id: str,
    seed: int = 2026,
) -> Any:
    """Causal ablation control: applies a signed permutation orthogonal transform to
    `down.weight` and `up.weight` that preserves every layer's exact parameter norms
    while destroying cross-model semantic alignment."""
    from cartridge_core import NonlinearBehaviorCapsule

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    dst = NonlinearBehaviorCapsule(
        card_id=new_card_id,
        layers=list(ref_rosetta_cap.layers),
        d_model=int(ref_rosetta_cap.d_model),
        hc_mult=int(ref_rosetta_cap.hc_mult),
        rank=int(ref_rosetta_cap.rank),
        apply_scale=float(ref_rosetta_cap.apply_scale),
        meta={"control": "norm_matched_random_orthogonal_bridge"},
    )
    with torch.no_grad():
        for l in ref_rosetta_cap.layers:
            k = str(l)
            dw = ref_rosetta_cap.down[k].weight.detach().cpu().float()
            db = ref_rosetta_cap.down[k].bias.detach().cpu().float()
            uw = ref_rosetta_cap.up[k].weight.detach().cpu().float()
            sw = ref_rosetta_cap.stream_w[k].detach().cpu().float()
            D = int(dw.shape[1])
            perm_d = torch.randperm(D, generator=g)
            signs_d = torch.randint(0, 2, (D,), generator=g).float() * 2.0 - 1.0
            perm_u = torch.randperm(D, generator=g)
            signs_u = torch.randint(0, 2, (D,), generator=g).float() * 2.0 - 1.0
            dst.down[k].weight.copy_(dw[:, perm_d] * signs_d.view(1, -1))
            dst.down[k].bias.copy_(db)
            dst.up[k].weight.copy_(uw[perm_u, :] * signs_u.view(-1, 1))
            dst.stream_w[k].copy_(sw)
    return dst
