<PARSED TEXT FOR PAGE: 1 / 6>
自然语言处理研究报告          /   迁移学习与信息抽取



文本与图像模型如何迁移
NLP & COMPUTER VISION / RESEARCH REVIEW / NOVEMBER 2026

迁移学习让模型复用已有参数。换到新任务后，瓶颈常出现在三个具体环节：输入是否保留所需证
据，模型能否按新规则定位目标，以及评分方式能否反映实际用途。本文用英文新闻实体抽取贯穿
讨论，并对照图像检索和视觉问答。




图 1 同一条新品新闻中，文字用字符区间定位名称，图像用二维坐标定位手机。教学示意。

从任务专用模型到开放类型抽取
BERT 先从无标注文本学习上下文，再用任务标签微调；视觉 Transformer 把图像块及其位置编
码成序列。两者都能用注意力连接远处的线索。CLIP 用成对图文学习整图匹配，又把自然语言引
入视觉检索。今天的开放类型抽取则允许用户指定标签；部署难点随之转向标签定义、输出边界与
阈值。 [1, 2, 3, 13]

为什么一条准确的图片说明仍可能丢失信息
CaptionQA（CVPR 2026）用 33,027 道选择题，比较直接看图答题与只读图片说明答题。“桌上
有一部手机”可以完全正确，却不足以回答“充电口朝哪边”。NegBench（CVPR 2025）从反方向检
验文本约束：检索“没有篮子的自行车”时，模型还得排除含篮子的图片。两项实验分别考查描述遗
漏和条件匹配。 [5, 4]

English summary. Transfer changes the evidence a model can use. Reliable evaluation
must also test where the answer occurs, which labels apply, and whether the decision rule
survives a change of domain.




                                                                            文献调研      ·   1
<PARSED TEXT FOR PAGE: 2 / 6>
自然语言处理研究报告         /   迁移学习与信息抽取


迁移收益取决于目标数据
TRANSFER LEARNING / DOMAIN AND LANGUAGE SHIFT

在英文财经新闻中识别公司名，可以先用已有编码器训练分类层，再检验两种干预：用行业文本继
续预训练，或用标注样本调整参数。全量微调更新原权重；低秩适配（LoRA）冻结原权重，学习
较小的更新矩阵。语料来源和更新方式是两个可分别控制的变量。 [6, 7]

同一策略在两项任务上的差距
任务与测试指标            原始 RoBERTa                   领域继续预训练

RCT-500 · micro-   79.3                         82.5（+3.2）
F1

ACL-ARC ·          63.0                         75.4（+12.4）
macro-F1

原文表 8 报告五个随机种子的均值。横向比较能看出同任务上的增益；纵向两行来自不同分类任
务，类别权重也不同。验证新闻 NER 是否受益，需要保持标注量、编码器与任务头一致，另测实
体级 F1。 [6]

如何区分语言差异与标注差异
OpenNER 的 36 个语料覆盖 52 种语言。把标签都映射为人名、地名和机构名后，有些语料仍把
公司的办公地点按用途标为地点，有些仍标为机构。直接比较两种语言的 F1，会把语言和标注习
惯混在一起。Universal NER v2 新增十种语言的 11 个数据集，并提供统一标注规范和平行评测
材料，让同一内容的跨语言比较更可行。 [11, 12]

可检验的假设：若平行文本、统一规范下的差距明显缩小，原始跨语料差距可能部分来自内容或标
注分布。再用本地原创新闻测试，才能知道结果是否适用于自然写作。

权重迁移也有边界
同底座的斯瓦希里语模型移入英语模型部分中间层后，五个基准平均分从 66.98 升到 69.09。对中
文用相同层段时，约 60% 的推理过程切回英语。这个实验说明任务能力可以部分迁移，输出语言
的稳定性也需要独立测量。 [8]




                                                              文献调研   ·   2
<PARSED TEXT FOR PAGE: 3 / 6>
自然语言处理研究报告        /   迁移学习与信息抽取


漏标究竟发生在哪一步
NER / BOUNDARIES, LABELS AND THRESHOLDS

“Paris Hilton visited Paris.” 中，第一个 Paris 属于完整人名，第二个才是地点。严格实体 F1 要
求起点、终点和类型同时正确。下面三种失误都能扣分，修复方法却不同。

症状                可能原因                    验证方法

能报出名称，却高          字符位置生成错误                用同一批预测分别按严格坐标和名称＋
亮到另一次出现                                   类型计分。

公司名总是漏掉           边界规范含糊                  让两位标注员独立标，再用裁决后的规
Inc.                                      则复测。

候选名称已生成，          候选分数低于阈值                保留候选分数，在独立验证集扫描阈
最终输出却漏掉                                   值，画精确率–召回率曲线。

位置误差能单独测出来
Qwen2.5-7B 在英文 CoNLL2003 输出带坐标的 JSON。严格 F1 为 60.84；同一批预测只按名称和
类型计分，F1 为 92.74。31.90 点差距定位了坐标问题。若改为行内标记并由程序计算坐标，仍须
报告原来的严格指标，才能说明修复带来了多少实际收益。 [10]

被阈值过滤的实体，看起来也像模型不认识
Golde 等人在多语言验证集发现，双编码器先分别编码标签和文本，最佳阈值约为 0.20–0.30；交
叉编码器联合编码，最佳阈值约为 0.40–0.50。两种模型都设 0.5，会让排名同时反映识别能力与
决策阈值的适配程度。部署时应先在验证集选阈值，再锁定参数测试；真正零样本的目标域只能直
接承接源域阈值。 [13]

标签规模也是变量。在该论文的配置中，交叉编码器处理超过 250 类时需分批输入，不同批次的
分数难以比较，效果陡降。250 是该配置的观察值。可固定文本和目标类型，逐步加入无关标签、
近义标签，分开检查上下文容量和类型混淆。 [13]




                                                        文献调研   ·   3
<PARSED TEXT FOR PAGE: 4 / 6>
自然语言处理研究报告        /   迁移学习与信息抽取


什么时候值得引入外部证据
RETRIEVAL / CROSS-DOMAIN GENERALIZATION

财经新闻漏掉一家新公司，可能因为模型缺背景知识，也可能因为简称与公司全名的标法不一致。
检索擅长补充前一种信息，而清楚的规则可以检验后一种解释。




图 2 NE-R1 与 IF-WRANER 在 CrossNER 五个领域的 micro-F1 差值。 [14] 表 2。

NE-R1 在 CoNLL-03 上训练后跨域测试，五域平均领先 1.18 点，音乐领域低 1.92 点。这是两个
完整系统的比较。原文另在四个数据集做消融：完整系统平均 87.52，去掉强化学习为 83.57，去
掉多任务初始化为 70.49。检索、初始化和学习策略共同影响最终分数，降幅也不能直接相加。
[14]

两个可以证伪的解释
知识不足：固定模型，给它不含金标答案、但能确认实体身份的人工核查材料。如果人工材料修复
漏报，自动检索却无效，优先检查候选文档的覆盖率与噪声。若材料正确仍然漏报，还要检查证据
融合和边界定位。

规范不清：保持检索材料不变，只给模型补一条边界规则。DiZiNER 用多个模型的标注分歧修订
指令；在 CrossNER 上，相对直接使用监督模型提高 6.4 点，相对已有强基线 B2NER 提高 0.4
点。第一项衡量整套规则修订流程的价值，第二项衡量与已有方案的差距。 [15]

还需要测算每次修复的成本
给所有样本追加检索或推理会增加计算。英文科学问答实验中，同一模型在 10,000 与 16,000 词
元预算下的正确率分别为 55.6% 和 53.1%。这个结果来自问答；在 NER 上应实测每次追加检索修
复的漏报数、新增误报数和延迟。 [16]




                                                                文献调研   ·   4
<PARSED TEXT FOR PAGE: 5 / 6>
自然语言处理研究报告      /   迁移学习与信息抽取


英文新闻上的最小验证实验
PROPOSED STUDY / 尚未运行

研究问题：在同等预算下，写清标注规则和引入外部证据，各自能修复哪些英文公司名抽取错误？
下面给出实验设计。前页数值均来自原论文。

先固定数据与评分
按报道日期划分训练、验证、测试集，将转载和近重复文章放在同一组。单列训练集中出现过与未
出现过的公司名。随机划分可能把同名实体分到两侧，掩盖新名称上的退化。严格 micro-F1 为主
指标，另报未见名称召回率和每条报道的第 95 百分位延迟。 [9]

交叉改变两个条件
规则条件            无检索             自动检索

只给类型名称          A · 基线          B · 仅增加证据

增加边界与类型定        C · 仅细化规范       D · 同时使用两者
义

四组共享模型、文本、解码设置和输出格式。比较 B−A 与 D−C，判断检索是否依赖规范。比较
C−A 与 D−B，判断规则是否仍能在已有证据时修复边界。对有争议样本增加人工证据条件，诊断
检索环节。

怎样判断结果可信
逐文档对齐预测，给错例标注漏报、多报、错类型、错边界或错位置。对同一批文档做配对
bootstrap，报告 F1 差值的 95% 区间。样本量小的子组同时报告实体数；阈值、规则和提示词均
在验证集确定。

若总 F1 升高但新名称召回停滞，进一步检查提升是否集中于熟悉名称。若金标边界仍有争议，保
留双人独立标注及裁决记录。若检索修复五个漏报却引入五个新误报，应按下游用途衡量漏报成
本、人工复核量和响应时间。




                                             文献调研   ·   5
<PARSED TEXT FOR PAGE: 6 / 6>
自然语言处理研究报告          /   迁移学习与信息抽取


参考文献
SELECTED PAPERS / 点击原文查看实验条件

[1] Devlin 等，NAACL，2019。BERT: Pre-training of Deep Bidirectional Transformers for Language
Understanding.原文 ↗
[2] Dosovitskiy 等，ICLR，2021。An Image is Worth 16x16 Words: Transformers for Image Recognition
at Scale.原文 ↗
[3] Radford 等，ICML，2021。Learning Transferable Visual Models From Natural Language
Supervision.原文 ↗
[4] Alhamoud 等，CVPR，2025。Vision-Language Models Do Not Understand Negation. 表 1a。原文 ↗
[5] Yang 等，CVPR 主会，2026。CaptionQA: Is Your Caption as Useful as the Image Itself?原文 ↗
[6] Gururangan 等，ACL，2020。Don’t Stop Pretraining: Adapt Language Models to Domains and Tasks.
表 8。原文 ↗
[7] Hu 等，ICLR，2022。LoRA: Low-Rank Adaptation of Large Language Models.原文 ↗
[8] Lasbordes 等，Findings of EMNLP，2026。Rethinking the Multilingual Reasoning Gap with Layer
Swap. 表 1。原文 ↗
[9] Findings of ACL，2025。Random Splitting Negatively Impacts NER Evaluation: Quantifying and
Eliminating the Overestimation of NER Performance.原文 ↗
[10] Zhan 等，Findings of EMNLP，2026。Assessment of Generative Named Entity Recognition in the
Era of Large Language Models.原文 ↗
[11] Palen-Michel 等，EMNLP 主会，2025。OpenNER 1.0: Standardized Open-Access Named Entity
Recognition Datasets in 50+ Languages. 第 3.4 节。原文 ↗
[12] Blevins 等，LREC，2026。Universal NER v2: Towards a Massively Multilingual Named Entity
Recognition Benchmark.原文 ↗
[13] Golde 等，EMNLP Findings，2026。What Matters When Building Universal Multilingual Named
Entity Recognition Models? 图 2–4、表 7。原文 ↗
[14] Chen 等，EMNLP 主会，2026。NE-R1: Enhancing Named Entity Recognition Model via
Reinforcement Learning. 表 2、3。原文 ↗
[15] Kim 与 Yoon，ACL 主会，2026。DiZiNER: Disagreement-guided Instruction Refinement via
Simulating Pilot Annotation for Zero-shot Named Entity Recognition. 表 1、2。原文 ↗
[16] Zhou 等，Findings of ACL，2026。When More Thinking Hurts: Overthinking in LLM Test-Time
Compute Scaling. 表 3。原文 ↗




                                                                                   文献调研        ·   6
