# G 条件准入实施计划

本文件只规定隔离补丁的验收范围。G 仍处于 [CPU 验证阶段](diagnostics/G-independent-audit.json)，科学条件见 [G 协议](G-protocol.md)。门禁、额度和双种子排程全部通过前，继续执行现行 [调度规则](scheduler-plan.md)。不占用训练卡等 G，不用任何保留种子或测试结果判断准入。

## 1. 先固定门禁证据，再切换规则

- 审查起点为 29 项计划，原始计划 SHA-256 为 `55fe60d9e351107c3e43783326437e0a422ed9fcd93e4c2163dc19f2cc1c3d64`。部署时读取最新计划并核对该前缀及后续合法追加。保留全部原定义、顺序、父链和既往决策。补丁不含计划、状态、日志或任何模型。
- 现有 GPU 门禁固定了下表前三个旧版本。先保留旧字节和哈希，门禁进程结束前不替换它们。验收器按门禁时点的清单复核旧版本，避免从新版调度器调用会重新哈希当前文件的旧 `live_inputs()`。新规则及实现单独锁定。门禁及 worker 封版后再登记实际 SHA、复核输入 bundle SHA 及完整 `receipt.json` SHA。禁止占位值或运行时自我批准。

|相对路径|审查起点 SHA-256|
|---|---|
|adaptive_planner.py|770d449878a68fc7669965e40e5cdc9000735ce018ef286639e3ea35001510fa|
|adaptive_evidence.py|ca532fcb821fd7a4d3b1d3b532457d1ab95e521d83f6885fa84ef2c439c6d5db|
|scheduler-plan.md|7874f6b3e24ee4cf1d2e68052edaa3fdafed52eea52cbeff220cb33cc45eb45a|
|evaluation/finalize_research.py|8fae816bff26feda12b84f439e481b3f2aa33b3e7bdbee41285af169c509ef6c|
|G-protocol.md|28b8e73dafc10268f3c7b1063aca2c9e200aa1255639f27440b8abf453f121cf|
|momentum_queue_g.py|417b8df7caff2c3683cd29b6e4368477d354d3e143965ea15534d3f9ec3e1208|
|check_momentum_queue_g.py|e05b7192d45d2bbbfc864fbe528d8a52f7da82781accf2282eb38e4dfe2c5a9c|
|diagnostics/G-cpu.json|5d78adeb1310cca99b8a7c7144d150a0f1192fded9c8a30b96ee68e947310923|
|diagnostics/G-independent-audit.json|215903abbf93cb3aec5cc130bd9761d94857f56705ddc6f36d2301f3c9049a88|

- 在 `adaptive_evidence.py` 或一个只读的 `g_evidence.py` 增加专用校验，证据嵌套在 `g_preflight` 下，避免触发 E 专用的顶层 `gpu_receipt_sha256` 分支。核对 17 个 CPU 来源、索引、B0 初态、G 入口、门禁两文件、门禁时的预算、三臂成功退出、逐卡实测及权重。绑定独立的第 64 步副本及对应 SHA。核对 B0/G 全 84 步的双视图输入摘要和真实计数，恢复臂核对第 65–84 步的顺序、方向、gid、置换、队列回绕、状态与 RNG。两卡终态各自一致，在线编码器梯度有限非零，教师 EMA 有数值证据，恢复后权重确实变化。单列恢复与不停跑的数值差。
- 从逐卡明细重算第 67–84 步每步较慢卡耗时之和，G 的 `main_loop_seconds` 必须有限、为正且 ≤33.6 秒。另报 matched core、外层开销、有效双视图 nt/s、查询数、显存与主机峰值。拒绝只给平均速度、只有通过标志或缺原始证据的收据。允许缓存由真实文件身份绑定的检查结果，交换文件后须失效。

## 2. 一次承诺六档，按父链逐档追加

- `adaptive_evidence.py` 增加 G 的 entry `momentum_queue_g.py`、stem `momentum-queue` 和 loss `momentum_queue_dcl`。`adaptive_planner.py` 的候选顺序为 A/B/D/E/F/G。新 `scheduler-plan.md` 显式写入条件、预算、平手顺序和退出规则，并同步 `RULE_SHA`。保持 D、further、E、F 的既有优先级，G 排在其后。G 缺证、失败、额度不足或未部署时一律不为 G 等待。
- 首次准入仅限仍有原比较作业在途、六个 B0 对照已定义且无失效链、无 G、无已冻结排名、无收尾交接时。原有比较已结束则关闭准入。提交前在追加锁内复查最新状态、计划字节、规则与证据 SHA、剩余时间和实有空间。门禁后审查至提交之间的耗时也要扣除。保留原有 CAS、持久决策日志、幂等恢复、重复作业防护，记录获准六档和真实预算。
- 先原子追加两个独立初始化种子 0、1 的 900 步任务。后续复用 `screening_extensions("G")`，逐种子要求上一档真实配对和同档 B0 验证齐全，延续至 1,800、2,700 步。早期负差照常推进。已准入的可达档位优先于排名和长曲线，未决档不能被某次预算拒绝静默当作完成。实际失败、缺锚点或依赖永久无效要写明终态，保留另一种子所有可达档位，禁止无限重试。
- 只允许双种子各 2,700 步、完整 144 行、面板/划分/探针/父链一致的 G 进入候选。单种子缺失时连无正式候选的探索回退路径也排除 G。原排序不变，先看双正，再看配对均值和较小差值，容差 `1e-10` 内按固定顺序。保留原四格 DCL 分析，G 单列。无稳健提升时报告探索结果。

## 3. 保守额度覆盖全部入口

令 U 为 `uncommitted_screening` 中 D、E、F 尚未排入且可达的作业总数。R 为硬截止剩余秒数减 21,600 和每个在途作业的 `pending_cost`。训练已核验的作业只扣剩余评估与交接时间。已有任务与 U 不重复计费。

- 门禁前要求 `R ≥ 2820 × (U + 40 + 6) + 825`，入队时按实时 R 复核，去掉已消耗的预检预留。40 项是主种子 20 对，最后从 19,800 到 20,000。不得按经验速度放宽。
- 以 GiB 为单位，预检前要求实际可用空间至少 `8 + 0.5 × (普通待完成数 + U + 20) + 0.625 × (G 待完成数 + 6 + 20) + 2.5`。最后一项用于预检。门禁完成后使用实际剩余空间，不再重复扣已占用诊断文件。实测更大时向上修正每项估计，不预支缓存释放。
- 将 `budget`、`budget_slots`、`append_plan`、`reclaim_features`、`long_curve` 和锁定后的 `replication_proposal` 统一为逐作业计费。后续只计尚缺档位，已排任务转入 pending。种子 1 提前跟进前仍须为种子 0 完整剩余配对留足时间和磁盘。获选 G 与 B0 一对至少 1.125 GiB，已验证单臂只计缺臂，保留 8 GiB 底线。沿用现行可再生缓存回收范围。

## 4. 封存权重证据，沿用线上入口

- 不改训练器、监督器、`continue_from.py`、面板、特征提取、科学探针及官方测试。沿用已在 CPU 验证的 `prepare → --resume → restore`。复核首次真实 GPU 接续。专用证据适配器只读快照，按 G 实际摘要算法核算 encoder、online、teacher 和 queue。核对完整 loss 配置、来源、初态、学习率、数据游标、两卡 RNG、79 个在线 AdamW 状态及步号、两头 BN 计数、有限教师、队列 dtype/形状/gid 和方向计数。步号 s 应满足 `total = 126 × floor(s/2) + 48 × (s mod 2)`，长度为 `min(total,4096)`，指针为 `total mod 4096`。同档 pairs、nt、ortho 必须等于 B0。
- 真实父权重 SHA、同入口、同种子和相邻步都要匹配。核对起点和终点双卡四项摘要与父快照和 final 实值。中间快照允许 `encoder=None`，沿用 `_checkpoint_receipt` 从 `state_dict` 的 `model.*` 张量独立计算摘要，验证 metadata、父链和面板加载摘要。训练中途的 900 步快照仅有一份保存状态，不宣称该步已有独立双卡摘要。下一段以两卡启动回执验证父状态。区分门禁逐步 EMA 证据与正式档位的状态一致性，不从端点臆推每步 EMA。验证及导出均只用在线编码器。
- `evaluation/report.py` 增加 entry 与 objective 映射，`evaluation/plot_performance.py` 增加独立图例和颜色。G 损失单列。验证 `evaluation/time_to_performance.py` 动态读取 METHOD_ENTRY 的行为，沿用观察档位、父链累计墙时和固定阈值。单列训练计时、完整墙时、评估及锁定后复验。
- `evaluation/finalize_research.py` 的 `choose_pair` 和所有入口白名单接受已准入 G。独立复查两种子 2,700 步及种子 0 最深共同档。保留互为对照的双锁、每侧 336 项确认与 790 项官方评估。只有原计划前缀、双锁、确认、两模型和两份 19 数据集特征清单 SHA 一致且 GPU 已释放，才可按 [锁定后复验协议](post-lock-replication.md) 追加同方法后缀。种子 1 优先，种子 2 只按既有条件续开。不得修改锁定结果或读取官方得分决定追加。

## 5. 隔离验收和部署边界

Sol 在独立临时副本交付补丁、基线/新版逐文件 SHA、规则哈希、只读真实计划 dry-run 和 CPU fixture 日志。扩展 `check_adaptive_planner.py`，必要时增加独立证据测试。至少覆盖以下分支。

1. 无门禁、晚到、失败、来源或逐卡记录篡改均不阻塞原排名。33.6 秒恰好通过，超过即拒绝。新旧来源分别绑定。
2. 秒数和字节刚好足够与各差一单位、训练转评估、U 变化、重复启动、CAS 冲突、负差续档、单链失败、两种子齐全冻结与平手末位。
3. 教师、队列、方向、计数、父 SHA、rank 回执、种子或 144 行任一错配均拒绝。覆盖末 200 步、半对复用、G 入选后的双锁、GPU 释放、后缀与种子 2 越权拒绝。核对报告映射和无插值阈值。
4. 对当前副本 dry-apply 后逐字节比对，核原前缀、冻结代码哈希与既有测试。仅由负责人在门禁退出、两侧服务无写操作时替换等待中的 planner/finalizer。主监督器持续运行。若赶不上原比较截止，保留审计并跳过 G。
