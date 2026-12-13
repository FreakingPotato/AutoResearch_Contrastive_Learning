# G 条件准入补丁验收

本目录的 `G-admission.patch` 从预训练根目录应用。逐文件新旧版本和冻结输入校验见 `G-admission-manifest.json`。候选副本位于 `candidate/work/autoresearch/pretraining`，基线副本位于 `baseline/work/autoresearch/pretraining`。独立目录完成补丁试应用和候选文件逐字节比对。

调度器在完整原比较仍有在途时评估 G 准入。已准入的两训练种子按真实父档与同档 B0 续跑至 2,700 步，早期正负分都保留。资源确证不足的终态绑定 G 首次准入决策，记录尚缺档位并先重新检查原比较额度。正式 G 选型要求两个种子都有 2,700 步完整配对结果。原四格 DCL 归因继续使用 B0/A/B/F。报告将 G 的训练损失单独出图，达标时间使用已有实测检查点时间和阈值。

GPU 验收复算冻结门禁的逐卡原始记录、三个作业、初次回绕及独立第 64 步副本。旧调度代码按门禁原清单从 `diagnostics/G-gate-sources` 核对，新调度代码按单独的部署审核锁核对。正式训练档复核队列、来源、学习率、两卡 RNG 数据结构及真实父子状态。900 步中间权重从在线张量计算编码器 SHA，只有实际的双卡启动或结束收据才用于核对双卡状态。正式选择的双向锁、每侧 336 项确认、790 项测试及两个各含 19 个数据集的特征清单释放由原流程处理。

部署负责人在真实 GPU 门禁正常退出并完成独立审核后，负责在预训练根目录的 `diagnostics/G-admission-lock.json` 写入四个字段。当前真实门禁没有可供封存的通过结果。

| 锁字段 | 取值来源 |
|---|---|
| `schema_version` | 整数 1 |
| `receipt_sha256` | 完整实际 `diagnostics/G-preflight/receipt.json` 的 SHA-256 |
| `source_bundle_sha256` | 已独立核准的历史门禁输入 bundle SHA-256 |
| `admission_sources` | 本目录差异清单中实际拟部署的 `adaptive_planner.py`、`adaptive_evidence.py`、`g_evidence.py`、`scheduler-plan.md`、`evaluation/finalize_research.py` 五个候选 SHA-256 |

`planner-fixtures.log` 和 `g-admission-fixtures.log` 是 CPU 夹具输出。夹具的合成数据仅存在临时目录。真实 29 项计划的只读演练见 `adaptive-planner-real-dry-run.json`、`finalizer-real-dry-run.json` 和 `real-gate-read-only.log`。真实验证收据的达标时间演练也写出隔离副本中的 `candidate/work/autoresearch/pretraining/evaluation/report/public-time-to-performance.json`，其中工作区检查点路径可相对定位。
