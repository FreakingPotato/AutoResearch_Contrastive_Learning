# G 与 E 等墙时组合补丁验收

`G-E-walltime.patch` 从预训练根目录应用。候选副本位于 `candidate/work/autoresearch/pretraining`，基线副本位于 `baseline/work/autoresearch/pretraining`。补丁从当前旧版源码到组合候选一次生成。新旧文件、冻结输入和原 G 审核制品的 SHA-256 见 `G-E-walltime-manifest.json`。

E 补测在双训练种子 2,700 步排名冻结后才可使用余量。现有主线种子 0、原已承诺分支、在途任务、确认窗口和磁盘底线优先扣除。首次为四档完整预留，待接续只为尚未入队且可达的阶段保留额度。追加事件含冻结排名与补测协议 SHA，接续父档用原评分与检查点回执核对。E 的既有普通轨迹继续用于普通分析。补测里累计训练墙时超过 5,400 秒的点保留原生评分并另列排除状态，补测的达标、均值及同预算计算都使用筛选后的观测。普通流程回退接管 E 时只复用已通过真实同档 B0 配对的权重。

`planner-fixtures.log`、`g-admission-fixtures.log`、`e-walltime-fixtures.log` 是隔离 CPU 测试。真实计划的只读演练见 `adaptive-planner-real-dry-run.json` 和 `finalizer-real-dry-run.json`。旧 G 候选与组合版本对同一份真实快照的原生达标时间报告逐字节对照。

上线窗口需等待真实 G 门禁进程进入终态。G 物理通过时，由负责人独立核对实际回执和归档旧政策，按组合清单的五份当前源码 SHA 封 `diagnostics/G-admission-lock.json`。字段仍为 `schema_version`、`receipt_sha256`、`source_bundle_sha256` 和 `admission_sources`。后者使用组合候选中的 `adaptive_planner.py`、`adaptive_evidence.py`、`g_evidence.py`、`scheduler-plan.md` 和 `evaluation/finalize_research.py`。G 门禁失败时，组合流程可按 E 自身的条件运行，G 保持无通过锁且无法准入。等待中的门禁及现行研究服务与计划均由负责人单独管理。
