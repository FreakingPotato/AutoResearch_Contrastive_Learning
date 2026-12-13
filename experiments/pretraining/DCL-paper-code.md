# Orthrus 与 DCL 负项的公式和实现

2026-12-13 查核。[PMC 的 Orthrus 预印本](https://pmc.ncbi.nlm.nih.gov/articles/PMC11482885/)在式（5）对两视图中不属于当前正对的样本求和后取一次对数，正项另给样本权重。[Yeh 等的 DCL 原文](https://arxiv.org/pdf/2110.06848)在式（2）定义两视图合并的负项和，式（6）对该和取对数。[Nature Methods 正式发表版本](https://www.nature.com/articles/s41592-026-03064-3)的 Methods 全文此次未能独立核验。式号只指上述公开文本，不外推到期刊版或其他会议版本。

把掩码后同视图、跨视图的负样本指数和分别写为 S 和 T。[冻结上游实现第 355–365 行](https://github.com/bowang-lab/Orthrus/blob/8a26aebbc3883ab9d8b7efd773e1d913c0fbddaa/orthrus/losses.py#L355-L365)计算 `log S + log T`，B0 与 A 保留它。B 与 [F](F-protocol.md) 采用 `log(S + T)`，与预印本展示的负项形式一致。两式的差依赖 S 和 T。对每个负样本 logit 求导，双项形式在两个集合内的导数各自加总为 1，联合形式分别加总为 S/(S+T) 和 T/(S+T)。因此负项相对正项的总力度和两视图的分配都会改变。

冻结的 `losses.py` SHA-256 为 `ad83e75913b27ba8cd9fbce361842241a9dd3525d919d47afb32ea2aa14b794b`。这个对照只说明已查公式与代码的差异，不能证明原作者训练公开权重时采用的具体版本。键侧梯度和两卡损失权重另由分布式测试核验。上游的负样本相似度日志还包含同视图自身项，B 和 F 排除该项，跨组比较须统一重算或省略这项日志。
