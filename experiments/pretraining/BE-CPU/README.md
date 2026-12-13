# B+E 隔离 CPU 核验

本目录依据 2026-12-13 09:55:52 UTC 的 [CPU 准备修订](https://github.com/FreakingPotato/AutoResearch_Contrastive_Learning/blob/main/experiments/pretraining/B-E-CPU-preparation-amendment.md)建立。正式 BE 实验仍未执行、未准入。原比较按原定时点推进，任何正式预检和参选仍须满足[前瞻修订](https://github.com/FreakingPotato/AutoResearch_Contrastive_Learning/blob/main/experiments/pretraining/B-E-prospective-amendment.md)的条件。

`be_composition.py` 在 E 的初始化基础上装配 B 的 `SingleLogSumExpDCL`，直接复用 E 的九批窗口数据流和恢复核验，使用独立的 BE 检查点元数据。该模块只提供参考装配和恢复接口，无训练命令或调度入口。`source-pins.sha256` 固定三份 BE 记录、E 协议、引用实现和检查器、训练索引清单及 13 个冻结基线文件。

`check_be_composition.py` 覆盖以下范围。

- 双进程 CPU Gloo 使用 9/39、39/39、9/39 的局部批大小。四格分别与现有集中式公式比较损失、两视图投影梯度和 DDP 参数梯度。额外检查 B 与 BE 的联合负项、跨卡键梯度及同输入一致性。同输入一致性仅验证目标函数，真实重组会改变一起出现的负样本。
- 两种子各用现有独立 B0 审计器核对首个完整 900 步区间的 200 窗和 56,700 对。匹配 B0 的有效遮罩及正对摘要、每个重组批的有序摘要和来源计数。游标 889 重建后逐张量比对余下的 22 个局部批，并核对原 E 检查器覆盖的边界及末尾窗口。
- 从本地临时 CPU 夹具生成检查点，校验完整模型、79 项 AdamW 状态、日程、投影局部 BatchNorm、两秩的 Python/NumPy/CPU Torch 随机状态，并比较恢复前后的下一步夹具更新。使用原评估加载器严格读取同一六轨架构及编码器摘要。夹具用合成投影输入和编码器梯度验证状态读写，未执行 Mamba CUDA 前向，也未读取验证面板、保留划分或正式测试数据。

从工作区根目录运行。

```bash
sha256sum -c staged-BE-composition/source-pins.sha256
env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 PYTHONPATH=work/autoresearch/pretraining:work/autoresearch/pretraining/evaluation:work/Orthrus \
  nice -n 10 ionice -c 3 work/venv/bin/python staged-BE-composition/check_be_composition.py \
  --out staged-BE-composition/cpu-receipt.json
```

复跑使用目录中新的 JSON 路径。临时夹具检查点在检查结束时清理。实际 GPU 预检仍需验证编码器前后向、恢复、真实吞吐及峰值显存。CPU 收据不能用于估算这些结果或 BE 分数。
