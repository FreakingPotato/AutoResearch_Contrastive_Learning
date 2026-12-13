# H 全局查询等权的 CPU 核验

本目录依据 2026-12-13 10:45:26 UTC 的 [H 协议](https://github.com/FreakingPotato/AutoResearch_Contrastive_Learning/blob/main/experiments/pretraining/H-global-mean-protocol.md)建立。H 仍处于隔离 CPU 准备阶段，正式预检、训练和评估均未准入。

`global_query_mean.py` 继承 B 的可微跨卡键、两个视图的联合负项和正对权重。每秩将整个双向本地均值乘 `2 * n_local / N_global`。可微 gather 的反向已汇总来自各秩的键梯度，DDP 再平均参数梯度，得到全局查询对等权的梯度。`N_global` 取 B 已去除填充的键张量长度，复用原有大小集合通信。`unscaled_local_mean_loss` 记录 B 的本地均值，`mean_loss` 记录用于反传的缩放标量。将后者跨秩取均值即可还原全局目标。正项、负项等组成指标仍沿用 B 的本地均值口径。

`check_global_query_mean.py` 用 64 位浮点数和双进程 CPU Gloo 比较现有集中式公式。相同的 48 对分别切为 9/39、39/9、24/24，另用 78 对检查 39/39。检查两个视图双向损失、正对权重、负列填充排除、DDP 参数梯度和本地投影梯度除以 2 后的对应集中式行。用相同的模型参数和合成输入比对等批量时 H 与 B 的逐位结果，并按全局原顺序核对三种 48 对分片。这里的分片不变性只针对固定投影输入和负例集合。真实编码器与局部 BatchNorm 的前后向、GPU 恢复、吞吐、显存和验证效果均未测量。`source-pins.sha256` 固定协议、B 损失、基线训练器及原始模型、数据与配置实现。

从工作区根目录运行。

```bash
sha256sum -c staged-H-global-mean/source-pins.sha256
env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 PYTHONPATH=work/autoresearch/pretraining:work/Orthrus \
  nice -n 10 ionice -c 3 work/venv/bin/python staged-H-global-mean/check_global_query_mean.py \
  --out staged-H-global-mean/cpu-receipt.json
```

复跑时在本目录选择新的收据路径。检查失败时保留对应的失败收据。
