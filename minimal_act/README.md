# minimal_act

这个目录现在改成了尽量贴近 LeRobot 官方 `ACT` 的训练和评估方法，而不是继续走我们前面那条自定义最小变体。

## 现在遵循的 LeRobot 假设

- 输入是“当前时刻”的 observation：
  - `observation.state`
  - `observation.images.<camera>`
- 输出是一个 future action chunk
- 训练时使用 VAE encoder：
  - 输入 `[CLS, robot_state, action_chunk]`
  - 损失为 `L1 + kl_weight * KLD`
- 推理时 latent 设为 `0`
- 评估时使用 LeRobot 风格 `select_action`
  - 如果开启 temporal ensemble，就每步重查策略并在线集成
  - 如果不开启，就按 `n_action_steps` 走 action queue

## 和官方仍有一个差异

这个 repo 自己采出来的数据有一帧 observation 对齐问题：

- `observation.state` 是上一时刻状态
- 图像是当前时刻图像

所以 `minimal_act/dataset.py` 里保留了一个数据适配：

- 训练时使用“前一条样本的图像 + 当前条样本的 state/action”

这是为了适配这份数据，不是 ACT 算法本身的一部分。

## 运行

重新训练：

```bash
rm -rf outputs/train/minimal_act
python -m minimal_act.train --device auto
```

LeRobot 风格评估：

```bash
python -m minimal_act.eval --device auto --temporal-ensemble-coeff 0.01 --n-action-steps 1
```

## 关键默认值

- `chunk_size=100`
- `n_action_steps=1`
- `vision_backbone=resnet18`
- `dim_model=512`
- `n_heads=8`
- `n_encoder_layers=4`
- `n_decoder_layers=1`
- `latent_dim=32`
- `kl_weight=10.0`
- `temporal_ensemble_coeff=0.01`

如果你想更贴官方，可以训练时加：

```bash
python -m minimal_act.train --device auto --pretrained-backbone
```

但这通常会触发 torchvision 下载 ImageNet 预训练权重。
