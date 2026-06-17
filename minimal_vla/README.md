# minimal_vla

这个目录是一个学习用的最小 VLA。它模仿 LeRobot `SmolVLA` 的核心数据流，但不加载真实的 `SmolVLM2-500M` 预训练 VLM，因此更容易读源码和单步调试。

## 对应 SmolVLA 的部分

- 输入 prefix：
  - `observation.images.<camera>`
  - `observation.state`
  - 自然语言任务文本
- action expert 输入：
  - noisy action chunk
  - flow-matching 时间 `t`
- 训练目标：
  - 采样噪声 `noise`
  - 构造 `x_t = t * noise + (1 - t) * action`
  - 预测速度场 `noise - action`
  - 用 MSE 训练
- 推理：
  - 从高斯噪声 action chunk 开始
  - 从 `t=1` 积分到 `t=0`
  - 得到可执行 action chunk
  - `select_action` 用 action queue 逐步输出

## 和官方 SmolVLA 的差异

- 官方使用预训练 `SmolVLM2-500M-Video-Instruct` 作为视觉语言 backbone。
- 这里使用小 CNN 编码图像，用 byte tokenizer 编码任务文本，用 Transformer encoder/decoder 表达 prefix + action expert。
- 官方支持 KV cache、RTC、padding 到 `max_state_dim/max_action_dim`、多相机和预训练权重微调；这里只保留最核心的 flow-matching 学习路径。

## 数据对齐

这个 repo 自己采的数据和 `minimal_act` 一样有一帧 observation 对齐问题：

- `observation.state` 是上一时刻状态
- 图像是当前时刻图像

所以 `minimal_vla/dataset.py` 保留同样的数据适配：

- 训练时使用“前一条样本的图像 + 当前条样本的 state/action”

这是为了适配这份数据，不是 VLA 算法本身的一部分。

## 运行

重新训练：

```bash
rm -rf outputs/train/minimal_vla
python -m minimal_vla.train --device auto
```

评估：

```bash
python -m minimal_vla.eval --device auto --hide-viewer
```

如果要更接近官方 SmolVLA 的 chunk 执行方式，可以让每次策略调用执行完整 chunk：

```bash
python -m minimal_vla.train --device auto --chunk-size 50 --n-action-steps 50
```

## 关键默认值

- `chunk_size=50`
- `n_action_steps=10`
- `max_language_tokens=48`
- `dim_model=256`
- `n_context_layers=2`
- `n_action_layers=4`
- `num_denoise_steps=10`

看源码时建议按这个顺序读：

1. `minimal_vla/dataset.py`
2. `minimal_vla/model.py`
3. `minimal_vla/train.py`
4. `minimal_vla/eval.py`

