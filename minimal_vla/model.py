from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class MinimalVLAConfig:
    state_dim: int
    action_dim: int
    chunk_size: int
    image_height: int
    image_width: int
    n_action_steps: int = 10
    vocab_size: int = 257
    max_language_tokens: int = 48
    dim_model: int = 256
    n_heads: int = 8
    dim_feedforward: int = 1024
    n_context_layers: int = 2
    n_action_layers: int = 4
    dropout: float = 0.1
    num_denoise_steps: int = 10
    min_period: float = 4e-3
    max_period: float = 4.0

    def to_dict(self) -> dict:
        return asdict(self)


class MinimalVLAPolicy(nn.Module):
    def __init__(self, config: MinimalVLAConfig) -> None:
        super().__init__()
        if config.n_action_steps > config.chunk_size:
            raise ValueError("n_action_steps must be <= chunk_size.")
        self.config = config
        self.model = MinimalVLAFlowMatching(config)
        self.reset()

    def reset(self) -> None:
        self._action_queue = deque([], maxlen=self.config.n_action_steps)

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        return self.model.sample_actions(batch)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict[str, float]]:
        losses = self.model(batch)
        action_is_pad = batch.get("action_is_pad")
        if action_is_pad is None:
            loss = losses.mean()
        else:
            valid_mask = ~action_is_pad.unsqueeze(-1)
            num_valid = valid_mask.sum() * losses.shape[-1]
            loss = (losses * valid_mask).sum() / num_valid.clamp_min(1)
        return loss, {"flow_mse": float(loss.item())}


class MinimalVLAFlowMatching(nn.Module):
    def __init__(self, config: MinimalVLAConfig) -> None:
        super().__init__()
        self.config = config
        self.image_encoder = SmallImageEncoder(config.dim_model)
        self.language_embed = nn.Embedding(config.vocab_size, config.dim_model, padding_idx=0)
        self.language_pos_embed = nn.Embedding(config.max_language_tokens, config.dim_model)
        self.state_proj = nn.Linear(config.state_dim, config.dim_model)
        context_layer = nn.TransformerEncoderLayer(
            d_model=config.dim_model,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context_encoder = nn.TransformerEncoder(context_layer, num_layers=config.n_context_layers)

        self.action_in_proj = nn.Linear(config.action_dim, config.dim_model)
        self.action_time_mlp_in = nn.Linear(config.dim_model * 2, config.dim_model)
        self.action_time_mlp_out = nn.Linear(config.dim_model, config.dim_model)
        self.action_pos_embed = nn.Embedding(config.chunk_size, config.dim_model)
        action_layer = nn.TransformerDecoderLayer(
            d_model=config.dim_model,
            nhead=config.n_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.action_decoder = nn.TransformerDecoder(action_layer, num_layers=config.n_action_layers)
        self.action_out_proj = nn.Linear(config.dim_model, config.action_dim)

    def sample_noise(self, shape: torch.Size | tuple[int, ...], device: torch.device) -> Tensor:
        return torch.randn(shape, dtype=torch.float32, device=device)

    def sample_time(self, batch_size: int, device: torch.device) -> Tensor:
        beta_dist = torch.distributions.Beta(concentration1=1.5, concentration0=1.0)
        time = beta_dist.sample((batch_size,)).to(device=device, dtype=torch.float32)
        return time * 0.999 + 0.001

    def encode_context(self, batch: dict[str, Tensor]) -> Tensor:
        image = batch["observation.images"][0] if isinstance(batch["observation.images"], list) else batch["observation.images"]
        image_tokens = self.image_encoder(image * 2.0 - 1.0)

        language_tokens = batch["language_tokens"]
        language_mask = batch["language_attention_mask"].bool()
        positions = torch.arange(language_tokens.shape[1], device=language_tokens.device)
        language = self.language_embed(language_tokens) + self.language_pos_embed(positions).unsqueeze(0)
        language = language * language_mask.unsqueeze(-1)

        state = self.state_proj(batch["observation.state"]).unsqueeze(1)
        context = torch.cat([image_tokens, language, state], dim=1)

        batch_size = context.shape[0]
        image_mask = torch.ones(batch_size, image_tokens.shape[1], dtype=torch.bool, device=context.device)
        state_mask = torch.ones(batch_size, 1, dtype=torch.bool, device=context.device)
        valid_mask = torch.cat([image_mask, language_mask, state_mask], dim=1)
        return self.context_encoder(context, src_key_padding_mask=~valid_mask)

    def embed_action_suffix(self, noisy_actions: Tensor, time: Tensor) -> Tensor:
        action_emb = self.action_in_proj(noisy_actions)
        time_emb = create_sinusoidal_time_embedding(
            time,
            self.config.dim_model,
            self.config.min_period,
            self.config.max_period,
        ).to(dtype=action_emb.dtype)
        time_emb = time_emb[:, None, :].expand_as(action_emb)
        action_time_emb = torch.cat([action_emb, time_emb], dim=-1)
        action_time_emb = self.action_time_mlp_in(action_time_emb)
        action_time_emb = F.silu(action_time_emb)
        action_time_emb = self.action_time_mlp_out(action_time_emb)

        positions = torch.arange(noisy_actions.shape[1], device=noisy_actions.device)
        return action_time_emb + self.action_pos_embed(positions).unsqueeze(0)

    def predict_velocity(self, context: Tensor, noisy_actions: Tensor, time: Tensor) -> Tensor:
        suffix = self.embed_action_suffix(noisy_actions, time)
        decoded = self.action_decoder(tgt=suffix, memory=context)
        return self.action_out_proj(decoded)

    def forward(
        self,
        batch: dict[str, Tensor],
        noise: Tensor | None = None,
        time: Tensor | None = None,
    ) -> Tensor:
        actions = batch["action"]
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1.0 - time_expanded) * actions
        target_velocity = noise - actions
        context = self.encode_context(batch)
        predicted_velocity = self.predict_velocity(context, x_t, time)
        return F.mse_loss(predicted_velocity, target_velocity, reduction="none")

    @torch.no_grad()
    def sample_actions(self, batch: dict[str, Tensor], noise: Tensor | None = None) -> Tensor:
        context = self.encode_context(batch)
        batch_size = context.shape[0]
        device = context.device
        if noise is None:
            noise = self.sample_noise(
                (batch_size, self.config.chunk_size, self.config.action_dim),
                device,
            )

        x_t = noise
        dt = -1.0 / self.config.num_denoise_steps
        for step in range(self.config.num_denoise_steps):
            time_value = 1.0 + step * dt
            time = torch.full((batch_size,), time_value, dtype=torch.float32, device=device)
            velocity = self.predict_velocity(context, x_t, time)
            x_t = x_t + dt * velocity
        return x_t


class SmallImageEncoder(nn.Module):
    def __init__(self, dim_model: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, dim_model, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, dim_model),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

    def forward(self, image: Tensor) -> Tensor:
        features = self.net(image)
        return features.flatten(2).transpose(1, 2)


def create_sinusoidal_time_embedding(
    time: Tensor,
    dimension: int,
    min_period: float,
    max_period: float,
) -> Tensor:
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    if time.ndim != 1:
        raise ValueError("time must have shape (batch_size,)")

    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=torch.float32, device=time.device)
    period = min_period * (max_period / min_period) ** fraction
    radians = (2.0 * math.pi / period)[None, :] * time[:, None]
    return torch.cat([torch.sin(radians), torch.cos(radians)], dim=-1)

