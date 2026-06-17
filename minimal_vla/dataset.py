from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from PIL import Image
from torch.utils.data import Dataset

from minimal_vla.config import DatasetConfig, DatasetInfo, NormalizationStats

DATA_ALIGNMENT = "prev_image_for_current_state"
PAD_TOKEN_ID = 0
BYTE_TOKEN_OFFSET = 1
BYTE_VOCAB_SIZE = 257


def to_1d_float_tensor(value) -> torch.Tensor:
    return torch.as_tensor(value, dtype=torch.float32).flatten()


def to_image_tensor(value) -> torch.Tensor:
    if isinstance(value, Image.Image):
        tensor = torch.from_numpy(np.asarray(value))
    else:
        tensor = torch.as_tensor(value)
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D image tensor, got shape={tuple(tensor.shape)}")
    if tensor.shape[-1] in (1, 3):
        tensor = tensor.permute(2, 0, 1)
    elif tensor.shape[0] not in (1, 3):
        raise ValueError(f"Unsupported image shape={tuple(tensor.shape)}")
    tensor = tensor.contiguous().to(torch.float32)
    if tensor.max().item() > 1.5:
        tensor = tensor / 255.0
    return tensor


def tokenize_task(task: str, max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    text = task if task.endswith("\n") else task + "\n"
    encoded = list(text.encode("utf-8"))[:max_length]
    tokens = torch.zeros(max_length, dtype=torch.long)
    mask = torch.zeros(max_length, dtype=torch.bool)
    if encoded:
        values = torch.tensor([byte + BYTE_TOKEN_OFFSET for byte in encoded], dtype=torch.long)
        tokens[: len(encoded)] = values
        mask[: len(encoded)] = True
    return tokens, mask


@dataclass
class DatasetTensors:
    state_mean: torch.Tensor
    state_std: torch.Tensor
    action_mean: torch.Tensor
    action_std: torch.Tensor


class LeRobotVLADataset(Dataset):
    def __init__(
        self,
        dataset_cfg: DatasetConfig,
        dataset_info: DatasetInfo,
        stats: NormalizationStats,
        chunk_size: int,
        max_language_tokens: int,
    ) -> None:
        self.dataset = LeRobotDataset(repo_id=dataset_cfg.repo_id, root=dataset_cfg.root)
        self.image_key = f"observation.images.{dataset_info.image_key}"
        self.chunk_size = int(chunk_size)
        self.language_tokens, self.language_attention_mask = tokenize_task(
            dataset_cfg.task,
            max_language_tokens,
        )
        self.norm = DatasetTensors(
            state_mean=torch.tensor(stats.state_mean, dtype=torch.float32),
            state_std=torch.tensor(stats.state_std, dtype=torch.float32),
            action_mean=torch.tensor(stats.action_mean, dtype=torch.float32),
            action_std=torch.tensor(stats.action_std, dtype=torch.float32),
        )
        self.episode_start_index, self.episode_end_exclusive = self._build_episode_bounds()
        self.valid_indices = self._build_valid_indices()

    def _build_episode_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        if hasattr(self.dataset, "episode_data_index"):
            episode_data_index = self.dataset.episode_data_index
            starts = np.asarray(episode_data_index["from"], dtype=np.int64)
            ends = np.asarray(episode_data_index["to"], dtype=np.int64)
            if ends.size > 0 and int(np.max(ends)) == len(self.dataset) - 1:
                ends = ends + 1
            index_to_start = np.empty(len(self.dataset), dtype=np.int64)
            index_to_end = np.empty(len(self.dataset), dtype=np.int64)
            for start, end in zip(starts.tolist(), ends.tolist(), strict=True):
                index_to_start[start:end] = start
                index_to_end[start:end] = end
            return index_to_start, index_to_end

        episode_ids = np.asarray([int(self.dataset[i]["episode_index"]) for i in range(len(self.dataset))], dtype=np.int64)
        index_to_start = np.empty(len(self.dataset), dtype=np.int64)
        index_to_end = np.empty(len(self.dataset), dtype=np.int64)
        start = 0
        while start < len(episode_ids):
            end = start + 1
            while end < len(episode_ids) and episode_ids[end] == episode_ids[start]:
                end += 1
            index_to_start[start:end] = start
            index_to_end[start:end] = end
            start = end
        return index_to_start, index_to_end

    def _build_valid_indices(self) -> np.ndarray:
        valid = []
        for index in range(len(self.dataset)):
            if index > int(self.episode_start_index[index]):
                valid.append(index)
        return np.asarray(valid, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.valid_indices))

    def _normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        return (state - self.norm.state_mean) / self.norm.state_std

    def _normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        return (action - self.norm.action_mean) / self.norm.action_std

    def __getitem__(self, dataset_index: int) -> dict[str, torch.Tensor]:
        index = int(self.valid_indices[dataset_index])
        item = self.dataset[index]
        image_item = self.dataset[index - 1]

        state = self._normalize_state(to_1d_float_tensor(item["observation.state"]))
        image = to_image_tensor(image_item[self.image_key])
        episode_end = int(self.episode_end_exclusive[index])

        action_chunk = []
        action_is_pad = []
        for offset in range(self.chunk_size):
            action_index = min(index + offset, episode_end - 1)
            future_item = self.dataset[action_index]
            action_chunk.append(self._normalize_action(to_1d_float_tensor(future_item["action"])))
            action_is_pad.append(action_index != index + offset)

        return {
            "observation.state": state,
            "image": image,
            "language_tokens": self.language_tokens.clone(),
            "language_attention_mask": self.language_attention_mask.clone(),
            "action": torch.stack(action_chunk, dim=0),
            "action_is_pad": torch.tensor(action_is_pad, dtype=torch.bool),
        }

