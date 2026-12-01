"""A masked temporal CNN with one prediction per complete recording."""

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

LABELS = ("N", "A", "O", "~")
MODEL_VERSION = 1


def recording_batch(waveforms):
    lengths = torch.tensor([len(wave) for wave in waveforms], dtype=torch.long)
    return pad_sequence(waveforms, batch_first=True).unsqueeze(1), lengths


class RhythmCNN(nn.Module):
    def __init__(self):
        super().__init__()
        specs = ((1, 16, 21, 5), (16, 24, 11, 3), (24, 40, 9, 2), (40, 64, 9, 2), (64, 64, 9, 1))
        self.strides = [spec[3] for spec in specs]
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(i, o, k, stride=s, padding=k // 2, bias=False),
                          nn.BatchNorm1d(o), nn.ReLU())
            for i, o, k, s in specs
        ])
        self.head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.25), nn.Linear(64, len(LABELS)))

    def forward(self, waveforms, lengths):
        for stride, block in zip(self.strides, self.blocks):
            waveforms = block(waveforms)
            lengths = (lengths + stride - 1) // stride
            mask = torch.arange(waveforms.shape[-1], device=waveforms.device) < lengths[:, None, None]
            waveforms = waveforms.masked_fill(~mask, 0)
        mean = waveforms.sum(-1) / lengths[:, None]
        maximum = waveforms.amax(-1)
        return self.head(torch.cat((mean, maximum), dim=1))
