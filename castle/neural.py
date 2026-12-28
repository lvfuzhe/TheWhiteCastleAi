"""Optional PyTorch policy/value network and portable, data-only web weights."""

import base64

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .encoding import ACTION_SIZE, BOARD_SIZE, TASK_SIZE, board, candidates, tasks
from .state import check
from .tree import Value

FORMAT = "castle-pv-1"
WIDTH = 256
MARGIN_SCALE = 30
SCORE_SCALE = 100


def observe(s, moves):
    return tuple(np.asarray(x, dtype=np.float32) for x in (board(s), tasks(s), candidates(s, moves)))


def batch(observations):
    boards, queues, moves = zip(*observations)
    lengths = torch.tensor([len(q) for q in queues])
    counts = torch.tensor([len(m) for m in moves])
    rows = pad_sequence(list(map(torch.as_tensor, moves)), batch_first=True)
    mask = torch.arange(rows.size(1))[None, :] < counts[:, None]
    return (
        torch.from_numpy(np.stack(boards)),
        pad_sequence(list(map(torch.as_tensor, queues)), batch_first=True),
        lengths,
        rows,
        mask,
    )


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH)
        )

    def forward(self, x):
        return x + self.block(x)


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.queue = nn.GRU(TASK_SIZE, 64, batch_first=True)
        self.trunk = nn.Sequential(
            nn.Linear(BOARD_SIZE + 64, WIDTH), *(Residual() for _ in range(6)), nn.LayerNorm(WIDTH)
        )
        self.action = nn.Linear(ACTION_SIZE, 128)
        self.context = nn.Linear(WIDTH, 128)
        self.policy = nn.Sequential(nn.SiLU(), nn.Linear(128, 1))
        self.value = nn.Sequential(nn.Linear(WIDTH, 128), nn.SiLU(), nn.Linear(128, 3))
        for head in (self.policy, self.value):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, boards, queues, lengths, moves, mask):
        sequence, _ = self.queue(queues)
        pending = sequence[torch.arange(len(boards), device=boards.device), lengths - 1]
        state = self.trunk(torch.cat((boards, pending), dim=1))
        hidden = self.action(moves) + self.context(state).unsqueeze(1)
        logits = moves[:, :, -1] + self.policy(hidden).squeeze(-1)
        return logits.masked_fill(~mask, -torch.inf), self.value(state)


class NeuralPolicy:
    def __init__(self, net):
        self.net = net.eval()

    @property
    def weights(self):
        # The web archive never needs pickle or a reference to a mutable training file.
        vector = torch.nn.utils.parameters_to_vector(self.net.parameters()).detach().cpu()
        raw = vector.numpy().astype("<f4", copy=False).tobytes()
        return {"format": FORMAT, "data": base64.b64encode(raw).decode("ascii")}

    @classmethod
    def from_weights(cls, weights):
        check(weights.get("format") == FORMAT, "策略价值模型版本不兼容。")
        check(isinstance(weights.get("data"), str), "策略价值模型缺少权重。")
        net = Network()
        raw = base64.b64decode(weights["data"], validate=True)
        values = np.frombuffer(raw, dtype="<f4")
        check(
            values.size == sum(p.numel() for p in net.parameters()) and np.isfinite(values).all(),
            "策略价值模型权重无效。",
        )
        torch.nn.utils.vector_to_parameters(torch.from_numpy(values.copy()), net.parameters())
        return cls(net)

    @torch.inference_mode()
    def predict(self, observation):
        logits, values = self.net(*batch([observation]))
        margin, total = values[0, 1:].tolist()
        # Predict the mean of both final scores as well as their difference for the analysis UI.
        mean = (total + 0.5) * SCORE_SCALE
        delta = margin * MARGIN_SCALE / 2
        return logits[0].softmax(0).tolist(), Value(
            mean + delta, mean - delta, torch.sigmoid(values[0, 0]).item()
        )

    def rank(self, s, moves):
        return self.predict(observe(s, moves))[0]

    def choose(self, s, moves, rng):
        if len(moves) == 1:
            return moves[0]
        return max(zip(self.rank(s, moves), moves), key=lambda pair: pair[0])[1]
