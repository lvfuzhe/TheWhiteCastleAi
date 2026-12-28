"""Shared command-line and browser defaults without importing PyTorch."""

SMALL = {
    "games": 8,
    "workers": 2,
    "simulations": 8,
    "eval_games": 4,
    "capacity": 8192,
    "batch_size": 128,
    "updates": 0,
    "lr": None,
}
TEN_K = {
    "games": 200,
    "workers": 4,
    "simulations": 32,
    "eval_games": 64,
    "capacity": 65536,
    "batch_size": 256,
    "updates": 128,
    "lr": 0.0001,
}
