import pytest

from pa_rl.env.synth import generate_user
from support import write_tiny_training_files


@pytest.fixture
def user(tmp_path):
    root = tmp_path / "u000"
    tasks = generate_user(root, "u000", seed=7, variant="A")
    return root, tasks


@pytest.fixture
def tiny_training_files(tmp_path):
    import torch

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield write_tiny_training_files(tmp_path)
    torch.set_num_threads(previous_threads)
