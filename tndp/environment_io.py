"""Shared environment construction adapter for experiment drivers."""
from pathlib import Path

def load_environment_module():
    """Load the common network constructor on demand."""
    import environment
    return environment


def build_environment(env_module, network: str, seed, data_dir, device, dtype):
    kwargs = dict(network=network)
    if seed is not None:
        kwargs['seed'] = int(seed)
    if data_dir is not None:
        kwargs['data_dir'] = data_dir
    if device is not None:
        kwargs['device'] = device
    if dtype is not None:
        kwargs['float_dtype'] = dtype
    return env_module.construct_env(**kwargs)


def build_sparse_environment(module, network, seed=None, data_dir=None):
    """Construct a CPU float64 environment for the sparse assignment solvers."""
    root = Path(__file__).resolve().parents[1]
    if data_dir is None:
        for candidate in (Path(getattr(module, 'DATA_DIR', root/'data')), root/'data', root):
            if (candidate/f'lines_{network}.txt').is_file() and (candidate/f'travel_time_{network}.txt').is_file():
                data_dir = candidate
                break
    return module.construct_env(network=network, seed=seed, data_dir=data_dir,
                                device='cpu', float_dtype='float64')
