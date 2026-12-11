"""Shared frequency-design primitives and environment identity."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np
import torch


@torch.no_grad()
def mirror_update(data, f, gradient, params, *, sensitivity=False):
    """Negative-entropy mirror step with exact box projection in log space.

    The raw gradient is not modified in place. Optional clipping applies only
    to the design update, not to reported AD gradient comparisons.
    """
    if sensitivity:
        # Appendix B.2 evaluates the norm in double precision and uses clamp projection.
        norm = torch.linalg.vector_norm(gradient.double()).item()
        clip = params.gradient_clip_norm
        scale = min(1.0, clip / norm) if clip is not None and norm > 0 else 1.0
        g = gradient * scale
        f_next = (f.log() - params.mu * g).clamp(data['f_min'].log(), data['f_max'].log()).exp()
        f_next = f_next.clamp(data['f_min'], data['f_max'])
        return f_next, norm, scale
    norm = torch.linalg.vector_norm(gradient)
    scale = 1.0
    if params.gradient_clip_norm is not None:
        scale = min(1.0, params.gradient_clip_norm / max(float(norm.item()), 1e-30))
    g = gradient * scale
    log_next = torch.maximum(data['f_min'].log(), torch.minimum(data['f_max'].log(), f.log()-params.mu*g))
    f_next = torch.maximum(data['f_min'], torch.minimum(data['f_max'], log_next.exp()))
    return f_next, float(norm.item()), scale


def environment_fingerprint(env):
    """Detect demand, ordering, network, or cost changes before replay."""
    h = hashlib.sha256()
    for key in ('line_ids', 'station_ids', 'od_pairs', 'sections', 'path_od',
                'path_index', 'path_section', 'strategy_section', 'member_strategy',
                'member_line', 'boarding_segment', 'onboard_member', 'onboard_segment',
                'segment_line', 'd', 'q', 't', 'kappa', 'f_min', 'f_max', 'p0', 'pi0'):
        a = np.ascontiguousarray(getattr(env, key))
        h.update(key.encode()); h.update(str(a.shape).encode()); h.update(str(a.dtype).encode()); h.update(a.tobytes())
    h.update(json.dumps(asdict(env.cost), sort_keys=True).encode())
    return h.hexdigest()


def freq_cols(env, f):
    return {**{f'f_{int(l)}_veh_s':float(x) for l,x in zip(env.line_ids,f)},
            **{f'f_{int(l)}_veh_h':float(x)*3600 for l,x in zip(env.line_ids,f)}}


def canonical_f(env, f):
    """Only repair floating-point bound roundoff; never round cache keys."""
    f = np.asarray(f, dtype=np.float64)
    lo, hi = np.asarray(env.f_min), np.asarray(env.f_max)
    if f.shape != lo.shape or not np.isfinite(f).all() or np.any(f<lo-2e-9) or np.any(f>hi+2e-9):
        raise ValueError('Invalid frequency vector or outside bounds.')
    return np.ascontiguousarray(np.clip(f,lo,hi),dtype='<f8')
