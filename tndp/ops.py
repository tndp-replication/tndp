"""Numerically stable grouped reductions and the ILD update."""

def group_sum(values, index, size):
    return values.new_zeros(size).index_add_(0, index, values)


def group_min(values, index, size):
    return values.new_full((size,), float('inf')).scatter_reduce_(
        0, index, values, reduce='amin', include_self=True
    )


def group_log_normalize(logits, index, size):
    """Stable log-softmax within each OD or strategy section."""
    maximum = logits.detach().new_full((size,), -float('inf')).scatter_reduce_(
        0, index, logits.detach(), reduce='amax', include_self=True
    )
    centered = logits - maximum[index]
    return centered - group_sum(centered.exp(), index, size).log()[index]


def ild_update(log_shares, costs, index, size, eta):
    """Multiplicative ILD update in log space; a group-wise shift cancels."""
    # The detached minimum improves numerical stability without changing the
    # normalized update or its derivative.
    relative = costs - group_min(costs.detach(), index, size)[index]
    return group_log_normalize(log_shares - eta * relative, index, size)


def group_cost_gaps(shares, costs, index, size):
    """Group minima and weighted excess costs, avoiding cancellation."""
    minimum = group_min(costs, index, size)
    gaps = group_sum(shares * (costs - minimum[index]), index, size)
    return minimum, gaps


def relative_path_gap(p, c, index, size):
    """Unweighted-OD relative gap (not demand-weighted)."""
    minimum = group_min(c, index, size)
    return (p * (c - minimum[index])).sum() / (p * c).sum()
