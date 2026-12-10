"""window_stats pool: local-window statistics over bounded arrays.

Each primitive reduces the incoming carry into a small base value, materializes a
fixed-size stack array, and computes a scalar statistic over adjacent windows.
The shapes deliberately differ from the existing array_reduce/sort/search pools:
pairwise sums, peak adjacent deltas, parity-run tracking, and weighted threshold
votes. All arithmetic is bounded by small compile-time constants.
"""

from composition.primitives import Primitive, _ent


def _params(idx, st):
    """Shared small positive parameters for window-stat primitives."""
    n, step, off, m = _ent(idx, st, 9, 11, 17, 80)
    return {
        "n": 5 + n,
        "step": step,
        "off": off,
        "mod": 23 + m,
    }


def _values(v, p):
    base = ((v % p["mod"]) + p["mod"]) % p["mod"]
    return [
        (base + i * p["step"] + (i % 3) * p["off"]) % p["mod"]
        for i in range(p["n"])
    ]


def _fill_c(st, iv, p):
    return (
        f"      int base_ws_{st} = (({iv} % {p['mod']}) + {p['mod']}) % {p['mod']};\n"
        f"      int win_{st}[{p['n']}];\n"
        f"      for (int i_ws_{st} = 0; i_ws_{st} < {p['n']}; ++i_ws_{st}) {{\n"
        f"          win_{st}[i_ws_{st}] = (base_ws_{st} + i_ws_{st} * {p['step']}\n"
        f"                              + (i_ws_{st} % 3) * {p['off']}) % {p['mod']};\n"
        f"      }}\n"
    )


def _window_pair_sum_emit(st, iv, ov, p):
    b = (
        f"    {{\n"
        + _fill_c(st, iv, p)
        + f"      int total_ws_{st} = 0;\n"
        + f"      for (int i_ws_{st} = 0; i_ws_{st} + 1 < {p['n']}; ++i_ws_{st}) {{\n"
        + f"          int pair_ws_{st} = win_{st}[i_ws_{st}] + win_{st}[i_ws_{st} + 1];\n"
        + f"          if (pair_ws_{st} >= {p['cut']}) total_ws_{st} += pair_ws_{st} % {p['fold']};\n"
        + f"      }}\n"
        + f"      {ov} = total_ws_{st} % {p['fold']};\n"
        + f"    }}\n"
    )
    return ("", b)


def _window_pair_sum_oracle(v, p):
    vals = _values(v, p)
    total = 0
    for i in range(len(vals) - 1):
        pair = vals[i] + vals[i + 1]
        if pair >= p["cut"]:
            total += pair % p["fold"]
    return total % p["fold"]


def _pair_params(idx, st):
    p = _params(idx, st)
    cut, fold = _ent(idx, st, 40, 47)
    p.update({"cut": 12 + cut, "fold": 3 + fold})
    return p


window_pair_sum = Primitive(
    name="window_pair_sum",
    kind="unbounded",
    max_complexity=9,
    emit_c=_window_pair_sum_emit,
    oracle=_window_pair_sum_oracle,
    out_bound=lambda b, p: p["fold"] - 1,
    params_for=_pair_params,
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"),
)


def _window_peak_delta_emit(st, iv, ov, p):
    b = (
        f"    {{\n"
        + _fill_c(st, iv, p)
        + f"      int peak_ws_{st} = 0;\n"
        + f"      for (int i_ws_{st} = 1; i_ws_{st} < {p['n']}; ++i_ws_{st}) {{\n"
        + f"          int delta_ws_{st} = win_{st}[i_ws_{st}] - win_{st}[i_ws_{st} - 1];\n"
        + f"          if (delta_ws_{st} < 0) delta_ws_{st} = -delta_ws_{st};\n"
        + f"          if (delta_ws_{st} > peak_ws_{st}) peak_ws_{st} = delta_ws_{st};\n"
        + f"      }}\n"
        + f"      {ov} = peak_ws_{st};\n"
        + f"    }}\n"
    )
    return ("", b)


def _window_peak_delta_oracle(v, p):
    vals = _values(v, p)
    peak = 0
    for i in range(1, len(vals)):
        delta = vals[i] - vals[i - 1]
        if delta < 0:
            delta = -delta
        if delta > peak:
            peak = delta
    return peak


window_peak_delta = Primitive(
    name="window_peak_delta",
    kind="unbounded",
    max_complexity=9,
    emit_c=_window_peak_delta_emit,
    oracle=_window_peak_delta_oracle,
    out_bound=lambda b, p: p["mod"] - 1,
    params_for=_params,
    cites=("ISO C11 6.5.6", "SEI CERT INT32-C"),
)


def _window_even_runs_emit(st, iv, ov, p):
    b = (
        f"    {{\n"
        + _fill_c(st, iv, p)
        + f"      int best_ws_{st} = 0;\n"
        + f"      int run_ws_{st} = 0;\n"
        + f"      for (int i_ws_{st} = 0; i_ws_{st} < {p['n']}; ++i_ws_{st}) {{\n"
        + f"          if ((win_{st}[i_ws_{st}] % 2) == 0) ++run_ws_{st};\n"
        + f"          else run_ws_{st} = 0;\n"
        + f"          if (run_ws_{st} > best_ws_{st}) best_ws_{st} = run_ws_{st};\n"
        + f"      }}\n"
        + f"      {ov} = best_ws_{st};\n"
        + f"    }}\n"
    )
    return ("", b)


def _window_even_runs_oracle(v, p):
    best = 0
    run = 0
    for value in _values(v, p):
        if value % 2 == 0:
            run += 1
        else:
            run = 0
        if run > best:
            best = run
    return best


window_even_runs = Primitive(
    name="window_even_runs",
    kind="unbounded",
    max_complexity=9,
    emit_c=_window_even_runs_emit,
    oracle=_window_even_runs_oracle,
    out_bound=lambda b, p: p["n"],
    params_for=_params,
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"),
)


def _window_weighted_vote_emit(st, iv, ov, p):
    b = (
        f"    {{\n"
        + _fill_c(st, iv, p)
        + f"      int vote_ws_{st} = 0;\n"
        + f"      for (int i_ws_{st} = 0; i_ws_{st} < {p['n']}; ++i_ws_{st}) {{\n"
        + f"          int weight_ws_{st} = (i_ws_{st} % {p['period']}) + 1;\n"
        + f"          if (win_{st}[i_ws_{st}] >= {p['pivot']}) vote_ws_{st} += weight_ws_{st};\n"
        + f"          else vote_ws_{st} -= weight_ws_{st};\n"
        + f"      }}\n"
        + f"      if (vote_ws_{st} < 0) vote_ws_{st} = -vote_ws_{st};\n"
        + f"      {ov} = vote_ws_{st} % {p['fold']};\n"
        + f"    }}\n"
    )
    return ("", b)


def _window_weighted_vote_oracle(v, p):
    vote = 0
    for i, value in enumerate(_values(v, p)):
        weight = (i % p["period"]) + 1
        if value >= p["pivot"]:
            vote += weight
        else:
            vote -= weight
    if vote < 0:
        vote = -vote
    return vote % p["fold"]


def _vote_params(idx, st):
    p = _params(idx, st)
    period, pivot, fold = _ent(idx, st, 4, 60, 53)
    p.update({
        "period": 2 + period,
        "pivot": 5 + pivot,
        "fold": 3 + fold,
    })
    return p


window_weighted_vote = Primitive(
    name="window_weighted_vote",
    kind="unbounded",
    max_complexity=9,
    emit_c=_window_weighted_vote_emit,
    oracle=_window_weighted_vote_oracle,
    out_bound=lambda b, p: p["fold"] - 1,
    params_for=_vote_params,
    cites=("ISO C11 6.8.5", "SEI CERT INT30-C"),
)


PRIMS = [
    window_pair_sum,
    window_peak_delta,
    window_even_runs,
    window_weighted_vote,
]
