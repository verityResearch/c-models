"""Bounded postorder DAG evaluation; no recursion or cross-call memo reuse."""


def bounded_postorder(root, expand, finish, *, max_states=64):
    """Return (value, None), or (None, reason) on cycles or exhausted work.

    Each distinct state expands and finishes at most once. All dependencies
    finish before their parent; shared dependencies reuse the same result.
    Callback errors propagate to the enclosing fail-closed verifier boundary.
    """
    if not isinstance(max_states, int) or isinstance(max_states, bool) or max_states < 1:
        return None, 'work capacity exceeded'
    completed, pending = {}, {}
    stack = [(root, False)]
    while stack:
        state, exiting = stack.pop()
        if state in completed:
            continue
        if exiting:
            description, children = pending.pop(state)
            completed[state] = finish(state, description, tuple(completed[child] for child in children))
            continue
        if state in pending:
            return None, 'cycle detected'
        if len(completed) + len(pending) >= max_states:
            return None, 'work capacity exceeded'
        description, children = expand(state)
        children = tuple(children)
        if len(children) > max_states:
            return None, 'work capacity exceeded'
        pending[state] = description, children
        stack.append((state, True))
        stack.extend((child, False) for child in reversed(children))
    return completed[root], None
