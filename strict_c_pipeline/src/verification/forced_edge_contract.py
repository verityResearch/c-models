"""Source-bound proof for a deliberately restricted, fully parsed task grammar.

No caller-supplied interval map is accepted. The exact instruction supplies
the domain; its signature, induction variable, limit and predicate must match
the complete supported C AST. This is arithmetic coverage, not semantic judge
authority. Unknown text or AST structure gives no proof.
"""
import hashlib
import re

from .forced_edge_bounds import Bounds, LIMITS, conditional_counting_loop_bounds


_NAME = r'[A-Za-z_][A-Za-z_0-9]*'
_INTEGER = r'-?(?:0|[1-9][0-9]{0,9})'
_TASK = re.compile(
    r'Implement C11 (?P<prototype>int ' + _NAME + r'\(int ' + _NAME
    + r'(?:, int ' + _NAME + r')*\))\. '
    r'For (?P<constraints>[^.]+), count indices (?P<index>' + _NAME
    + r') in \[0,(?P<limit>' + _NAME + r')\) for which (?P<predicate>[^.]+)\. '
    r'Inputs outside these preconditions are not required\. '
    r'No input/output or global state\. Provide a separate assertion testbench\.'
    r'(?P<portable> All intermediate values fit even the C minimum int range\.)?'
)
_BOUND = re.compile(r'(?P<low>' + _INTEGER + r')<=(?P<name>' + _NAME
                    + r')<=(?P<high>' + _INTEGER + r')')


def prove_counting_task(code, instruction, active_code, target_names):
    """Return recomputed source/instruction/active-source-bound evidence or None.

    Caller must retain prior sandbox admission gates and all actual UB or
    infrastructure findings. This function is used only for an abstention.
    """
    if (not all(isinstance(value, str) for value in (code, instruction, active_code))
            or len(code) > 4096 or len(active_code) > 4096 or len(instruction) > 4096):
        return None
    match = _TASK.fullmatch(instruction)
    if match is None:
        return None
    try:
        from pycparser import CParser, c_ast, c_generator
    except ImportError:
        return None
    try:
        # Parse every clause, including the entire predicate. No ignored suffix.
        clauses = re.split(r', | and ', match['constraints'])
        if len(clauses) > 16:
            return None
        intervals = {}
        for clause in clauses:
            bound = _BOUND.fullmatch(clause)
            if bound is None or bound['name'] in intervals:
                return None
            low, high = int(bound['low']), int(bound['high'])
            if not LIMITS['int'][0] <= low <= high <= LIMITS['int'][1]:
                return None
            intervals[bound['name']] = Bounds('int', low, high)

        parser = CParser()
        original = parser.parse(code)
        active = parser.parse(active_code)
        prototype = parser.parse(match['prototype'] + ';')
        if (len(original.ext) != 1 or not isinstance(original.ext[0], c_ast.FuncDef)
                or len(active.ext) != 1 or not isinstance(active.ext[0], c_ast.FuncDef)):
            return None
        function = original.ext[0]
        generator = c_generator.CGenerator()
        if (generator.visit(original) != generator.visit(active)
                or generator.visit(function.decl) != generator.visit(prototype.ext[0])
                or target_names != [function.decl.name]):
            return None
        parameter_names = [parameter.name for parameter in function.decl.type.args.params]
        if list(intervals) != parameter_names:
            return None

        # The existing restricted loop checker rejects extra statements, writes,
        # shadowing, unusual increments and unsafe intermediate arithmetic.
        lemma = conditional_counting_loop_bounds(code, intervals, portable_int=bool(match['portable']))
        if lemma is None:
            return None
        loop = function.body.block_items[1]
        if (loop.init.decls[0].name != match['index']
                or loop.cond.right.name != match['limit']):
            return None
        body = loop.stmt
        if isinstance(body, c_ast.Compound):
            body = body.block_items[0]
        # Statement injection cannot be accepted as a predicate.
        if re.search(r'[;{}#]|/\*|//', match['predicate']):
            return None
        predicate_tree = parser.parse('int predicate(void) { return (' + match['predicate'] + '); }')
        expected = predicate_tree.ext[0].body.block_items[0].expr
        if generator.visit(expected) != generator.visit(body.cond):
            return None
        digest = lambda value: hashlib.sha256(value.encode('utf-8')).hexdigest()
        return {
            'schema': 'restricted-counting-task-proof-v1',
            'scope': 'forced_edge_arithmetic_coverage',
            'function': function.decl.name,
            'source_sha256': digest(code),
            'instruction_sha256': digest(instruction),
            'active_source_sha256': digest(active_code),
            'parameter_bounds': {name: [value.low, value.high] for name, value in intervals.items()},
            'index_bounds': [lemma['index'].low, lemma['index'].high],
            'predicate_left_bounds': [lemma['predicate_left'].low, lemma['predicate_left'].high],
            'count_bounds': [lemma['count'].low, lemma['count'].high],
        }
    except (ValueError, TypeError, AttributeError, IndexError, RecursionError):
        return None
    except Exception as error:
        if type(error).__name__ == 'ParseError':
            return None
        raise
