"""Optional, fail-closed signed-expression proof for the pinned int/long ABI.

Resolvers must supply proven identifier values, never task prose or sampled
bounds. Every evaluated AST node must fit its C effective type before a
parent remainder or cast can use it. None means no proof, not observed UB.
"""
from dataclasses import dataclass
import re


LIMITS = {'int': (-(1 << 31), (1 << 31) - 1),
          'long': (-(1 << 63), (1 << 63) - 1)}


@dataclass(frozen=True)
class Bounds:
    kind: str
    low: int
    high: int


class NoProof(ValueError):
    pass


class UnsafeArithmetic(NoProof):
    pass


def checked(kind, low, high):
    if kind not in LIMITS or not LIMITS[kind][0] <= low <= high <= LIMITS[kind][1]:
        raise UnsafeArithmetic('intermediate outside effective signed type')
    return Bounds(kind, low, high)


def proven_expression_bounds(expression, resolve, *, max_depth=4, unsafe=None, value_limit=None,
                             resolve_call=None):
    """Prove a restricted expression; unsupported syntax/dependency returns None.

    Only signed int/long, decimal literals, +,-,*,/,%, unary +/- and
    value-preserving casts are supported. Parsing never invokes a compiler.
    """
    try:
        from pycparser import CParser, c_ast
    except ImportError:
        return None
    if not isinstance(expression, str) or len(expression) > 4096:
        return None
    # Reject statement injection and preprocessing before wrapping an expression.
    if re.search(r'[;{}#]|/\*|//', expression):
        return None
    count = 0

    def evaluate(node, depth):
        nonlocal count
        count += 1
        if depth > max_depth or count > 64:
            raise NoProof('expression capacity')
        if isinstance(node, c_ast.ID):
            result = resolve(node.name)
            if not isinstance(result, Bounds):
                raise NoProof('unproven identifier')
            return checked(result.kind, result.low, result.high)
        if isinstance(node, c_ast.Constant):
            if not re.fullmatch(r'(?:0|[1-9][0-9]*)(?:[lL])?', node.value):
                raise NoProof('unsupported literal')
            value = int(node.value.rstrip('lL'))
            kind = 'long' if node.value[-1:] in 'lL' or value > LIMITS['int'][1] else 'int'
            return checked(kind, value, value)
        if isinstance(node, c_ast.FuncCall):
            if resolve_call is None or not isinstance(node.name, c_ast.ID):
                raise NoProof('unproven helper')
            arguments = [] if node.args is None else node.args.exprs
            # Arguments are proved first: a safe callee cannot repair caller UB.
            values = tuple(visit(argument, depth + 1) for argument in arguments)
            result = resolve_call(node.name.name, values)
            if not isinstance(result, Bounds):
                raise NoProof('unproven helper return')
            return checked(result.kind, result.low, result.high)
        if isinstance(node, c_ast.Cast):
            target = node.to_type.type
            if (not isinstance(target, c_ast.TypeDecl)
                    or not isinstance(target.type, c_ast.IdentifierType)
                    or target.quals):
                raise NoProof('unsupported cast')
            names = target.type.names
            if names not in (['int'], ['long'], ['long', 'int']):
                raise NoProof('unsupported cast type')
            value = visit(node.expr, depth + 1)
            return checked('long' if 'long' in names else 'int', value.low, value.high)
        if isinstance(node, c_ast.UnaryOp) and node.op in ('+', '-'):
            value = visit(node.expr, depth + 1)
            if node.op == '+':
                return value
            return checked(value.kind, -value.high, -value.low)
        if not isinstance(node, c_ast.BinaryOp) or node.op not in ('+', '-', '*', '/', '%'):
            raise NoProof('unsupported expression')
        left, right = visit(node.left, depth + 1), visit(node.right, depth + 1)
        kind = 'long' if 'long' in (left.kind, right.kind) else 'int'
        if node.op == '+':
            return checked(kind, left.low + right.low, left.high + right.high)
        if node.op == '-':
            return checked(kind, left.low - right.high, left.high - right.low)
        if node.op == '*':
            products = [a * b for a in (left.low, left.high)
                        for b in (right.low, right.high)]
            return checked(kind, min(products), max(products))
        if right.low != right.high or right.low == 0:
            raise NoProof('divisor must be a nonzero constant')
        divisor = right.low
        if divisor == -1 and left.low <= LIMITS[kind][0] <= left.high:
            raise UnsafeArithmetic('signed division/remainder overflow')
        if node.op == '%':
            magnitude = abs(divisor) - 1
            return checked(kind, max(left.low, -magnitude) if left.low < 0 else 0,
                           min(left.high, magnitude) if left.high > 0 else 0)
        def quotient(value):
            return (abs(value) // abs(divisor)) * (-1 if (value < 0) != (divisor < 0) else 1)
        endpoints = [quotient(left.low), quotient(left.high)]
        return checked(kind, min(endpoints), max(endpoints))

    def visit(node, depth):
        result = evaluate(node, depth)
        if value_limit is not None and not value_limit[0] <= result.low <= result.high <= value_limit[1]:
            raise NoProof('portable intermediate bound unproven')
        return result

    try:
        tree = CParser().parse('void probe(void) { return (' + expression + '); }')
        return visit(tree.ext[0].body.block_items[0].expr, 0)
    except UnsafeArithmetic as error:
        if unsafe is not None:
            unsafe.append(str(error))
        return None
    except (NoProof, ValueError, TypeError, AttributeError, RecursionError):
        return None
    except Exception as error:
        # Parser versions expose ParseError from different modules.
        if type(error).__name__ == 'ParseError':
            return None
        raise


def proven_scalar_body_bounds(body, parameters, arguments, return_kind, *, resolve_call=None,
                              max_depth=4, unsafe=None):
    """Prove a pure straight-line scalar body, with sequential local updates.

    No loops, branches, globals, storage escapes, aggregate accesses, or unknown
    statements are ignored. Callers must obtain this exact body/signature from
    the compiler-active source and prove the arguments before entering here.
    """
    try:
        from pycparser import CParser, c_ast, c_generator
    except ImportError:
        return None
    if len(body) > 4096 or len(parameters) != len(arguments) or return_kind not in LIMITS:
        return None
    try:
        environment = {}
        declared = {}
        for (kind, name), argument in zip(parameters, arguments):
            if kind not in LIMITS or name in environment or not isinstance(argument, Bounds):
                return None
            environment[name] = checked(kind, argument.low, argument.high)
            declared[name] = kind
        tree = CParser().parse('int proof(void) {' + body + '}')
        statements = tree.ext[0].body.block_items or []
        if not 1 <= len(statements) <= 64 or not isinstance(statements[-1], c_ast.Return):
            return None
        generator = c_generator.CGenerator()

        def expression(node):
            if node is None:
                return None
            def bound_call(name, values):
                if name in environment or resolve_call is None:
                    return None
                return resolve_call(name, values)
            return proven_expression_bounds(generator.visit(node), environment.get,
                                            max_depth=max_depth, unsafe=unsafe,
                                            resolve_call=bound_call)

        for statement in statements[:-1]:
            if isinstance(statement, c_ast.Decl):
                if (statement.name in environment or statement.storage or statement.funcspec
                        or statement.quals or not isinstance(statement.type, c_ast.TypeDecl)
                        or statement.type.quals or not isinstance(statement.type.type, c_ast.IdentifierType)):
                    return None
                names = statement.type.type.names
                if names not in (['int'], ['long'], ['long', 'int']):
                    return None
                value = expression(statement.init)
                if value is None:
                    return None
                kind = 'long' if 'long' in names else 'int'
                declared[statement.name] = kind
                environment[statement.name] = checked(kind, value.low, value.high)
            elif (isinstance(statement, c_ast.Assignment) and statement.op == '='
                  and isinstance(statement.lvalue, c_ast.ID) and statement.lvalue.name in environment):
                value = expression(statement.rvalue)
                if value is None:
                    return None
                name = statement.lvalue.name
                environment[name] = checked(declared[name], value.low, value.high)
            else:
                return None
        result = expression(statements[-1].expr)
        return None if result is None else checked(return_kind, result.low, result.high)
    except UnsafeArithmetic as error:
        if unsafe is not None:
            unsafe.append(str(error))
        return None
    except (NoProof, ValueError, TypeError, AttributeError, RecursionError):
        return None
    except Exception as error:
        if type(error).__name__ == 'ParseError':
            return None
        raise


def unshadowed_helper_name(body, parameter_names, name):
    """Prove the caller has no local declaration shadowing a direct callee."""
    if name in parameter_names:
        return False
    try:
        from pycparser import CParser, c_ast
        tree = CParser().parse('void proof(void) {' + body + '}')
        pending = [tree]
        count = 0
        while pending:
            count += 1
            if count > 4096:
                return False
            node = pending.pop()
            if isinstance(node, (c_ast.Decl, c_ast.Typedef)) and node.name == name:
                return False
            pending.extend(child for _, child in node.children())
        return True
    except (ImportError, ValueError, TypeError, AttributeError, RecursionError):
        return False
    except Exception as error:
        if type(error).__name__ == 'ParseError':
            return False
        raise


def conditional_counting_loop_bounds(code, validated_parameter_bounds, *, portable_int=False):
    """Conditional AST lemma for a single canonical counting loop.

    The caller must independently validate and bind the parameter contract to
    this exact source. This entry point is NOT connected to admission and does
    not parse prose or authenticate a contract. Unsupported structure returns
    None. Loop and expression bounds are derived, not supplied by the caller.
    """
    from pycparser import CParser, c_ast, c_generator
    import hashlib

    if len(code) > 4096:
        return None
    try:
        tree = CParser().parse(code)
        if len(tree.ext) != 1 or not isinstance(tree.ext[0], c_ast.FuncDef):
            return None
        fn = tree.ext[0]
        parameters = fn.decl.type.args.params
        names = [p.name for p in parameters]
        if len(set(names)) != len(names) or set(names) != set(validated_parameter_bounds):
            return None
        for parameter in parameters:
            if (not isinstance(parameter.type, c_ast.TypeDecl)
                    or not isinstance(parameter.type.type, c_ast.IdentifierType)
                    or parameter.type.type.names != ['int'] or parameter.quals):
                return None
            value = validated_parameter_bounds[parameter.name]
            if not isinstance(value, Bounds) or value.kind != 'int':
                return None
            checked(value.kind, value.low, value.high)
            if portable_int and not -32767 <= value.low <= value.high <= 32767:
                return None
        statements = fn.body.block_items
        if len(statements) != 3:
            return None
        counter, loop, returned = statements

        def zero_int_decl(node):
            return (isinstance(node, c_ast.Decl)
                    and not node.storage and not node.funcspec
                    and isinstance(node.type, c_ast.TypeDecl)
                    and isinstance(node.type.type, c_ast.IdentifierType)
                    and node.type.type.names == ['int'] and not node.quals and not node.type.quals
                    and isinstance(node.init, c_ast.Constant)
                    and node.init.type == 'int' and node.init.value == '0')

        if (not zero_int_decl(counter) or counter.name in names
                or not isinstance(loop, c_ast.For)
                or not isinstance(loop.init, c_ast.DeclList)
                or len(loop.init.decls) != 1):
            return None
        index = loop.init.decls[0]
        if not zero_int_decl(index) or index.name in names + [counter.name]:
            return None
        condition = loop.cond
        if (not isinstance(condition, c_ast.BinaryOp) or condition.op != '<'
                or not isinstance(condition.left, c_ast.ID) or condition.left.name != index.name
                or not isinstance(condition.right, c_ast.ID) or condition.right.name not in names
                or not isinstance(loop.next, c_ast.UnaryOp) or loop.next.op not in ('p++', '++')
                or not isinstance(loop.next.expr, c_ast.ID) or loop.next.expr.name != index.name):
            return None
        limit = validated_parameter_bounds[condition.right.name]
        if limit.low < 0 or limit.high < 1:
            return None
        body = loop.stmt
        if isinstance(body, c_ast.Compound) and len(body.block_items or []) == 1:
            body = body.block_items[0]
        if not isinstance(body, c_ast.If) or body.iffalse is not None:
            return None
        increment = body.iftrue
        if (not isinstance(increment, c_ast.UnaryOp) or increment.op not in ('p++', '++')
                or not isinstance(increment.expr, c_ast.ID) or increment.expr.name != counter.name
                or not isinstance(returned, c_ast.Return)
                or not isinstance(returned.expr, c_ast.ID) or returned.expr.name != counter.name):
            return None
        predicate = body.cond
        if not isinstance(predicate, c_ast.BinaryOp) or predicate.op not in ('<', '<=', '>', '>=', '==', '!='):
            return None
        environment = dict(validated_parameter_bounds)
        environment[index.name] = Bounds('int', 0, limit.high - 1)
        generator = c_generator.CGenerator()
        value_limit = (-32767, 32767) if portable_int else None
        left = proven_expression_bounds(generator.visit(predicate.left), environment.get, value_limit=value_limit)
        right = proven_expression_bounds(generator.visit(predicate.right), environment.get, value_limit=value_limit)
        if left is None or right is None:
            return None
        # The final induction increment and every possible counter increment fit.
        checked('int', 0, limit.high)
        return {'scope': 'conditional_loop_lemma_not_admission',
                'source_sha256': hashlib.sha256(code.encode()).hexdigest(),
                'index': environment[index.name], 'predicate_left': left,
                'predicate_right': right, 'count': Bounds('int', 0, limit.high)}
    except (NoProof, ValueError, TypeError, AttributeError, RecursionError):
        return None
    except Exception as error:
        if type(error).__name__ == 'ParseError':
            return None
        raise
