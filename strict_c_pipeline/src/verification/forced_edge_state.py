"""Bounded, code-derived abstract execution for pure scalar/array functions.

This proves arithmetic, initialization, indexing and termination for a small
AST subset. No task prose, sampled inputs or externally supplied ranges enter
the public proof. Failure means unsupported, never a native UB verdict.

Values are closed intervals over a declared C type. Every intermediate is
checked before its parent operation; remainder and casts never hide a prior
overflow. Path conditions only narrow intervals (never widen them), so a
narrowed state is always a subset of the unnarrowed state.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import re
import sys

from .forced_edge_bounds import Bounds, LIMITS

MAX_WORK = 1 << 17
MAX_STATES = 16
MAX_ARRAY = 128
MAX_ITERATIONS = 1024
MAX_CALL_DEPTH = 4
MAX_RECURSION = 256
MAX_SPLIT = 64
PYTHON_RECURSION_LIMIT = 20000
MAX_SUMMARIES = 256
WITNESS_CORNERS = (LIMITS['int'][0], -1, 0, 1, LIMITS['int'][1])
MAX_WITNESS_INPUTS = 256
# Capacity ceiling for loops over a declared root extent (D-20261002-16): a
# larger declared cap is still recorded, but a loop needing more trips than
# this refuses as capacity rather than running unbounded.
MAX_EXTENT_ITERATIONS = 1 << 14
MAX_EXTENT_WORK_TRIPS = 128


class Unsupported(ValueError):
    pass


class Overflow(Unsupported):
    """A checked operation is undefined for some value in the operand box."""


@dataclass(frozen=True)
class Array:
    cells: tuple
    kind: str = 'int'
    heap: bool = False
    # Row width of a two-dimensional array. Zero means one dimension, so every
    # existing construction keeps its meaning without naming the field.
    row: int = 0


@dataclass(frozen=True)
class ExtentArray:
    """A read-only `const T *a` root parameter paired with its count `n`.

    Only bound under an owner-declared maximum extent (D-20261002-16 policy
    2). The element count is the root's own count parameter, held by NAME and
    proven never written, so its current interval always contains the true
    count; a read `a[i]` is admitted only when every index is below that
    interval's proven lower bound. Every element is its type's full domain.
    Not an Array: every site not prepared for it keeps declining.
    """
    kind: str
    count: str
    cap: int


@dataclass(frozen=True)
class ExtentString:
    """A read-only `const char *s` root parameter under a declared cap.

    The string length is only known to lie in [low, high] (initially [0, cap]),
    and the object is taken to be exactly length+1 bytes, the tightest object a
    NUL-terminated string can occupy. A read `s[i]` is admitted only when
    every index is at most the proven lower length bound; the terminator at
    index `length` is readable and every other byte is the full char domain.
    """
    kind: str
    cap: int
    low: int
    high: int


@dataclass(frozen=True)
class PointerState:
    kind: str
    status: str


@dataclass(frozen=True)
class Uninit:
    kind: str


@dataclass(frozen=True)
class Record:
    kind: str
    fields: tuple


@dataclass(frozen=True)
class Slice:
    """A pointer into a named array at a proven offset.

    The base is held by NAME, not by value, so every read and write goes through
    the current binding. An alias therefore cannot observe a stale copy of the
    storage it points into, and freeing the base leaves the name bound to a
    non-array so any later use through the alias declines.
    """
    base: str
    offset: int
    readonly: bool = False
    kind: str = ''


@dataclass(frozen=True)
class SliceRange:
    """A pointer into a named array at a PROVEN-BOUNDED-BUT-NOT-EXACT offset.

    Not a Slice (deliberately not a subclass): a Slice reader that already
    gates on `isinstance(x, Slice)` never receives one of these and safely
    declines exactly as it did before this type existed. Produced only by
    merge_states joining two same-base Slices whose offsets differ (e.g. a
    loop whose trip count is input-dependent, so its exit cursor position
    varies) -- the narrowest few sites that need to read through, advance,
    or re-mirror a joined cursor accept this type explicitly; everywhere
    else, a SliceRange reaching an unprepared site raises Unsupported
    rather than being silently mishandled.
    """
    base: str
    offset_low: int
    offset_high: int
    readonly: bool = False
    kind: str = ''


def pointer_span(pointer):
    """The proven offset span of a Slice (one offset) or a SliceRange."""
    if isinstance(pointer, SliceRange):
        return pointer.offset_low, pointer.offset_high
    return pointer.offset, pointer.offset


@dataclass(frozen=True)
class PointerCell:
    """A borrowed pointer-to-pointer: the caller's own pointer variable.

    The cell holds the NAME of the callee-local binding that mirrors the
    caller's array, so `*p` reads the array and `*p = q` rebinds it. On return
    the mirrored binding is written back to the caller's variable, which is how
    a helper that grows a buffer hands the new block to its caller.
    """
    base: str
    kind: str
    readonly: bool = False


@dataclass(frozen=True)
class CursorCell:
    """A borrowed pointer-to-pointer over a scalar CURSOR, not an array block.

    Unlike PointerCell (whose base names a mirrored array so `*p` means
    "the array"), a CursorCell's base names a callee-local binding that holds
    the caller's own pointer VALUE (a Slice into whatever it currently points
    at, or a PointerState). `*p` reads that value directly; `*p = q` rebinds
    it to a new pointer value copied from `q` (not an ownership transfer of a
    different block, since the backing storage is unchanged -- only the
    cursor's position/target moves). On return the mirrored value is written
    back to the caller's variable, the same way a scan/parse helper hands its
    advanced read position back to its caller.
    """
    base: str
    kind: str
    readonly: bool = False


class FunctionTable(dict):
    def __init__(self):
        super().__init__()
        self.records = {}
        self.aliases = {}
        self.constants = {}
        self.enums = {}


INTEGER_KINDS = ('int', 'long')
UNSIGNED_LIMITS = {'unsigned int':(0,2**32-1), 'unsigned long':(0,2**64-1),
                   'unsigned long long':(0,2**64-1), 'size_t':(0,2**64-1)}
NUMERIC_KINDS = (*INTEGER_KINDS, *UNSIGNED_LIMITS)
# Allocator name to its argument count. calloc(n, size) states the element
# count separately; malloc(size) states only the byte total.
ALLOCATORS = {'malloc': 1, 'calloc': 2, 'realloc': 2}
# Plain char signedness is implementation-defined. The pinned GCC x86-64 Linux
# oracle makes it signed; a model where that does not hold must refuse the proof
# rather than assume it, exactly as the LP64 guard refuses a different int model.
PLAIN_CHAR_SIGNED = True
CHAR_LIMITS = {'char': (-128, 127), 'signed char': (-128, 127),
               'unsigned char': (0, 255), 'unsigned short': (0, 65535)}
# unsigned short (uint16_t only; no plain or signed short spelling is accepted)
# rides with the character kinds because it shares their one load-bearing
# property: every read promotes to int (C11 6.3.1.1p2) and every store is
# range-checked or wraps modulo 2**16. It is excluded from the const-char
# cursor shape, which is byte-specific.
CHAR_KINDS = tuple(CHAR_LIMITS)
# Conversion into these wraps by definition; the signed kinds decline instead.
WRAPPING_LIMITS = {**UNSIGNED_LIMITS, 'unsigned char': (0, 255), 'unsigned short': (0, 65535)}
SCALAR_BYTES = {'signed char':1,'unsigned char':1,'char':1,'unsigned short':2,'int':4,'unsigned int':4,'long':8,'unsigned long':8,
                'unsigned long long':8,'size_t':8}


# Fixed-width names on the pinned GCC13 x86-64 LP64 oracle. Only widths this
# model already proves are declared; anything else stays a parse blocker rather
# than an unwidened guess. Each name is reserved against redefinition exactly as
# size_t is, so candidate code cannot silently change a proven width.
PARSE_AID_TARGETS = (('size_t', 'unsigned long'), ('int8_t', 'signed char'),
                     ('uint8_t', 'unsigned char'), ('uint16_t', 'unsigned short'),
                     ('int32_t', 'int'),
                     ('uint32_t', 'unsigned int'), ('int64_t', 'long'),
                     ('uint64_t', 'unsigned long'), ('intptr_t', 'long'),
                     ('uintptr_t', 'unsigned long'), ('ptrdiff_t', 'long'))
PARSE_AIDS = ''.join(f'typedef {target} {name};\n' for name, target in PARSE_AID_TARGETS)
AID_NAMES = tuple(name for name, _ in PARSE_AID_TARGETS)


# The simple escapes of C11 6.4.4.4. Numeric escapes are deliberately absent:
# an octal or hexadecimal form can name a value outside the execution character
# set, so it declines rather than being decoded here.
CHARACTER_ESCAPES = {'\\0': 0, '\\a': 7, '\\b': 8, '\\t': 9, '\\n': 10,
                     '\\v': 11, '\\f': 12, '\\r': 13, '\\"': 34, "\\'": 39,
                     '\\?': 63, '\\\\': 92}


def format_literals(literal):
    """The plain ASCII text before and after the single %d of a format literal."""
    if len(literal) < 2 or literal[0] != '"' or literal[-1] != '"':
        raise Unsupported('unsupported format contract')
    text = literal[1:-1]
    if text.count('%d') != 1:
        raise Unsupported('unsupported format contract')
    prefix, suffix = text.split('%d')
    if any(c in '%\\"' or not 32 <= ord(c) <= 126 for c in prefix + suffix):
        raise Unsupported('unsupported format contract')
    return prefix, suffix


def character_literal(text):
    """Value of a C character constant, restricted to a checked subset.

    A character constant has type int. Only a single printable member of the
    basic execution character set, or one simple escape, is decoded; anything
    wider or numerically escaped returns None so the caller declines.
    """
    if len(text) < 3 or not text.startswith("'") or not text.endswith("'"):
        return None
    body = text[1:-1]
    if body in CHARACTER_ESCAPES:
        return CHARACTER_ESCAPES[body]
    if len(body) == 1 and ' ' <= body <= '~' and body not in ("'", '\\'):
        return ord(body)
    return None


def string_literal_values(text):
    """Character values of a C string literal, restricted to a checked subset.

    Only printable basic-execution-character-set bytes and the same simple
    escapes character_literal() accepts are decoded; a wide/concatenated
    literal, an octal/hex escape, or an unrecognized escape returns None so
    the caller declines rather than guessing a byte value.
    """
    if len(text) < 2 or not text.startswith('"') or not text.endswith('"'):
        return None
    body = text[1:-1]
    values = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == '\\':
            pair = body[i:i + 2]
            if pair not in CHARACTER_ESCAPES:
                return None
            values.append(CHARACTER_ESCAPES[pair])
            i += 2
        elif ' ' <= ch <= '~' and ch != '"':
            values.append(ord(ch))
            i += 1
        else:
            return None
    return values


def bounded(kind, low, high, *, ub=False):
    # Integer widths are LP64. Storage and work caps are separate constraints.
    limits = UNSIGNED_LIMITS.get(kind,CHAR_LIMITS.get(kind,LIMITS.get(kind)))
    if limits is None or low > high:
        raise Unsupported('intermediate or conversion outside proven type')
    if not limits[0] <= low <= high <= limits[1]:
        if ub and kind in INTEGER_KINDS:
            raise Overflow('signed arithmetic outside ' + kind)
        raise Unsupported('intermediate or conversion outside proven type')
    return Bounds(kind, low, high)


def join(values):
    if values and all(isinstance(v, Record) and v.kind == values[0].kind for v in values):
        fields = []
        for index, (name, _) in enumerate(values[0].fields):
            items = [v.fields[index][1] for v in values]
            if any(isinstance(v,Uninit) for v in items):
                merged = Uninit(items[0].kind)
            else:
                merged = join(items)
            fields.append((name,merged))
        return Record(values[0].kind,tuple(fields))
    if values and all(isinstance(v, Array) and v.kind == values[0].kind
                       and len(v.cells) == len(values[0].cells) for v in values):
        # An array-typed record field, reached only through the Record branch
        # above (a bare Array never joins here otherwise -- every other Array
        # binding is joined by merge_states' own separate, dedicated per-name
        # handling). Blind per-index union, matching that same convention: a
        # cell any path leaves unwritten stays unwritten after the join.
        merged_cells = tuple(
            None if any(v.cells[index] is None for v in values) else join([v.cells[index] for v in values])
            for index in range(len(values[0].cells)))
        return Array(merged_cells, values[0].kind, False, values[0].row)
    if not values or any(value.kind != values[0].kind for value in values):
        raise Unsupported('incompatible value join')
    return bounded(values[0].kind, min(value.low for value in values), max(value.high for value in values))


def arithmetic_kind(left, right):
    ranks={'int':1,'unsigned int':1,'long':2,'unsigned long':2,'unsigned long long':3}
    a='unsigned long' if left.kind=='size_t' else left.kind
    b='unsigned long' if right.kind=='size_t' else right.kind
    if a in ranks and b in ranks:
        if a==b:return a
        if a in INTEGER_KINDS and b in INTEGER_KINDS:return 'long'
        if a in UNSIGNED_LIMITS and b in UNSIGNED_LIMITS:
            return max((a,b),key=ranks.get)
        unsigned,signed=(a,b) if a in UNSIGNED_LIMITS else (b,a)
        if ranks[unsigned]>=ranks[signed]:return unsigned
        if LIMITS[signed][1]>=UNSIGNED_LIMITS[unsigned][1]:return signed
        return 'unsigned '+signed
    raise Unsupported('non-int arithmetic conversion')


def integer_literal(text):
    """Select C11 literal type on the pinned LP64 integer widths."""
    match=re.fullmatch(r'(0[xX][0-9a-fA-F]+|0[0-7]*|[1-9][0-9]*)([uU](?:[lL]|ll|LL)?|(?:[lL]|ll|LL)[uU]?)?',text)
    if not match:raise Unsupported('unsupported literal')
    digits,suffix=match.group(1), (match.group(2) or '').lower()
    decimal=not digits.startswith('0')
    value=int(digits,16 if digits.lower().startswith('0x') else 10 if decimal else 8)
    if suffix=='':candidates=['int','long'] if decimal else ['int','unsigned int','long','unsigned long']
    elif suffix=='u':candidates=['unsigned int','unsigned long','unsigned long long']
    elif suffix=='l':candidates=['long'] if decimal else ['long','unsigned long']
    elif suffix in ('ul','lu'):candidates=['unsigned long','unsigned long long']
    elif suffix in ('ull','llu'):candidates=['unsigned long long']
    else:raise Unsupported('signed long long literal not modeled')
    for kind in candidates:
        limits=UNSIGNED_LIMITS.get(kind,LIMITS.get(kind))
        if value<=limits[1]:return bounded(kind,value,value)
    raise Unsupported('literal exceeds supported C type')


@lru_cache(maxsize=8)
def parsed_functions(code):
    from pycparser import CParser, c_ast
    if len(code) > 65536 or '#' in code:
        raise Unsupported('requires bounded compiler-active text')
    # Parsing aids for the explicitly qualified LP64 lane, not width inference.
    tree = CParser().parse(PARSE_AIDS + code)
    functions = FunctionTable()
    # size_t keeps its dedicated handling in type_names; the remaining aids
    # resolve through the alias table, the same path a candidate's own typedef
    # takes, so no width is special-cased at a use site.
    functions.aliases.update({name: target for name, target in PARSE_AID_TARGETS
                              if name != 'size_t'})
    for node in tree.ext[len(AID_NAMES):]:
        if (isinstance(node,c_ast.Decl) and node.name is None
                and isinstance(node.type,c_ast.Enum) and node.type.values):
            if node.quals or node.storage or node.funcspec:
                raise Unsupported('decorated enum definition')
            if node.type.name in functions.enums or node.type.name in functions.records:
                raise Unsupported('duplicate enum or record tag')
            next_value=0
            enum_values=[]
            for item in node.type.values.enumerators:
                if item.name in functions.constants or item.name in functions or item.name in functions.aliases:
                    raise Unsupported('duplicate enum identifier')
                if len(functions.constants)>=256:
                    raise Unsupported('enum constant capacity')
                value=None
                if item.value is not None:
                    # C integer constant expressions cannot call functions or
                    # read storage, even when abstract evaluation could do so.
                    pending=[item.value]
                    while pending:
                        part=pending.pop()
                        if not isinstance(part,(c_ast.Constant,c_ast.ID,c_ast.BinaryOp,c_ast.UnaryOp,c_ast.TernaryOp)):
                            raise Unsupported('unsupported enum constant expression')
                        if isinstance(part,c_ast.ID) and part.name not in functions.constants:
                            raise Unsupported('nonconstant enum initializer')
                        pending.extend(child for _,child in part.children())
                    value=StateProof(functions,exact=True).expr(item.value,{})
                    value=bounded('int',value.low,value.high)
                else:
                    value=bounded('int',next_value,next_value)
                functions.constants[item.name]=value
                enum_values.append(value.low)
                next_value=value.low+1
            if node.type.name:
                # GCC13 LP64, without short/packed enums: object type differs
                # from the enumerator constants, which remain int in C11.
                functions.enums[node.type.name]='int' if min(enum_values)<0 else 'unsigned int'
            continue
        if isinstance(node,c_ast.Typedef):
            if (node.quals or node.storage!=['typedef'] or not isinstance(node.type,c_ast.TypeDecl)
                    or node.type.quals or node.name in AID_NAMES or node.name in functions.aliases
                    or node.name in functions or node.name in functions.constants):
                raise Unsupported('unsupported or duplicate typedef')
            target=node.type.type
            if isinstance(target,c_ast.Struct) and target.name:
                if target.decls:
                    if target.name in functions.records or target.name in functions.enums:
                        raise Unsupported('duplicate typedef record')
                    functions.records[target.name]=target
                if target.name not in functions.records:
                    raise Unsupported('incomplete typedef record')
                kind='record:global:'+target.name
            elif isinstance(target,(c_ast.IdentifierType,c_ast.Enum)):
                kind=StateProof(functions).type_names(node.type)
            else:
                raise Unsupported('unsupported typedef target')
            functions.aliases[node.name]=kind
            continue
        if (isinstance(node,c_ast.Decl) and node.name is None
                and isinstance(node.type,c_ast.Struct) and node.type.name and node.type.decls):
            if (node.quals or node.storage or node.funcspec or node.type.name in functions.records
                    or node.type.name in functions.enums):
                raise Unsupported('duplicate or decorated record definition')
            functions.records[node.type.name] = node.type
            continue
        if (not isinstance(node, c_ast.FuncDef) or node.decl.name in functions
                or node.decl.name in functions.constants or node.decl.name in functions.aliases):
            raise Unsupported('globals, typedefs, prototypes or duplicate definitions')
        # ``inline`` on an internal-linkage definition is only an inlining
        # hint (C11 6.7.4p6-8): calls keep the plain static call semantics.
        # External-linkage inline (and every other specifier) stays refused.
        if (node.decl.storage not in ([], ['static'])
                or node.decl.funcspec not in ([], *([['inline']] if node.decl.storage == ['static'] else []))):
            raise Unsupported('unsupported function declaration')
        functions[node.decl.name] = node
    if len(functions) > 64:
        raise Unsupported('function count capacity')
    return functions


class Frame:
    def __init__(self, loop):
        self.loop = loop
        self.breaks = []
        self.continues = []


class StateProof:
    def __init__(self, functions, exact=False):
        from pycparser import c_ast
        self.ast = c_ast
        self.functions = functions
        self.work = 0
        # Root-only exact disjunctions for a signed input used exclusively by
        # the canonical ((x % N) + N) % N normalizer. Each representative is
        # analyzed by a fresh ordinary proof, so every arm retains the normal
        # per-proof work cap and joins only after complete return values exist.
        self.modulo_partition_cases = 0
        self.modulo_partition_work = 0
        self.stack = []
        self.cache = {}
        self.summary_attempts = 0
        self.frames = []
        # Exact mode is only used to confirm concrete counterexamples: every
        # value must stay a singleton, so a raised Overflow is a real input.
        self.exact = exact
        self.recursive = {}
        self.return_effects = None
        self.readonly_arrays = set()
        # Every name ever bound as a block-scope enumerator in this analysis.
        # Writes to such a name abstain even after its block ends: conservative.
        self.local_enum_constants = set()
        self.effect_temp = 0
        # Names of the callee-local blocks that mirror a caller's pointer through
        # a pointer cell. They are owned by the caller, so they are neither
        # leaked at return nor freeable here, yet realloc may retire them.
        self.cell_mirrors = set()
        self.effect_reached = set()
        self.record_definitions = {f'record:global:{name}':node
                                   for name,node in getattr(functions,'records',{}).items()}
        self.record_layouts = {}
        # Declared-extent root bindings (D-20261002-16 policy 2): empty unless
        # the owner declared a maximum extent, so default behavior is unchanged.
        self.root_extents = {}
        self.max_iterations = MAX_ITERATIONS
        self.max_work = MAX_WORK

    def tick(self):
        self.work += 1
        if self.work > self.max_work:
            raise Unsupported('work capacity')

    def value(self, kind, low, high, *, ub=False):
        if kind in WRAPPING_LIMITS:
            if low>high:raise Unsupported('inverted unsigned interval')
            modulus=WRAPPING_LIMITS[kind][1]+1
            if low//modulus==high//modulus:
                low,high=low%modulus,high%modulus
            else:
                low,high=0,modulus-1
        if self.exact and low != high:
            raise Unsupported('inexact witness path')
        return bounded(kind, low, high, ub=ub)

    def joined(self, values):
        result = join(values)
        if isinstance(result,Record):
            if self.exact:
                raise Unsupported('aggregate witness path unsupported')
            return result
        if self.exact and result.low != result.high:
            raise Unsupported('inexact witness path')
        return result

    def type_names(self, typ):
        ast = self.ast
        if isinstance(typ,ast.TypeDecl) and isinstance(typ.type,ast.Enum):
            local=f'record:{self.stack[-1]}:{typ.type.name}' if self.stack else ''
            if (typ.quals not in ([],['const']) or typ.type.values is not None
                    or local in self.record_definitions
                    or typ.type.name not in getattr(self.functions,'enums',{})):
                raise Unsupported('unknown, inline or shadowed enum type')
            return self.functions.enums[typ.type.name]
        if isinstance(typ,ast.TypeDecl) and isinstance(typ.type,ast.Struct):
            # A const-qualified record is an ordinary record the caller may not
            # write, exactly as a const scalar is; writability is tracked
            # separately, so the qualifier alone is not a reason to decline.
            if typ.quals not in ([], ['const']) or typ.type.decls:
                raise Unsupported('qualified or inline record type')
            local = f'record:{self.stack[-1]}:{typ.type.name}' if self.stack else ''
            key = local if local in self.record_definitions else f'record:global:{typ.type.name}'
            if key not in self.record_definitions:
                raise Unsupported('undefined record type')
            return key
        # A const-qualified scalar is an ordinary value that the compiler
        # forbids writing; no other qualifier is modelled.
        if (not isinstance(typ, ast.TypeDecl) or typ.quals not in ([], ['const'])
                or not isinstance(typ.type, ast.IdentifierType)):
            raise Unsupported('unsupported type')
        names = typ.type.names
        if names == ['void']:
            return 'void'
        if len(names)==1 and names[0] in getattr(self.functions,'aliases',{}):
            return self.functions.aliases[names[0]]
        if names == ['int']:
            return 'int'
        if names in (['long'], ['long', 'int']):
            return 'long'
        if names == ['size_t']:
            return 'size_t'
        if names in (['unsigned','long'],['unsigned','long','int']):
            return 'unsigned long'
        if names in (['unsigned'],['unsigned','int']):
            return 'unsigned int'
        if names in (['unsigned','long','long'],['unsigned','long','long','int']):
            return 'unsigned long long'
        if names == ['char']:
            if not PLAIN_CHAR_SIGNED:
                raise Unsupported('plain char signedness not proven on this model')
            return 'char'
        if names == ['signed','char']:
            return 'signed char'
        if names == ['unsigned','char']:
            return 'unsigned char'
        raise Unsupported('unsupported scalar type')

    def scalar_type(self, declaration):
        ast = self.ast
        if (declaration.quals not in ([], ['const']) or declaration.storage or declaration.funcspec
                or not isinstance(declaration.type, ast.TypeDecl)):
            raise Unsupported('unsupported scalar declaration')
        return self.type_names(declaration.type)

    def read(self, name, env):
        if name not in env and name in getattr(self.functions,'constants',{}):
            return self.functions.constants[name]
        value = env.get(name)
        if not isinstance(value, (Bounds,Record)):
            raise Unsupported('uninitialized or non-scalar read')
        if isinstance(value, Bounds) and value.kind in CHAR_KINDS:
            return bounded('int', value.low, value.high)
        return value

    def new_record(self, kind):
        if kind not in self.record_layouts:
            definition = self.record_definitions[kind]
            if not 1 <= len(definition.decls) <= MAX_STATES:
                raise Unsupported('record field capacity')
            fields = []
            for field in definition.decls:
                if field.bitsize is not None or field.name in {n for n,_ in fields}:
                    raise Unsupported('bitfield or duplicate record member')
                if isinstance(field.type, self.ast.ArrayDecl):
                    # A fixed-size array member (e.g. `int a[6];`,
                    # `char text[8];`): same numeric/char-kind restriction as
                    # every other member, plus a provably-constant dimension
                    # (a struct member's extent can never depend on a runtime
                    # value, so evaluating it against an empty env is exact,
                    # not a narrowing). Starts fully uninitialized, matching
                    # declare_array's own convention for a plain local array.
                    element = field.type.type
                    if (field.type.dim is None or field.type.dim_quals
                            or not isinstance(element, self.ast.TypeDecl)
                            or not isinstance(element.type, self.ast.IdentifierType)):
                        raise Unsupported('unsupported record member type')
                    element_kind = self.type_names(element)
                    if element_kind not in (*NUMERIC_KINDS, *CHAR_KINDS):
                        raise Unsupported('unsupported record member type')
                    extent = self.expr(field.type.dim, {})
                    if extent.low != extent.high or not 1 <= extent.low <= MAX_ARRAY:
                        raise Unsupported('unsupported record member type')
                    fields.append((field.name, Array((None,) * extent.low, element_kind, False)))
                    continue
                member_kind = self.scalar_type(field)
                if member_kind not in NUMERIC_KINDS:
                    raise Unsupported('unsupported record member type')
                fields.append((field.name,Uninit(member_kind)))
            self.record_layouts[kind] = tuple(fields)
        return Record(kind,self.record_layouts[kind])

    def zero_record(self, kind):
        record = self.new_record(kind)
        return Record(kind, tuple((name, bounded(member.kind, 0, 0))
                                 for name, member in record.fields))

    def null_constant(self, node):
        ast = self.ast
        if isinstance(node, ast.Constant):
            return node.type == 'int' and node.value == '0'
        return (isinstance(node, ast.Cast) and isinstance(node.to_type.type, ast.PtrDecl)
                and isinstance(node.to_type.type.type, ast.TypeDecl)
                and isinstance(node.to_type.type.type.type, ast.IdentifierType)
                and node.to_type.type.type.type.names == ['void']
                and self.null_constant(node.expr))

    def record_allocation_count(self, node, call, kind, typing):
        """Element count of a record allocation stated as "count * sizeof *p".

        Only the shape that names its own element type is accepted, so the count
        never depends on a padded byte width this model does not know.
        """
        ast = self.ast

        def names_element(operand):
            if not (isinstance(operand, ast.UnaryOp) and operand.op == 'sizeof'):
                return False
            if (isinstance(operand.expr, ast.UnaryOp) and operand.expr.op == '*'
                    and isinstance(operand.expr.expr, ast.ID)
                    and operand.expr.expr.name == node.name):
                return True
            return (isinstance(operand.expr, ast.Typename)
                    and self.type_names(operand.expr.type) == kind)

        arguments = call.args.exprs
        if len(arguments) == 2:
            if not names_element(arguments[1]):
                raise Unsupported('record allocation size not tied to its element')
            counted = arguments[0]
        elif names_element(arguments[0]):
            return 1
        elif (isinstance(arguments[0], ast.BinaryOp) and arguments[0].op == '*'
                and names_element(arguments[0].right)):
            counted = arguments[0].left
        elif (isinstance(arguments[0], ast.BinaryOp) and arguments[0].op == '*'
                and names_element(arguments[0].left)):
            counted = arguments[0].right
        else:
            raise Unsupported('record allocation size not tied to its element')
        count = self.expr(counted, typing)
        if count.low != count.high or not 1 <= count.low <= MAX_ARRAY:
            raise Unsupported('unproven allocation extent')
        return count.low

    def reallocation(self, node, call, kind, width, env):
        """`T *q = realloc(old, n * sizeof(T))`.

        The new block keeps the old initialized prefix and the old block is
        released on success, so any later use of it declines as a use after
        free. On the null path the old block is untouched, exactly as C leaves
        it. A shrink truncates the prefix; growth leaves the tail indeterminate.
        """
        ast = self.ast
        old_alias = self.pointer_value(call.args.exprs[0], env)
        old_base, old = None, None
        if old_alias is not None:
            old_base = old_alias.base
            old = env.get(old_base)
            if (not isinstance(old, Array) or not (old.heap or old_base in self.cell_mirrors)
                    or old.kind != kind or old_alias.offset):
                raise Unsupported('realloc of storage that is not a whole heap block')
        elif not self.null_constant(call.args.exprs[0]):
            raise Unsupported('realloc of an unknown pointer')
        size = self.expr(call.args.exprs[1], env)
        if size.low != size.high or size.low % width or not width <= size.low <= width * MAX_ARRAY:
            raise Unsupported('unproven allocation extent')
        count = size.low // width
        prefix = tuple(old.cells[:count]) if old is not None else ()
        cells = prefix + (None,) * (count - len(prefix))
        allocated, failed = dict(env), dict(env)
        allocated[node.name] = Array(cells, kind, True)
        if old_base is not None:
            allocated[old_base] = PointerState(kind, 'freed')
        failed[node.name] = PointerState(kind, 'null')
        return [allocated, failed], []

    def null_pointer(self, node):
        """True for a null pointer constant: `0` or `((void *)0)` (C11
        6.3.2.3p3), which is how the preprocessed corpus spells NULL."""
        ast = self.ast
        if isinstance(node, ast.Constant) and node.type == 'int' and node.value in ('0', '0L'):
            return True
        if isinstance(node, ast.Cast):
            return (isinstance(node.expr, ast.Constant) and node.expr.type == 'int'
                    and node.expr.value in ('0', '0L'))
        return False

    def deferred_allocation(self, node, env):
        """`p = alloc(...)` or `p = NULL` on a pointer that owns nothing.

        The leak obligation is discharged at return by scanning the frame for
        a heap-owning binding, and it is keyed on the NAME, so overwriting a
        pointer that still owns a block would retire the obligation with it
        and turn a leak into a proof. Refusing that overwrite is the whole
        soundness argument here: a name that owns live storage is never
        rebound, so no obligation is ever dropped.
        """
        ast = self.ast
        name = node.lvalue.name
        held = env.get(name)
        if isinstance(held, Array) and held.heap:
            raise Unsupported('allocation over live storage')
        if not isinstance(held, PointerState) or held.status not in ('null', 'freed', 'declared'):
            raise Unsupported('allocation over unsupported storage')
        if self.null_pointer(node.rvalue):
            env[name] = PointerState(held.kind, 'null')
            return [env], []
        declaration = ast.Decl(name, [], None, [], [],
                               ast.PtrDecl([], ast.TypeDecl(name, [], None,
                                                            ast.IdentifierType(held.kind.split()))),
                               node.rvalue, None)
        staging = dict(env)
        # heap_declaration reads `sizeof *p` through the name it is binding.
        staging[name] = PointerState(held.kind, 'declared')
        states, _ = self.heap_declaration(declaration, staging)
        return states, []

    def heap_declaration(self, node, env):
        ast = self.ast
        call = node.init
        allocator = call.name.name
        if (self.exact or node.quals or node.storage or node.funcspec or node.type.quals
                or allocator in env or allocator in self.functions or call.args is None
                or len(call.args.exprs) != ALLOCATORS[allocator]):
            raise Unsupported('unsupported allocation declaration')
        kind = self.type_names(node.type.type)
        typing = dict(env)
        typing[node.name] = PointerState(kind, 'declared')
        if kind.startswith('record:'):
            # A record's byte width depends on the compiler's padding, which this
            # model does not carry, so no byte total is divided here. The element
            # count is read straight out of the "count * sizeof *p" idiom,
            # where the sizeof names this very allocation's element type.
            count = self.record_allocation_count(node, call, kind, typing)
            cells = tuple(self.new_record(kind) for _ in range(count))
            if allocator == 'calloc':
                cells = tuple(self.zero_record(kind) for _ in range(count))
            allocated, failed = dict(env), dict(env)
            allocated[node.name] = Array(cells, kind, True)
            failed[node.name] = PointerState(kind, 'null')
            return [allocated, failed], []
        # An element width is what turns a byte count into a cell count. Only
        # scalar kinds this model already carries have one.
        width = SCALAR_BYTES.get(kind)
        if width is None or kind not in (*INTEGER_KINDS, *UNSIGNED_LIMITS, *CHAR_KINDS):
            raise Unsupported('unsupported allocated element type')
        if allocator == 'realloc':
            return self.reallocation(node, call, kind, width, env)
        requested = [self.expr(argument, typing) for argument in call.args.exprs]
        if any(value.low != value.high for value in requested):
            raise Unsupported('unproven allocation extent')
        total = 1
        for value in requested:
            total *= value.low
        if total % width or not width <= total <= width*MAX_ARRAY:
            raise Unsupported('unproven allocation extent')
        # calloc zeroes its storage, so every cell starts defined. malloc leaves
        # each cell indeterminate, which keeps a read before a write declining.
        initial = bounded(kind, 0, 0) if allocator == 'calloc' else None
        allocated, failed = dict(env), dict(env)
        allocated[node.name] = Array((initial,)*(total//width), kind, True)
        failed[node.name] = PointerState(kind, 'null')
        return [allocated, failed], []

    def expression_kind(self,node,env,depth=0):
        """Determine conditional-arm types without evaluating inactive code."""
        self.tick()
        if depth>64:raise Unsupported('expression type capacity')
        a=self.ast
        kind=lambda child:self.expression_kind(child,env,depth+1)
        def common(left,right):
            if left==right:return left
            return arithmetic_kind(Bounds(left,0,0),Bounds(right,0,0))
        if isinstance(node,a.Constant):
            return 'int' if node.type=='char' else integer_literal(node.value).kind
        if isinstance(node,a.ID):
            value=env.get(node.name,getattr(self.functions,'constants',{}).get(node.name))
            if value is not None:
                return 'int' if value.kind in CHAR_KINDS else value.kind
        if isinstance(node,a.Cast):return self.type_names(node.to_type.type)
        if isinstance(node,a.FuncCall) and isinstance(node.name,a.ID) and node.name.name in self.functions and node.name.name not in env:
            return self.type_names(self.functions[node.name.name].decl.type.type)
        if isinstance(node,a.BinaryOp):
            if node.op in ('==','!=','<','<=','>','>=','&&','||'):return 'int'
            if node.op in ('<<','>>'):return kind(node.left)
            return common(kind(node.left),kind(node.right))
        if isinstance(node,a.TernaryOp):return common(kind(node.iftrue),kind(node.iffalse))
        if isinstance(node,a.UnaryOp):
            if node.op=='sizeof':return 'size_t'
            if node.op=='!':return 'int'
            if node.op in ('+','-','~'):return kind(node.expr)
            if node.op=='*' and isinstance(node.expr,a.ID):
                held=env.get(node.expr.name)
                if isinstance(held,PointerCell):held=env.get(held.base)
                if isinstance(held,Array):return 'int' if held.kind in CHAR_KINDS else held.kind
        if isinstance(node,a.ArrayRef):
            holder=node.name
            if (isinstance(holder,a.UnaryOp) and holder.op=='*' and isinstance(holder.expr,a.ID)
                    and isinstance(env.get(holder.expr.name),PointerCell)):
                holder=a.ID(env[holder.expr.name].base)
            node=a.ArrayRef(holder,node.subscript)
        if isinstance(node,a.ArrayRef) and isinstance(node.name,a.ID):
            array=env.get(node.name.name)
            if isinstance(array,Array):return 'int' if array.kind=='char' else array.kind
        if isinstance(node,a.StructRef):
            owner=kind(node.name)
            if node.type=='->' and owner.startswith('ptr:'):owner=owner[4:]
            definition=self.record_definitions.get(owner)
            if definition:
                for field in definition.decls:
                    if field.name==node.field.name:return self.scalar_type(field)
        raise Unsupported('unknown expression type')

    def expr(self, node, env, depth=0):
        self.tick()
        if depth > 64:
            raise Unsupported('expression capacity')
        ast = self.ast
        ev = lambda child: self.expr(child, env, depth + 1)
        if isinstance(node, ast.BinaryOp) and node.op in ('==', '!='):
            for pointer, null in ((node.left,node.right),(node.right,node.left)):
                if isinstance(pointer, ast.ID) and self.null_constant(null):
                    value = env.get(pointer.name)
                    if isinstance(value, PointerState) and value.status == 'null':
                        result = node.op == '=='
                    elif isinstance(value, Array) and value.heap:
                        result = node.op == '!='
                    else:
                        continue
                    return self.value('int', int(result), int(result))
        if isinstance(node, ast.ID):
            return self.read(node.name, env)
        if isinstance(node,ast.StructRef) and node.type == '->' and isinstance(node.field,ast.ID):
            # C11 6.5.2.3p4: `E1->E2` is defined as `(*E1).E2`. The member
            # read below already resolves a record reached through a cursor
            # once it is spelled that way, so rewriting the arrow is the
            # whole of it; every obligation (the pointer's bounds, its
            # const-ness, the member's own definedness) is discharged by
            # the dereference and member paths unchanged.
            node = ast.StructRef(ast.UnaryOp('*', node.name), '.', node.field)
        if isinstance(node,ast.StructRef) and node.type == '.' and isinstance(node.field,ast.ID):
            record = ev(node.name)
            if not isinstance(record,Record):
                raise Unsupported('member read on non-record')
            member = dict(record.fields).get(node.field.name)
            if not isinstance(member,Bounds):
                raise Unsupported('unknown or uninitialized record member')
            return member
        if isinstance(node, ast.Constant):
            if node.type == 'char':
                value = character_literal(node.value)
                if value is None:
                    raise Unsupported('unsupported literal')
                # A character constant has type int in C, not char.
                return self.value('int', value, value)
            if node.type in ('string','float','double','long double'):
                raise Unsupported('unsupported literal')
            return integer_literal(node.value)
        if (isinstance(node, ast.ArrayRef) and isinstance(node.name, ast.ID)
                and isinstance(env.get(node.name.name), (ExtentArray, ExtentString))):
            return self.extent_read(env[node.name.name], node.subscript, env, depth)[0]
        if isinstance(node, ast.ArrayRef):
            cells, low, high = self.array_access(node, env, depth)
            selected = cells[low:high + 1]
            if any(value is None for value in selected):
                raise Unsupported('possibly uninitialized array read')
            return self.joined(selected)
        if isinstance(node, ast.UnaryOp) and node.op == '*':
            if (isinstance(node.expr, ast.BinaryOp) and node.expr.op == '+'
                    and isinstance(node.expr.left, ast.ID)):
                # C11 6.5.2.1: `*(p + i)` is by definition `p[i]`.
                return self.expr(ast.ArrayRef(node.expr.left, node.expr.right), env, depth + 1)
            return self.expr(ast.ArrayRef(node.expr, ast.Constant('int','0')), env, depth + 1)
        if (isinstance(node, ast.BinaryOp) and node.op in ('==', '!=', '<', '<=', '>', '>=')
                and (isinstance(env.get(getattr(node.left, 'name', None)), (Slice, SliceRange))
                     or isinstance(env.get(getattr(node.right, 'name', None)), (Slice, SliceRange)))):
            left, right = self.pointer_value(node.left, env), self.pointer_value(node.right, env)
            if left is None or right is None:
                raise Unsupported('comparison of a pointer against a non-pointer')
            if left.base != right.base:
                # Comparing pointers into different objects is not ordered by C.
                raise Unsupported('comparison of aliases into different objects')
            # A joined cursor (SliceRange) spans several proven offsets, so
            # ordering it against another pointer into the same object is
            # decided only when the two offset spans do not overlap; when
            # they do, the outcome is the sound [0,1] (both branches are
            # then explored), never a guess. A plain Slice is the
            # single-offset span, so the exact result is unchanged for it.
            left_low, left_high = pointer_span(left)
            right_low, right_high = pointer_span(right)
            outcome = {'==': (1, 1) if left_low == left_high == right_low == right_high
                             else (0, 0) if left_high < right_low or right_high < left_low
                             else (0, 1),
                       '!=': (0, 0) if left_low == left_high == right_low == right_high
                             else (1, 1) if left_high < right_low or right_high < left_low
                             else (0, 1),
                       '<': (1, 1) if left_high < right_low else (0, 0) if left_low >= right_high else (0, 1),
                       '<=': (1, 1) if left_high <= right_low else (0, 0) if left_low > right_high else (0, 1),
                       '>': (1, 1) if left_low > right_high else (0, 0) if left_high <= right_low else (0, 1),
                       '>=': (1, 1) if left_low >= right_high else (0, 0) if left_high < right_low else (0, 1),
                       }[node.op]
            return self.value('int', *outcome)
        if isinstance(node, ast.BinaryOp) and node.op == '-':
            # Pointer difference (ptrdiff_t): two pointer-valued operands
            # into the SAME object subtract to their offset distance. A
            # bare array name is itself a pointer value here (pointer_value
            # already decays it to Slice(name, 0, ...)), so ``p - src`` is
            # covered the same as ``p - q`` between two named aliases.
            # Plain integer subtraction resolves neither side to a pointer
            # and falls through unchanged to the general numeric path below.
            left_ptr, right_ptr = self.pointer_value(node.left, env), self.pointer_value(node.right, env)
            if left_ptr is not None and right_ptr is not None:
                if left_ptr.base != right_ptr.base:
                    raise Unsupported('pointer difference between different objects')
                # A joined cursor's distance from another pointer into the
                # same object is the interval difference of the two offset
                # spans (exact for two plain Slices, whose spans are single
                # offsets).
                left_low, left_high = pointer_span(left_ptr)
                right_low, right_high = pointer_span(right_ptr)
                return self.value('long', left_low - right_high, left_high - right_low)
        if isinstance(node, ast.Cast):
            kind = self.type_names(node.to_type.type)
            if kind not in (*INTEGER_KINDS, 'size_t', *UNSIGNED_LIMITS, *CHAR_KINDS):
                raise Unsupported('unsupported cast')
            value = ev(node.expr)
            # Narrowing outside the target is implementation-defined, not
            # proven; it declines rather than wrapping.
            narrowed = self.value(kind, value.low, value.high)
            if kind in CHAR_KINDS:
                # The cast yields a character, but every use of it is promoted.
                return bounded('int', narrowed.low, narrowed.high)
            return narrowed
        if isinstance(node, ast.TernaryOp):
            result_kind=self.expression_kind(node,env)
            condition = ev(node.cond)
            values = []
            if condition.low != 0 or condition.high != 0:
                narrowed = self.assume(node.cond, env, True)
                if narrowed is not None:
                    values.append(self.expr(node.iftrue, narrowed, depth + 1))
            if condition.low <= 0 <= condition.high:
                narrowed = self.assume(node.cond, env, False)
                if narrowed is not None:
                    values.append(self.expr(node.iffalse, narrowed, depth + 1))
            converted=[self.value(result_kind,v.low,v.high) if isinstance(v,Bounds) else v for v in values]
            if any(v.kind!=result_kind for v in converted):raise Unsupported('conditional type mismatch')
            return self.joined(converted)
        if isinstance(node, ast.FuncCall):
            if not isinstance(node.name, ast.ID) or node.name.name in env:
                raise Unsupported('indirect or shadowed callee')
            arguments = () if node.args is None else tuple(ev(arg) for arg in node.args.exprs)
            return self.call(node.name.name, arguments)
        if isinstance(node, ast.UnaryOp) and node.op == 'sizeof':
            if isinstance(node.expr, ast.Typename):
                kind = self.type_names(node.expr.type)
                size = SCALAR_BYTES.get(kind)
                if size:
                    return self.value('size_t',size,size)
            if (isinstance(node.expr, ast.UnaryOp) and node.expr.op == '*'
                    and isinstance(node.expr.expr, ast.ID)):
                value = env.get(node.expr.expr.name)
                if isinstance(value, PointerState) or isinstance(value, Array) and value.heap:
                    size = SCALAR_BYTES.get(value.kind)
                    if size:
                        return self.value('size_t',size,size)
            if isinstance(node.expr, ast.ID):
                array = env.get(node.expr.name)
                parameters=self.functions[self.stack[-1]].decl.type.args.params if self.stack else []
                borrowed=any(p.name==node.expr.name and isinstance(p.type,ast.PtrDecl) for p in parameters)
                if isinstance(array,PointerState) or isinstance(array,Array) and (array.heap or borrowed):
                    return self.value('size_t',8,8)
                if isinstance(array, Array) and array.kind in SCALAR_BYTES:
                    size=len(array.cells)*SCALAR_BYTES[array.kind]
                    return self.value('size_t',size,size)
            raise Unsupported('unsupported sizeof operand')
        if isinstance(node, ast.UnaryOp) and node.op in ('+', '-', '!', '~'):
            value = ev(node.expr)
            if value.kind not in (*INTEGER_KINDS,*UNSIGNED_LIMITS):
                raise Unsupported('non-int unary conversion')
            if node.op=='~':
                if value.kind in UNSIGNED_LIMITS:
                    maximum=UNSIGNED_LIMITS[value.kind][1]
                    return self.value(value.kind,maximum-value.high,maximum-value.low)
                # C11 6.5.3.3p4: ~x is the bitwise complement of x's value,
                # equal to -x-1 exactly, for every representable signed int --
                # unlike unary -, there is no INT_MIN-style UB case (~INT_MIN
                # is representable as INT_MAX), so this never overflows the
                # kind's own range and needs no ub=True.
                return self.value(value.kind,-value.high-1,-value.low-1)
            if node.op == '+':
                return value
            if node.op == '-':
                return self.value(value.kind, -value.high, -value.low, ub=True)
            return self.value('int', int(value.low == value.high == 0), int(value.low <= 0 <= value.high))
        if not isinstance(node, ast.BinaryOp):
            raise Unsupported('side effect or unsupported expression')
        # Exhaust a small repeated scalar domain before interval evaluation.
        # Each point preserves C intermediate checks; this is a partition of
        # the entire input box, not sampling or a task-derived precondition.
        if not self.exact and node.op in ('+', '-', '*', '/', '%'):
            names = {}
            pending = [node]
            pure = True
            while pending:
                child = pending.pop()
                self.tick()
                if isinstance(child, ast.ID):
                    names[child.name] = names.get(child.name, 0) + 1
                elif not isinstance(child, (ast.BinaryOp, ast.Constant)):
                    pure = False
                    break
                pending.extend(part for _, part in child.children())
            if pure:
                candidates = [(env[name].high - env[name].low, name)
                              for name, count in names.items()
                              if count > 1 and isinstance(env.get(name), Bounds)
                              and 0 < env[name].high - env[name].low < MAX_SPLIT]
                if candidates:
                    _, name = min(candidates)
                    original = env[name]
                    values = []
                    for point in range(original.low, original.high + 1):
                        narrowed = dict(env)
                        narrowed[name] = bounded(original.kind, point, point)
                        values.append(self.expr(node, narrowed, depth + 1))
                    return self.joined(values)
        op = node.op
        if op in ('&&', '||'):
            left = ev(node.left)
            # The right operand is checked only on paths where C evaluates
            # it; the narrowed state is a subset of the current state.
            right_env = self.assume(node.left, env, op == '&&')
            left_true = left.low != 0 or left.high != 0
            left_false = left.low <= 0 <= left.high
            if (right_env is None or (op == '&&' and not left_true)
                    or (op == '||' and not left_false)):
                constant = 0 if op == '&&' else 1
                return self.value('int', constant, constant)
            right = self.expr(node.right, right_env, depth + 1)
            a = (int(not left_false), int(left_true))
            b = (int(not (right.low <= 0 <= right.high)), int(right.low != 0 or right.high != 0))
            values = [(x and y) if op == '&&' else (x or y) for x in a for y in b]
            return self.value('int', min(values), max(values))
        left, right = ev(node.left), ev(node.right)
        if op in ('<<','>>'):
            width={'int':32,'unsigned int':32,'long':64,'unsigned long':64,'unsigned long long':64,'size_t':64}.get(left.kind)
            if width is None or right.kind not in NUMERIC_KINDS:
                raise Unsupported('unsupported shift type')
            if right.low<0 or right.high>=width:raise Overflow('shift count outside promoted width')
            if left.low<0:raise Unsupported('negative signed shift operand')
            if op=='<<':return self.value(left.kind,left.low<<right.low,left.high<<right.high,ub=True)
            return self.value(left.kind,left.low>>right.high,left.high>>right.low)
        kind=arithmetic_kind(left,right)
        left=self.value(kind,left.low,left.high)
        right=self.value(kind,right.low,right.high)
        if op in ('<', '<=', '>', '>=', '==', '!='):
            if op == '<': low, high = left.high < right.low, left.low < right.high
            elif op == '<=': low, high = left.high <= right.low, left.low <= right.high
            elif op == '>': low, high = left.low > right.high, left.high > right.low
            elif op == '>=': low, high = left.low >= right.high, left.high >= right.low
            else:
                equal = left.low == left.high == right.low == right.high
                disjoint = left.high < right.low or right.high < left.low
                low, high = (equal, not disjoint) if op == '==' else (disjoint, not equal)
            return self.value('int', int(low), int(high))
        if op == '+': return self.value(kind, left.low + right.low, left.high + right.high, ub=True)
        if op == '-': return self.value(kind, left.low - right.high, left.high - right.low, ub=True)
        if op == '*':
            values = [a*b for a in (left.low, left.high) for b in (right.low, right.high)]
            return self.value(kind, min(values), max(values), ub=True)
        if op in ('&', '|', '^'):
            if (op == '&' and kind in INTEGER_KINDS and (left.low < 0) != (right.low < 0)):
                # Bitwise AND never overflows (C11 6.5.10). With GCC's two's
                # complement representation, ANDing any in-range signed value
                # with a nonnegative mask clears the sign bit and cannot set a
                # bit the mask lacks, so the result lies in [0, mask.high].
                mask = right if left.low < 0 else left
                return self.value(kind, 0, mask.high)
            if kind not in (*INTEGER_KINDS,*UNSIGNED_LIMITS) or left.low < 0 or right.low < 0:
                raise Unsupported('negative or wide bitwise operand')
            if left.low == left.high and right.low == right.high:
                value = {'&': int.__and__, '|': int.__or__, '^': int.__xor__}[op](left.low, right.low)
                return self.value(kind, value, value)
            maximum = min(left.high, right.high) if op == '&' else (1 << max(left.high, right.high).bit_length()) - 1
            return self.value(kind, 0, maximum)
        if op not in ('/', '%') or right.low <= 0 <= right.high:
            raise Unsupported('unsupported operator or divisor')
        if kind in INTEGER_KINDS and right.low <= -1 <= right.high and left.low == LIMITS[kind][0]:
            raise Overflow('signed division overflow')
        if op == '%':
            if left.low == left.high and right.low == right.high:
                value = abs(left.low) % abs(right.low) * (-1 if left.low < 0 else 1)
                return self.value(kind, value, value)
            magnitude = max(abs(right.low), abs(right.high)) - 1
            return self.value(kind, max(left.low, -magnitude) if left.low < 0 else 0,
                              min(left.high, magnitude) if left.high > 0 else 0)
        def quotient(value, divisor):
            return abs(value)//abs(divisor) * (-1 if (value < 0) != (divisor < 0) else 1)
        # Truncating division is monotone in each operand while the divisor
        # keeps one sign, so the box corners bound the quotient.
        values = [quotient(a, b) for a in (left.low, left.high) for b in (right.low, right.high)]
        return self.value(kind, min(values), max(values))

    def narrow_target(self, target, env):
        """Resolve a comparison operand to (current Bounds, updater) for
        assume(), or None when this operand isn't a supported narrowing
        target -- returning None is always sound (assume() just skips it).

        A bare local scalar (the original, only supported shape) updates its
        own env entry. A single dereference of a pointer/cursor proven to a
        SINGLE array cell (the same soundness precondition array_access()
        already requires: the Slice's offset is one proven value, not a
        range) updates that one cell in place -- narrowing e.g. `*s` in
        `*s >= '0' && *s <= '9'` the same way narrowing a plain `int c` in
        `c >= '0' && c <= '9'` already worked, so a digit-range guard
        immediately followed by `int d = *s - '0';` proves `d` tightly
        instead of losing all of it and going on to a real interval-overflow
        false positive on unrelated later arithmetic on `d`.
        """
        ast = self.ast
        extent_target = None
        if (isinstance(target, ast.ArrayRef) and isinstance(target.name, ast.ID)
                and isinstance(env.get(target.name.name), ExtentString)):
            extent_target = target.name.name, target.subscript
        elif (isinstance(target, ast.UnaryOp) and target.op == '*' and isinstance(target.expr, ast.ID)
                and isinstance(env.get(target.expr.name), ExtentString)):
            extent_target = target.expr.name, ast.Constant('int', '0')
        if extent_target is not None:
            return self.extent_narrow_target(*extent_target, env)
        if isinstance(target, ast.ID) and isinstance(env.get(target.name), Bounds):
            name = target.name
            return env[name], (lambda kind, low, high, st, name=name:
                                {**st, name: bounded(kind, low, high)})
        if (isinstance(target, ast.UnaryOp) and target.op == '*' and isinstance(target.expr, ast.UnaryOp)
                and target.expr.op == '*' and isinstance(target.expr.expr, ast.ID)
                and isinstance(env.get(target.expr.expr.name), CursorCell)):
            # `**p` used directly (no local `const char *s = *p;` copy):
            # same resolution as the single-deref-through-CursorCell case,
            # just reached through the extra `*` wrapper.
            target = ast.UnaryOp('*', target.expr.expr)
        if isinstance(target, ast.UnaryOp) and target.op == '*' and isinstance(target.expr, ast.ID):
            held = env.get(target.expr.name)
            if isinstance(held, CursorCell):
                held = env.get(held.base)
            if isinstance(held, Slice):
                base = env.get(held.base)
                if not isinstance(base, Array) or base.row or not 0 <= held.offset < len(base.cells):
                    return None
                cell = base.cells[held.offset]
                if not isinstance(cell, Bounds):
                    return None
                base_name, offset = held.base, held.offset
                def updater(kind, low, high, st, base_name=base_name, offset=offset):
                    array = st[base_name]
                    cells = list(array.cells)
                    cells[offset] = bounded(kind, low, high)
                    return {**st, base_name: Array(tuple(cells), array.kind, array.heap, array.row)}
                return cell, updater
            if isinstance(held, SliceRange):
                # A joined cursor spans several proven offsets, each of which
                # already independently satisfied whatever guard is being
                # narrowed on its own path before those paths merged (assume
                # narrows a single entering state, produced by exactly that
                # per-path guard-then-merge sequence) -- so narrowing EVERY
                # cell across the whole span by the same guard is sound: it
                # can only intersect each cell's existing range, never widen
                # it, and the backing array is this call's own private
                # mirror (never shared with anything outside this cursor).
                base = env.get(held.base)
                if (not isinstance(base, Array) or base.row
                        or not 0 <= held.offset_low <= held.offset_high < len(base.cells)):
                    return None
                span = base.cells[held.offset_low:held.offset_high + 1]
                if any(not isinstance(c, Bounds) for c in span):
                    return None
                current = self.joined(list(span))
                base_name, low_index, high_index = held.base, held.offset_low, held.offset_high
                def updater(kind, low, high, st, base_name=base_name, low_index=low_index, high_index=high_index):
                    array = st[base_name]
                    cells = list(array.cells)
                    narrowed = bounded(kind, low, high)
                    for index in range(low_index, high_index + 1):
                        cells[index] = narrowed
                    return {**st, base_name: Array(tuple(cells), array.kind, array.heap, array.row)}
                return current, updater
            return None
        return None

    def extent_read(self, extent, subscript, env, depth=0):
        """Read one declared-extent root element; return (value, index)."""
        index = self.expr(subscript, env, depth + 1)
        if not isinstance(index, Bounds) or index.low < 0:
            raise Overflow('array index not proven in bounds')
        if isinstance(extent, ExtentArray):
            count = env.get(extent.count)
            if (not isinstance(count, Bounds) or count.high > extent.cap
                    or index.high >= count.low):
                raise Overflow('array index not proven in bounds')
            # A byte-sized element promotes to int on every read (C11 6.3.1.1p2).
            kind = 'int' if extent.kind in CHAR_KINDS else extent.kind
            return bounded(kind, *declared_domain(extent.kind)), index
        # A NUL-terminated string of length L occupies (at least) L+1 bytes;
        # only indexes up to the proven lower length bound are inside every
        # admitted object.
        if index.high > extent.low:
            raise Overflow('array index not proven in bounds')
        if index.low == index.high == extent.low == extent.high:
            return bounded('int', 0, 0), index
        return bounded('int', *CHAR_LIMITS[extent.kind]), index

    def extent_narrow_target(self, name, subscript, env):
        """Narrow a declared string by a guard on one exactly-indexed byte.

        A byte proven nonzero at index e extends the proven length to e+1; a
        byte proven zero at index e (with e at the proven lower bound) fixes
        the length at e. Narrowed byte values themselves are not stored, which
        only loses precision.
        """
        try:
            current, index = self.extent_read(env[name], subscript, env)
        except Overflow:
            return None
        if index.low != index.high:
            return None
        offset = index.low

        def updater(kind, low, high, st, name=name, offset=offset):
            extent = st.get(name)
            if not isinstance(extent, ExtentString):
                return st
            if not low <= 0 <= high and extent.low < offset + 1 <= extent.high:
                return {**st, name: ExtentString(extent.kind, extent.cap, offset + 1, extent.high)}
            if low == high == 0 and offset == extent.low:
                return {**st, name: ExtentString(extent.kind, extent.cap, offset, offset)}
            return st
        updater.extent = True
        return current, updater

    def assume(self, node, env, truth):
        """Return a state narrowed by ``node`` having truth value ``truth``.

        Narrowing is optional: returning ``env`` unchanged is always sound.
        ``None`` means the condition cannot take that value in this state.
        """
        self.tick()
        ast = self.ast
        if isinstance(node, ast.UnaryOp) and node.op == '!':
            return self.assume(node.expr, env, not truth)
        if isinstance(node, ast.BinaryOp) and node.op in ('&&', '||'):
            if (node.op == '&&') == truth:
                first = self.assume(node.left, env, truth)
                return None if first is None else self.assume(node.right, first, truth)
            return env
        if ((isinstance(node, ast.ArrayRef) and isinstance(node.name, ast.ID)
                or isinstance(node, ast.UnaryOp) and node.op == '*' and isinstance(node.expr, ast.ID))
                and isinstance(env.get(getattr(node.name if isinstance(node, ast.ArrayRef) else node.expr,
                                               'name', None)), ExtentString)):
            # A bare declared-string byte used as a condition is `byte != 0`.
            node = ast.BinaryOp('!=', node, ast.Constant('int', '0'))
        if not isinstance(node, ast.BinaryOp) or node.op not in ('<', '<=', '>', '>=', '==', '!='):
            return env
        negated = {'<': '>=', '<=': '>', '>': '<=', '>=': '<', '==': '!=', '!=': '=='}
        op = node.op if truth else negated[node.op]
        mirrored = {'<': '>', '<=': '>=', '>': '<', '>=': '<=', '==': '==', '!=': '!='}
        state = env
        for target, other, relation in ((node.left, node.right, op), (node.right, node.left, mirrored[op])):
            resolved = self.narrow_target(target, env)
            if resolved is None:
                continue
            current, update = resolved
            bound = self.expr(other, env)
            common=arithmetic_kind(current,bound)
            promoted=self.value(common,current.low,current.high)
            bound=self.value(common,bound.low,bound.high)
            low, high = promoted.low, promoted.high
            if relation == '<': high = min(high, bound.high - 1)
            elif relation == '<=': high = min(high, bound.high)
            elif relation == '>': low = max(low, bound.low + 1)
            elif relation == '>=': low = max(low, bound.low)
            elif relation == '==': low, high = max(low, bound.low), min(high, bound.high)
            elif bound.low == bound.high:
                if bound.low == low: low += 1
                if bound.low == high: high -= 1
            if low > high:
                return None
            if common in UNSIGNED_LIMITS:
                # Pull the narrowed comparison interval back through modulo
                # conversion. A hull of multiple preimages is conservative.
                modulus=UNSIGNED_LIMITS[common][1]+1
                first,last=current.low//modulus,current.high//modulus
                if last-first>2:raise Unsupported('conversion preimage capacity')
                pieces=[(max(current.low,low+k*modulus),min(current.high,high+k*modulus))
                        for k in range(first,last+1)]
            else:
                pieces=[(max(current.low,low),min(current.high,high))]
            pieces=[(lo,hi) for lo,hi in pieces if lo<=hi]
            if not pieces:return None
            low,high=min(lo for lo,hi in pieces),max(hi for lo,hi in pieces)
            if getattr(update, 'extent', False):
                # An interval cannot exclude an interior zero, so a declared
                # string byte guard reports nonzero-ness explicitly.
                if relation == '!=' and bound.low == bound.high == 0:
                    state = update(current.kind, 1, 1, state)
                elif not low <= 0 <= high or low == high == 0:
                    state = update(current.kind, low, high, state)
            elif (low, high) != (current.low, current.high):
                state = update(current.kind, low, high, state)
        return state

    def declare_matrix(self, node, env):
        """Declare `T name[rows][cols]` as one row-major block.

        Storing it flat keeps every existing cell operation working; the row
        width is what lets a row subscript be bounds-checked against its own
        extent rather than against the whole block.
        """
        ast = self.ast
        inner = node.type.type
        if (node.quals or node.storage or node.funcspec or node.type.dim_quals
                or inner.dim_quals or node.type.dim is None or inner.dim is None
                or not isinstance(inner.type, ast.TypeDecl) or inner.type.quals
                or not isinstance(inner.type.type, ast.IdentifierType)):
            raise Unsupported('unsupported array declaration')
        kind = self.type_names(inner.type)
        if kind not in (*NUMERIC_KINDS, *CHAR_KINDS):
            raise Unsupported('unsupported array element')
        rows, cols = self.expr(node.type.dim, env), self.expr(inner.dim, env)
        if rows.low != rows.high or cols.low != cols.high:
            raise Unsupported('array capacity or nonconstant extent')
        if not 1 <= rows.low * cols.low <= MAX_ARRAY or cols.low < 1:
            raise Unsupported('array capacity or nonconstant extent')
        if node.init is not None:
            raise Unsupported('matrix initializer not modeled')
        env[node.name] = Array((None,) * (rows.low * cols.low), kind, False, cols.low)
        return [env], []

    def pointer_value(self, node, env):
        """Resolve a pointer-valued expression to a Slice (or, for an ID
        already bound to a joined cursor, a SliceRange), or None.

        Handles a name already bound to an array or an alias, and either of
        those shifted by an offset proven to a single value. One past the end is
        allowed to be formed, as C permits; dereferencing it still declines at
        the access.
        """
        ast = self.ast
        if (isinstance(node, ast.UnaryOp) and node.op == '*' and isinstance(node.expr, ast.ID)
                and isinstance(env.get(node.expr.name), PointerCell)):
            cell = env[node.expr.name]
            base = env.get(cell.base)
            if isinstance(base, Array):
                return Slice(cell.base, 0, cell.readonly, base.kind)
            return None
        if (isinstance(node, ast.UnaryOp) and node.op == '*' and isinstance(node.expr, ast.ID)
                and isinstance(env.get(node.expr.name), CursorCell)):
            # A CursorCell's mirrored local already holds the caller's own
            # pointer VALUE (a Slice into whatever it currently points at,
            # base name unchanged), not an array to point at offset 0 -- so
            # dereferencing it is reading that value through, not building a
            # fresh Slice at the cell itself.
            cell = env[node.expr.name]
            mirrored = env.get(cell.base)
            if isinstance(mirrored, Slice):
                return Slice(mirrored.base, mirrored.offset, mirrored.readonly or cell.readonly, mirrored.kind)
            if isinstance(mirrored, SliceRange):
                return SliceRange(mirrored.base, mirrored.offset_low, mirrored.offset_high,
                                  mirrored.readonly or cell.readonly, mirrored.kind)
            return None
        if isinstance(node, ast.ID):
            target = env.get(node.name)
            if isinstance(target, (Slice, SliceRange)):
                return target
            if isinstance(target, Array):
                if target.row:
                    return None
                return Slice(node.name, 0, node.name in self.readonly_arrays, target.kind)
            return None
        if isinstance(node, ast.BinaryOp) and node.op in ('+', '-'):
            for base_side, offset_side in ((node.left, node.right), (node.right, node.left)):
                if node.op == '-' and base_side is node.right:
                    continue
                alias = self.pointer_value(base_side, env)
                if alias is None:
                    continue
                offset = self.expr(offset_side, env)
                if offset.low != offset.high:
                    raise Unsupported('pointer offset not proven')
                step = offset.low if node.op == '+' else -offset.low
                base = env.get(alias.base)
                moved = alias.offset + step
                if not isinstance(base, Array) or not 0 <= moved <= len(base.cells):
                    raise Overflow('pointer offset not proven in bounds')
                return Slice(alias.base, moved, alias.readonly, alias.kind)
        return None

    def pointer_alias(self, node, env):
        """Build a pointer alias into an array, or None when the shape is other.

        Only a base that is already an array in this frame is aliased, and only
        at an offset proven to a single value. The element type must match the
        base exactly, so an alias cannot reinterpret storage as another width.
        """
        ast = self.ast
        if node.storage or node.funcspec or node.quals not in ([], ['const']):
            return None
        alias = self.pointer_value(node.init, env)
        if alias is None:
            return None
        if self.type_names(node.type.type) != alias.kind:
            raise Unsupported('pointer alias changes the element type')
        # A pointer to const borrows without granting a write.
        readonly = bool(alias.readonly or node.quals or node.type.type.quals
                        or alias.base in self.readonly_arrays)
        if isinstance(alias, SliceRange):
            return SliceRange(alias.base, alias.offset_low, alias.offset_high, readonly, alias.kind)
        return Slice(alias.base, alias.offset, readonly, alias.kind)

    def array_access(self, node, env, depth=0):
        ast = self.ast
        if isinstance(node.name, ast.ArrayRef) and isinstance(node.name.name, ast.ID):
            block = env.get(node.name.name.name)
            if not isinstance(block, Array) or not block.row:
                raise Unsupported('nonlocal or aliased array')
            outer = self.expr(node.name.subscript, env, depth + 1)
            inner = self.expr(node.subscript, env, depth + 1)
            rows = len(block.cells) // block.row
            # Each subscript is checked against its own extent, so a column
            # index cannot run past its row into the next one.
            if not 0 <= outer.low <= outer.high < rows:
                raise Overflow('array index not proven in bounds')
            if not 0 <= inner.low <= inner.high < block.row:
                raise Overflow('array index not proven in bounds')
            low = outer.low * block.row + inner.low
            high = outer.high * block.row + inner.high
            return block.cells, low, high
        if (isinstance(node.name, ast.StructRef) and node.name.type == '.'
                and isinstance(node.name.field, ast.ID)):
            record = self.expr(node.name.name, env, depth + 1)
            if not isinstance(record, Record):
                raise Unsupported('nonlocal or aliased array')
            target = dict(record.fields).get(node.name.field.name)
            if not isinstance(target, Array) or target.row or target.heap:
                raise Unsupported('nonlocal or aliased array')
            index = self.expr(node.subscript, env, depth + 1)
            if not 0 <= index.low <= index.high < len(target.cells):
                raise Overflow('array index not proven in bounds')
            return target.cells, index.low, index.high
        holder = node.name
        if (isinstance(holder, ast.UnaryOp) and holder.op == '*' and isinstance(holder.expr, ast.ID)
                and isinstance(env.get(holder.expr.name), PointerCell)):
            holder = ast.ID(env[holder.expr.name].base)
        if (isinstance(holder, ast.UnaryOp) and holder.op == '*' and isinstance(holder.expr, ast.ID)
                and isinstance(env.get(holder.expr.name), CursorCell)):
            # `**p` where p is a CursorCell: the cell's mirrored local
            # already holds a Slice (the caller's cursor value), so the
            # ordinary Slice-resolution below applies unchanged once the
            # holder points at that mirror instead of at the cell itself.
            holder = ast.ID(env[holder.expr.name].base)
        if isinstance(holder, ast.ID) and isinstance(env.get(holder.name), CursorCell):
            # `*p` itself (single dereference, rewritten to `p[0]` by the
            # generic expr() UnaryOp handler): same mirror redirection.
            holder = ast.ID(env[holder.name].base)
        if not isinstance(holder, ast.ID):
            raise Unsupported('nonlocal or aliased array')
        target = env.get(holder.name)
        shift_low = shift_high = 0
        if isinstance(target, Slice):
            # Resolve through the alias to whatever its base is bound to now.
            shift_low = shift_high = target.offset
            target = env.get(target.base)
        elif isinstance(target, SliceRange):
            # A joined cursor spanning several proven offsets (e.g. across a
            # loop whose trip count is input-dependent) -- every offset in
            # the span must independently prove the access in bounds, so the
            # whole span is checked, not just one representative point.
            shift_low, shift_high = target.offset_low, target.offset_high
            target = env.get(target.base)
        if not isinstance(target, Array):
            raise Unsupported('nonlocal or aliased array')
        if target.row:
            # A single subscript names a row, which is a pointer to its first
            # element; that is the borrowed-pointer shape, not a cell access.
            raise Unsupported('row of a matrix used as a value')
        index = self.expr(node.subscript, env, depth + 1)
        cells = target.cells
        low, high = index.low + shift_low, index.high + shift_high
        if not 0 <= low <= high < len(cells):
            raise Overflow('array index not proven in bounds')
        return cells, low, high

    def sequence(self, statements, env):
        states, returned = [dict(env)], []
        for statement in statements:
            following = []
            for state in states:
                next_states, values = self.statement(statement, state)
                following.extend(next_states)
                returned.extend(values)
            if len(following) > MAX_STATES:
                following = [self.merge_states(following)]
            if len(returned) > 1:
                returned = [self.joined(returned)]
            states = following
        return states, returned

    def integer_constant_expression(self, node, env):
        """C11 6.6 integer constant expressions, restricted to a checked subset."""
        ast = self.ast
        pending = [node]
        while pending:
            part = pending.pop()
            if isinstance(part, ast.Constant):
                if part.type not in ('int', 'char') and not part.type.endswith('int'):
                    return False
                continue
            if isinstance(part, ast.ID):
                if part.name in env:
                    if part.name not in self.local_enum_constants:
                        return False
                elif part.name not in getattr(self.functions, 'constants', {}):
                    return False
                continue
            if isinstance(part, ast.UnaryOp) and part.op == 'sizeof':
                if not isinstance(part.expr, ast.Typename):
                    return False
                continue
            if isinstance(part, ast.UnaryOp):
                if part.op not in ('-', '+', '~', '!'):
                    return False
                pending.append(part.expr)
            elif isinstance(part, ast.BinaryOp):
                pending.extend((part.left, part.right))
            elif isinstance(part, ast.TernaryOp):
                pending.extend((part.cond, part.iftrue, part.iffalse))
            elif isinstance(part, ast.Cast):
                if self.type_names(part.to_type.type) not in NUMERIC_KINDS:
                    return False
                pending.append(part.expr)
            else:
                return False
        return True

    def declare_array(self, node, env):
        ast = self.ast
        if isinstance(node.type.type, ast.ArrayDecl):
            return self.declare_matrix(node, env)
        # A block-scope `static const` array is a constant table. Its storage
        # outlives the call, but const means the value cannot change between
        # calls, so modelling it fresh each time is exact. A static that is NOT
        # const would carry mutations across calls and is still refused.
        constant_table = (node.storage == ['static']
                          and ('const' in (node.quals or [])
                               or 'const' in (node.type.type.quals or [])))
        is_char_element = (isinstance(node.type.type, ast.TypeDecl)
                           and isinstance(node.type.type.type, ast.IdentifierType)
                           and node.type.type.type.names == ['char'])
        is_string_init = (isinstance(node.init, ast.Constant) and node.init.type == 'string')
        string_values = None
        dim = node.type.dim
        if dim is None and is_char_element and is_string_init:
            # C11 6.7.9p22: an array of char with no declared size, initialized
            # from a string literal, takes an implicit size of strlen+1 -- one
            # slot reserved for the terminating NUL. A literal this restricted
            # decoder cannot decode (a wide prefix, octal/hex escape, or an
            # unrecognized escape) leaves dim None, so the row below declines.
            string_values = string_literal_values(node.init.value)
            if string_values is not None:
                dim = ast.Constant('int', str(len(string_values) + 1))
        if (node.funcspec or node.type.dim_quals
                or dim is None
                or (node.quals and not constant_table)
                or (node.storage and not constant_table)
                or not isinstance(node.type.type, ast.TypeDecl)
                or (node.type.type.quals and not constant_table)
                or not isinstance(node.type.type.type, (ast.IdentifierType,ast.Struct,ast.Enum))):
            raise Unsupported('unsupported array declaration')
        kind = 'char' if is_char_element else self.type_names(node.type.type)
        if kind not in (*NUMERIC_KINDS,*CHAR_KINDS) and not kind.startswith('record:'):
            # unsigned char/signed char arrays reuse every check below
            # unchanged: bounded() already enforces each kind's own portable
            # range (CHAR_LIMITS), so no separate range check is needed for
            # them the way the 'char' cell_kind=='int' path has one.
            raise Unsupported('unsupported array element')
        if constant_table:
            self.readonly_arrays.add(node.name)
        extent = self.expr(dim, env)
        if extent.low != extent.high or not 1 <= extent.low <= MAX_ARRAY:
            raise Unsupported('array capacity or nonconstant extent')
        if node.init is not None and not self.integer_constant_expression(dim, env):
            # A variable length array cannot be initialized (C11 6.7.9p3).
            raise Unsupported('initialized variable length array')
        cells = [None] * extent.low
        if kind.startswith('record:'):
            if node.init is not None:
                raise Unsupported('record array initializer not modeled')
            cells = [self.new_record(kind)] * extent.low
        if node.init is not None:
            if is_string_init:
                if string_values is None:
                    string_values = string_literal_values(node.init.value)
                # Room for the implicit NUL is always required here (an
                # explicit dim exactly equal to the string length, C11's
                # no-NUL exception, is not modeled -- decline rather than
                # produce a non-NUL-terminated "string").
                if not is_char_element or string_values is None or len(string_values) >= len(cells):
                    raise Unsupported('unsupported initializer')
                cells = [bounded('int', 0, 0)] * len(cells)
                for index, code_point in enumerate(string_values):
                    cells[index] = bounded('int', code_point, code_point)
            elif not isinstance(node.init, ast.InitList) or len(node.init.exprs) > len(cells):
                raise Unsupported('unsupported initializer')
            else:
                cell_kind='int' if kind in CHAR_KINDS else kind
                cells = [bounded(cell_kind, 0, 0)] * len(cells)
                for index, item in enumerate(node.init.exprs):
                    value = self.expr(item, env)
                    if kind in CHAR_KINDS and not CHAR_LIMITS[kind][0] <= value.low <= value.high <= CHAR_LIMITS[kind][1]:
                        raise Unsupported('char conversion outside portable range')
                    cells[index] = self.value(cell_kind, value.low, value.high)
        env[node.name] = Array(tuple(cells), kind)

    def format_declaration(self, node, env):
        if self.scalar_type(node) != 'int':
            raise Unsupported('unsupported format call')
        return self.format_result(node.name, node.init, env)

    def format_result(self, name, call, env):
        """Bounded C11 snprintf %d summary on a local char array, bound to `name`.

        Separate states preserve length/initialization correlation. Failure
        retains unknown bytes, never a fabricated successfully written string.
        Library identity and the ASCII execution set require native qualification.
        """
        ast = self.ast
        if (self.exact or 'snprintf' in self.functions or 'snprintf' in env
                or call.args is None or len(call.args.exprs) != 4):
            raise Unsupported('unsupported format call')
        target, capacity, fmt, operand = call.args.exprs
        if (not isinstance(target, ast.ID) or not isinstance(env.get(target.name), Array)
                or env[target.name].kind != 'char' or not isinstance(fmt, ast.Constant)
                or fmt.type != 'string'):
            raise Unsupported('unsupported format contract')
        prefix, suffix = format_literals(fmt.value)
        array = env[target.name]
        size = self.expr(capacity, env)
        value = self.expr(operand, env)
        if (size.low != size.high or not 0 <= size.low <= len(array.cells)
                or value.kind != 'int'):
            raise Unsupported('unproven format capacity or argument type')
        states = []
        # Partition by sign and decimal digit count, not by sampled values.
        for negative in (False, True):
            for digits in range(1, 11):
                minimum = 0 if digits == 1 else 10 ** (digits - 1)
                maximum = 10 ** digits - 1
                low, high = (-maximum, -max(1, minimum)) if negative else (minimum, maximum)
                low, high = max(low, value.low), min(high, value.high)
                if low > high:
                    continue
                self.tick()
                text = ([bounded('int', ord(c), ord(c)) for c in prefix]
                        + ([bounded('int', 45, 45)] if negative else [])
                        + [bounded('int', 48, 57)] * digits
                        + [bounded('int', ord(c), ord(c)) for c in suffix])
                count = len(text)
                state = dict(env)
                cells = list(array.cells)
                written = min(count, max(0, size.low - 1))
                for index in range(written):
                    cells[index] = text[index]
                if size.low:
                    cells[written] = bounded('int', 0, 0)
                state[target.name] = Array(tuple(cells), 'char')
                state[name] = bounded('int', count, count)
                states.append(state)
        failed = dict(env)
        failed[target.name] = Array(tuple(None if i < size.low else cell
                                         for i, cell in enumerate(array.cells)), 'char')
        failed[name] = bounded('int', LIMITS['int'][0], -1)
        states.append(failed)
        if len(states) > MAX_STATES:
            raise Unsupported('format path capacity')
        return states, []

    def assign(self, lvalue, value, env):
        ast = self.ast
        if isinstance(lvalue,ast.StructRef) and lvalue.type == '->' and isinstance(lvalue.field,ast.ID):
            # Same definition on the store side: `E1->E2 = v` is
            # `(*E1).E2 = v`, so the const and bounds checks on the
            # dereference below apply to it unchanged.
            lvalue = ast.StructRef(ast.UnaryOp('*', lvalue.name), '.', lvalue.field)
        if isinstance(lvalue,ast.StructRef) and lvalue.type == '.' and isinstance(lvalue.field,ast.ID):
            if isinstance(lvalue.name, ast.ID) and lvalue.name.name in self.readonly_arrays:
                raise Unsupported('write through const record')
            record = self.expr(lvalue.name,env)
            if not isinstance(record,Record) or lvalue.field.name not in dict(record.fields):
                raise Unsupported('unknown record member assignment')
            old = dict(record.fields)[lvalue.field.name]
            member = self.value(old.kind,value.low,value.high)
            updated = Record(record.kind,tuple((name,member if name==lvalue.field.name else val)
                                               for name,val in record.fields))
            return self.assign(lvalue.name,updated,env)
        if isinstance(lvalue,ast.ID) and isinstance(env.get(lvalue.name),Record):
            if not isinstance(value,Record) or value.kind != env[lvalue.name].kind:
                raise Unsupported('incompatible record assignment')
            env[lvalue.name] = value
            return
        if isinstance(lvalue, ast.UnaryOp) and lvalue.op == '*':
            return self.assign(ast.ArrayRef(lvalue.expr, ast.Constant('int','0')), value, env)
        if isinstance(lvalue, ast.ID) and lvalue.name in self.local_enum_constants:
            raise Unsupported('write to enumeration constant')
        if isinstance(lvalue, ast.ID) and isinstance(env.get(lvalue.name), (Bounds, Uninit)):
            kind = env[lvalue.name].kind
            env[lvalue.name] = self.value(kind, value.low, value.high)
        elif isinstance(lvalue, ast.ArrayRef):
            # A matrix write names its block through two subscripts, so the
            # target is found by walking down to the base rather than assuming
            # the immediate operand is the name.
            holder = lvalue.name
            while isinstance(holder, ast.ArrayRef):
                holder = holder.name
            if isinstance(holder, ast.StructRef) and holder.type == '.' and isinstance(holder.field, ast.ID):
                # A fixed-size array record member (`s.arr[i] = value;`):
                # array_access already bounds-checks the index against this
                # same field; reuse it rather than re-deriving the check, then
                # rebuild the record with the field's Array replaced -- the
                # already-existing ID/Record branch above (line ~1344) stores
                # the rebuilt record back through the same recursive assign()
                # call every other record-field write already uses.
                cells, low, high = self.array_access(lvalue, env)
                record = self.expr(holder.name, env)
                array_value = dict(record.fields)[holder.field.name]
                kind = array_value.kind
                if kind in CHAR_KINDS and not CHAR_LIMITS[kind][0] <= value.low <= value.high <= CHAR_LIMITS[kind][1]:
                    raise Unsupported('char conversion outside portable range')
                narrowed = self.value('int' if kind in CHAR_KINDS else kind, value.low, value.high)
                cells = list(cells)
                for index in range(low, high + 1):
                    if low == high: cells[index] = narrowed
                    elif cells[index] is not None: cells[index] = self.joined([cells[index], narrowed])
                updated_array = Array(tuple(cells), kind, False, array_value.row)
                updated_record = Record(record.kind, tuple(
                    (name, updated_array if name == holder.field.name else val)
                    for name, val in record.fields))
                return self.assign(holder.name, updated_record, env)
            if (isinstance(holder, ast.UnaryOp) and holder.op == '*' and isinstance(holder.expr, ast.ID)
                    and isinstance(env.get(holder.expr.name), PointerCell)):
                # Element constness is carried by the mirrored block itself.
                holder = ast.ID(env[holder.expr.name].base)
            if not isinstance(holder, ast.ID):
                raise Unsupported('nonlocal or aliased array')
            if holder.name in self.readonly_arrays:
                raise Unsupported('write through const array parameter')
            if isinstance(lvalue.name, ast.ID) and isinstance(env.get(lvalue.name.name), Slice):
                alias = env[lvalue.name.name]
                if alias.readonly:
                    raise Unsupported('write through const pointer alias')
                shifted = ast.ArrayRef(ast.ID(alias.base),
                                       ast.BinaryOp('+', lvalue.subscript,
                                                    ast.Constant('int', str(alias.offset))))
                return self.assign(shifted, value, env)
            cells, low, high = self.array_access(lvalue, env)
            kind = env[holder.name].kind
            if kind.startswith('record:'):
                if not isinstance(value,Record) or value.kind != kind:
                    raise Unsupported('incompatible record array assignment')
            if kind in CHAR_KINDS and not CHAR_LIMITS[kind][0] <= value.low <= value.high <= CHAR_LIMITS[kind][1]:
                raise Unsupported('char conversion outside portable range')
            if not kind.startswith('record:'):
                value = self.value('int' if kind in CHAR_KINDS else kind, value.low, value.high)
            cells = list(cells)
            for index in range(low, high + 1):
                # Non-singleton writes cannot establish initialization and
                # cannot overwrite all possible old cells with one value.
                if low == high: cells[index] = value
                elif cells[index] is not None: cells[index] = self.joined([cells[index], value])
            previous = env[holder.name]
            env[holder.name] = Array(tuple(cells), kind, previous.heap, previous.row)
        else:
            raise Unsupported('nonlocal or indirect assignment')

    def effect_call_in(self, expression):
        """The single effect helper call inside a condition, or None."""
        ast = self.ast
        found = []
        pending = [expression]
        while pending:
            part = pending.pop()
            if isinstance(part, ast.FuncCall) and self.effect_function(part) is not None:
                found.append(part)
            pending.extend(child for _, child in part.children())
        if len(found) > 1:
            raise Unsupported('several effect calls in one condition')
        return found[0] if found else None

    def if_with_effect(self, node, call, env):
        """`if (... helper(&x) ...)` runs the helper first through the effect
        interpreter, binding its result to a temporary, and then tests the
        condition with the call replaced by that temporary. The temporary is
        dropped from every resulting state."""
        ast = self.ast
        self.effect_temp += 1
        name = f'__effect{self.effect_temp}'
        result_kind = self.type_names(self.effect_function(call).decl.type.type)
        if result_kind not in NUMERIC_KINDS:
            raise Unsupported('effect call in a condition returns no scalar')
        declaration = ast.Decl(name, [], [], [], [],
                               ast.TypeDecl(name, [], None, ast.IdentifierType([result_kind])),
                               call, None)
        cond = node.cond
        other = None
        if cond is call:
            rewritten = ast.ID(name)
        elif isinstance(cond, ast.UnaryOp) and cond.expr is call and cond.op in ('!', '-', '+', '~'):
            rewritten = ast.UnaryOp(cond.op, ast.ID(name))
        elif isinstance(cond, ast.BinaryOp) and cond.left is call:
            rewritten = ast.BinaryOp(cond.op, ast.ID(name), cond.right)
            other = cond.right
        elif isinstance(cond, ast.BinaryOp) and cond.right is call and cond.op not in ('&&', '||'):
            # A short-circuit right operand runs only sometimes, so it is not
            # hoisted; the helper's effects would otherwise happen unconditionally.
            rewritten = ast.BinaryOp(cond.op, cond.left, ast.ID(name))
            other = cond.left
        else:
            raise Unsupported('effect call nested too deeply in a condition')
        if other is not None:
            # The other operand is unsequenced with the call, so it may not
            # touch anything the call can modify.
            touched = {argument.expr.name if isinstance(argument, ast.UnaryOp) and argument.op == '&'
                       and isinstance(argument.expr, ast.ID) else argument.name
                       for argument in (call.args.exprs if call.args else [])
                       if isinstance(argument, (ast.ID, ast.UnaryOp))}
            pending = [other]
            while pending:
                part = pending.pop()
                if isinstance(part, ast.ID) and part.name in touched:
                    raise Unsupported('unsequenced read beside an effect call')
                if isinstance(part, (ast.FuncCall, ast.Assignment)) or (
                        isinstance(part, ast.UnaryOp) and part.op in ('++', '--', 'p++', 'p--')):
                    raise Unsupported('several side effects in one condition')
                pending.extend(child for _, child in part.children())
        # Route the hoisted declaration through `statement` rather than calling
        # the array-effect interpreter directly. A subclass that overrides the
        # declaration dispatch -- GraphProof gates which effect shapes may reach
        # that interpreter, and isolates it in a delegate -- must see this call
        # too, or the same helper is analyzed one way as a statement and another
        # way inside a condition.
        entry_states, _ = self.statement(declaration, dict(env))
        states, values = [], []
        for entry in entry_states:
            following, returned = self.statement(ast.If(rewritten, node.iftrue, node.iffalse), entry)
            for state in following:
                state.pop(name, None)
            states.extend(following); values.extend(returned)
        return states, values

    def effect_function(self, call):
        ast = self.ast
        if not isinstance(call, ast.FuncCall) or not isinstance(call.name, ast.ID):
            return None
        function = self.functions.get(call.name.name)
        if function is not None and any(isinstance(p.type, ast.PtrDecl)
                                        for p in function.decl.type.args.params):
            return function
        return None

    def effect_result_statement(self, call, function, follow, env):
        """Run `call` (a call of `function`, one of this unit's own) in the
        declaration form `T tmp = call;` under a fresh local name, T being
        the callee's declared return type, then run the statement
        `follow(tmp)` (a return or a store of `tmp`) from every resulting
        state, dropping the temporary afterwards.

        The declaration is dispatched through statement(), so whichever
        engine owns this call (the disjoint-array effect interpreter here,
        or a graph engine's own call machinery when it overrides the
        declaration form) is the one that runs it.
        """
        import copy
        ast = self.ast
        name = '_effect_result'
        while name in env:
            name += '_'
        declared = copy.deepcopy(function.decl.type.type)
        inner = declared
        while not isinstance(inner, ast.TypeDecl):
            inner = inner.type
        inner.declname = name
        declaration = ast.Decl(name, [], None, [], [], declared, call, None)
        states, values = self.statement(declaration, env)
        next_states = []
        for state in states:
            effects_before = len(self.return_effects) if self.return_effects is not None else 0
            following, returned = self.statement(follow(name), state)
            values.extend(returned)
            for following_state in following:
                following_state.pop(name, None)
                next_states.append(following_state)
            if self.return_effects is not None:
                for _value, exit_env in self.return_effects[effects_before:]:
                    exit_env.pop(name, None)
        return next_states, values

    def array_effect_declaration(self, node, env, discard=False):
        """Execute a direct helper on disjoint caller arrays, retaining exits.

        No pointer identity, offset, escape, recursive effect summary, or aliases
        are assumed safe. Unsupported forms decline before producing a proof.
        """
        ast = self.ast
        function = self.effect_function(node.init)
        name = function.decl.name
        if name in env or name in self.stack or len(self.stack) >= MAX_CALL_DEPTH:
            raise Unsupported('aliased, shadowed or recursive effect call')
        arguments = node.init.args.exprs if node.init.args is not None else []
        parameters = function.decl.type.args.params
        if len(parameters) != len(arguments):
            raise Unsupported('effect arity mismatch')
        local, bindings, readonly = {}, {}, set()
        # A helper may borrow one buffer through several pointers, as `begin` and
        # `end` do. The disjoint-array path below cannot express that, since it
        # binds one array per parameter name. Resolve every pointer argument
        # first; when they carry offsets or share a base, bind each borrowed
        # buffer ONCE under its own local name and give each parameter a slice
        # into it. Reads and writes through any of those parameters then meet in
        # the same storage, which is what makes the shared borrow sound.
        resolved, pointer_params = {}, []
        for parameter, argument in zip(parameters, arguments):
            if not isinstance(parameter.type, ast.PtrDecl):
                continue
            pointer_params.append(parameter.name)
            try:
                resolved[parameter.name] = (self.pointer_value(argument, env), parameter, argument)
            except Unsupported:
                resolved[parameter.name] = (None, parameter, argument)
        aliases = {n: a for n, (a, _p, _x) in resolved.items() if a is not None}
        bases = [a.base for a in aliases.values()]
        # A pointer argument that is not simply the name of an array in this
        # frame is a slice into one: a shifted alias, or a name already bound
        # to one. Those must go through the shared-borrow path, which binds
        # each borrowed buffer once and gives every parameter a slice into
        # it, whatever the offset -- including zero, which is what a loop's
        # first iteration produces for `base + i * stride`.
        indirect = any(not (isinstance(argument, ast.ID) and isinstance(env.get(argument.name), Array))
                       for _alias, _parameter, argument in resolved.values()
                       if _alias is not None)
        shared_borrow = (pointer_params and len(aliases) == len(pointer_params)
                         and (len(set(bases)) != len(bases)
                              or any(a.offset for a in aliases.values())
                              or indirect))
        if shared_borrow:
            locals_for_base = {}
            for base in dict.fromkeys(bases):
                storage = env.get(base)
                if not isinstance(storage, Array):
                    raise Unsupported('unsupported or aliased array parameter')
                local_name = '__borrowed_' + base
                if local_name in local:
                    raise Unsupported('unsupported or aliased array parameter')
                locals_for_base[base] = local_name
                local[local_name] = Array(storage.cells, storage.kind)
            for parameter, argument in zip(parameters, arguments):
                if parameter.name in aliases:
                    alias = aliases[parameter.name]
                    if self.type_names(parameter.type.type) != alias.kind:
                        raise Unsupported('borrowed pointer changes the element type')
                    writes = not (parameter.type.type.quals or parameter.type.quals)
                    if writes and alias.base in self.readonly_arrays:
                        raise Unsupported('discarded const effect parameter')
                    local[parameter.name] = Slice(locals_for_base[alias.base], alias.offset,
                                                  not writes or alias.readonly, alias.kind)
                    if not writes:
                        readonly.add(parameter.name)
                else:
                    if parameter.name in local or parameter.storage or parameter.funcspec:
                        raise Unsupported('duplicate or decorated effect parameter')
                    value = self.expr(argument, env)
                    local[parameter.name] = self.value(self.scalar_type(parameter),
                                                       value.low, value.high)
            for base, local_name in locals_for_base.items():
                bindings[local_name] = base
        rebindable = set()
        cursor_bases = {}
        for parameter, argument in zip(parameters, arguments):
            if shared_borrow:
                break
            if (isinstance(parameter.type, ast.PtrDecl) and isinstance(parameter.type.type, ast.PtrDecl)
                    and isinstance(argument, ast.UnaryOp) and argument.op == '&'
                    and isinstance(argument.expr, ast.ID)):
                held = env.get(argument.expr.name)
                cell_kind = self.type_names(parameter.type.type.type)
                if isinstance(held, (Slice, SliceRange)) and held.kind == cell_kind:
                    # A borrowed CURSOR (e.g. `const char *cur = buf;` passed
                    # as `&cur` to a scan/parse helper taking `const char
                    # **p`), not an array block to mirror -- the callee reads
                    # and advances the pointer VALUE itself, so a CursorCell
                    # holds that value directly rather than an Array copy.
                    # Scoped to a const pointee (the callee can move the
                    # cursor but never write through it) so only the backing
                    # array's CONTENT needs mirroring in, read-only, never
                    # written back -- the cursor's own final position is the
                    # only thing this arc hands back to the caller.
                    if not parameter.type.type.type.quals:
                        raise Unsupported('unsupported or aliased array parameter')
                    backing = env.get(held.base)
                    if not isinstance(backing, Array) or backing.row:
                        raise Unsupported('unsupported or aliased array parameter')
                    local_name = '__cursor_' + argument.expr.name
                    backing_name = '__cursor_storage_' + argument.expr.name
                    if (local_name in local or backing_name in local or parameter.name in local
                            or argument.expr.name in bindings.values()):
                        raise Unsupported('unsupported or aliased array parameter')
                    local[backing_name] = Array(backing.cells, backing.kind, False)
                    readonly.add(backing_name)
                    if isinstance(held, Slice):
                        local[local_name] = Slice(backing_name, held.offset, True, held.kind)
                    else:
                        local[local_name] = SliceRange(backing_name, held.offset_low, held.offset_high,
                                                        True, held.kind)
                    local[parameter.name] = CursorCell(local_name, cell_kind, bool(parameter.type.type.quals))
                    bindings[local_name] = argument.expr.name
                    rebindable.add(local_name)
                    cursor_bases[local_name] = (held.base, held.readonly)
                    continue
                if isinstance(held, Array) and held.heap:
                    if held.kind != cell_kind:
                        raise Unsupported('pointer cell changes the element type')
                    mirrored = Array(held.cells, held.kind)
                elif isinstance(held, PointerState) and held.status == 'null' and held.kind == cell_kind:
                    mirrored = held
                else:
                    raise Unsupported('unsupported or aliased array parameter')
                local_name = '__cell_' + argument.expr.name
                if local_name in local or parameter.name in local or argument.expr.name in bindings.values():
                    raise Unsupported('unsupported or aliased array parameter')
                local[local_name] = mirrored
                if argument.expr.name in self.readonly_arrays and not parameter.type.type.type.quals:
                    raise Unsupported('discarded const effect parameter')
                if parameter.type.type.type.quals:
                    readonly.add(local_name)
                local[parameter.name] = PointerCell(local_name, cell_kind, bool(parameter.type.type.quals))
                bindings[local_name] = argument.expr.name
                rebindable.add(local_name)
                continue
            if parameter.name in local or parameter.storage or parameter.funcspec:
                raise Unsupported('duplicate or decorated effect parameter')
            if isinstance(parameter.type, ast.PtrDecl):
                kind = self.type_names(parameter.type.type)
                scalar = (isinstance(argument, ast.UnaryOp) and argument.op == '&'
                          and isinstance(argument.expr, ast.ID)
                          and isinstance(env.get(argument.expr.name), (Bounds, Uninit)))
                actual = argument.expr if scalar else argument
                storage = env.get(actual.name) if isinstance(actual, ast.ID) else None
                # A scalar out-parameter borrows one cell of its declared kind;
                # the kind is what keeps a size_t counter from being widened or
                # narrowed through an int-typed pointer.
                if scalar and storage.kind in NUMERIC_KINDS:
                    storage = Array((None if isinstance(storage, Uninit) else storage,), storage.kind)
                # A borrowed array of records (e.g. struct Cell *cells) is
                # sound by the same rule as a scalar-element array: the
                # element kind must be a known, exact type, matching what
                # the caller's own storage already is. Only extends the
                # numeric-only gate to a bound record kind; every other
                # condition here (const, ID-ness, Array-ness, kind match,
                # no duplicate binding) is unchanged.
                record_kind = (kind.startswith('record:') and kind in self.record_definitions)
                if (parameter.type.quals
                        or (kind not in NUMERIC_KINDS and kind not in CHAR_KINDS and not record_kind)
                        or not isinstance(argument, ast.ID)
                        and not scalar or not isinstance(storage, Array)
                        or storage.kind != kind or actual.name in bindings.values()):
                    raise Unsupported('unsupported or aliased array parameter')
                bindings[parameter.name] = actual.name
                # Array parameters borrow storage; freeing through a borrowed
                # pointer is outside this restricted effect contract.
                local[parameter.name] = Array(storage.cells, storage.kind)
                if actual.name in self.readonly_arrays and not parameter.type.type.quals:
                    raise Unsupported('discarded const effect parameter')
                if parameter.type.type.quals:
                    readonly.add(parameter.name)
            else:
                value = self.expr(argument, env)
                local[parameter.name] = self.value(self.scalar_type(parameter), value.low, value.high)
        self.summary_attempts += 1
        if self.summary_attempts > MAX_SUMMARIES:
            raise Unsupported('summary capacity')
        result_kind = self.type_names(function.decl.type.type)
        if result_kind=='void' and not discard:
            raise Unsupported('void helper used as value')
        target_kind = self.scalar_type(node)
        saved = self.frames, self.return_effects, self.readonly_arrays, self.cell_mirrors
        self.frames, self.return_effects, self.readonly_arrays = [], [], readonly
        self.cell_mirrors = rebindable
        self.stack.append(name)
        try:
            states, returned = self.sequence(function.body.block_items or [], local)
            effects = self.return_effects
        finally:
            self.stack.pop()
            self.frames, self.return_effects, self.readonly_arrays, self.cell_mirrors = saved
        if result_kind=='void':
            if any(isinstance(v,Array) and v.heap for st in states for v in st.values()):
                raise Unsupported('allocated effect storage left live')
            effects.extend((self.value('int',0,0),st) for st in states)
            states=[]
            returned=[self.value('int',0,0)] if effects else []
        if states or not returned or not effects or len(effects) > MAX_STATES:
            raise Unsupported('incomplete or excessive effect return paths')
        output = []
        for value, exit_state in effects:
            converted = self.value('int' if result_kind=='void' else result_kind, value.low, value.high)
            state = dict(env)
            state[node.name] = self.value(target_kind, converted.low, converted.high)
            for parameter, caller in bindings.items():
                if parameter not in exit_state:
                    raise Unsupported('escaped effect storage')
                array = exit_state[parameter]
                original = env[caller]
                if parameter in rebindable:
                    # A pointer cell may hand back a different block, a null, or
                    # the freed marker of the block it was given.
                    if isinstance(array, Array):
                        state[caller] = Array(array.cells, array.kind, True)
                    elif isinstance(array, PointerState):
                        state[caller] = array
                    elif isinstance(array, Slice) and parameter in cursor_bases:
                        # The exit Slice's base still names this call's own
                        # local mirror of the backing array; the caller's
                        # variable must go back to naming ITS array, at the
                        # cursor's new (possibly advanced) offset.
                        origin, origin_readonly = cursor_bases[parameter]
                        state[caller] = Slice(origin, array.offset, origin_readonly, array.kind)
                    elif isinstance(array, SliceRange) and parameter in cursor_bases:
                        origin, origin_readonly = cursor_bases[parameter]
                        state[caller] = SliceRange(origin, array.offset_low, array.offset_high,
                                                   origin_readonly, array.kind)
                    else:
                        raise Unsupported('escaped effect storage')
                    continue
                length = len(original.cells) if isinstance(original, Array) else 1
                if not isinstance(array, Array) or len(array.cells) != length:
                    raise Unsupported('escaped effect storage')
                if caller in self.readonly_arrays and array != env[caller]:
                    raise Unsupported('write through transitive const parameter')
                state[caller] = (Array(array.cells,array.kind,original.heap,original.row) if isinstance(original, Array)
                                 else array.cells[0] if array.cells[0] is not None else Uninit(array.kind))
            output.append(state)
        self.effect_reached.add(name)
        return output, []

    def statement(self, node, env):
        self.tick()
        ast = self.ast
        effect = node
        if (isinstance(node, ast.FuncCall) and isinstance(node.name, ast.ID)
                and node.name.name == 'free'):
            if ('free' in env or 'free' in self.functions or node.args is None
                    or len(node.args.exprs) != 1 or not isinstance(node.args.exprs[0], ast.ID)):
                raise Unsupported('unsupported deallocation')
            name = node.args.exprs[0].name
            value = env.get(name)
            if isinstance(value, PointerState) and value.status == 'null':
                return [env], []
            if not isinstance(value, Array) or not value.heap:
                raise Unsupported('invalid free or unsupported borrowed deallocation')
            env[name] = PointerState(value.kind,'freed')
            return [env], []
        if (isinstance(node, ast.Cast) and isinstance(node.to_type.type, ast.TypeDecl)
                and isinstance(node.to_type.type.type, ast.IdentifierType)
                and node.to_type.type.type.names == ['void']):
            effect = node.expr
        function = self.effect_function(effect)
        if function is not None:
            name = '_effect_result'
            while name in env:
                name += '_'
            kind = self.type_names(function.decl.type.type)
            if kind=='void':kind='int'
            declaration = ast.Decl(name, [], None, [], [],
                                   ast.TypeDecl(name, [], None, ast.IdentifierType([kind])),
                                   effect, None)
            states, values = self.array_effect_declaration(declaration, env, discard=True)
            for state in states:
                state.pop(name)
            return states, values
        if effect is not node:
            # Discarding a value does not discard evaluation or its faults.
            if (isinstance(effect,ast.FuncCall) and isinstance(effect.name,ast.ID)
                    and effect.name.name=='free'):
                return self.statement(effect,env)
            self.expr(effect,env)
            return [env],[]
        if (isinstance(node, ast.FuncCall) and isinstance(node.name, ast.ID)
                and node.name.name == '__attribute__' and node.name.name not in self.functions
                and node.name.name not in env and node.args is not None
                and len(node.args.exprs) == 1 and isinstance(node.args.exprs[0], ast.ID)
                and node.args.exprs[0].name == 'fallthrough' and self.frames
                and not self.frames[-1].loop):
            return [env], []
        if isinstance(node, ast.Compound):
            prior = set(env)
            states, values = self.sequence(node.block_items or [], env)
            if any(isinstance(value,Array) and value.heap for state in states
                   for name,value in state.items() if name not in prior):
                raise Unsupported('allocated storage escapes block without cleanup')
            return [{name: value for name, value in state.items() if name in prior} for state in states], values
        if isinstance(node, ast.Decl):
            if node.name is None and isinstance(node.type,ast.Struct) and node.type.name and node.type.decls:
                if node.quals or node.storage or node.funcspec or not self.stack:
                    raise Unsupported('decorated local record')
                key = f'record:{self.stack[-1]}:{node.type.name}'
                if key in self.record_definitions and self.record_definitions[key] is not node.type:
                    raise Unsupported('shadowed record tag')
                self.record_definitions[key] = node.type
                return [env],[]
            if node.name is None and isinstance(node.type, ast.Enum) and node.type.values:
                # A block-scope enum definition contributes constants, not
                # storage. They bind in this block's environment rather than the
                # function table, so an inner definition cannot leak outward or
                # collide with another function's tag.
                if node.quals or node.storage or node.funcspec:
                    raise Unsupported('decorated local enum')
                next_value = 0
                for item in node.type.values.enumerators:
                    if (item.name in env or item.name in self.functions
                            or item.name in getattr(self.functions, 'constants', {})):
                        raise Unsupported('shadowed local enum constant')
                    if item.value is None:
                        value = bounded('int', next_value, next_value)
                    else:
                        if not self.integer_constant_expression(item.value, env):
                            raise Unsupported('nonconstant local enum initializer')
                        value = self.expr(item.value, env)
                        if value.low != value.high:
                            raise Unsupported('nonconstant local enum initializer')
                        value = bounded('int', value.low, value.high)
                    env[item.name] = value
                    self.local_enum_constants.add(item.name)
                    next_value = value.low + 1
                return [env],[]
            if node.name in env:
                raise Unsupported('shadowed declaration')
            if isinstance(node.type, ast.PtrDecl) and node.init is not None:
                alias = self.pointer_alias(node, env)
                if alias is not None:
                    env[node.name] = alias
                    return [env],[]
            if (isinstance(node.type,ast.PtrDecl) and isinstance(node.init,ast.FuncCall)
                    and isinstance(node.init.name,ast.ID) and node.init.name.name in ALLOCATORS):
                return self.heap_declaration(node,env)
            if (isinstance(node.type, ast.PtrDecl) and not node.quals and not node.funcspec
                    and not node.type.quals and (node.init is None or self.null_pointer(node.init))):
                # `T *p = NULL;` or `T *p;`: storage deferred to a later
                # assignment. The name owns nothing yet, so it is bound as a
                # pointer that holds no block, and every later use meets the
                # obligations a declaration-form allocation already carries.
                #
                # A `static` (or `static _Thread_local`) pointer is admitted
                # here with a weaker binding than an automatic one. An
                # automatic `T *p = NULL` is null on entry to every call. A
                # static one is null only on the FIRST call: it retains
                # whatever the previous call left, and this model proves one
                # call, so its incoming value is unknown rather than null.
                # Binding it 'declared' keeps a read or a comparison before
                # assignment declining, while an assignment before any read
                # -- which is what makes these rows provable -- is unaffected.
                if node.storage and set(node.storage) - {'static', '_Thread_local'}:
                    raise Unsupported('unsupported pointer storage class')
                kind = self.type_names(node.type.type)
                env[node.name] = PointerState(kind, 'declared' if node.storage else 'null')
                return [env], []
            if (isinstance(node.init, ast.FuncCall) and isinstance(node.init.name, ast.ID)
                    and node.init.name.name == 'snprintf'):
                return self.format_declaration(node, env)
            if self.effect_function(node.init) is not None:
                return self.array_effect_declaration(node, env)
            if isinstance(node.type, ast.ArrayDecl):
                self.declare_array(node, env)
            else:
                kind = self.scalar_type(node)
                if kind.startswith('record:'):
                    if 'const' in (node.quals or []):
                        # A const record may be read but never written through,
                        # so the name is marked exactly as a const array is.
                        self.readonly_arrays.add(node.name)
                    value = self.new_record(kind) if node.init is None else self.expr(node.init,env)
                    if not isinstance(value,Record) or value.kind != kind:
                        raise Unsupported('incompatible record initializer')
                    env[node.name] = value
                    return [env],[]
                if node.init is None:
                    env[node.name] = Uninit(kind)
                else:
                    init=node.init
                    if (isinstance(init,ast.ArrayRef) and isinstance(init.subscript,ast.UnaryOp)
                            and init.subscript.op in ('++','--','p++','p--')
                            and isinstance(init.subscript.expr,ast.ID)):
                        # This entire initializer is one indexed read; no
                        # competing operand can observe the index update.
                        index=init.subscript.expr
                        update=ast.UnaryOp(init.subscript.op,index)
                        if not init.subscript.op.startswith('p'):self.statement(update,env)
                        value=self.expr(ast.ArrayRef(init.name,index),env)
                        if init.subscript.op.startswith('p'):self.statement(update,env)
                    else:
                        value = self.expr(init, env)
                    env[node.name] = self.value(kind, value.low, value.high)
            return [env], []
        if isinstance(node, ast.UnaryOp) and node.op in ('++', 'p++', '--', 'p--'):
            if (isinstance(node.expr, ast.UnaryOp) and node.expr.op == '*'
                    and isinstance(node.expr.expr, ast.ID)
                    and isinstance(env.get(node.expr.expr.name), CursorCell)):
                # `++(*p);` / `--(*p);`: advance the pointer VALUE p points
                # to by one element -- the same pointer-step semantics as
                # `++cur;` for a plain Slice-bound name, just redirected
                # through the CursorCell's mirrored local.
                cell = env[node.expr.expr.name]
                mirrored = env.get(cell.base)
                step = 1 if '+' in node.op else -1
                if isinstance(mirrored, Slice):
                    base = env.get(mirrored.base)
                    moved = mirrored.offset + step
                    if not isinstance(base, Array) or not 0 <= moved <= len(base.cells):
                        raise Overflow('pointer step not proven in bounds')
                    env[cell.base] = Slice(mirrored.base, moved, mirrored.readonly, mirrored.kind)
                    return [env], []
                if isinstance(mirrored, SliceRange):
                    base = env.get(mirrored.base)
                    moved_low, moved_high = mirrored.offset_low + step, mirrored.offset_high + step
                    if not isinstance(base, Array) or not 0 <= moved_low <= moved_high <= len(base.cells):
                        raise Overflow('pointer step not proven in bounds')
                    env[cell.base] = SliceRange(mirrored.base, moved_low, moved_high,
                                                mirrored.readonly, mirrored.kind)
                    return [env], []
                raise Unsupported('pointer step not proven in bounds')
            if not isinstance(node.expr, ast.ID):
                op='+=' if '+' in node.op else '-='
                return self.statement(ast.Assignment(op,node.expr,ast.Constant('int','1')),env)
            if node.expr.name in self.local_enum_constants:
                raise Unsupported('write to enumeration constant')
            alias = env.get(node.expr.name)
            if isinstance(alias, Slice):
                # Stepping a pointer moves its offset. One past the end may be
                # formed but not dereferenced, so the bound here is inclusive.
                base = env.get(alias.base)
                step = 1 if '+' in node.op else -1
                moved = alias.offset + step
                if not isinstance(base, Array) or not 0 <= moved <= len(base.cells):
                    raise Overflow('pointer step not proven in bounds')
                env[node.expr.name] = Slice(alias.base, moved, alias.readonly, alias.kind)
                return [env], []
            if isinstance(alias, SliceRange):
                # Stepping a joined cursor moves the whole span by the same
                # amount; each end must independently stay in bounds (one
                # past the end allowed, matching the exact-Slice case above).
                base = env.get(alias.base)
                step = 1 if '+' in node.op else -1
                moved_low, moved_high = alias.offset_low + step, alias.offset_high + step
                if not isinstance(base, Array) or not 0 <= moved_low <= moved_high <= len(base.cells):
                    raise Overflow('pointer step not proven in bounds')
                env[node.expr.name] = SliceRange(alias.base, moved_low, moved_high, alias.readonly, alias.kind)
                return [env], []
            value = self.read(node.expr.name, env)
            delta = 1 if '+' in node.op else -1
            env[node.expr.name] = self.value(value.kind, value.low + delta, value.high + delta, ub=True)
            return [env], []
        if (isinstance(node, ast.Assignment) and node.op == '=' and isinstance(node.lvalue, ast.ID)
                and isinstance(env.get(node.lvalue.name), (PointerState, Array))
                and (self.null_pointer(node.rvalue)
                     or (isinstance(node.rvalue, ast.FuncCall) and isinstance(node.rvalue.name, ast.ID)
                         and node.rvalue.name.name in ALLOCATORS
                         and node.rvalue.name.name not in env
                         and node.rvalue.name.name not in self.functions))):
            return self.deferred_allocation(node, env)
        if (isinstance(node, ast.Assignment) and node.op == '='
                and isinstance(node.lvalue, (ast.ID, ast.ArrayRef))
                and self.effect_function(node.rvalue) is not None
                and isinstance(self.effect_function(node.rvalue).decl.type.type, ast.TypeDecl)):
            # `x = helper(arr, ...)` / `p[i] = helper(arr, ...)`: the helper
            # is a full expression sequenced before the store (C11 6.5.16),
            # so exactly `T tmp = helper(arr, ...); x = tmp;`.
            function = self.effect_function(node.rvalue)
            if self.type_names(function.decl.type.type) == 'void':
                raise Unsupported('value assigned from void helper')
            return self.effect_result_statement(
                node.rvalue, function,
                lambda name, lvalue=node.lvalue: ast.Assignment('=', lvalue, ast.ID(name)), env)
        if isinstance(node, ast.Assignment):
            if (node.op == '=' and isinstance(node.lvalue, ast.ID)
                    and node.lvalue.name not in self.local_enum_constants
                    and isinstance(env.get(node.lvalue.name), (Bounds, Uninit))
                    and env[node.lvalue.name].kind == 'int'
                    and isinstance(node.rvalue, ast.FuncCall) and isinstance(node.rvalue.name, ast.ID)
                    and node.rvalue.name.name == 'snprintf'):
                return self.format_result(node.lvalue.name, node.rvalue, env)
            if (node.op == '=' and isinstance(node.lvalue, ast.UnaryOp) and node.lvalue.op == '*'
                    and isinstance(node.lvalue.expr, ast.ID)
                    and isinstance(env.get(node.lvalue.expr.name), PointerCell)):
                # Rebinding the caller's pointer: ownership of the right-hand
                # block moves into the cell, so the local name it came from is
                # retired and any later use of that name declines.
                cell = env[node.lvalue.expr.name]
                if cell.readonly:
                    raise Unsupported('write through const pointer cell')
                if not isinstance(node.rvalue, ast.ID):
                    raise Unsupported('pointer cell assigned from a non-name')
                incoming = env.get(node.rvalue.name)
                if isinstance(incoming, Array) and incoming.heap and incoming.kind == cell.kind:
                    env[cell.base] = Array(incoming.cells, incoming.kind)
                    env[node.rvalue.name] = PointerState(cell.kind, 'freed')
                elif isinstance(incoming, PointerState) and incoming.status == 'null':
                    env[cell.base] = incoming
                else:
                    raise Unsupported('pointer cell assigned from unsupported storage')
                return [env], []
            if (node.op == '=' and isinstance(node.lvalue, ast.UnaryOp) and node.lvalue.op == '*'
                    and isinstance(node.lvalue.expr, ast.ID)
                    and isinstance(env.get(node.lvalue.expr.name), CursorCell)):
                # Rebinding the caller's own pointer VALUE (a scan/parse
                # cursor's advanced position), not transferring ownership of a
                # different block -- the backing storage is unchanged, only
                # the mirrored Slice's offset (or null status) moves.
                cell = env[node.lvalue.expr.name]
                if cell.readonly:
                    raise Unsupported('write through const pointer cell')
                if self.null_constant(node.rvalue):
                    env[cell.base] = PointerState(cell.kind, 'null')
                    return [env], []
                moved = self.pointer_value(node.rvalue, env)
                if moved is None or moved.kind != cell.kind:
                    raise Unsupported('pointer cell assigned from unsupported storage')
                env[cell.base] = moved
                return [env], []
            if (node.op == '=' and isinstance(node.lvalue, ast.ArrayRef)
                    and isinstance(node.lvalue.subscript, ast.UnaryOp)
                    and node.lvalue.subscript.op in ('p++', 'p--')
                    and isinstance(node.lvalue.subscript.expr, ast.ID)):
                index = node.lvalue.subscript.expr
                pending = [node.rvalue]
                while pending:
                    child = pending.pop()
                    self.tick()
                    if isinstance(child, ast.ID) and child.name == index.name:
                        raise Unsupported('unsequenced index read and modification')
                    pending.extend(part for _, part in child.children())
                value = self.expr(node.rvalue, env)
                self.assign(ast.ArrayRef(node.lvalue.name, index), value, env)
                return self.statement(ast.UnaryOp(node.lvalue.subscript.op, index), env)
            if node.op != '=':
                if not isinstance(node.lvalue, (ast.ID,ast.ArrayRef,ast.StructRef,ast.UnaryOp)) or node.op not in (
                        '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '<<=', '>>='):
                    raise Unsupported('unsupported compound assignment')
                # Re-reading this address is valid only for a pure lvalue.
                # Side-effecting indices and pointer updates remain unsupported.
                pending=[node.lvalue]
                while pending:
                    child=pending.pop()
                    self.tick()
                    if (isinstance(child,(ast.Assignment,ast.FuncCall))
                            or isinstance(child,ast.UnaryOp) and child.op in ('++','--','p++','p--')):
                        raise Unsupported('side-effecting compound lvalue')
                    pending.extend(part for _,part in child.children())
                node = ast.Assignment('=', node.lvalue, ast.BinaryOp(node.op[:-1], node.lvalue, node.rvalue))
            value = self.expr(node.rvalue, env)
            self.assign(node.lvalue, value, env)
            return [env], []
        if (isinstance(node, ast.Return) and self.effect_function(node.expr) is not None
                and isinstance(self.effect_function(node.expr).decl.type.type, ast.TypeDecl)):
            # `return helper(arr, ...)`: exactly `T tmp = helper(arr, ...);
            # return tmp;` (C11 6.8.6.4 converts the operand to the return
            # type either way). Only a helper returning a scalar (a TypeDecl
            # return type) has a declaration form to run.
            function = self.effect_function(node.expr)
            if self.type_names(function.decl.type.type) == 'void':
                raise Unsupported('value returned from void helper')
            return self.effect_result_statement(node.expr, function, lambda name: ast.Return(ast.ID(name)), env)
        if isinstance(node, ast.Return):
            if any(isinstance(value,Array) and value.heap for value in env.values()):
                raise Unsupported('allocated storage returned without cleanup')
            kind = self.type_names(self.functions[self.stack[-1]].decl.type.type) if self.stack else None
            if node.expr is None:
                if kind!='void' or self.return_effects is None:
                    raise Unsupported('void return outside effect helper')
                value=self.value('int',0,0)
            else:
                if kind=='void':raise Unsupported('value returned from void helper')
                value = self.expr(node.expr, env)
            if self.stack:
                if isinstance(value, Record):
                    if value.kind != kind:
                        raise Unsupported('incompatible record return')
                else:
                    value = self.value('int' if kind=='void' else kind, value.low, value.high)
            if self.return_effects is not None:
                if len(self.return_effects) >= MAX_STATES:
                    raise Unsupported('effect return capacity')
                self.return_effects.append((value, dict(env)))
            return [], [value]
        if isinstance(node, ast.If):
            call = self.effect_call_in(node.cond)
            if call is not None:
                return self.if_with_effect(node, call, env)
            condition = self.expr(node.cond, env)
            states, values = [], []
            if condition.low != 0 or condition.high != 0:
                narrowed = self.assume(node.cond, env, True)
                if narrowed is not None:
                    next_states, returned = self.statement(node.iftrue, dict(narrowed))
                    states.extend(next_states); values.extend(returned)
            if condition.low <= 0 <= condition.high:
                narrowed = self.assume(node.cond, env, False)
                if narrowed is not None:
                    next_states, returned = ([dict(narrowed)], []) if node.iffalse is None else self.statement(node.iffalse, dict(narrowed))
                    states.extend(next_states); values.extend(returned)
            return states, values
        if isinstance(node, ast.Switch):
            return self.switch(node, env)
        if isinstance(node, ast.For):
            return self.for_loop(node, env)
        if isinstance(node, ast.While):
            return self.loop(node.cond, node.stmt, None, dict(env))
        if isinstance(node, ast.Break):
            if not self.frames:
                raise Unsupported('break outside loop or switch')
            self.frames[-1].breaks.append(env)
            return [], []
        if isinstance(node, ast.Continue):
            for frame in reversed(self.frames):
                if frame.loop:
                    frame.continues.append(env)
                    return [], []
            raise Unsupported('continue outside loop')
        if isinstance(node, ast.EmptyStatement):
            return [env], []
        if (isinstance(node, ast.FuncCall) and isinstance(node.name, ast.ID)
                and node.name.name == 'abort' and node.args is None
                and 'abort' not in env and 'abort' not in self.functions):
            # abort() is noreturn: this path never reaches a later statement
            # or its own return, so it contributes neither a continuing
            # state nor a return value -- the same shape Break/Continue use
            # to hand a path off elsewhere, here handing it off to nothing.
            return [], []
        raise Unsupported('unknown statement, loop or side effect')

    def switch(self, node, env):
        ast = self.ast
        selector = self.expr(node.cond, env)
        if not isinstance(node.stmt, ast.Compound):
            raise Unsupported('unsupported switch')
        cases, defaults, values = set(), 0, []
        branches, selected, default = [], None, None
        for case in node.stmt.block_items or []:
            if isinstance(case, ast.Case):
                value = self.expr(case.expr, env)
                if value.low != value.high or value.low in cases:
                    raise Unsupported('nonconstant or duplicate case')
                cases.add(value.low)
                if selector.low == selector.high == value.low:
                    selected = case
            elif isinstance(case, ast.Default):
                defaults += 1
                default = case
            else:
                raise Unsupported('unsupported switch statement')
            branches.append(case)
        if defaults != 1:
            raise Unsupported('incomplete switch or path capacity')
        starts = list(range(len(branches)))
        if self.exact:
            if selector.low != selector.high:
                raise Unsupported('inexact switch selector')
            starts = [branches.index(selected if selected is not None else default)]
        frame = Frame(loop=False)
        self.frames.append(frame)
        try:
            for start in starts:
                states = [dict(env)]
                for case in branches[start:]:
                    following = []
                    for state in states:
                        remaining, returned = self.sequence(case.stmts or [], state)
                        following.extend(remaining)
                        values.extend(returned)
                    states = following
                    if not states:
                        break
                    if len(states) > MAX_STATES:
                        raise Unsupported('switch path capacity')
                # Reaching the end without break is a valid switch exit.
                frame.breaks.extend(states)
        finally:
            self.frames.pop()
        if defaults != 1 or len(values) > MAX_STATES:
            raise Unsupported('incomplete switch or path capacity')
        breaks = self.project(frame.breaks, set(env))
        exits = [self.merge_states(breaks)] if breaks else []
        return exits, values

    def merge_states(self, states):
        if not states or len(states) > MAX_STATES or any(set(s) != set(states[0]) for s in states):
            raise Unsupported('incompatible path states')
        if len(states) == 1:
            return dict(states[0])
        merged = {}
        for name in states[0]:
            values = [s[name] for s in states]
            if all(isinstance(v, Bounds) for v in values):
                merged[name] = self.joined(values)
            elif all(isinstance(v,Record) for v in values):
                merged[name] = self.joined(values)
            elif all(isinstance(v, (Bounds, Uninit)) for v in values) and len({v.kind for v in values}) == 1:
                # Assigned on some paths only: still indeterminate afterwards.
                merged[name] = Uninit(values[0].kind)
            elif (all(isinstance(v, Array) for v in values)
                  and len({(v.kind, v.heap, len(v.cells), v.row) for v in values}) == 1):
                # The row width is part of the array's shape: a joined
                # two-dimensional array keeps it, so later `m[r][c]` reads
                # still resolve (and still bounds-check each subscript
                # against its own extent) after a branch or loop merge.
                merged[name] = Array(tuple(None if any(x is None for x in cells) else self.joined(cells)
                                          for cells in zip(*(v.cells for v in values))),
                                     values[0].kind, values[0].heap, values[0].row)
            elif all(isinstance(v,PointerState) and v==values[0] for v in values):
                merged[name] = values[0]
            elif all(isinstance(v, ExtentArray) and v == values[0] for v in values):
                merged[name] = values[0]
            elif (all(isinstance(v, ExtentString) for v in values)
                  and len({(v.kind, v.cap) for v in values}) == 1):
                merged[name] = ExtentString(values[0].kind, values[0].cap,
                                            min(v.low for v in values), max(v.high for v in values))
            elif all(isinstance(v,(PointerCell,CursorCell)) and v==values[0] for v in values):
                # The cell descriptor itself names a separately-tracked
                # local, so identical descriptors across paths carry no
                # per-path state of their own to reconcile.
                merged[name] = values[0]
            elif all(isinstance(v,Slice) and v==values[0] for v in values):
                # Same base/offset/kind/readonly on every path -- nothing to
                # reconcile.
                merged[name] = values[0]
            elif (all(isinstance(v,(Slice,SliceRange)) for v in values)
                  and len({(v.base,v.kind,v.readonly) for v in values}) == 1):
                # Same base/kind/readonly, but the offset differs across
                # paths (e.g. a loop whose trip count is input-dependent, so
                # its exit cursor position varies) -- sound to join into a
                # SliceRange spanning every path's offset, since every
                # consumer of a SliceRange must itself prove the whole span
                # in bounds before using it (narrower than assuming any one
                # path's exact offset, never wider than the true reachable
                # set).
                offsets = [v.offset if isinstance(v,Slice) else v.offset_low for v in values]
                offsets += [v.offset if isinstance(v,Slice) else v.offset_high for v in values]
                merged[name] = SliceRange(values[0].base, min(offsets), max(offsets),
                                          values[0].readonly, values[0].kind)
            else:
                raise Unsupported('incompatible storage join')
        return merged

    def for_loop(self, node, env):
        ast = self.ast
        state = dict(env)
        declared = None
        name = None
        if isinstance(node.init, ast.DeclList) and len(node.init.decls) == 1:
            declaration = node.init.decls[0]
            if isinstance(declaration.type, ast.ArrayDecl) or declaration.init is None:
                raise Unsupported('unsupported loop initializer')
            state = self.statement(declaration, state)[0][0]
            declared = name = declaration.name
        elif (isinstance(node.init, ast.Assignment) and node.init.op == '='
                and isinstance(node.init.lvalue, ast.ID)):
            state = self.statement(node.init, state)[0][0]
            name = node.init.lvalue.name
        elif node.init is not None:
            raise Unsupported('unsupported loop initializer')
        # A postfix decrement used as the value of the condition itself, with
        # no separate step clause, is a distinct idiom from the ++/--/+=/-=
        # step forms handled below: `for (T i = N; i-- > 0;) body` tests the
        # variable's value BEFORE decrementing it, and the decrement is the
        # loop's only step. This is sound to desugar to the already-supported
        # step-free comparison form `while (i > 0) { --i; body; }`, which
        # yields the same sequence of values inside body (N-1 .. 0) and the
        # same true/false exit -- restricted to `declared is not None` (the
        # variable is declared fresh right here) because the discarded exit
        # value's true one's-complement wrap on the final failing test is
        # otherwise unobservable: `declared` is always popped from every exit
        # state a few lines below, so the desugared form's (unwrapped, at 0)
        # exit value is never compared against the true (wrapped) one.
        if (node.next is None and declared is not None
                and isinstance(node.cond, ast.BinaryOp) and node.cond.op == '>'
                and isinstance(node.cond.left, ast.UnaryOp) and node.cond.left.op == 'p--'
                and isinstance(node.cond.left.expr, ast.ID) and node.cond.left.expr.name == name):
            rewritten_cond = ast.BinaryOp('>', ast.ID(name), node.cond.right)
            decrement = ast.UnaryOp('--', ast.ID(name))
            body_items = list(node.stmt.block_items or []) if isinstance(node.stmt, ast.Compound) else [node.stmt]
            rewritten_body = ast.Compound([decrement] + body_items)
            exits, returned = self.loop(rewritten_cond, rewritten_body, None, state)
            for exit_state in exits:
                exit_state.pop(declared, None)
            return exits, returned
        ordered_step = None
        if isinstance(node.next, ast.ExprList) and name is not None:
            # Validate the existing restricted step forms, but execute the
            # entire comma clause in source order. Moving companion steps to
            # the body reorders reads of the induction variable and can hide
            # signed overflow. A compound keeps each step at the loop edge.
            steps = list(node.next.exprs)
            named = []
            for step in steps:
                if (isinstance(step, ast.UnaryOp) and step.op in ('++', 'p++', '--', 'p--')
                        and isinstance(step.expr, ast.ID)):
                    named.append(step.expr.name)
                elif (isinstance(step, ast.Assignment) and step.op in ('+=', '-=')
                        and isinstance(step.lvalue, ast.ID)):
                    named.append(step.lvalue.name)
                else:
                    raise Unsupported('unsupported loop control')
            if len(set(named)) != len(named) or named.count(name) != 1:
                raise Unsupported('unsupported loop control')
            pending = [node.stmt]
            while pending:
                child = pending.pop()
                self.tick()
                if isinstance(child, ast.Continue):
                    raise Unsupported('unsupported loop control')
                pending.extend(part for _, part in child.children())
            ordered_step = ast.Compound(steps)
            node = ast.For(node.init, node.cond, steps[named.index(name)], node.stmt)
        # An absent initializer carries the induction variable in from the
        # enclosing scope; the step still names it, and the entry state already
        # holds whatever range it reached there.
        stepped = None
        if node.next is None:
            stepped = None
        elif (isinstance(node.next, ast.UnaryOp) and node.next.op in ('++', 'p++', '--', 'p--')
                and isinstance(node.next.expr, ast.ID)):
            stepped = node.next.expr.name
        elif (isinstance(node.next, ast.Assignment) and node.next.op in ('+=', '-=')
                and isinstance(node.next.lvalue, ast.ID)):
            # A stride is admissible only when it is a single positive value, so
            # the induction variable stays monotone exactly as ++ and -- keep it.
            # A zero or unproven stride could step nowhere, or in both directions
            # on different paths, and neither is a terminating loop.
            stride = self.expr(node.next.rvalue, state)
            if not isinstance(stride, Bounds) or stride.low != stride.high or stride.low <= 0:
                raise Unsupported('unsupported loop control')
            stepped = node.next.lvalue.name
        else:
            raise Unsupported('unsupported loop control')
        if name is None:
            name = stepped
        elif stepped is not None and stepped != name:
            raise Unsupported('unsupported loop control')
        if node.cond is None and node.next is not None:
            # A stepped loop with no condition never leaves through the header,
            # so its exits would depend entirely on the body while the step keeps
            # running. Decline rather than model that shape here.
            raise Unsupported('unsupported loop control')
        if name is None and node.cond is not None:
            raise Unsupported('unsupported loop control')
        # A missing condition is the always-true header of `for (;;)`. Exits then
        # come only from `break` or `return` in the body, and the iteration cap
        # still refuses a loop with no proven exit.
        condition = node.cond if node.cond is not None else ast.Constant('int', '1')
        # The induction variable is only changed by the loop step. This is a
        # deliberate restriction, not required for soundness of the join.
        pending = [node.stmt] if name is not None else []
        while pending:
            self.tick()
            current = pending.pop()
            if ((isinstance(current, ast.Decl) and current.name == name)
                    or (isinstance(current, ast.Assignment) and isinstance(current.lvalue, ast.ID) and current.lvalue.name == name)
                    or (isinstance(current, ast.UnaryOp) and current.op in ('++', 'p++', '--', 'p--')
                        and isinstance(current.expr, ast.ID) and current.expr.name == name)):
                raise Unsupported('loop-body control mutation')
            pending.extend(child for _, child in current.children())
        exits, returned = self.loop(
            condition, node.stmt, ordered_step if ordered_step is not None else node.next, state)
        if declared is not None:
            for exit_state in exits:
                exit_state.pop(declared, None)
        return exits, returned

    def record_append_block(self, node, state):
        """Recognize `arr[idx].f1=...; ...; arr[idx].fN=...; ++idx;` as a
        write-then-append idiom equivalent in kind to the already-supported
        single-node `arr[i++]=value` case, but spread across the record's
        several fields as separate statements in one straight-line block.

        Deliberately narrow and self-contained: only a single, contiguous
        run of same-(array,index) field writes immediately followed (no
        statement in between, so no break/continue can slip between them)
        by exactly one increment of that same index, covering every field
        of the record with no duplicate or leftover field, and no other
        statement in the block that writes or increments that index. Any
        other shape falls through un-detected -- append_storage simply
        stays False, the existing (always-sound, sometimes-imprecise)
        blind-merge path unchanged.
        """
        ast = self.ast
        if not isinstance(node, ast.Compound) or not node.block_items:
            return False
        items = node.block_items
        groups = {}
        for index, stmt in enumerate(items):
            if (isinstance(stmt, ast.Assignment) and stmt.op == '='
                    and isinstance(stmt.lvalue, ast.StructRef) and stmt.lvalue.type == '.'
                    and isinstance(stmt.lvalue.field, ast.ID)
                    and isinstance(stmt.lvalue.name, ast.ArrayRef)
                    and isinstance(stmt.lvalue.name.name, ast.ID)
                    and isinstance(stmt.lvalue.name.subscript, ast.ID)):
                key = (stmt.lvalue.name.name.name, stmt.lvalue.name.subscript.name)
                groups.setdefault(key, []).append((index, stmt.lvalue.field.name))
        if len(groups) != 1:
            return False
        (array_name, idx_name), writes = next(iter(groups.items()))
        positions = [index for index, _ in writes]
        fields_written = [field for _, field in writes]
        if len(set(fields_written)) != len(fields_written):
            return False
        if positions != list(range(positions[0], positions[0] + len(positions))):
            return False
        next_position = positions[-1] + 1
        if next_position >= len(items):
            return False
        increment = items[next_position]
        if not (isinstance(increment, ast.UnaryOp) and increment.op in ('++', 'p++')
                and isinstance(increment.expr, ast.ID) and increment.expr.name == idx_name):
            return False
        for index, stmt in enumerate(items):
            if index in positions or index == next_position:
                continue
            if (isinstance(stmt, ast.Assignment) and isinstance(stmt.lvalue, ast.ID)
                    and stmt.lvalue.name == idx_name):
                return False
            if (isinstance(stmt, ast.UnaryOp) and isinstance(stmt.expr, ast.ID)
                    and stmt.expr.name == idx_name):
                return False
        array_value = state.get(array_name)
        if not isinstance(array_value, Array) or not array_value.kind.startswith('record:'):
            return False
        kind = array_value.kind
        if kind not in self.record_layouts:
            try:
                self.new_record(kind)
            except Unsupported:
                return False
        required = {name for name, _ in self.record_layouts[kind]}
        return set(fields_written) == required

    def loop(self, cond, body, step, state):
        """Abstractly iterate until the condition is proven false everywhere.

        Each iteration's state is a sound over-approximation, so reaching a
        definitely-false condition within the cap proves termination for every
        concrete input in the entry state.
        """
        exits, returned = [], []
        append_storage = False
        pending = [body]
        while pending:
            child = pending.pop()
            self.tick()
            if (isinstance(child, self.ast.ArrayRef)
                    and isinstance(child.subscript, self.ast.UnaryOp)
                    and child.subscript.op in ('p++', 'p--')):
                append_storage = True
            elif self.record_append_block(child, state):
                append_storage = True
            pending.extend(part for _, part in child.children())
        def collect(states):
            if not states:
                return []
            if not append_storage:
                return self.loop_exit_states(states, body)
            groups = {}
            for item in states:
                key = tuple(sorted((name, value if not isinstance(value, Array)
                                    else (value.kind, tuple(c is not None for c in value.cells)))
                                   for name, value in item.items()))
                if key in groups:
                    groups[key] = self.merge_states([groups[key], item])
                else:
                    groups[key] = item
            if len(groups) > MAX_STATES:
                raise Unsupported('initialized prefix path capacity')
            return list(groups.values())
        relational = (step is None and isinstance(cond, self.ast.BinaryOp)
                      and cond.op in ('<', '<=', '>', '>=')
                      and isinstance(cond.left, self.ast.ID)
                      and isinstance(cond.right, self.ast.ID)
                      and cond.left.name != cond.right.name)
        frame = Frame(loop=True)
        scope = set(state)
        self.frames.append(frame)
        try:
            frontier = [state]
            for iteration in range(self.max_iterations + 1):
                next_frontier = []
                for state in frontier:
                    condition = self.expr(cond, state)
                    if condition.low <= 0 <= condition.high:
                        leaving = self.assume(cond, state, False)
                        if leaving is not None:
                            exits = collect(exits + [dict(leaving)])
                    if condition.low == condition.high == 0:
                        continue
                    if iteration == self.max_iterations:
                        raise Unsupported('loop iteration capacity')
                    entering = self.assume(cond, state, True)
                    if entering is None:
                        continue
                    following, values = self.statement(body, dict(entering))
                    returned.extend(values)
                    if len(returned) > 1:
                        returned = [self.joined(returned)]
                    following.extend(self.project(frame.continues, scope))
                    frame.continues = []
                    if frame.breaks:
                        exits = collect(exits + self.project(frame.breaks, scope))
                        frame.breaks = []
                    for following_state in following:
                        if step is None:
                            next_frontier.append(following_state)
                        else:
                            next_frontier.extend(self.statement(step, following_state)[0])
                if not next_frontier:
                    break
                # Keep disjoint control histories while the existing state
                # budget permits; merging remains conservative at capacity.
                frontier = self.loop_frontier_states(next_frontier, append_storage, relational, body)
        finally:
            self.frames.pop()
        exits.extend(self.project(frame.breaks, scope))
        return collect(exits), returned

    def loop_exit_states(self, states, body):
        """Join the exits of a non-append loop; GraphProof may keep them split."""
        return [self.merge_states(states)]

    def loop_frontier_states(self, states, append_storage, relational, body):
        """Canonicalize a loop frontier using the ordinary merge policy.

        GraphProof overrides this for its narrowly recognized allocation-loop
        shape. Keeping the hook here leaves scalar and array loop behavior
        unchanged.
        """
        unique = {tuple(sorted(s.items())): s for s in states}
        frontier = list(unique.values())
        if append_storage:
            return self._collect_loop_states(frontier)
        if not relational or len(frontier) > MAX_STATES:
            return [self.merge_states(frontier)]
        return frontier

    def _collect_loop_states(self, states):
        groups = {}
        for item in states:
            key = tuple(sorted((name, value if not isinstance(value, Array)
                                else (value.kind, tuple(c is not None for c in value.cells)))
                               for name, value in item.items()))
            if key in groups:
                groups[key] = self.merge_states([groups[key], item])
            else:
                groups[key] = item
        if len(groups) > MAX_STATES:
            raise Unsupported('initialized prefix path capacity')
        return list(groups.values())

    @staticmethod
    def project(states, scope):
        for state in states:
            if not scope <= set(state):
                raise Unsupported('incompatible path states')
        return [{name: value for name, value in state.items() if name in scope} for state in states]

    def is_recursive(self, name):
        if name not in self.recursive:
            ast = self.ast
            found = False
            pending = [self.functions[name].body]
            while pending:
                self.tick()
                current = pending.pop()
                if isinstance(current, ast.FuncCall) and isinstance(current.name, ast.ID) and current.name.name == name:
                    found = True
                    break
                pending.extend(child for _, child in current.children())
            self.recursive[name] = found
        return self.recursive[name]

    def _normalized_modulo_partition(self, function, arguments):
        """Return exact finite input arms for canonical signed normalization.

        Eligibility is intentionally syntactic and narrow: the complete
        signed parameter domain must be present, and its sole body use must be
        the exact ``((parameter % N) + N) % N`` expression. Representatives
        0..N-1 cover every input because the C signed remainder is normalized
        by that expression. ``N <= MAX_SPLIT`` also makes the intermediate
        addition representable for every supported signed remainder.
        """
        params = function.decl.type.args.params
        if len(params) != len(arguments):
            return None

        def constant(node):
            if not isinstance(node, self.ast.Constant) or node.type != 'int':
                return None
            try:
                value = integer_literal(node.value)
            except (Unsupported, TypeError, ValueError):
                return None
            return value.low if value.low == value.high else None

        selected = []
        product = 1
        for index, (parameter, argument) in enumerate(zip(params, arguments)):
            if not isinstance(argument, Bounds) or argument.kind not in INTEGER_KINDS:
                continue
            if (argument.low, argument.high) != LIMITS[argument.kind]:
                continue
            try:
                if self.scalar_type(parameter) != argument.kind:
                    continue
            except Unsupported:
                continue

            occurrences = []
            parents = {}
            pending = [(function.body, None)]
            while pending:
                node, parent = pending.pop()
                if isinstance(node, self.ast.ID) and node.name == parameter.name:
                    occurrences.append((node, parent))
                for _, child in node.children():
                    parents[id(child)] = node
                    pending.append((child, node))
            if len(occurrences) != 1:
                continue
            identifier, inner = occurrences[0]
            if not (isinstance(inner, self.ast.BinaryOp) and inner.op == '%'
                    and inner.left is identifier):
                continue
            n = constant(inner.right)
            addition = parents.get(id(inner))
            outer = parents.get(id(addition)) if addition is not None else None
            if (n is None or not 1 <= n <= MAX_SPLIT
                    or not isinstance(addition, self.ast.BinaryOp)
                    or addition.op != '+' or addition.left is not inner
                    or constant(addition.right) != n
                    or not isinstance(outer, self.ast.BinaryOp)
                    or outer.op != '%' or outer.left is not addition
                    or constant(outer.right) != n):
                continue
            selected.append((index, argument.kind, n))
            product *= n
            if product > MAX_SPLIT:
                return None

        if not selected:
            return None
        arms = [list(arguments)]
        for index, kind, n in selected:
            arms = [arm[:index] + [bounded(kind, residue, residue)] + arm[index + 1:]
                    for arm in arms for residue in range(n)]
        return arms

    def call(self, name, arguments):
        # Keep the existing abstract interval proof authoritative whenever it
        # succeeds. The finite disjunction is a targeted fallback for the
        # array-index refusal this gap exposes; it must not change prior bounds
        # or turn unrelated conservative results into different proofs.
        if (self.stack or type(self) is not StateProof or name not in self.functions
                or self.root_extents):
            return self._call_unpartitioned(name, arguments)
        arms = self._normalized_modulo_partition(self.functions[name], arguments)
        if arms is None:
            return self._call_unpartitioned(name, arguments)

        baseline = StateProof(self.functions, self.exact)
        try:
            result = baseline._call_unpartitioned(name, arguments)
        except Unsupported as error:
            self.work += baseline.work
            self.summary_attempts += baseline.summary_attempts
            self.cache.update(baseline.cache)
            self.effect_reached.update(baseline.effect_reached)
            if (not isinstance(error, Overflow)
                    or str(error) != 'array index not proven in bounds'):
                raise
        else:
            self.work += baseline.work
            self.summary_attempts += baseline.summary_attempts
            self.cache.update(baseline.cache)
            self.effect_reached.update(baseline.effect_reached)
            self.cache[(name, arguments)] = result
            return result

        results = []
        total_work = 0
        total_summaries = 0
        total_effects = set()
        self.modulo_partition_cases = len(arms)
        try:
            for arm in arms:
                subproof = StateProof(self.functions, self.exact)
                try:
                    results.append(subproof._call_unpartitioned(name, tuple(arm)))
                finally:
                    total_work += subproof.work
                    total_summaries += subproof.summary_attempts
                    self.cache.update(subproof.cache)
                    total_effects.update(subproof.effect_reached)
        finally:
            self.modulo_partition_work = total_work
            self.work += total_work
            self.summary_attempts += total_summaries
            self.effect_reached.update(total_effects)
        result = self.joined(results)
        self.cache[(name, arguments)] = result
        return result

    def _call_unpartitioned(self, name, arguments):
        self.tick()
        if name not in self.functions:
            raise Unsupported('unknown call, cycle or call depth')
        concrete = all(value.low == value.high for value in arguments)
        if name in self.stack:
            # Direct recursion is unrolled abstractly; each level is a sound
            # over-approximation and the depth cap keeps it fail-closed.
            if self.stack.count(name) >= MAX_RECURSION:
                raise Unsupported('unknown call, cycle or call depth')
        elif len(set(self.stack)) >= MAX_CALL_DEPTH:
            raise Unsupported('unknown call, cycle or call depth')
        key = (name, arguments)
        if key in self.cache:
            return self.cache[key]
        if not self.exact:
            # A previously proved pure summary is valid for every subinterval of
            # its arguments. This reduces work without increasing either budget.
            for (cached_name, cached_args), result in self.cache.items():
                self.tick()
                if (cached_name == name and len(cached_args) == len(arguments)
                        and all(a.kind == b.kind and a.low <= b.low <= b.high <= a.high
                                for a, b in zip(cached_args, arguments))):
                    return result
        if not concrete and self.is_recursive(name):
            # Recursion is only followed for concrete arguments; a small box
            # is split into its concrete points and the results are joined.
            width = 1
            for value in arguments:
                width *= value.high - value.low + 1
            if width <= MAX_SPLIT:
                points = [()]
                for value in arguments:
                    points = [p + (bounded(value.kind, v, v),) for p in points for v in range(value.low, value.high + 1)]
                result = join([self.call(name, point) for point in points])
                self.cache[key] = result
                return result
        self.summary_attempts += 1
        if self.summary_attempts > MAX_SUMMARIES:
            raise Unsupported('summary capacity')
        function = self.functions[name]
        kind = self.type_names(function.decl.type.type)
        # A record return is already handled end to end elsewhere in this
        # function and its callers: new_record() already restricts every
        # field of a record kind to NUMERIC_KINDS before it can exist, join()
        # and self.joined() already merge Record results across paths, and
        # any record with a pointer field is routed to GraphProof before
        # StateProof.call is ever reached (make_proof), so a record kind
        # reaching this gate is always pointer-field-free. Only the gate
        # itself never admitted it.
        if (kind not in NUMERIC_KINDS and kind != 'unsigned short'
                and not (kind.startswith('record:') and kind in self.record_definitions)):
            raise Unsupported('unsupported return type')
        params = function.decl.type.args.params
        if len(params) != len(arguments):
            raise Unsupported('arity mismatch')
        env = {}
        root_extents = self.root_extents if not self.stack else {}
        for parameter, value in zip(params, arguments):
            if parameter.name in root_extents:
                if parameter.name in env:
                    raise Unsupported('unsupported or duplicate parameter')
                env[parameter.name] = root_extents[parameter.name]
                continue
            parameter_kind = self.scalar_type(parameter)
            # A character parameter is ordinary storage with a complete declared
            # domain. Only the binding accepts it; record members, bitwise
            # operands and constant-expression casts stay numeric-only, and every
            # read of the parameter promotes to int before any arithmetic.
            admissible = (*NUMERIC_KINDS, *CHAR_KINDS)
            if parameter_kind not in admissible or parameter.name in env or value.kind not in admissible:
                raise Unsupported('unsupported or duplicate parameter')
            env[parameter.name] = self.value(parameter_kind, value.low, value.high)
        self.stack.append(name)
        saved_frames, self.frames = self.frames, []
        saved_effects, self.return_effects = self.return_effects, None
        saved_readonly, self.readonly_arrays = self.readonly_arrays, set()
        try:
            states, returned = self.sequence(function.body.block_items or [], env)
        finally:
            self.stack.pop()
            self.frames = saved_frames
            self.return_effects = saved_effects
            self.readonly_arrays = saved_readonly
        if states or not returned:
            raise Unsupported('missing return path')
        result = self.joined(returned)
        if result.kind != kind:
            if result.kind not in INTEGER_KINDS:
                raise Unsupported('return conversion')
            result = self.value(kind, result.low, result.high)
        if kind == 'unsigned short':
            # Return conversion to unsigned short is modular (C11 6.3.1.3p2,
            # applied by value() above); every use of the call then promotes
            # to int, exactly as a cast to a narrow kind does.
            result = bounded('int', result.low, result.high)
        self.cache[key] = result
        return result


class _RecursionLimit:
    """Deep abstract recursion needs Python frames; the proof's own depth,
    iteration and work caps are what bound the analysis."""

    def __enter__(self):
        self.previous = sys.getrecursionlimit()
        sys.setrecursionlimit(max(self.previous, PYTHON_RECURSION_LIMIT))

    def __exit__(self, *_):
        sys.setrecursionlimit(self.previous)


DECLARED_EXTENT_ENV = 'STRICT_C_DECLARED_MAX_EXTENT'


def declared_max_extent(value=None):
    """The owner-declared maximum root extent, or None (D-20261002-16 policy 2).

    ``value`` overrides the environment. Unset, empty, non-decimal or
    nonpositive declarations all mean "no declared extent": pointer roots
    then stay refused exactly as before.
    """
    import os
    if value is None:
        value = os.getenv(DECLARED_EXTENT_ENV, '')
    text = str(value).strip()
    if not text.isdecimal():
        return None
    cap = int(text)
    return cap if cap > 0 else None


def prove_function_state(code, name, declared_extent=None):
    """Prove the complete supported function for every signed-int argument.

    With a declared maximum extent, `const T *a, size_t n` and `const char *s`
    root parameters are admitted over that declared domain only, and the
    proof records the cap.
    """
    with _RecursionLimit():
        return _prove_function_state(code, name, declared_max_extent(declared_extent))


def make_proof(functions,exact=False):
    from pycparser import c_ast
    if any(isinstance(field.type,c_ast.PtrDecl) for record in getattr(functions,'records',{}).values()
           for field in record.decls):
        from .forced_edge_graph import GraphProof
        return GraphProof(functions,exact)
    return StateProof(functions,exact)


def declared_domain(kind):
    """The complete value range of one declared scalar type, or None.

    A type qualifies when this model already carries its full range, so an
    unsigned parameter is as complete a domain as an int one. A pointer never
    qualifies: its extent and validity come from outside the function.
    """
    return UNSIGNED_LIMITS.get(kind, CHAR_LIMITS.get(kind, LIMITS.get(kind)))


def _root_writes(proof, function, names):
    """True when the root body may change, shadow or expose any of ``names``."""
    ast = proof.ast
    pending = [function.body]
    while pending:
        node = pending.pop()
        proof.tick()
        if isinstance(node, ast.Decl) and node.name in names:
            return True
        if (isinstance(node, ast.Assignment) and isinstance(node.lvalue, ast.ID)
                and node.lvalue.name in names):
            return True
        if (isinstance(node, ast.UnaryOp) and node.op in ('++', 'p++', '--', 'p--', '&')
                and isinstance(node.expr, ast.ID) and node.expr.name in names):
            return True
        pending.extend(child for _, child in node.children())
    return False


def declared_extent_roots(proof, name, cap):
    """Bind declared-extent pointer roots; return (extents, count names, evidence).

    `const T *a` immediately followed by a `size_t n` is a counted array:
    n in [0, cap], elements full-domain T. A `const char` (any byte kind)
    pointer not so followed is a NUL-terminated string of length [0, cap].
    The pointer and count parameters must never be written, shadowed or have
    their address taken in the root body, so the count interval always holds
    the true element count. Any other pointer shape stays refused.
    """
    ast = proof.ast
    function = proof.functions[name]
    parameters = function.decl.type.args.params or []
    extents, counts, evidence = {}, {}, []
    for index, parameter in enumerate(parameters):
        typ = getattr(parameter, 'type', None)
        if not isinstance(typ, ast.PtrDecl):
            continue
        pointee = typ.type
        if (parameter.storage or parameter.funcspec or parameter.quals not in ([], ['const'])
                or typ.quals not in ([], ['const']) or not isinstance(pointee, ast.TypeDecl)
                or 'const' not in pointee.quals or not parameter.name):
            raise Unsupported('unsupported declared-extent root')
        kind = proof.type_names(pointee)
        if declared_domain(kind) is None:
            raise Unsupported('unsupported declared-extent element')
        following = parameters[index + 1] if index + 1 < len(parameters) else None
        count_kind = None
        if following is not None and not isinstance(following.type, ast.PtrDecl):
            try:
                count_kind = proof.scalar_type(following)
            except Unsupported:
                count_kind = None
        if count_kind == 'size_t':
            if following.name in counts.values() or not following.name:
                raise Unsupported('unsupported declared-extent count')
            extents[parameter.name] = ExtentArray(kind, following.name, cap)
            counts[parameter.name] = following.name
            evidence.append({'parameter': parameter.name, 'shape': 'counted_array',
                             'count_parameter': following.name, 'count': [0, cap],
                             'element_kind': kind, 'element_domain': list(declared_domain(kind))})
        elif count_kind is None and kind in ('char', 'signed char', 'unsigned char'):
            # A byte pointer beside some other integer may be a counted buffer
            # rather than a string; that shape stays refused.
            extents[parameter.name] = ExtentString(kind, cap, 0, cap)
            evidence.append({'parameter': parameter.name, 'shape': 'nul_terminated_string',
                             'length': [0, cap], 'object_bytes': 'length+1',
                             'element_kind': kind})
        else:
            raise Unsupported('unsupported declared-extent root')
    if extents and _root_writes(proof, function, set(extents) | set(counts.values())):
        raise Unsupported('declared-extent root may be written')
    return extents, set(counts.values()), evidence


def full_domain_arguments(proof, name, extents=None, counts=()):
    """Every declared scalar parameter over its complete pinned type domain.

    Declared-extent pointer roots get a placeholder (bound from
    ``proof.root_extents`` at call time) and their counts the declared range.
    """
    extents = extents or {}
    parameters = proof.functions[name].decl.type.args.params
    if any(parameter.name in extents for parameter in parameters):
        arguments = []
        for parameter in parameters:
            if parameter.name in extents:
                arguments.append(bounded('int', 0, 0))
                continue
            kind = proof.scalar_type(parameter)
            domain = declared_domain(kind)
            if domain is None:
                raise Unsupported('unsupported or duplicate parameter')
            if parameter.name in counts:
                cap = next(e.cap for e in extents.values())
                if not domain[0] <= 0 <= cap <= domain[1]:
                    raise Unsupported('declared extent outside count type')
                domain = (0, cap)
            arguments.append(bounded(kind, *domain))
        return tuple(arguments)
    kinds = [proof.scalar_type(parameter) for parameter in parameters]
    domains = [declared_domain(kind) for kind in kinds]
    if any(domain is None for domain in domains):
        raise Unsupported('unsupported or duplicate parameter')
    return tuple(bounded(kind, *domain) for kind, domain in zip(kinds, domains))


def _prove_function_state(code, name, declared_extent=None):
    try:
        functions = parsed_functions(code)
        proof = make_proof(functions)
        if name not in functions:
            return None
        extents, counts, extent_evidence = {}, set(), []
        if declared_extent is not None:
            extents, counts, extent_evidence = declared_extent_roots(proof, name, declared_extent)
        if extents:
            if type(proof) is not StateProof:
                raise Unsupported('declared extent outside the scalar state proof')
            proof.root_extents = extents
            # A loop over a declared extent may need cap+1 trips; capacity
            # scales with the declared cap, soundness does not depend on it.
            trips = min(declared_extent + 2, MAX_EXTENT_ITERATIONS)
            # Work grows with the trip count times the loop body's own cost.
            scale = -(-trips // MAX_EXTENT_WORK_TRIPS)
            proof.max_iterations = max(MAX_ITERATIONS, trips)
            proof.max_work = MAX_WORK * max(1, scale)
        arguments = full_domain_arguments(proof, name, extents, counts)
        result = proof.call(name, arguments)
        evidence = {'source_sha256': hashlib.sha256(code.encode()).hexdigest(),
                    'function': name, 'return_bounds': [result.low, result.high],
                    'work': proof.work, 'summaries': proof.summary_attempts,
                    'domains': [value.kind for value in arguments],
                    'scope': 'complete_supported_function_full_declared_domain'}
        if extents:
            # Valid only under this owner-declared input domain.
            evidence['scope'] = 'complete_supported_function_declared_extent_domain'
            evidence['domains'] = [('pointer' if parameter.name in extents else value.kind)
                                   for parameter, value in zip(functions[name].decl.type.args.params,
                                                               arguments)]
            evidence['declared_extent'] = {'max_extent': declared_extent,
                                           'decision': 'D-20261002-16',
                                           'roots': extent_evidence}
        return evidence
    except (ImportError, Unsupported, ValueError, TypeError, AttributeError, RecursionError):
        return None
    except Exception as error:
        if type(error).__name__ == 'ParseError':
            return None
        raise


def standalone_overflow_witness(code, name):
    with _RecursionLimit():
        return _standalone_overflow_witness(code, name)


def _standalone_overflow_witness(code, name):
    """Find a concrete int argument tuple on which ``name`` is undefined.

    Evaluation is exact: every value stays a singleton, branches are decided,
    and loops are executed concretely, so a reported witness is a real input
    that reaches signed overflow, INT_MIN/-1, an out-of-range shift, an
    out-of-bounds index. Indeterminate reads remain unsupported, not confirmed
    UB witnesses. ``None`` means no
    corner input was confirmed, not that the function is safe.
    """
    try:
        functions = parsed_functions(code)
        if name not in functions:
            return None
        parameters = functions[name].decl.type.args.params
        if not parameters or len(parameters) > 5:
            return None
        # Wider signatures use fewer corners so the point count stays capped.
        corners = {4: (LIMITS['int'][0], -1, 1, LIMITS['int'][1]),
                   5: (LIMITS['int'][0], 1, LIMITS['int'][1])}.get(len(parameters), WITNESS_CORNERS)
        points = [()]
        for _ in parameters:
            points = [p + (corner,) for p in points for corner in corners]
        assert len(points) <= MAX_WITNESS_INPUTS
        for point in points:
            proof = StateProof(functions, exact=True)
            try:
                proof.call(name, tuple(bounded('int', v, v) for v in point))
            except Overflow as error:
                return {'function': name, 'inputs': list(point), 'kind': str(error),
                        'source_sha256': hashlib.sha256(code.encode()).hexdigest(),
                        'scope': 'exact_concrete_evaluation_of_full_reachable_path'}
            except Unsupported:
                continue
        return None
    except (ImportError, Unsupported, ValueError, TypeError, AttributeError, RecursionError):
        return None
    except Exception as error:
        if type(error).__name__ == 'ParseError':
            return None
        raise


def proof_adjudicated_helpers(code):
    """Static helpers whose every call site lies inside a state-proven root.

    D-20261002-16 policy 1. A function qualifies only when all of these hold:
    it has internal linkage (``static``); its name is never used except as the
    direct callee of a call expression (no address taken, no pointer escape,
    no shadowing local or parameter); it is reached in the call graph from a
    root that ``prove_function_state`` proves over its complete declared
    domain; and no unproven function that could run without a proven caller
    (external linkage, escaped name, or no caller) reaches it. Recursion is
    allowed only inside that proven-only region, so no helper or cycle can
    justify itself. Such a helper is adjudicated by the proven calls into it
    and needs no standalone full-domain audit. Any parse refusal or other doubt
    returns the empty set, which keeps every standalone audit.
    """
    with _RecursionLimit():
        try:
            return _proof_adjudicated_helpers(code)
        except (ImportError, Unsupported, ValueError, TypeError, AttributeError, RecursionError):
            return frozenset()
        except Exception as error:
            if type(error).__name__ == 'ParseError':
                return frozenset()
            raise


def _proof_adjudicated_helpers(code):
    from pycparser import c_ast
    functions = parsed_functions(code)
    callers = {name: set() for name in functions}
    escaped = set()

    class Uses(c_ast.NodeVisitor):
        def __init__(self, owner):
            self.owner = owner

        def visit_FuncCall(self, node):
            if isinstance(node.name, c_ast.ID) and node.name.name in functions:
                callers[node.name.name].add(self.owner)
            else:
                self.visit(node.name)
            if node.args is not None:
                self.visit(node.args)

        def visit_ID(self, node):
            if node.name in functions:
                escaped.add(node.name)

        def visit_Decl(self, node):
            # A local or parameter named like a function makes call-site
            # attribution ambiguous; keep that function's standalone audit.
            if node.name in functions:
                escaped.add(node.name)
            self.generic_visit(node)

    for name, node in functions.items():
        visitor = Uses(name)
        params = node.decl.type.args
        if params is not None:
            visitor.visit(params)
        visitor.visit(node.body)
    proven = {name for name in functions if _prove_function_state(code, name) is not None}
    callees = {name: {callee for callee, sites in callers.items() if name in sites}
               for name in functions}

    def closure(seeds):
        # Executions continue from a function into its unproven callees; a
        # proven callee is covered by its own full-domain proof.
        seen, pending = set(), list(seeds)
        while pending:
            for callee in callees[pending.pop()]:
                if callee not in proven and callee not in seen:
                    seen.add(callee)
                    pending.append(callee)
        return seen

    # Any unproven function that may run without a proven caller taints all it
    # reaches: external linkage, an escaped name, or no caller at all.
    sources = {name for name, node in functions.items() if name not in proven
               and (node.decl.storage != ['static'] or name in escaped or not callers[name])}
    tainted = sources | closure(sources)
    reached = closure(proven)
    return frozenset(name for name in reached
                     if name not in tainted and name not in escaped
                     and functions[name].decl.storage == ['static'])
