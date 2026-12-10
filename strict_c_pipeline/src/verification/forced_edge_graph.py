"""Bounded persistent heap graph for code-derived linked-record proofs.

Every allocation has distinct identity. Branches own immutable heap snapshots;
neither list shape nor ownership is inferred from helper names or task prose.
"""
from dataclasses import dataclass
from . import forced_edge_state as s

HEAP = '@graph_heap'
MAX_OBJECTS = 64
MAX_GRAPH_LOOP_FRONTIER = 32
MAX_GRAPH_ALIAS_CHOICES = 8

@dataclass(frozen=True)
class Ref:
    kind: str
    index: int | None
    readonly: bool = False

    @property
    def low(self):
        return int(self.index is not None)

    @property
    def high(self):
        return self.low

@dataclass(frozen=True)
class MaybeRef:
    """Either the null pointer or the object at ``index`` -- not known which.

    Deliberately NOT a `nullable` flag on Ref. Every site that already asks
    `isinstance(value, Ref)` and then trusts `index is not None` to mean "a
    real object" would have to be audited one by one, and missing one would
    silently dereference, free or compare a pointer that may be null. As its
    own class it matches none of those tests, so an untaught path declines
    instead of guessing -- the same fail-closed convention the sandbox uses.

    Only a dominating null check turns one back into a Ref: see assume().
    """
    kind: str
    index: int
    readonly: bool = False

    @property
    def low(self):
        # Truthiness is exactly what is unknown: null is 0, an object is 1.
        return 0

    @property
    def high(self):
        return 1

@dataclass(frozen=True)
class ChoiceRef:
    """A bounded, explicit set of possible graph-pointer identities."""
    kind: str
    indices: tuple
    readonly: bool = False

    @property
    def low(self):
        return int(None not in self.indices)

    @property
    def high(self):
        return int(any(index is not None for index in self.indices))

@dataclass(frozen=True)
class Cursor:
    """A borrowed pointer-to-graph-pointer: the ADDRESS of one storage
    location that currently holds a ``struct X *``.

    ``place`` names that location, never a value copied out of it:
    ``('local', name)`` for a graph-pointer local whose address was taken
    (``&head``), or ``('field', index, field)`` for a pointer member of the
    heap object at ``index`` (``&node->next``). Both forms are re-resolved
    against the CURRENT state on every read and write, so a free() that
    clears the slot, or a later store into the same local, is seen rather
    than remembered. ``kind`` is the cursor's own type (``ptr:ptr:record:X``);
    ``kind[4:]`` is the pointee type held in that location.
    """
    kind: str
    place: tuple

@dataclass(frozen=True)
class Heap:
    objects: tuple = ()
    # Parallel to ``objects``: the stable syntactic allocation site (source
    # coordinate of the ``malloc`` call) that produced each slot, or ``None``
    # for a slot that predates site tracking. Used only to decide whether a
    # length-divergent merge is a same-site allocation-history join.
    sites: tuple = ()

class GraphProof(s.StateProof):
    def __init__(self,functions,exact=False):
        super().__init__(functions,exact)
        self.graph_returns = None
        # A stack of {param_name: caller_local_name} for the scalar out-
        # parameters (borrowed `int *ok`-shaped arguments) active in the
        # CURRENTLY EXECUTING call frame, or {} for the overwhelming common
        # case of no out-parameters. Only the Return handler and execute()
        # itself ever look at this; every other consumer of execute()'s or
        # invoke()'s (value, heap) return tuples is completely unaffected,
        # since the wrapping this enables is strictly opt-in per call site.
        self.active_out_params = []
        # Parallel stack for a borrowed GRAPH-POINTER out-parameter
        # (`Node **link`): {param_name: synthetic_local_name}, the
        # synthetic name being where that parameter's current value
        # actually lives in this frame (see execute()). Empty for the
        # overwhelming common case of no such out-parameters.
        self.active_ref_out_params = []
        # Parallel stack recording, for the CURRENTLY EXECUTING call frame,
        # the true argument-order of every out-parameter (scalar or graph-
        # pointer) -- active_out_params/active_ref_out_params are per-kind
        # dicts, whose own iteration order does not reflect the original
        # argument order when a call mixes both kinds.
        self.active_out_order = []
        # How many borrowed-Array parameter bindings this proof has made.
        # Not used by the proof itself: it exists so a twin can assert which
        # ROUTE a call took, not merely that it produced the right answer.
        # The delegate and this binding overlap -- the binding can handle an
        # all-numeric call and yields the delegate's answer -- so a test that
        # checks only the answer cannot tell them apart.
        self.borrowed_array_bindings = 0
        # Parallel stack for a borrowed numeric/char ARRAY parameter.
        self.active_array_out_params = []

    def _graph_allocation_loop(self, body):
        """Recognize one syntactic malloc site inside a loop body.

        Multi-site loops are excluded and continue through the ordinary
        conservative merge path. Calls to functions defined in this
        translation unit are followed (each definition once), so a
        non-recursive helper such as push(head, v) that owns the malloc
        counts as that one site; a recursive helper chain declines. Keeping
        disjoint frontier states only adds precision over merging (every
        path is still explored); the frontier cap still bounds the work.
        """
        calls = []
        pending = [(body, ())]
        visited = set()
        while pending:
            node, chain = pending.pop()
            if isinstance(node, self.ast.FuncCall) and isinstance(node.name, self.ast.ID):
                callee = node.name.name
                if callee == 'malloc':
                    calls.append(node)
                elif callee in self.functions:
                    if callee in chain:
                        return False
                    if callee not in visited:
                        visited.add(callee)
                        pending.append((self.functions[callee].body, chain + (callee,)))
            pending.extend((child, chain) for _, child in node.children())
        if len(calls) != 1:
            return False
        return True

    def loop_frontier_states(self, states, append_storage, relational, body):
        """Retain exact heap histories for the single-site graph append loop."""
        if not states or HEAP not in states[0]:
            return super().loop_frontier_states(states, append_storage, relational, body)
        if not self._graph_allocation_loop(body):
            return super().loop_frontier_states(states, append_storage, relational, body)
        unique = {}
        for item in states:
            key = repr(tuple(sorted(item.items(), key=lambda pair: pair[0])))
            unique[key] = item
        if len(unique) > MAX_GRAPH_LOOP_FRONTIER:
            raise s.Unsupported('graph loop frontier capacity')
        return list(unique.values())

    def loop_exit_states(self, states, body):
        """Keep exact exit heap histories for the same single-site loop.

        Disjoint exits are the paths the merge would have joined; carrying
        them separately is strictly more precise and still explores every
        path. Over the ordinary state budget the merge decides as before.
        """
        if (not states or HEAP not in states[0]
                or not self._graph_allocation_loop(body)):
            return super().loop_exit_states(states, body)
        unique = {}
        for item in states:
            key = repr(tuple(sorted(item.items(), key=lambda pair: pair[0])))
            unique[key] = item
        if len(unique) > s.MAX_STATES:
            return super().loop_exit_states(states, body)
        return list(unique.values())

    def type_names(self,typ):
        a=self.ast
        if isinstance(typ,a.PtrDecl):
            if typ.quals:
                raise s.Unsupported('qualified graph pointer')
            return 'ptr:'+self.type_names(typ.type)
        if isinstance(typ,a.TypeDecl) and isinstance(typ.type,a.Struct) and typ.quals == ['const']:
            typ=a.TypeDecl(typ.declname,[],typ.align,typ.type)
        if (isinstance(typ,a.TypeDecl) and isinstance(typ.type,a.IdentifierType)
                and typ.type.names == ['void']):
            return 'void'
        return super().type_names(typ)

    def scalar_type(self,decl):
        if isinstance(decl.type,self.ast.PtrDecl):
            if decl.storage or decl.funcspec:
                raise s.Unsupported('decorated graph pointer')
            return self.type_names(decl.type)
        return super().scalar_type(decl)

    def convert(self,kind,value,readonly=False):
        if kind.startswith('ptr:'):
            if isinstance(value,ChoiceRef):
                if value.kind != kind:
                    raise s.Unsupported('incompatible graph pointer conversion')
                if value.readonly and not readonly:
                    raise s.Unsupported('discarded graph const qualification')
                return ChoiceRef(kind,value.indices,readonly)
            if isinstance(value,MaybeRef):
                # Assigning a maybe-null pointer to another pointer of the
                # same type is the same value under a new name; refusing it
                # would be incompleteness, and it would also replace an
                # unrelated row's real blocker with this one.
                if value.kind != kind:
                    raise s.Unsupported('incompatible graph pointer conversion')
                if value.readonly and not readonly:
                    raise s.Unsupported('discarded graph const qualification')
                return MaybeRef(kind,value.index,readonly)
            if isinstance(value,s.Bounds) and value.low == value.high == 0:
                value=Ref('ptr:void',None)
            if not isinstance(value,Ref) or value.index is not None and value.kind != kind:
                raise s.Unsupported('incompatible graph pointer conversion')
            if value.readonly and not readonly:
                raise s.Unsupported('discarded graph const qualification')
            return Ref(kind,value.index,readonly)
        if not isinstance(value,s.Bounds):
            raise s.Unsupported('pointer used as scalar')
        return self.value(kind,value.low,value.high)

    def pointee_const(self,typ):
        return isinstance(typ,self.ast.PtrDecl) and getattr(typ.type,'quals',[]) == ['const']

    def graph_record(self,ref,env):
        heap=env[HEAP]
        if isinstance(ref,ChoiceRef):
            if None in ref.indices:
                raise s.Unsupported('nullable graph choice dereference')
            if (not ref.indices or len(ref.indices)>MAX_GRAPH_ALIAS_CHOICES
                    or len(set(ref.indices))!=len(ref.indices)):
                raise s.Unsupported('invalid graph alias choice')
            records=[self.graph_record(Ref(ref.kind,index,ref.readonly),env)
                     for index in ref.indices]
            return self.joined(records)
        if (not isinstance(ref,Ref) or ref.index is None or ref.index >= len(heap.objects)
                or heap.objects[ref.index] is None):
            raise s.Unsupported('null, dangling or unknown graph dereference')
        record=heap.objects[ref.index]
        if ref.kind != 'ptr:'+record.kind:
            raise s.Unsupported('graph effective type mismatch')
        return record

    def cursor_read(self,cursor,env):
        """The pointer value currently stored at the cursor's location."""
        if cursor.place[0]=='local':
            value=env.get(cursor.place[1])
            if not isinstance(value,Ref):
                raise s.Unsupported('unsupported graph cursor target')
            if value.index is not None:
                self.graph_record(value,env)
            return value
        _,index,field=cursor.place
        record=self.graph_record(Ref(cursor.kind[4:],index),env)
        value=dict(record.fields).get(field)
        if isinstance(value,s.Uninit) or value is None:
            raise s.Unsupported('uninitialized graph member')
        return value

    def cursor_write(self,cursor,value,env):
        """Store through the cursor into the location it names."""
        if cursor.place[0]=='local':
            name=cursor.place[1]
            old=env.get(name)
            if not isinstance(old,Ref):
                raise s.Unsupported('unsupported graph cursor target')
            if old.readonly:
                raise s.Unsupported('write through const graph pointer')
            env[name]=self.convert(old.kind,value,old.readonly)
            return
        _,index,field=cursor.place
        record=self.graph_record(Ref(cursor.kind[4:],index),env)
        fields=dict(record.fields)
        if field not in fields:
            raise s.Unsupported('unknown graph field')
        old=fields[field]
        fields[field]=self.convert(old.kind,value)
        objects=list(env[HEAP].objects)
        objects[index]=s.Record(record.kind,tuple(fields.items()))
        env[HEAP]=Heap(tuple(objects),env[HEAP].sites)

    def _record_array_target(self,node,env):
        """``(ref, field, array)`` for ``p->arr[i]`` (or a stack record's
        ``s.arr[i]``), or None when this is not that shape.

        The base engine's own array_access resolves a record array member
        only through a ``.`` on a by-value Record it can evaluate directly.
        A graph record lives in the heap and is named by a Ref, so the
        member is reached through graph_record() instead; everything after
        that -- one extent, no row, not a heap array -- is the same shape it
        already accepts.
        """
        a=self.ast
        if not (isinstance(node,a.ArrayRef) and isinstance(node.name,a.StructRef)
                and isinstance(node.name.field,a.ID)):
            return None
        if not (node.name.type=='->' or self._is_stack_member(node.name,env)):
            return None
        ref=self.expr(node.name.name,env)
        if not isinstance(ref,Ref):
            return None
        record=self.graph_record(ref,env)
        value=dict(record.fields).get(node.name.field.name)
        if not isinstance(value,s.Array) or value.row or value.heap:
            return None
        return ref,node.name.field.name,value

    def _record_array_index(self,node,array,env):
        index=self.expr(node.subscript,env)
        if not 0 <= index.low <= index.high < len(array.cells):
            raise s.Overflow('array index not proven in bounds')
        return index.low,index.high

    def read(self,name,env):
        value=env.get(name)
        if isinstance(value,MaybeRef):
            # Reading the VALUE is fine -- it is dereferencing it that needs a
            # narrowing check. Its object is still validated, so a maybe-null
            # reference to a freed slot is refused rather than carried.
            self.graph_record(Ref(value.kind,value.index,value.readonly),env)
            return value
        if isinstance(value,Ref):
            if value.index is not None:
                self.graph_record(value,env)
            return value
        return super().read(name,env)

    def flexible_member(self,kind):
        """``(name, element_kind)`` of a trailing flexible array member
        (C11 6.7.2.1p18), or None when the record has none.

        Only the LAST member may be one, and only with an element kind this
        engine already models. A dim-less array anywhere else is not a
        flexible array member and stays refused by new_record.
        """
        a=self.ast
        definition=self.record_definitions[kind]
        last=definition.decls[-1]
        if not (isinstance(last.type,a.ArrayDecl) and last.type.dim is None):
            return None
        element=last.type.type
        if (last.type.dim_quals or not isinstance(element,a.TypeDecl)
                or not isinstance(element.type,a.IdentifierType)):
            raise s.Unsupported('unsupported graph member')
        element_kind=self.type_names(element)
        if element_kind not in (*s.NUMERIC_KINDS,*s.CHAR_KINDS):
            raise s.Unsupported('unsupported graph member')
        return last.name,element_kind

    def flexible_allocation_count(self,size,kind,element_kind,env):
        """The element count of ``sizeof(T) + n * sizeof(E)``, or None.

        The sizes must name exactly the record and its flexible element
        type, so the allocation is still tied to the pointed-to type; only
        the trailing extent is new. ``n`` must be proven to one value,
        because it becomes the member's extent and every later index is
        checked against it.
        """
        a=self.ast
        if not (isinstance(size,a.BinaryOp) and size.op=='+'):
            return None
        base,extra=size.left,size.right
        if not (isinstance(base,a.UnaryOp) and base.op=='sizeof'
                and isinstance(base.expr,a.Typename)
                and self.type_names(base.expr.type)==kind):
            return None
        if not (isinstance(extra,a.BinaryOp) and extra.op=='*'):
            return None
        count_node,element_node=extra.left,extra.right
        if not (isinstance(element_node,a.UnaryOp) and element_node.op=='sizeof'
                and isinstance(element_node.expr,a.Typename)
                and self.type_names(element_node.expr.type)==element_kind):
            return None
        count=self.expr(count_node,env)
        if count.low!=count.high or not 1<=count.low<=s.MAX_ARRAY:
            raise s.Unsupported('flexible array extent not proven constant')
        return count.low

    def new_record(self,kind,flexible=None):
        definition=self.record_definitions[kind]
        if not 1 <= len(definition.decls) <= s.MAX_STATES:
            raise s.Unsupported('graph record capacity')
        fields=[]
        for field in definition.decls:
            if field.bitsize is not None or field.name in dict(fields) or field.quals or self.pointee_const(field.type):
                raise s.Unsupported('graph bitfield or duplicate member')
            if isinstance(field.type, self.ast.ArrayDecl) and field.type.dim is None:
                # A flexible array member has no extent of its own; it gets
                # the one the allocation paid for. Without that extent (a
                # by-value declaration of such a record, which C does not
                # allow either) there is nothing sound to model.
                if field is not definition.decls[-1] or flexible is None:
                    raise s.Unsupported('unsupported graph member')
                _name,element_kind=self.flexible_member(kind)
                fields.append((field.name, s.Array((None,) * flexible, element_kind, False)))
                continue
            if isinstance(field.type, self.ast.ArrayDecl):
                # Same fixed-size-array-member recognition as the base
                # engine's new_record(): numeric/char element kind, a
                # provably-constant dimension (a struct member's extent
                # never depends on a runtime value, so an empty env is
                # exact), all-None initial cells.
                element = field.type.type
                if (field.type.dim is None or field.type.dim_quals
                        or not isinstance(element, self.ast.TypeDecl)
                        or not isinstance(element.type, self.ast.IdentifierType)):
                    raise s.Unsupported('unsupported graph member')
                element_kind = self.type_names(element)
                if element_kind not in (*s.NUMERIC_KINDS, *s.CHAR_KINDS):
                    raise s.Unsupported('unsupported graph member')
                extent = self.expr(field.type.dim, {})
                if extent.low != extent.high or not 1 <= extent.low <= s.MAX_ARRAY:
                    raise s.Unsupported('unsupported graph member')
                fields.append((field.name, s.Array((None,) * extent.low, element_kind, False)))
                continue
            typ=self.scalar_type(field)
            scalar_pointer=(typ.startswith('ptr:') and typ[4:] in
                            (*s.NUMERIC_KINDS,*s.CHAR_KINDS))
            if (typ not in s.NUMERIC_KINDS and typ not in s.CHAR_KINDS
                    and not typ.startswith('ptr:record:') and not scalar_pointer):
                raise s.Unsupported('unsupported graph member')
            fields.append((field.name,s.Uninit(typ)))
        return s.Record(kind,tuple(fields))

    def zero_record(self,kind):
        record=self.new_record(kind)
        fields=[]
        for name,member in record.fields:
            if isinstance(member,s.Uninit) and member.kind.startswith('ptr:'):
                fields.append((name,Ref(member.kind,None)))
            else:
                fields.append((name,s.bounded(member.kind,0,0)))
        return s.Record(kind,tuple(fields))

    def _reference_indices(self,value):
        if isinstance(value,Ref):
            return (value.index,)
        if isinstance(value,MaybeRef):
            return (None,value.index)
        if isinstance(value,ChoiceRef):
            return value.indices
        return None

    def _reference_choice(self,values):
        if not values:
            raise s.Unsupported('empty graph alias join')
        first=values[0]
        indices=set()
        for value in values:
            candidates=self._reference_indices(value)
            if candidates is None or value.kind!=first.kind or value.readonly!=first.readonly:
                return None
            indices.update(candidates)
        ordered=tuple(sorted(indices,key=lambda index:(index is not None,index if index is not None else -1)))
        if len(ordered)>MAX_GRAPH_ALIAS_CHOICES:
            raise s.Unsupported('graph alias choice capacity')
        if len(ordered)==1:
            return Ref(first.kind,ordered[0],first.readonly)
        if len(ordered)==2 and ordered[0] is None:
            return MaybeRef(first.kind,ordered[1],first.readonly)
        return ChoiceRef(first.kind,ordered,first.readonly)

    def _validate_reference_choice(self,ref,env):
        if not isinstance(ref,ChoiceRef):
            raise s.Unsupported('not a graph alias choice')
        if (not ref.indices or len(ref.indices)>MAX_GRAPH_ALIAS_CHOICES
                or len(set(ref.indices))!=len(ref.indices)):
            raise s.Unsupported('invalid graph alias choice')
        for index in ref.indices:
            if index is not None:
                self.graph_record(Ref(ref.kind,index,ref.readonly),env)

    def joined(self,values):
        if values and all(isinstance(v,(Ref,MaybeRef,ChoiceRef)) for v in values):
            choice=self._reference_choice(values)
            if choice is not None:
                return choice
        if values and all(isinstance(v,s.Record) and v.kind == values[0].kind for v in values):
            fields=[]
            for index,(name,_) in enumerate(values[0].fields):
                items=[v.fields[index][1] for v in values]
                value=s.Uninit(items[0].kind) if any(isinstance(v,s.Uninit) for v in items) else self.joined(items)
                fields.append((name,value))
            return s.Record(values[0].kind,tuple(fields))
        if any(isinstance(v,Cursor) for v in values):
            # A cursor names a location, so two cursors merge only when they
            # name the SAME location. Nothing here invents a location
            # covering both, which would be a summary rather than a join.
            if all(isinstance(v,Cursor) and v == values[0] for v in values):
                return values[0]
            raise s.Unsupported('unresolved graph cursor join')
        if any(isinstance(v,(Ref,MaybeRef,ChoiceRef)) for v in values):
            raise s.Unsupported('unresolved graph alias join')
        return super().joined(values)

    def _check_provenance_arity(self,heap):
        # A heap's site tuple must account for every object one-for-one.
        # zip() silently stops at the shorter iterable, which would let a
        # malformed or truncated site tuple hide live tail objects from
        # every check below; fail closed instead of ever letting that pass.
        if len(heap.sites)!=len(heap.objects):
            raise s.Unsupported('incompatible allocation histories')

    def _reaches_tail(self,value,heap,n,seen):
        # Generic cycle-safe walk of one analyzer value: a Record recurses
        # into every field (including a Record nested directly in a field,
        # not only a Ref to one), and a Ref recurses through the heap by
        # index. True the moment any reachable Ref index is >= n; ``seen``
        # is heap-object indices only, so it is shared and correct across
        # separate top-level values walked against the same heap.
        if isinstance(value,Ref):
            if value.index is None:
                return False
            if value.index>=n:
                return True
            if value.index in seen:
                return False
            seen.add(value.index)
            return self._reaches_tail(heap.objects[value.index],heap,n,seen)
        if isinstance(value,ChoiceRef):
            # A null alternative does not erase the other reachable objects.
            for index in value.indices:
                if index is None:
                    continue
                if index>=n:
                    return True
                if index not in seen:
                    seen.add(index)
                    if self._reaches_tail(heap.objects[index],heap,n,seen):
                        return True
            return False
        if isinstance(value,MaybeRef):
            # It may be the object, so for truncation purposes it reaches it.
            if value.index>=n:
                return True
            if value.index in seen:
                return False
            seen.add(value.index)
            return self._reaches_tail(heap.objects[value.index],heap,n,seen)
        if isinstance(value,Cursor):
            # A field cursor names storage INSIDE its object, so that object
            # is reachable for truncation exactly as a Ref to it would be. A
            # local cursor names stack storage; the local it names is walked
            # on its own.
            if value.place[0] != 'field':
                return False
            index=value.place[1]
            if index>=n:
                return True
            if index in seen:
                return False
            seen.add(index)
            return self._reaches_tail(heap.objects[index],heap,n,seen)
        if isinstance(value,s.Record):
            return any(self._reaches_tail(field,heap,n,seen) for _,field in value.fields)
        return False

    def _tail_reachable(self,heap,n):
        # True if any object kept in the [0,n) prefix reaches (directly or
        # through a chain of pointer/record fields, cycles included) an
        # object at index >= n. Dropping such a tail slot would be unsound:
        # something still inside the kept region could still read it.
        seen=set()
        result=False
        for i in range(n):
            seen.add(i)
            if self._reaches_tail(heap.objects[i],heap,n,seen):
                result=True
                break
        return result

    def _join_allocation_histories(self,heaps,states):
        # Branches that only diverge in how many objects a single, common
        # allocation site produced (a conditional or looped malloc) may join
        # by dropping the unreached tail: same-site branches merge, a
        # different site, a mismatched prefix, a nested surviving reference,
        # or malformed provenance still declines.
        for heap in heaps:
            self._check_provenance_arity(heap)
        n=min(len(h.objects) for h in heaps)
        prefix=heaps[0].sites[:n]
        for heap in heaps:
            if heap.sites[:n]!=prefix:
                raise s.Unsupported('incompatible allocation histories')
        tail_sites={site for heap in heaps for site in heap.sites[n:]}
        if len(tail_sites)>1:
            raise s.Unsupported('incompatible allocation histories')
        for heap in heaps:
            if self._tail_reachable(heap,n):
                raise s.Unsupported('incompatible allocation histories')
        for state,heap in zip(states,heaps):
            seen=set()
            if any(self._reaches_tail(v,heap,n,seen) for k,v in state.items() if k!=HEAP):
                raise s.Unsupported('incompatible allocation histories')
        truncated=[Heap(heap.objects[:n],heap.sites[:n]) for heap in heaps]
        return truncated,[{**state,HEAP:heap} for state,heap in zip(states,truncated)]

    def merge_states(self,states):
        if not states or any(set(v)!=set(states[0]) for v in states):
            raise s.Unsupported('incompatible graph states')
        heaps=[v[HEAP] for v in states]
        for heap in heaps:
            self._check_provenance_arity(heap)
        if len({len(h.objects) for h in heaps}) != 1:
            heaps,states=self._join_allocation_histories(heaps,states)
        else:
            # Equal length is not proof of a shared allocation: compare
            # every slot's site explicitly rather than zip(), which would
            # silently stop short of a malformed/mismatched site tuple.
            length=len(heaps[0].objects)
            for heap in heaps:
                if len(heap.sites)!=length:
                    raise s.Unsupported('incompatible allocation histories')
            for index in range(length):
                if len({heap.sites[index] for heap in heaps})!=1:
                    raise s.Unsupported('incompatible allocation histories')
        objects=[]
        for items in zip(*(h.objects for h in heaps)):
            if all(v is None for v in items):
                objects.append(None)
            elif any(v is None for v in items):
                raise s.Unsupported('incompatible graph lifetime join')
            else:
                objects.append(self.joined(items))
        refs={name for name,value in states[0].items() if isinstance(value,(Ref,MaybeRef,ChoiceRef,Cursor))}
        scalar=[{k:v for k,v in state.items() if k not in refs and k!=HEAP} for state in states]
        merged=super().merge_states(scalar)
        merged[HEAP]=Heap(tuple(objects),heaps[0].sites)
        for name in refs:
            merged[name]=self.joined([state[name] for state in states])
        return merged

    def _site_is_stack(self,heap,index):
        # Path-sensitive, not a global name/index registry: true only when
        # THIS heap currently tags THIS slot "stack:". The same numeric
        # index means nothing on its own -- a different branch, call or
        # later declaration can freely reuse it for a heap allocation.
        self._check_provenance_arity(heap)
        if type(index) is not int or not 0<=index<len(heap.sites):
            # A malformed non-int index (bool included: bool is an int
            # subclass but never a real slot number here) fails closed
            # rather than reaching the comparison and raising TypeError.
            return False
        site=heap.sites[index]
        return isinstance(site,str) and site.startswith('stack:')

    def _stack_backed(self,ref,env):
        if not isinstance(ref,Ref) or ref.index is None:
            return False
        return self._site_is_stack(env[HEAP],ref.index)

    def _is_stack_member(self,node,env):
        # C.4 ``.`` access: only equivalent to ``->`` when the base ID's
        # CURRENT value is a Ref into a slot this state's own heap tags
        # "stack:" right now.
        a=self.ast
        return (node.type=='.' and isinstance(node.name,a.ID)
                and self._stack_backed(env.get(node.name.name),env))

    def _maybe_graph_operand(self,node,env):
        # False only for an ID currently bound to a delegated, non-graph
        # value (a scalar heap Array or its PointerState) -- evaluating
        # that through this class's own expr()/read() is unsupported by
        # design; the base engine's comparison handling owns it instead.
        a=self.ast
        if isinstance(node,a.ID):
            return not isinstance(env.get(node.name),(s.Array,s.PointerState))
        return True

    def _nullable_field_target(self,node,env,truth):
        """Narrow a graph pointer member tested against null."""
        a=self.ast
        if not isinstance(node,a.BinaryOp) or node.op not in ('==','!='):
            return None
        for side,other in ((node.left,node.right),(node.right,node.left)):
            if (isinstance(side,a.StructRef) and isinstance(side.field,a.ID)
                    and (side.type=='->' or self._is_stack_member(side,env))
                    and self.null_constant(other)):
                wants_object=(truth if node.op=='!=' else not truth)
                return side,wants_object
        return None

    def _assume_nullable_field(self,side,env,wants_object):
        # A graph pointer can be a ChoiceRef, which the scalar expression
        # evaluator intentionally refuses to read.  Use the bound graph value
        # directly so ambiguous bases remain unchanged and fail closed.
        base=env.get(side.name.name) if isinstance(side.name,self.ast.ID) else self.expr(side.name,env)
        if isinstance(base,ChoiceRef):
            self._validate_reference_choice(base,env)
            # The guard constrains only the selected object's field. Without
            # base/heap correlation, leave ambiguous targets unchanged.
            if len(base.indices)!=1 or base.indices[0] is None:
                return env
            base=Ref(base.kind,base.indices[0],base.readonly)
        if not isinstance(base,Ref) or base.index is None:
            return env
        record=self.graph_record(base,env)
        fields=dict(record.fields)
        value=fields.get(side.field.name)
        candidates=self._reference_indices(value)
        if candidates is None:
            return env
        selected=tuple(index for index in candidates if (index is not None)==wants_object)
        if not selected:
            return None
        if len(selected)==1:
            narrowed=Ref(value.kind,selected[0],value.readonly)
        else:
            narrowed=ChoiceRef(value.kind,selected,value.readonly)
        fields[side.field.name]=narrowed
        objects=list(env[HEAP].objects)
        objects[base.index]=s.Record(record.kind,tuple(fields.items()))
        state=dict(env)
        state[HEAP]=Heap(tuple(objects),env[HEAP].sites)
        return state

    def _nullable_target(self,node,env,truth):
        """(name, wants_object) for a condition that decides a MaybeRef.

        Recognised: a bare `p`, and `p == 0` / `p != 0` either way round.
        `!p` needs no case -- the base assume() rewrites it into this one.
        """
        a=self.ast
        if isinstance(node,a.ID) and isinstance(env.get(node.name),(MaybeRef,ChoiceRef)):
            return node.name,truth
        if isinstance(node,a.BinaryOp) and node.op in ('==','!='):
            for side,other in ((node.left,node.right),(node.right,node.left)):
                if (isinstance(side,a.ID) and isinstance(env.get(side.name),(MaybeRef,ChoiceRef))
                        and self.null_constant(other)):
                    return side.name,(truth if node.op=='!=' else not truth)
        return None,None

    def assume(self,node,env,truth):
        name,wants_object=self._nullable_target(node,env,truth)
        if name is not None:
            value=env[name]
            state=dict(env)
            indices=self._reference_indices(value)
            selected=tuple(index for index in indices if (index is not None)==wants_object)
            if not selected:
                return []
            if len(selected)==1:
                narrowed=Ref(value.kind,selected[0],value.readonly)
            elif None in selected and len(selected)==2:
                narrowed=MaybeRef(value.kind,next(index for index in selected if index is not None),value.readonly)
            else:
                narrowed=ChoiceRef(value.kind,selected,value.readonly)
            state=dict(env)
            state[name]=narrowed
            return state
        field_target=self._nullable_field_target(node,env,truth)
        if field_target is not None:
            side,wants_object=field_target
            return self._assume_nullable_field(side,env,wants_object)
        return super().assume(node,env,truth)

    def expr(self,node,env,depth=0):
        a=self.ast
        if (isinstance(node,a.UnaryOp) and node.op=='sizeof' and isinstance(node.expr,a.ID)
                and isinstance(env.get(node.expr.name),Ref)):
            return self.value('size_t',8,8)
        if self.null_constant(node):
            # Plain integer zero remains an integer except in pointer conversion.
            if isinstance(node,a.Cast):
                return Ref('ptr:void',None)
        member=self._record_array_target(node,env) if isinstance(node,a.ArrayRef) else None
        if member is not None:
            _ref,_field,array=member
            low,high=self._record_array_index(node,array,env)
            cells=array.cells[low:high+1]
            if any(cell is None for cell in cells):
                raise s.Unsupported('uninitialized graph member')
            return cells[0] if len(cells)==1 else self.joined(list(cells))
        if isinstance(node,a.StructRef) and node.type=='.':
            record=self.expr(node.name,env,depth+1)
            if isinstance(record,s.Record):
                value=dict(record.fields).get(node.field.name)
                if isinstance(value,s.Uninit) or value is None:
                    raise s.Unsupported('uninitialized graph member')
                if isinstance(value,s.Bounds) and value.kind in s.CHAR_KINDS:
                    return s.bounded('int',value.low,value.high)
                return value
        if isinstance(node,a.StructRef) and (node.type=='->' or self._is_stack_member(node,env)):
            record=self.graph_record(self.expr(node.name,env,depth+1),env)
            value=dict(record.fields).get(node.field.name)
            if isinstance(value,s.Uninit) or value is None:
                raise s.Unsupported('uninitialized graph member')
            if isinstance(value,s.Bounds) and value.kind in s.CHAR_KINDS:
                # A char member undergoes the same integer promotion to int
                # that reading a plain char variable already gets (read()).
                return s.bounded('int',value.low,value.high)
            return value
        if isinstance(node,a.UnaryOp) and node.op=='&' and isinstance(node.expr,a.ID):
            ref=env.get(node.expr.name)
            if self._stack_backed(ref,env):
                # C.4: a stack record's own local name already carries its
                # Ref identity, so its address is exactly that Ref, read
                # from this state's own heap tag, not any cross-path record.
                return ref
            if isinstance(ref,Ref) and ref.kind.startswith('ptr:record:'):
                # The address of a graph-pointer LOCAL (``&head``): a cursor
                # naming that local's storage. Not the Ref it holds -- the
                # point is that a later store through the cursor is seen by
                # the local, which copying the Ref out would lose.
                return Cursor('ptr:'+ref.kind,('local',node.expr.name))
        if (isinstance(node,a.UnaryOp) and node.op=='&' and isinstance(node.expr,a.StructRef)
                and (node.expr.type=='->' or self._is_stack_member(node.expr,env))):
            # The address of a graph-pointer MEMBER (``&node->next``).
            base=self.expr(node.expr.name,env,depth+1)
            record=self.graph_record(base,env)
            if base.readonly:
                raise s.Unsupported('graph cursor through const pointer')
            field=node.expr.field.name
            fields=dict(record.fields)
            if field not in fields:
                raise s.Unsupported('unknown graph field')
            if not fields[field].kind.startswith('ptr:record:'):
                raise s.Unsupported('unsupported graph cursor target')
            return Cursor('ptr:'+fields[field].kind,('field',base.index,field))
        if (isinstance(node,a.UnaryOp) and node.op=='*' and isinstance(node.expr,a.ID)
                and isinstance(env.get(node.expr.name),Cursor)):
            return self.cursor_read(env[node.expr.name],env)
        if isinstance(node,a.ID) and isinstance(env.get(node.name),Cursor):
            # A cursor-valued name read as a value (`struct N **tail =
            # head;`): the cursor IS the value, so it copies by naming the
            # same location, not by reading through it. Without this the
            # name fell to the base engine's read(), which accepts only a
            # Bounds or a Record and refused a perfectly ordinary copy.
            return env[node.name]
        if (isinstance(node,a.UnaryOp) and node.op=='!' and isinstance(node.expr,a.ID)
                and isinstance(env.get(node.expr.name),(MaybeRef,ChoiceRef))):
            return self.value('int',0,1)
        if isinstance(node,a.UnaryOp) and node.op=='!' and isinstance(node.expr,a.ID) and isinstance(env.get(node.expr.name),Ref):
            value=self.read(node.expr.name,env)
            return self.value('int',int(value.index is None),int(value.index is None))
        if (isinstance(node,a.BinaryOp) and node.op in ('==','!=')
                and self._maybe_graph_operand(node.left,env)
                and self._maybe_graph_operand(node.right,env)):
            # Evaluate eagerly only once neither side can be a delegated,
            # non-graph value (Array/PointerState): evaluating one of those
            # through this path, not the base engine's own comparison
            # handling, is exactly what raised a bare "uninitialized or
            # non-scalar read" for a plain ``int *counts; ... counts==0``.
            left,right=self.expr(node.left,env,depth+1),self.expr(node.right,env,depth+1)
            if isinstance(left,(MaybeRef,ChoiceRef)) or isinstance(right,(MaybeRef,ChoiceRef)):
                return self.value('int',0,1)
            if isinstance(left,Ref) or isinstance(right,Ref):
                if not isinstance(left,Ref):left=self.convert(right.kind,left)
                if not isinstance(right,Ref):right=self.convert(left.kind,right)
                if left.index is not None:self.graph_record(left,env)
                if right.index is not None:self.graph_record(right,env)
                result=(left.index == right.index) == (node.op == chr(61)+chr(61))
                return self.value('int',int(result),int(result))
        if isinstance(node,a.FuncCall) and isinstance(node.name,a.ID) and node.name.name in self.functions:
            results=self.invoke(node,env)
            if any(heap != env[HEAP] for _,heap,_ in results):
                raise s.Unsupported('effectful nested graph expression')
            return self.joined([value for value,_,_ in results])
        return super().expr(node,env,depth)

    def assign(self,target,value,env):
        a=self.ast
        if isinstance(target,a.ID) and isinstance(env.get(target.name),Cursor):
            old=env[target.name]
            if not isinstance(value,Cursor) or value.kind!=old.kind:
                raise s.Unsupported('incompatible graph cursor assignment')
            env[target.name]=value
            return
        if (isinstance(target,a.UnaryOp) and target.op=='*' and isinstance(target.expr,a.ID)
                and isinstance(env.get(target.expr.name),Cursor)):
            self.cursor_write(env[target.expr.name],value,env)
            return
        if isinstance(target,a.ID) and isinstance(env.get(target.name),Ref):
            old=env[target.name]
            env[target.name]=self.convert(old.kind,value,old.readonly)
            return
        if isinstance(target,a.StructRef) and (target.type=='->' or self._is_stack_member(target,env)):
            ref=self.expr(target.name,env)
            record=self.graph_record(ref,env)
            if ref.readonly:raise s.Unsupported('write through const graph pointer')
            fields=dict(record.fields)
            if target.field.name not in fields:raise s.Unsupported('unknown graph field')
            old=fields[target.field.name]
            fields[target.field.name]=self.convert(old.kind,value)
            objects=list(env[HEAP].objects)
            objects[ref.index]=s.Record(record.kind,tuple(fields.items()))
            env[HEAP]=Heap(tuple(objects),env[HEAP].sites)
            return
        member=self._record_array_target(target,env) if isinstance(target,a.ArrayRef) else None
        if member is not None:
            ref,field,array=member
            if ref.readonly:raise s.Unsupported('write through const graph pointer')
            low,high=self._record_array_index(target,array,env)
            if (array.kind in s.CHAR_KINDS
                    and not s.CHAR_LIMITS[array.kind][0] <= value.low <= value.high <= s.CHAR_LIMITS[array.kind][1]):
                # The same portability refusal the base engine applies at its
                # own record-array-member write. Without it this path would
                # wrap the value through self.value() and silently admit a
                # store the other engine declines on the identical construct.
                raise s.Unsupported('char conversion outside portable range')
            stored=self.convert(array.kind,value)
            cells=list(array.cells)
            for position in range(low,high+1):
                # An index proven to one cell stores exactly; a range may
                # land on any of its cells, so each keeps its old value
                # joined with the new one rather than being overwritten.
                if low==high:
                    cells[position]=stored
                elif cells[position] is not None:
                    cells[position]=self.joined([cells[position],stored])
            record=self.graph_record(ref,env)
            fields=dict(record.fields)
            fields[field]=s.Array(tuple(cells),array.kind,array.heap,array.row)
            objects=list(env[HEAP].objects)
            objects[ref.index]=s.Record(record.kind,tuple(fields.items()))
            env[HEAP]=Heap(tuple(objects),env[HEAP].sites)
            return
        if (isinstance(target,a.ArrayRef) and isinstance(target.name,a.ID)
                and isinstance(env.get(target.name.name),s.Array)
                and env[target.name.name].kind.startswith('ptr:')):
            # A write into a malloc'd array of graph pointers. The base
            # engine's own ArrayRef assign renormalizes the stored value as
            # a numeric Bounds, which a Ref is not; reuse its index/bounds
            # proof (array_access) and store the Ref through convert() the
            # same way a graph pointer local or field is written, instead.
            array=env[target.name.name]
            if not isinstance(value,(Ref,MaybeRef,ChoiceRef)):raise s.Unsupported('non-pointer write into graph pointer array')
            value=self.convert(array.kind,value)
            cells,low,high=self.array_access(target,env)
            cells=list(cells)
            for index in range(low,high+1):
                if low==high:cells[index]=value
                elif cells[index] is not None:cells[index]=self.joined([cells[index],value])
            env[target.name.name]=s.Array(tuple(cells),array.kind,array.heap,array.row)
            return
        return super().assign(target,value,env)

    def invoke(self,call,env,*,value_required=True):
        a=self.ast
        name=call.name.name
        if name in env:raise s.Unsupported('shadowed graph callee')
        if value_required and self.type_names(self.functions[name].decl.type.type)=='void':
            raise s.Unsupported('void graph helper used as value')
        exprs=[] if call.args is None else call.args.exprs
        params=self.functions[name].decl.type.args.params if name in self.functions else []
        out_param_indices=[]
        out_caller_names=[]
        out_param_originals=[]
        args=[]
        for index,argument in enumerate(exprs):
            # A borrowed scalar out-parameter (`&ok` into `int *ok`, the
            # caller's own plain int variable): recognized only for this
            # exact narrow shape (a bare `&ID` naming a currently-Bounds-
            # valued local, matched against a NUMERIC_KINDS pointer
            # parameter) -- everything else still evaluates through the
            # ordinary self.expr() path exactly as before.
            if (index < len(params) and isinstance(params[index].type, a.PtrDecl)
                    and isinstance(argument, a.UnaryOp) and argument.op == '&'
                    and isinstance(argument.expr, a.ID)
                    and isinstance(env.get(argument.expr.name), s.Bounds)
                    and self.type_names(params[index].type.type) in s.NUMERIC_KINDS):
                if argument.expr.name in out_caller_names:
                    # Two accepted out-parameters naming the SAME caller
                    # local (`f(&v, &v)`): each would get its own private
                    # write-back slot below, so a write through one is
                    # invisible to the other and the later slot silently
                    # overwrites the earlier one's result when both are
                    # zipped back onto that one caller name -- unsound, not
                    # merely imprecise. Decline instead of proving it either
                    # way; true aliasing here is rare enough not to need a
                    # unified-write model yet.
                    raise s.Unsupported('aliased graph out-parameters')
                out_param_indices.append(index)
                out_caller_names.append(argument.expr.name)
                out_param_originals.append(env[argument.expr.name])
                args.append(None)
                continue
            # A borrowed graph-pointer out-parameter (`&head` into
            # `Node **link`, the caller's own graph-pointer local): the
            # SAME shape as the scalar out-parameter above, one level up
            # the pointer chain. `originals_by_position` in execute()
            # distinguishes the two kinds by type (Ref vs Bounds), so no
            # separate bookkeeping is needed here beyond recognizing the
            # argument shape.
            if (index < len(params) and isinstance(params[index].type, a.PtrDecl)
                    and isinstance(params[index].type.type, a.PtrDecl)
                    and isinstance(argument, a.UnaryOp) and argument.op == '&'
                    and isinstance(argument.expr, a.ID)
                    and isinstance(env.get(argument.expr.name), Ref)
                    and env[argument.expr.name].kind == self.type_names(params[index].type.type)):
                if argument.expr.name in out_caller_names:
                    raise s.Unsupported('aliased graph out-parameters')
                out_param_indices.append(index)
                out_caller_names.append(argument.expr.name)
                out_param_originals.append(env[argument.expr.name])
                args.append(None)
                continue
            # A borrowed numeric or char ARRAY argument (a bare `sorted`
            # naming the caller's own array, matched against `const int *`
            # or `int *`). The all-numeric case already routes to the base
            # engine's array-effect delegate and never reaches here; this is
            # the MIXED call the delegate refuses, where one parameter is a
            # graph pointer and another borrows a plain scalar array, so the
            # whole call falls to this dispatch and nothing here knew how to
            # bind an Array. Borrowed exactly as array_effect_declaration
            # borrows one: the caller's cells by value, the element kind
            # matched exactly so no reinterpretation of width is possible,
            # and const-ness carried through to a real write refusal.
            if (index < len(params) and isinstance(params[index].type, a.PtrDecl)
                    and not isinstance(params[index].type.type, a.PtrDecl)
                    and isinstance(argument, a.ID)
                    and isinstance(env.get(argument.name), s.Array)
                    and not env[argument.name].row and not env[argument.name].heap
                    and env[argument.name].kind in (*s.NUMERIC_KINDS, *s.CHAR_KINDS)
                    and self.type_names(params[index].type.type) == env[argument.name].kind):
                if argument.name in out_caller_names:
                    # Same duplicate-key hazard as the aliased out-parameter
                    # case above: two bindings onto one caller name write
                    # back through one dict key and silently keep the last.
                    raise s.Unsupported('aliased graph array arguments')
                if argument.name in self.readonly_arrays and not params[index].type.type.quals:
                    raise s.Unsupported('discarded const graph array argument')
                out_param_indices.append(index)
                out_caller_names.append(argument.name)
                out_param_originals.append(env[argument.name])
                args.append(None)
                continue
            args.append(self.expr(argument,env))
        outcomes=self.execute(name,args,env[HEAP],out_param_indices=tuple(out_param_indices),
                              out_param_originals=tuple(out_param_originals))
        if not out_caller_names:
            return outcomes
        return [(value,heap,dict(zip(out_caller_names,out_values)) if out_values else {})
                for value,heap,out_values in outcomes]

    def out_values(self,state):
        """This frame's out-parameter values, in argument order, as one
        tuple positionally matching invoke()'s own out_caller_names.

        One reader for all three borrowed shapes so a return statement and
        a void fall-off cannot disagree about what a call handed back:
        a graph pointer reads the synthetic local its Cursor names, a
        borrowed array hands back its whole cells tuple under the caller's
        own heap/row flags, and a scalar cell reads its one cell, falling
        back to the caller's original value on a path that never wrote it.
        """
        out_params=self.active_out_params[-1] if self.active_out_params else {}
        ref_out_params=self.active_ref_out_params[-1] if self.active_ref_out_params else {}
        array_out_params=self.active_array_out_params[-1] if self.active_array_out_params else {}
        out_order=self.active_out_order[-1] if self.active_out_order else []
        if not out_order:
            return None
        values=[]
        for name in out_order:
            if name in ref_out_params:
                values.append(state[ref_out_params[name]])
            elif name in array_out_params:
                original=array_out_params[name]
                values.append(s.Array(state[name].cells,original.kind,original.heap,original.row))
            else:
                cell=state[name].cells[0]
                values.append(out_params[name] if isinstance(cell,s.Uninit) else cell)
        return tuple(values)

    def execute(self,name,args,heap,out_param_indices=(),out_param_originals=()):
        self.tick()
        if name not in self.functions or self.stack.count(name)>=s.MAX_RECURSION:
            raise s.Unsupported('graph call depth or unknown function')
        if name not in self.stack and len(set(self.stack))>=s.MAX_CALL_DEPTH:
            raise s.Unsupported('graph call depth')
        self.summary_attempts+=1
        if self.summary_attempts>s.MAX_SUMMARIES:raise s.Unsupported('graph call capacity')
        function=self.functions[name]
        params=function.decl.type.args.params
        if len(params)!=len(args):raise s.Unsupported('graph arity mismatch')
        env={HEAP:heap}
        out_params={}
        ref_out_params={}
        array_out_params={}
        borrowed_readonly=set()
        out_order=[]
        originals_by_position=dict(zip(out_param_indices,out_param_originals))
        for index,(param,value) in enumerate(zip(params,args)):
            if param.name in env:raise s.Unsupported('duplicate graph parameter')
            if index in out_param_indices and isinstance(originals_by_position[index],s.Array):
                # A borrowed numeric or char ARRAY parameter (`const int
                # *sorted`), on a call the array-effect delegate refuses
                # because another parameter is a graph pointer. Borrowed by
                # VALUE of its cells, exactly as array_effect_declaration
                # binds one (`local[param] = Array(storage.cells, kind)`):
                # the callee reads and writes its own copy, and a non-const
                # parameter's final cells are written back to the caller's
                # array on return, which is what makes the borrow visible
                # rather than lost. A const parameter is registered readonly
                # for the duration, so a write through it refuses in the
                # base engine's own array_access rather than being silently
                # accepted and then discarded at write-back.
                original=originals_by_position[index]
                env[param.name]=s.Array(original.cells,original.kind)
                array_out_params[param.name]=original
                self.borrowed_array_bindings += 1
                if param.type.type.quals:
                    borrowed_readonly.add(param.name)
                out_order.append(param.name)
            elif index in out_param_indices and isinstance(originals_by_position[index],Ref):
                # A borrowed graph-pointer out-parameter (`Node **link`):
                # the caller's local storage, addressed rather than copied,
                # exactly like the address-of-a-local Cursor `&head`
                # already models -- but the location it names lives in the
                # CALLEE's own frame (a synthetic binding seeded with the
                # caller's current Ref), since the caller's own local isn't
                # in scope here. On return, whatever this synthetic binding
                # last held is what gets written back to the caller's local
                # (untouched if the callee never wrote through it, advanced
                # or replaced if it did) -- read directly, with no separate
                # Uninit/original-substitution step needed, because the
                # binding starts at the real original value already.
                synthetic='__outref_'+param.name
                env[synthetic]=originals_by_position[index]
                env[param.name]=Cursor(self.scalar_type(param),('local',synthetic))
                ref_out_params[param.name]=synthetic
                out_order.append(param.name)
            elif index in out_param_indices:
                # A borrowed scalar out-parameter (`int *ok`): one mutable
                # cell the callee can write through *ok, matching exactly
                # how array_effect_declaration's own scalar out-parameter
                # already borrows one cell for the base engine's calls.
                # Starts Uninit (not the caller's original value) so a read
                # before any write still correctly declines -- the ORIGINAL
                # is kept separately, only to substitute back in on a path
                # that returns without ever writing *ok (a real, common
                # shape: the C standard permits leaving an out-parameter
                # untouched on a path where the caller doesn't need it, and
                # the caller's own prior value is exactly what persists
                # there -- not "uninitialized").
                kind=self.type_names(param.type.type)
                env[param.name]=s.Array((s.Uninit(kind),),kind,False)
                out_params[param.name]=originals_by_position[index]
                out_order.append(param.name)
            else:
                env[param.name]=self.convert(self.scalar_type(param),value,self.pointee_const(param.type))
        saved=self.frames,self.graph_returns,self.readonly_arrays
        self.frames,self.graph_returns=[],[]
        # A const-qualified borrowed array is readonly for exactly this
        # frame. Union rather than replacement: a name the CALLER already
        # held readonly stays readonly here too, so a const-ness the caller
        # established cannot be dropped by crossing the call.
        self.readonly_arrays=self.readonly_arrays|borrowed_readonly
        self.active_out_params.append(out_params)
        self.active_ref_out_params.append(ref_out_params)
        self.active_array_out_params.append(array_out_params)
        self.active_out_order.append(out_order)
        self.stack.append(name)
        try:
            states,_=self.sequence(function.body.block_items or [],env)
            if self.type_names(function.decl.type.type)=='void':
                for state in states:
                    self.graph_returns.append((self.value('int',0,0),state[HEAP],self.out_values(state)))
            elif states:raise s.Unsupported('missing graph return')
            result=self.graph_returns
        finally:
            self.stack.pop()
            self.active_out_params.pop()
            self.active_ref_out_params.pop()
            self.active_array_out_params.pop()
            self.active_out_order.pop()
            self.frames,self.graph_returns,self.readonly_arrays=saved
        if not result:raise s.Unsupported('no graph return path')
        self.effect_reached.add(name)
        # Equal heap snapshots permit scalar-result joins without losing any
        # heap/value dependency. Keep pointer identities and other heaps apart.
        groups={}
        for value,heap,out_values in result:
            key=(heap,value.kind if isinstance(value,s.Bounds) else value)
            groups.setdefault(key,([],[]))[0].append(value)
            if out_values is not None:
                groups[key][1].append(out_values)
        outcomes=[]
        for (heap,_),(values,out_values_list) in groups.items():
            joined_out=(tuple(self.joined([ov[position] for ov in out_values_list])
                              for position in range(len(out_values_list[0])))
                       if out_values_list else None)
            outcomes.append((self.joined(values),heap,joined_out))
        return outcomes

    def call(self,name,arguments):
        if self.exact:raise s.Unsupported('graph witnesses not implemented')
        if name not in self.functions:
            # The same guard the base engine's own call() applies as its
            # first action. Without it an unmodelled callee reached through
            # expr() -- a library function, or calloc arriving here because
            # the record-pointer declaration branch models only malloc --
            # indexes self.functions and raises a bare KeyError. That is a
            # crash escaping the refusal contract rather than an abstention,
            # the same class as the KeyError('@graph_heap') fixed in
            # 22b7ef328. A verifier must decline, never fault.
            raise s.Unsupported('unknown call, cycle or call depth')
        if self.type_names(self.functions[name].decl.type.type) not in s.INTEGER_KINDS:
            raise s.Unsupported('unsupported graph root return type')
        outcomes=self.execute(name,arguments,Heap())
        # A stack-backed record (C.4) is reclaimed by scope exit, not free();
        # it is never a leak, so only a heap allocation still live at return
        # is one. Read per-outcome from that outcome's own heap tags, not a
        # cross-outcome index set -- two outcomes can number their slots
        # differently.
        if any(any(record is not None and not self._site_is_stack(heap,index)
                   for index,record in enumerate(heap.objects)) for _,heap,_ in outcomes):
            raise s.Unsupported('graph allocations remain live at root return')
        return self.joined([value for value,_,_ in outcomes])

    def statement(self,node,env):
        a=self.ast
        if (isinstance(node,a.Cast) and isinstance(node.to_type.type,a.TypeDecl)
                and isinstance(node.to_type.type.type,a.IdentifierType)
                and node.to_type.type.type.names==['void']):
            if isinstance(node.expr,a.FuncCall):return self.statement(node.expr,env)
            self.expr(node.expr,env)
            return [env],[]
        if isinstance(node,a.Decl) and node.name in env:
            raise s.Unsupported('shadowed graph declaration')
        if (isinstance(node,a.Assignment) and node.op=='=' and isinstance(node.lvalue,a.ID)
                and isinstance(node.rvalue,a.FuncCall) and isinstance(node.rvalue.name,a.ID)
                and node.rvalue.name.name in self.functions):
            # A full-expression assignment sequences the helper before the
            # store. Keep each returned value paired with its own heap.
            result=[]
            for value,heap,out_values in self.invoke(node.rvalue,env):
                state=dict(env);state[HEAP]=heap
                self.assign(node.lvalue,value,state)
                for caller_name,out_value in (out_values or {}).items():
                    # Write back a borrowed scalar out-parameter (`&ok`) the
                    # same way any other assignment updates a local: through
                    # the existing Bounds env-entry path, not a special case.
                    state[caller_name]=out_value
                result.append(state)
            return result,[]
        effect=node.init if isinstance(node,a.Decl) else node
        if isinstance(effect,a.FuncCall):
            function=self.effect_function(effect)
            if function is not None:
                pointers=[p.type for p in function.decl.type.args.params if isinstance(p.type,a.PtrDecl)]
                def eligible(typ):
                    if isinstance(typ.type, a.PtrDecl):
                        # A pointer-to-pointer parameter (`const char **p`,
                        # a scan/parse cursor's own address): eligible only
                        # for a const char pointee, the CursorCell shape
                        # array_effect_declaration now models -- a plain T**
                        # otherwise stays outside the effect interpreter.
                        pointee = typ.type.type
                        return (isinstance(pointee, a.TypeDecl) and isinstance(pointee.type, a.IdentifierType)
                                and bool(pointee.quals) and self.type_names(pointee) in s.CHAR_KINDS
                                and self.type_names(pointee) != 'unsigned short')
                    return self.type_names(typ.type) == 'int'
                if all(eligible(typ) for typ in pointers):
                    # Reuse the qualified disjoint-array effect interpreter.
                    # Its local frame contains only borrowed numeric storage;
                    # caller heap state passes through unchanged, not forgotten.
                    delegate=s.StateProof(self.functions,self.exact)
                    delegate.work=self.work
                    delegate.summary_attempts=self.summary_attempts
                    delegate.stack=list(self.stack)
                    delegate.readonly_arrays=set(self.readonly_arrays)
                    try:
                        outcomes=(delegate.array_effect_declaration(node,env) if isinstance(node,a.Decl)
                                  else delegate.statement(node,env))
                    finally:
                        self.work=delegate.work
                        self.summary_attempts=delegate.summary_attempts
                        self.effect_reached.update(delegate.effect_reached)
                        self.effect_reached.update(name for name,_args in delegate.cache)
                    return outcomes
        if (isinstance(node,a.Decl) and isinstance(node.type,a.ArrayDecl)
                and isinstance(node.type.type,a.PtrDecl) and node.type.dim is not None
                and node.init is None and not node.type.dim_quals and not node.quals
                and not node.storage and not node.funcspec):
            # A fixed-size stack array of graph pointers (struct X *nodes[N]).
            # Cells are Ref values, exactly like the malloc'd array-of-Ref
            # case; only the declaration differs (dim proven, not counted
            # from an allocator call), heap=False so it is never freed.
            element_kind=self.type_names(node.type.type)
            if element_kind.startswith('ptr:record:') and element_kind[4:] in self.record_definitions:
                count=self.expr(node.type.dim,env)
                if count.low==count.high and 1<=count.low<=MAX_OBJECTS:
                    env[node.name]=s.Array((None,)*count.low,element_kind,False)
                    return [env],[]
        if isinstance(node,a.Decl) and isinstance(node.type,a.TypeDecl):
            try:
                struct_kind=self.scalar_type(node)
            except s.Unsupported:
                struct_kind=None
            if struct_kind is not None and struct_kind.startswith('record:') and struct_kind in self.record_definitions:
                # C.4: a plain, by-value struct local ("beside a stack
                # record"), named directly (struct X) or through a typedef
                # (X) -- scalar_type already resolves both identically to
                # how a pointer declaration resolves the same type. Its own
                # name carries the Ref identity that &name and .field read
                # through; free() on that identity is guarded below.
                if node.name in env:raise s.Unsupported('shadowed graph declaration')
                if node.init is not None:raise s.Unsupported('unsupported graph stack record initializer')
                if node.type.quals:raise s.Unsupported('qualified graph stack record')
                kind=struct_kind
                heap=env[HEAP]
                if len(heap.objects)>=MAX_OBJECTS:raise s.Unsupported('graph object capacity')
                site='stack:'+str(getattr(node,'coord',id(node)))
                index=len(heap.objects)
                env[node.name]=Ref('ptr:'+kind,index,False)
                env[HEAP]=Heap(heap.objects+(self.new_record(kind),),heap.sites+(site,))
                return [env],[]
        if isinstance(node,a.Decl) and isinstance(node.type,a.PtrDecl):
            if node.name in env:raise s.Unsupported('shadowed graph declaration')
            kind=self.scalar_type(node)
            delegated_source=(isinstance(node.init,a.ID)
                               and isinstance(env.get(node.init.name),(s.Array,s.PointerState,s.Slice)))
            if (not kind.startswith('ptr:record:') and not kind.startswith('ptr:ptr:')
                    and kind[4:] not in self.record_definitions
                    and ((isinstance(node.init,a.FuncCall) and isinstance(node.init.name,a.ID)
                          and node.init.name.name in s.ALLOCATORS)
                         or delegated_source)):
                # A plain scalar heap array (int*/char*/etc, never a graph
                # record) coexisting with graph pointers in the same
                # function, OR a plain pointer alias of one (e.g. a char*
                # read cursor over a char* buffer): delegate its whole
                # lifecycle -- allocation/aliasing, every indexed read/
                # write, and free() -- to the base engine's own
                # heap_declaration/Slice/Array machinery, unmodeled here
                # and unmodified by this delegation.
                return super().statement(node,env)
            if (kind.startswith('ptr:ptr:record:') and kind[8:] in self.record_definitions
                    and isinstance(node.init,a.FuncCall) and isinstance(node.init.name,a.ID)
                    and node.init.name.name=='malloc'):
                # A malloc'd array of graph pointers (T **stack = malloc(n *
                # sizeof *stack)): the cells are Ref values, not scalars, but
                # the base engine's own Array holds any cell value opaquely,
                # and GraphProof's own joined()/expr() overrides -- always
                # the active ones, since this is a GraphProof instance --
                # already know how to merge and read a Ref wherever one
                # lives, so indexed read/write and free() need no new code
                # beyond this declaration.
                if 'malloc' in env or 'malloc' in self.functions or node.init.args is None:
                    raise s.Unsupported('unsupported graph pointer array allocator')
                element_kind=kind[4:]
                count=self.record_allocation_count(node,node.init,element_kind,env)
                allocated,failed=dict(env),dict(env)
                allocated[node.name]=s.Array((None,)*count,element_kind,True)
                failed[node.name]=s.PointerState(element_kind,'null')
                return [allocated,failed],[]
            if (kind.startswith('ptr:ptr:record:') and kind[8:] in self.record_definitions
                    and node.init is not None):
                # A link cursor declaration (``struct X **tail = &head``).
                # Only an initializer evaluating to a cursor of exactly this
                # type binds one; every other ptr:ptr shape falls through to
                # the refusal below with its own label unchanged.
                try:
                    value=self.expr(node.init,env)
                except s.Unsupported:
                    value=None
                if isinstance(value,Cursor) and value.kind==kind:
                    env[node.name]=value
                    return [env],[]
            if (kind.startswith('ptr:record:') and isinstance(node.init,a.FuncCall)
                    and isinstance(node.init.name,a.ID) and node.init.name.name=='calloc'):
                # Record arrays use the base allocator's count parser; it
                # derives element count from sizeof(T) without dividing by a
                # compiler-dependent padded record width. GraphProof's
                # new_record/zero_record preserve pointer-member typing and
                # calloc's null initialization.
                return super().statement(node,env)
            if not kind.startswith('ptr:record:'):raise s.Unsupported('unsupported graph pointer kind')
            if isinstance(node.init,a.FuncCall) and isinstance(node.init.name,a.ID) and node.init.name.name=='malloc':
                if 'malloc' in env or 'malloc' in self.functions or node.init.args is None or len(node.init.args.exprs)!=1:
                    raise s.Unsupported('unsupported graph allocator')
                size=node.init.args.exprs[0]
                sized=False
                if isinstance(size,a.UnaryOp) and size.op=='sizeof':
                    if isinstance(size.expr,a.Typename):
                        sized=self.type_names(size.expr.type)==kind[4:]
                    elif (isinstance(size.expr,a.UnaryOp) and size.expr.op=='*'
                          and isinstance(size.expr.expr,a.ID) and size.expr.expr.name==node.name):
                        sized=True
                flexible=None
                if not sized:
                    member=self.flexible_member(kind[4:])
                    if member is not None:
                        flexible=self.flexible_allocation_count(size,kind[4:],member[1],env)
                        sized=flexible is not None
                if not sized:
                    raise s.Unsupported('graph allocation size not tied to pointed type')
                heap=env[HEAP]
                if len(heap.objects)>=MAX_OBJECTS:raise s.Unsupported('graph object capacity')
                site=str(getattr(node.init,'coord',id(node.init)))
                good,bad=dict(env),dict(env)
                good[node.name]=Ref(kind,len(heap.objects),self.pointee_const(node.type))
                good[HEAP]=Heap(heap.objects+(self.new_record(kind[4:],flexible),),heap.sites+(site,))
                bad[node.name]=Ref(kind,None,self.pointee_const(node.type))
                return [good,bad],[]
            if isinstance(node.init,a.FuncCall) and isinstance(node.init.name,a.ID) and node.init.name.name in self.functions:
                outcomes=self.invoke(node.init,env)
                result=[]
                for value,heap,_ in outcomes:
                    state=dict(env);state[HEAP]=heap
                    state[node.name]=self.convert(kind,value,self.pointee_const(node.type))
                    result.append(state)
                return result,[]
            if node.init is None:raise s.Unsupported('uninitialized graph pointer')
            if (isinstance(node.init,a.ArrayRef) and isinstance(node.init.subscript,a.UnaryOp)
                    and node.init.subscript.op in ('++','--','p++','p--')
                    and isinstance(node.init.subscript.expr,a.ID)):
                # A pointer decl whose initializer is one indexed read with a
                # pre/post inc/dec subscript (e.g. ``stack[--top]``), the same
                # shape the base engine's own scalar Decl handling desugars.
                # That desugar lives in the scalar branch only; replicate it
                # here rather than dropping to a bare expr() eval that can
                # never itself perform the ``--``/``++`` side effect.
                index=node.init.subscript.expr
                update=a.UnaryOp(node.init.subscript.op,index)
                if not node.init.subscript.op.startswith('p'):self.statement(update,env)
                value=self.expr(a.ArrayRef(node.init.name,index),env)
                if node.init.subscript.op.startswith('p'):self.statement(update,env)
            else:
                value=self.expr(node.init,env)
            env[node.name]=self.convert(kind,value,self.pointee_const(node.type))
            return [env],[]
        if isinstance(node,a.Decl) and isinstance(node.init,a.FuncCall) and isinstance(node.init.name,a.ID) and node.init.name.name in self.functions:
            kind=self.scalar_type(node)
            results=[]
            for value,heap,out_values in self.invoke(node.init,env):
                state={**env,**(out_values or {})};state[HEAP]=heap;state[node.name]=self.convert(kind,value)
                results.append(state)
            return results,[]
        if isinstance(node,a.FuncCall) and isinstance(node.name,a.ID):
            if node.name.name=='free':
                if 'free' in env or 'free' in self.functions or node.args is None or len(node.args.exprs)!=1:
                    raise s.Unsupported('unsupported graph free')
                if (isinstance(node.args.exprs[0],a.ID)
                        and isinstance(env.get(node.args.exprs[0].name),(s.Array,s.PointerState))):
                    # A delegated scalar heap array (see the Decl branch
                    # above), never a graph object: its own free() lifecycle
                    # is the base engine's, unmodified by graph semantics.
                    return super().statement(node,env)
                ref=self.expr(node.args.exprs[0],env)
                if not isinstance(ref,Ref):raise s.Unsupported('invalid graph free')
                if ref.index is None:return [env],[]
                if self._stack_backed(ref,env):
                    raise s.Unsupported('free of a stack graph record')
                self.graph_record(ref,env)
                if ref.readonly:raise s.Unsupported('const graph free')
                objects=list(env[HEAP].objects);objects[ref.index]=None
                env[HEAP]=Heap(tuple(objects),env[HEAP].sites)
                return [env],[]
            if node.name.name in self.functions:
                return [{**env,HEAP:heap,**(out_values or {})}
                        for _,heap,out_values in self.invoke(node,env,value_required=False)],[]
        if (isinstance(node,a.Return) and isinstance(node.expr,a.FuncCall) and isinstance(node.expr.name,a.ID)
                and node.expr.name.name in self.functions):
            # `return helper(...)` on one of this unit's own functions: the
            # same declaration-form desugar the base engine applies to an
            # array-effect helper, run here so the declaration reaches this
            # engine's own call dispatch (the disjoint-array delegate for a
            # numeric-array helper, the pointer/scalar declaration sites for
            # a graph helper, allocating ones included) and the follow-up
            # return stays graph-shaped.
            function=self.functions[node.expr.name.name]
            if isinstance(function.decl.type.type,a.TypeDecl) and self.type_names(function.decl.type.type)=='void':
                raise s.Unsupported('value returned from void helper')
            return self.effect_result_statement(node.expr,function,lambda name:a.Return(a.ID(name)),env)
        if (isinstance(node,a.Assignment) and node.op=='=' and isinstance(node.lvalue,a.StructRef)
                and isinstance(node.rvalue,a.FuncCall) and isinstance(node.rvalue.name,a.ID)
                and node.rvalue.name.name in self.functions):
            # `r->left = helper(...)`: the helper is a full expression
            # sequenced before the store (C11 6.5.16), so exactly
            # `T tmp = helper(...); r->left = tmp;` -- the field store of a
            # named local the graph engine already models.
            function=self.functions[node.rvalue.name.name]
            if isinstance(function.decl.type.type,a.TypeDecl) and self.type_names(function.decl.type.type)=='void':
                raise s.Unsupported('value assigned from void helper')
            return self.effect_result_statement(
                node.rvalue,function,lambda name,lvalue=node.lvalue:a.Assignment('=',lvalue,a.ID(name)),env)
        if isinstance(node,a.Return):
            typ=self.functions[self.stack[-1]].decl.type.type
            kind=self.type_names(typ)
            value=self.value('int',0,0) if kind=='void' and node.expr is None else self.convert(kind,self.expr(node.expr,env),self.pointee_const(typ))
            if len(self.graph_returns)>=s.MAX_SUMMARIES:raise s.Unsupported('graph return capacity')
            self.graph_returns.append((value,env[HEAP],self.out_values(env)))
            return [],[]
        if isinstance(node,a.For) and isinstance(node.next,a.Assignment):
            if not isinstance(node.init,a.DeclList) or len(node.init.decls)!=1:
                raise s.Unsupported('unsupported graph traversal initializer')
            decl=node.init.decls[0]
            if not isinstance(decl.type,a.PtrDecl):raise s.Unsupported('unsupported graph traversal type')
            states,_=self.statement(decl,dict(env))
            if len(states)!=1:raise s.Unsupported('ambiguous graph traversal start')
            exits,values=self.loop(node.cond,node.stmt,node.next,states[0])
            for state in exits:state.pop(decl.name,None)
            return exits,values
        return super().statement(node,env)
