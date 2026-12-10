#!/usr/bin/env python3
"""Smart-contract oracle (Phase 0): pinned solc + offline py-evm + bytecode analyser.

Defensive/offline only: no network, no RPC, no fork. Fails closed when the
pinned solc binary is missing or its sha256 differs from SHA256SUMS.
Run with the sc-oracle venv python (needs py-evm).  CLI: compile|disasm|analyse|selector.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

SOLC_DIR = Path(os.environ.get("SC_ORACLE_SOLC_DIR", "/home/user/sc-oracle/solc"))
SOLC_VERSIONS = ("0.4.26", "0.5.17", "0.6.12", "0.7.6", "0.8.19", "0.8.24", "0.8.28")


class OracleError(RuntimeError):
    """Fail-closed error: the oracle cannot give a trustworthy answer."""


def default_evm_version(version: str) -> str:
    major_minor = tuple(int(x) for x in version.split(".")[:2])
    if major_minor <= (0, 4):
        return "byzantium"   # 0.4.x does not know petersburg
    if major_minor <= (0, 5):
        return "petersburg"
    if major_minor <= (0, 7):
        return "istanbul"
    return "london"  # avoids PUSH0 (0.8.20+ default shanghai)


def solc_sha(version: str) -> str:
    """Verify the binary against SHA256SUMS; return its hex digest or raise."""
    binary = SOLC_DIR / f"solc-{version}"
    sums = SOLC_DIR / "SHA256SUMS"
    if not binary.is_file() or not sums.is_file():
        raise OracleError(f"solc {version} or SHA256SUMS missing in {SOLC_DIR}")
    expected = {}
    for line in sums.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2:
            expected[parts[1].lstrip("*")] = parts[0]
    want = expected.get(binary.name)
    if not want:
        raise OracleError(f"no pinned sha256 for {binary.name}")
    got = hashlib.sha256(binary.read_bytes()).hexdigest()
    if got != want:
        raise OracleError(f"sha256 mismatch for {binary.name}: {got} != {want}")
    return got


@dataclass
class Compiled:
    name: str
    creation: bytes
    runtime: bytes
    abi: list
    storage_layout: dict | None
    receipt: dict = field(default_factory=dict)


def compile(source: str, version: str, optimizer_runs: int | None = None,
            evm_version: str | None = None, contract: str | None = None,
            timeout: float = 60.0) -> dict[str, Compiled]:
    """Compile one source file with the pinned solc; returns {contract_name: Compiled}."""
    sha = solc_sha(version)  # fail closed before executing anything
    evm_version = evm_version or default_evm_version(version)
    settings: dict = {
        "optimizer": {"enabled": optimizer_runs is not None},
        "evmVersion": evm_version,
        "outputSelection": {"*": {"*": ["abi", "evm.bytecode.object", "evm.deployedBytecode.object"]}},
    }
    if optimizer_runs is not None:
        settings["optimizer"]["runs"] = optimizer_runs
    major_minor = tuple(int(x) for x in version.split(".")[:2])
    if major_minor >= (0, 6):   # metadata.bytecodeHash is a 0.6+ setting (0.5.17 rejects it)
        settings["metadata"] = {"bytecodeHash": "none"}
    if major_minor >= (0, 5):  # storageLayout needs >= 0.5.13
        settings["outputSelection"]["*"]["*"].append("storageLayout")
    inp = {"language": "Solidity", "sources": {"in.sol": {"content": source}}, "settings": settings}
    try:
        proc = subprocess.run([str(SOLC_DIR / f"solc-{version}"), "--standard-json"],
                              input=json.dumps(inp), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise OracleError("solc timeout") from exc
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise OracleError(f"solc produced no JSON: {proc.stderr[:300]}") from exc
    errs = [e for e in out.get("errors", []) if e.get("severity") == "error"]
    if errs:
        raise OracleError("; ".join(e.get("formattedMessage", e.get("message", "?")) for e in errs)[:1500])
    receipt = {"solc_sha256": sha, "solc_version": version, "optimizer_runs": optimizer_runs,
               "evm_version": evm_version, "bytecode_hash": "none" if major_minor >= (0, 6) else "n/a",
               "source_sha256": hashlib.sha256(source.encode()).hexdigest()}
    res = {}
    for name, c in out.get("contracts", {}).get("in.sol", {}).items():
        if contract and name != contract:
            continue
        rt = bytes.fromhex(c["evm"]["deployedBytecode"]["object"])
        cr = bytes.fromhex(c["evm"]["bytecode"]["object"])
        r = dict(receipt, creation_sha256=hashlib.sha256(cr).hexdigest(),
                 runtime_sha256=hashlib.sha256(rt).hexdigest())
        res[name] = Compiled(name, cr, rt, c.get("abi", []), c.get("storageLayout"), r)
    if contract and contract not in res:
        raise OracleError(f"contract {contract} not found")
    return res


# ---------------------------------------------------------------- executor
def keccak(data: bytes) -> bytes:
    from eth_hash.auto import keccak as k
    return k(data)


def selector(signature: str) -> bytes:
    return keccak(signature.encode())[:4]


def _vm_class(evm_version: str):
    from eth.vm import forks
    table = {"byzantium": forks.ByzantiumVM, "constantinople": forks.ConstantinopleVM,
             "petersburg": forks.PetersburgVM, "istanbul": forks.IstanbulVM, "berlin": forks.BerlinVM,
             "london": forks.LondonVM, "paris": forks.ParisVM, "shanghai": forks.ShanghaiVM}
    if evm_version not in table:
        raise OracleError(f"unsupported fork {evm_version}")
    return table[evm_version]


class _Timeout(Exception):
    pass


@dataclass
class CallResult:
    success: bool
    returndata: bytes
    revert_data: bytes
    gas_used: int
    logs: list  # (address, [topics], data)
    storage_diff: dict  # {address_hex: {slot: (old, new)}}
    error: str = ""
    opcode_trace: list = field(default_factory=list)
    opcode_trace_truncated: bool = False


def result_receipt(result: CallResult) -> dict:
    """Serialize the externally observable result for a bounded oracle trace."""
    return {
        "success": result.success,
        "returndata": "0x" + result.returndata.hex(),
        "revert_data": "0x" + result.revert_data.hex(),
        "gas_used": result.gas_used,
        "logs": [{"address": a, "topics": ["0x" + t.hex() for t in topics],
                   "data": "0x" + data.hex()} for a, topics, data in result.logs],
        "storage_diff": {
            address: {str(slot): [old, new] for slot, (old, new) in slots.items()}
            for address, slots in result.storage_diff.items()
        },
        "error": result.error,
        "opcode_trace": result.opcode_trace,
        "opcode_trace_truncated": result.opcode_trace_truncated,
    }


def execute_trace(evm, steps: list[dict], *, max_steps: int = 32,
                  max_calldata: int = 4096, max_value: int = 10**24,
                  max_returndata: int = 1 << 20, max_code_size: int = 24_576,
                  max_opcode_trace: int = 4096) -> dict:
    """Run a bounded sequence of sandbox calls and return replayable receipts.

    A trace is deliberately a sequence of calls rather than a free-form RPC
    request: callers supply only hex calldata, numeric sandbox identities and
    values.  This keeps the admission surface offline and makes vulnerable /
    fixed comparisons deterministic.
    """
    if len(steps) > max_steps:
        raise OracleError(f"trace has {len(steps)} steps; limit is {max_steps}")
    if max_opcode_trace <= 0:
        raise OracleError("opcode trace limit must be positive")
    receipts = []
    for number, step in enumerate(steps):
        if not isinstance(step, dict) or "to" not in step:
            raise OracleError(f"trace step {number} needs a sandbox address")
        address_text = step["to"]
        if not isinstance(address_text, str):
            raise OracleError(f"trace step {number} address must be hex")
        try:
            to = bytes.fromhex(address_text[2:] if address_text.startswith("0x") else address_text)
        except ValueError as exc:
            raise OracleError(f"trace step {number} has invalid address") from exc
        if len(to) != 20:
            raise OracleError(f"trace step {number} address must be 20 bytes")
        try:
            raw_caller = step.get("caller", "0xca11")
            caller_n = raw_caller if isinstance(raw_caller, int) else int(raw_caller, 0)
        except (TypeError, ValueError) as exc:
            raise OracleError(f"trace step {number} caller must be an integer") from exc
        if caller_n < 0 or caller_n >= 1 << 160:
            raise OracleError(f"trace step {number} caller is outside address range")
        caller = EVM.addr(caller_n)
        calldata = step.get("calldata", "0x")
        if not isinstance(calldata, str):
            raise OracleError(f"trace step {number} calldata must be hex")
        try:
            data = bytes.fromhex(calldata[2:] if calldata.startswith("0x") else calldata)
        except ValueError as exc:
            raise OracleError(f"trace step {number} has invalid calldata") from exc
        if len(data) > max_calldata:
            raise OracleError(f"trace step {number} calldata exceeds {max_calldata} bytes")
        try:
            value = int(step.get("value", 0))
        except (TypeError, ValueError) as exc:
            raise OracleError(f"trace step {number} value must be an integer") from exc
        if value < 0 or value > max_value:
            raise OracleError(f"trace step {number} value exceeds sandbox limit")
        code = evm.state.get_code(to)
        if len(code) > max_code_size:
            raise OracleError(f"trace step {number} runtime exceeds {max_code_size} bytes")
        caller_balance_before = evm.state.get_balance(caller)
        target_balance_before = evm.state.get_balance(to)
        result = evm.call(to, data, value=value, caller=caller, trace=True,
                          trace_limit=max_opcode_trace)
        if len(result.returndata) > max_returndata or len(result.revert_data) > max_returndata:
            raise OracleError(f"trace step {number} returndata exceeds {max_returndata} bytes")
        code_analysis = analyse(code) if code else {"empty_code": True}
        caller_balance_after = evm.state.get_balance(caller)
        target_balance_after = evm.state.get_balance(to)
        receipts.append({"step": number, "to": "0x" + to.hex(), "caller": "0x" + caller.hex(),
                         "calldata": "0x" + data.hex(), "value": value,
                         "runtime_sha256": hashlib.sha256(code).hexdigest(),
                         "block_context": dict(evm.block_context),
                         "balance_before": {"caller": caller_balance_before, "target": target_balance_before},
                         "balance_after": {"caller": caller_balance_after, "target": target_balance_after},
                         "balance_delta": {"caller": caller_balance_after - caller_balance_before,
                                           "target": target_balance_after - target_balance_before},
                         "code_analysis": code_analysis,
                         "result": result_receipt(result)})
    return {"steps": receipts, "step_count": len(receipts)}


def compare_exploit_traces(vulnerable: dict, fixed: dict, *, require_vulnerable_success: bool = True) -> dict:
    """Check a pair of already-replayed traces for a defensive repair sample.

    The vulnerable trace must demonstrate the intended state-changing effect;
    the fixed trace must not reproduce that effect.  Functional checks are
    supplied separately by the generator and remain explicit receipts.
    """
    v_steps, f_steps = vulnerable.get("steps", []), fixed.get("steps", [])
    if len(v_steps) != len(f_steps):
        raise OracleError("vulnerable and fixed traces must have equal length")
    for number, (v_step, f_step) in enumerate(zip(v_steps, f_steps)):
        fields = ("to", "caller", "calldata", "value")
        if any(v_step.get(field) != f_step.get(field) for field in fields):
            raise OracleError(f"vulnerable and fixed traces differ at step {number}")
    v_success = [s["result"]["success"] for s in v_steps]
    f_success = [s["result"]["success"] for s in f_steps]
    v_diffs = [s["result"]["storage_diff"] for s in v_steps]
    f_diffs = [s["result"]["storage_diff"] for s in f_steps]
    demonstrated = any(v_diffs)
    blocked = any(v and not f for v, f in zip(v_success, f_success)) or any(
        vd and not fd for vd, fd in zip(v_diffs, f_diffs))
    if require_vulnerable_success and not (any(v_success) and demonstrated):
        raise OracleError("vulnerable trace does not demonstrate a successful state change")
    if not blocked:
        raise OracleError("fixed trace reproduces the vulnerable effect")
    return {"vulnerable_success": any(v_success), "vulnerable_state_change": demonstrated,
            "fixed_blocks_effect": True, "steps": len(v_steps)}


class EVM:
    """Single-state offline EVM. Not thread safe; timeouts use SIGALRM (main thread)."""

    def __init__(self, evm_version: str = "london", gas_limit: int = 10_000_000,
                 timeout: float = 20.0, timestamp: int = 1, chain_id: int = 1):
        from eth.chains.base import MiningChain
        from eth.db.atomic import AtomicDB
        if timestamp < 0 or chain_id <= 0:
            raise OracleError("invalid deterministic block context")
        klass = MiningChain.configure(__name__="OracleChain", vm_configuration=((0, _vm_class(evm_version)),), chain_id=chain_id)
        chain = klass.from_genesis(AtomicDB(), {"difficulty": 0, "gas_limit": 30_000_000, "timestamp": timestamp})
        self.state = chain.get_vm().state
        self.evm_version, self.gas_limit, self.timeout = evm_version, gas_limit, timeout
        self.block_context = {"timestamp": timestamp, "chain_id": chain_id, "gas_limit": 30_000_000}
        self._nonces: dict[bytes, int] = {}

    @staticmethod
    def addr(n: int) -> bytes:
        return n.to_bytes(20, "big")

    def fund(self, who: bytes, wei: int) -> None:
        self.state.set_balance(who, wei)

    def _run(self, message, is_create: bool, origin: bytes, trace: bool = False,
             trace_limit: int = 4096) -> CallResult:
        from eth.vm.transaction_context import BaseTransactionContext
        st = self.state
        writes: dict = {}
        orig_set = st.set_storage

        def spy(address, slot, value):
            writes.setdefault((bytes(address), slot), st.get_storage(address, slot))
            return orig_set(address, slot, value)

        st.set_storage = spy
        opcode_trace: list[dict] = []
        opcode_trace_truncated = False
        original_opcodes = None
        if trace:
            original_opcodes = st.computation_class.opcodes
            wrapped = {}
            for code, opcode in original_opcodes.items():
                class TracedOpcode:
                    def __init__(self, inner, op_code):
                        self.inner, self.op_code = inner, op_code
                        self.mnemonic = inner.mnemonic
                    def __call__(self, computation):
                        nonlocal opcode_trace_truncated
                        if len(opcode_trace) < trace_limit:
                            depth = 0
                            parent = getattr(computation, "parent_computation", None)
                            while parent is not None and depth < 64:
                                depth += 1
                                parent = getattr(parent, "parent_computation", None)
                            opcode_trace.append({"pc": max(0, computation.code.program_counter - 1),
                                                 "opcode": self.op_code, "mnemonic": self.mnemonic,
                                                 "stack_depth": len(computation._stack),
                                                 "call_depth": depth,
                                                 "gas_remaining": computation.get_gas_remaining()})
                        else:
                            opcode_trace_truncated = True
                        return self.inner(computation=computation)
                wrapped[code] = TracedOpcode(opcode, code)
            st.computation_class.opcodes = wrapped
        ctx = BaseTransactionContext(gas_price=0, origin=origin)
        old = signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(_Timeout()))
        signal.setitimer(signal.ITIMER_REAL, self.timeout)
        snapshot = st.snapshot()
        try:
            comp = st.computation_class.apply_create_message(st, message, ctx) if is_create \
                else st.computation_class.apply_message(st, message, ctx)
        except _Timeout:
            st.revert(snapshot)
            return CallResult(False, b"", b"", self.gas_limit, [], {}, "timeout", opcode_trace,
                              opcode_trace_truncated)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
            st.set_storage = orig_set
            if original_opcodes is not None:
                st.computation_class.opcodes = original_opcodes
        ok = comp.is_success
        diff: dict = {}
        if ok:
            st.commit(snapshot)
            for (a, slot), before in writes.items():
                now = st.get_storage(a, slot)
                if now != before:
                    diff.setdefault("0x" + a.hex(), {})[slot] = (before, now)
        else:
            st.revert(snapshot)
        reverted = comp.is_error and type(comp.error).__name__ == "Revert"
        logs = [("0x" + bytes(a).hex(), list(t), d) for a, t, d in comp.get_log_entries()] if ok else []
        return CallResult(ok, comp.output if ok and not is_create else b"",
                          comp.output if reverted else b"", self.gas_limit - comp.get_gas_remaining(),
                          logs, diff, "" if ok else type(comp.error).__name__, opcode_trace,
                          opcode_trace_truncated)

    def deploy(self, creation: bytes, deployer: bytes = None, value: int = 0, args: bytes = b""):
        """Returns (contract_address, CallResult). address None on failure."""
        from eth.vm.message import Message
        from eth._utils.address import generate_contract_address
        deployer = deployer or self.addr(0xD0)
        nonce = self._nonces.get(deployer, 0)
        self._nonces[deployer] = nonce + 1
        new = generate_contract_address(deployer, nonce)
        msg = Message(gas=self.gas_limit, to=b"", sender=deployer, value=value, data=b"",
                      code=creation + args, create_address=new)
        res = self._run(msg, True, deployer)
        return (new if res.success else None), res

    def call(self, to: bytes, calldata: bytes = b"", value: int = 0, caller: bytes = None,
             trace: bool = False, trace_limit: int = 4096) -> CallResult:
        from eth.vm.message import Message
        caller = caller or self.addr(0xCA11)
        msg = Message(gas=self.gas_limit, to=to, sender=caller, value=value, data=calldata,
                      code=self.state.get_code(to))
        return self._run(msg, False, caller, trace=trace, trace_limit=trace_limit)


def abi_word(x: int) -> bytes:
    return (x % (1 << 256)).to_bytes(32, "big")


# ---------------------------------------------------------------- analyser
OPS = {0x00: "STOP", 0x01: "ADD", 0x02: "MUL", 0x03: "SUB", 0x04: "DIV", 0x05: "SDIV", 0x06: "MOD", 0x07: "SMOD",
       0x08: "ADDMOD", 0x09: "MULMOD", 0x0A: "EXP", 0x0B: "SIGNEXTEND", 0x10: "LT", 0x11: "GT", 0x12: "SLT",
       0x13: "SGT", 0x14: "EQ", 0x15: "ISZERO", 0x16: "AND", 0x17: "OR", 0x18: "XOR", 0x19: "NOT", 0x1A: "BYTE",
       0x1B: "SHL", 0x1C: "SHR", 0x1D: "SAR", 0x20: "SHA3", 0x30: "ADDRESS", 0x31: "BALANCE", 0x32: "ORIGIN",
       0x33: "CALLER", 0x34: "CALLVALUE", 0x35: "CALLDATALOAD", 0x36: "CALLDATASIZE", 0x37: "CALLDATACOPY",
       0x38: "CODESIZE", 0x39: "CODECOPY", 0x3A: "GASPRICE", 0x3B: "EXTCODESIZE", 0x3C: "EXTCODECOPY",
       0x3D: "RETURNDATASIZE", 0x3E: "RETURNDATACOPY", 0x3F: "EXTCODEHASH", 0x40: "BLOCKHASH", 0x41: "COINBASE",
       0x42: "TIMESTAMP", 0x43: "NUMBER", 0x44: "DIFFICULTY", 0x45: "GASLIMIT", 0x46: "CHAINID", 0x47: "SELFBALANCE",
       0x48: "BASEFEE", 0x50: "POP", 0x51: "MLOAD", 0x52: "MSTORE", 0x53: "MSTORE8", 0x54: "SLOAD", 0x55: "SSTORE",
       0x56: "JUMP", 0x57: "JUMPI", 0x58: "PC", 0x59: "MSIZE", 0x5A: "GAS", 0x5B: "JUMPDEST", 0x5F: "PUSH0",
       0xF0: "CREATE", 0xF1: "CALL", 0xF2: "CALLCODE", 0xF3: "RETURN", 0xF4: "DELEGATECALL", 0xF5: "CREATE2",
       0xFA: "STATICCALL", 0xFD: "REVERT", 0xFE: "INVALID", 0xFF: "SELFDESTRUCT"}
for _i in range(32):
    OPS[0x60 + _i] = f"PUSH{_i + 1}"
for _i in range(16):
    OPS[0x80 + _i] = f"DUP{_i + 1}"
    OPS[0x90 + _i] = f"SWAP{_i + 1}"
for _i in range(5):
    OPS[0xA0 + _i] = f"LOG{_i}"
# (pops, pushes) for the generic stack model
EFFECT = {"STOP": (0, 0), "ADDMOD": (3, 1), "MULMOD": (3, 1), "SHA3": (2, 1), "CALLDATACOPY": (3, 0),
          "CODECOPY": (3, 0), "EXTCODECOPY": (4, 0), "RETURNDATACOPY": (3, 0), "POP": (1, 0), "MSTORE": (2, 0),
          "MSTORE8": (2, 0), "SSTORE": (2, 0), "JUMP": (1, 0), "JUMPI": (2, 0), "JUMPDEST": (0, 0), "RETURN": (2, 0),
          "REVERT": (2, 0), "CREATE": (3, 1), "CREATE2": (4, 1), "CALL": (7, 1), "CALLCODE": (7, 1),
          "DELEGATECALL": (6, 1), "STATICCALL": (6, 1), "SELFDESTRUCT": (1, 0), "INVALID": (0, 0)}
for _n in ("ADD MUL SUB DIV SDIV MOD SMOD EXP SIGNEXTEND LT GT SLT SGT EQ AND OR XOR BYTE SHL SHR SAR").split():
    EFFECT[_n] = (2, 1)
for _n in "ISZERO NOT BALANCE CALLDATALOAD EXTCODESIZE EXTCODEHASH BLOCKHASH MLOAD SLOAD".split():
    EFFECT[_n] = (1, 1)
for _n in ("ADDRESS ORIGIN CALLER CALLVALUE CALLDATASIZE CODESIZE GASPRICE RETURNDATASIZE COINBASE TIMESTAMP NUMBER "
           "DIFFICULTY GASLIMIT CHAINID SELFBALANCE BASEFEE PC MSIZE GAS PUSH0").split():
    EFFECT[_n] = (0, 1)
for _i in range(5):
    EFFECT[f"LOG{_i}"] = (2 + _i, 0)

TERMINATORS = {"STOP", "RETURN", "REVERT", "INVALID", "SELFDESTRUCT", "JUMP"}
STATE_WRITE = {"SSTORE", "CREATE", "CREATE2", "CALL", "CALLCODE", "DELEGATECALL", "SELFDESTRUCT",
               "LOG0", "LOG1", "LOG2", "LOG3", "LOG4"}
STATE_READ = {"SLOAD", "BALANCE", "SELFBALANCE", "ADDRESS", "ORIGIN", "CALLER", "CALLVALUE", "GASPRICE",
              "EXTCODESIZE", "EXTCODEHASH", "EXTCODECOPY", "BLOCKHASH", "COINBASE", "TIMESTAMP", "NUMBER",
              "DIFFICULTY", "GASLIMIT", "CHAINID", "BASEFEE", "STATICCALL"}
SITE_OPS = {"CALL", "DELEGATECALL", "CALLCODE", "SELFDESTRUCT", "CREATE2", "CREATE", "STATICCALL"}


def disassemble(code: bytes) -> list[tuple[int, str, int | None]]:
    """[(pc, mnemonic, push_value|None)], skipping PUSH immediate data."""
    out, pc = [], 0
    while pc < len(code):
        op = code[pc]
        name = OPS.get(op, f"UNKNOWN_{op:02x}")
        if 0x60 <= op <= 0x7F:
            n = op - 0x5F
            out.append((pc, name, int.from_bytes(code[pc + 1:pc + 1 + n].ljust(n, b"\0"), "big")))
            pc += 1 + n
        else:
            out.append((pc, name, None))
            pc += 1
    return out


def _blocks(ins):
    """Split into basic blocks keyed by start index; returns (blocks, pc->block index map)."""
    blocks, cur = [], []
    for i in ins:
        if i[1] == "JUMPDEST" and cur:
            blocks.append(cur)
            cur = []
        cur.append(i)
        if i[1] in TERMINATORS or i[1] == "JUMPI":
            blocks.append(cur)
            cur = []
    if cur:
        blocks.append(cur)
    return blocks


def _entry_has_callvalue(ins, idx, tgt, jumpdests, budget=24) -> bool:
    """Walk linearly from a function entry (following `PUSH dest JUMP`) looking for the CALLVALUE guard."""
    k = idx.get(tgt) if tgt is not None else None
    while k is not None and budget > 0 and k < len(ins):
        pc, n, v = ins[k]
        if n == "CALLVALUE" and "ISZERO" in [x[1] for x in ins[k + 1:k + 3]]:
            return True
        if n in ("REVERT", "RETURN", "STOP", "SSTORE", "SLOAD", "CALLDATALOAD", "SHA3"):
            return False
        if n == "JUMP" and k and ins[k - 1][2] in jumpdests:
            k = idx.get(ins[k - 1][2])
        else:
            k += 1
        budget -= 1
    return False


def analyse(runtime: bytes) -> dict:
    ins = disassemble(runtime)
    jumpdests = {pc for pc, n, _ in ins if n == "JUMPDEST"}
    blocks = _blocks(ins)
    start = {b[0][0]: k for k, b in enumerate(blocks)}
    # selectors: PUSH4 within two ops of an EQ (GT/LT pivots of binary search are skipped);
    # target = first PUSH of a jumpdest after the EQ. Limitation: PUSH1-3 selectors (leading zero bytes)
    # are not recognised by this PUSH4-only rule.
    selectors: dict[int, int | None] = {}
    for k, (pc, name, val) in enumerate(ins):
        if name != "PUSH4":
            continue
        window = [x[1] for x in ins[k + 1:k + 3]]
        if "EQ" not in window or any(w in ("GT", "LT") for w in window[:window.index("EQ")]):
            continue
        tgt = None
        for x in ins[k + 1:k + 8]:
            if x[1].startswith("PUSH") and x[2] in jumpdests:
                tgt = x[2]
                break
        selectors.setdefault(val, tgt)
    # per-selector reachable region (constants that are jumpdests are followed; over-approximate)
    funcs = {}
    start_idx = {pc: k for k, (pc, _, _) in enumerate(ins)}
    for sel, tgt in selectors.items():
        seen, work, ops, size = set(), [tgt] if tgt is not None else [], [], 0
        while work and size < 4000:
            s = work.pop()
            if s in seen or s not in start:
                continue
            seen.add(s)
            blk = blocks[start[s]]
            size += len(blk)
            for pc, n, v in blk:
                ops.append((pc, n))
                # tags are PUSH2 (PUSH1 only in tiny code); only trust them in blocks that end in a jump,
                # which avoids following coincidental constants such as PUSH1 0xe0 (shift amounts).
                if (n == "PUSH2" or (n == "PUSH1" and len(runtime) < 256)) and v in jumpdests \
                        and blk[-1][1] in ("JUMP", "JUMPI") and v not in seen:
                    work.append(v)
            if blk[-1][1] in ("JUMPI",) or blk[-1][1] not in TERMINATORS:
                nxt = blk[-1][0] + 1 + (int(blk[-1][1][4:]) if blk[-1][1].startswith("PUSH") else 0)
                work.append(nxt)
        names = {n for _, n in ops}
        guarded = _entry_has_callvalue(ins, start_idx, tgt, jumpdests)
        writes = bool(names & STATE_WRITE)
        reads = bool(names & (STATE_READ - {"CALLVALUE"}))
        if not guarded:
            mut = "payable"
        elif writes:
            mut = "nonpayable"
        else:
            mut = "view" if reads else "pure"
        funcs["0x%08x" % sel] = {"target": tgt, "mutability": mut, "writes_state": writes,
                                 "payable": not guarded}
    # SSTORE slot resolution via per-block constant propagation
    literal, dynamic = set(), 0
    for blk in blocks:
        stack: list = []

        def pop():
            return stack.pop() if stack else None
        for pc, n, v in blk:
            if n.startswith("PUSH"):
                stack.append(v)
            elif n == "PUSH0":
                stack.append(0)
            elif n.startswith("DUP"):
                d = int(n[3:])
                stack.append(stack[-d] if len(stack) >= d else None)
            elif n.startswith("SWAP"):
                d = int(n[4:])
                if len(stack) > d:
                    stack[-1], stack[-1 - d] = stack[-1 - d], stack[-1]
                else:
                    stack[:] = [None] * (d + 1)
            else:
                pops, pushes = EFFECT.get(n, (0, 0))
                if n == "SSTORE":
                    slot = stack[-1] if stack else None
                    if isinstance(slot, int):
                        literal.add(slot)
                    else:
                        dynamic += 1
                for _ in range(pops):
                    pop()
                if pushes:
                    stack.append(None)
    sites = [{"pc": pc, "op": n} for pc, n, _ in ins if n in SITE_OPS]
    return {"selectors": sorted(selectors), "functions": funcs,
            "sstore_literal_slots": sorted(literal), "sstore_dynamic_or_unresolved": dynamic,
            "call_sites": sites, "has_delegatecall": any(s["op"] == "DELEGATECALL" for s in sites),
            "has_selfdestruct": any(s["op"] == "SELFDESTRUCT" for s in sites),
            "has_create2": any(s["op"] == "CREATE2" for s in sites),
            "sstore_pcs": [pc for pc, n, _ in ins if n == "SSTORE"],
            "callvalue_global_guard": "CALLVALUE" in [n for _, n, _ in ins[:8]]}


def _canon(t: dict) -> str:
    if t["type"] == "tuple":
        return "(" + ",".join(_canon(c) for c in t["components"]) + ")" + t["type"][5:]
    if t["type"].startswith("tuple"):
        return "(" + ",".join(_canon(c) for c in t["components"]) + ")" + t["type"][5:]
    return t["type"]


def abi_signatures(abi: list) -> dict:
    """{'0xsel': {'sig': 'f(uint256)', 'mutability': ...}} from a solc ABI."""
    out = {}
    for e in abi:
        if e.get("type") != "function":
            continue
        sig = e["name"] + "(" + ",".join(_canon(i) for i in e["inputs"]) + ")"
        mut = e.get("stateMutability") or ("payable" if e.get("payable") else
                                           "view" if e.get("constant") else "nonpayable")
        out["0x" + selector(sig).hex()] = {"sig": sig, "mutability": mut}
    return out


def cross_check(runtime: bytes, abi: list) -> dict:
    """Compare analyser selectors/mutability with solc's ABI. Mutability mismatches are reported, not hidden."""
    a, ref = analyse(runtime), abi_signatures(abi)
    got = set(a["functions"])
    want = set(ref)
    mism = {s: {"abi": ref[s]["mutability"], "analysed": a["functions"][s]["mutability"]}
            for s in got & want if ref[s]["mutability"] != a["functions"][s]["mutability"]}
    return {"missing_selectors": sorted(want - got), "extra_selectors": sorted(got - want),
            "mutability_mismatch": mism, "ok": got == want and not mism}


# ---------------------------------------------------------------- CLI
def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("source"); c.add_argument("--solc", required=True)
    c.add_argument("--runs", type=int); c.add_argument("--evm-version")
    a = sub.add_parser("analyse")
    a.add_argument("runtime_hex")
    d = sub.add_parser("disasm")
    d.add_argument("runtime_hex")
    s = sub.add_parser("selector")
    s.add_argument("signature")
    args = p.parse_args(argv)
    try:
        if args.cmd == "compile":
            res = compile(Path(args.source).read_text(), args.solc, args.runs, args.evm_version)
            print(json.dumps({n: {"runtime": c.runtime.hex(), "creation": c.creation.hex(), "abi": c.abi,
                                  "storageLayout": c.storage_layout, "receipt": c.receipt} for n, c in res.items()}, indent=1))
        elif args.cmd == "analyse":
            print(json.dumps(analyse(bytes.fromhex(args.runtime_hex.removeprefix("0x"))), indent=1))
        elif args.cmd == "disasm":
            for pc, n, v in disassemble(bytes.fromhex(args.runtime_hex.removeprefix("0x"))):
                print(f"{pc:05x} {n}" + (f" 0x{v:x}" if v is not None else ""))
        else:
            print("0x" + selector(args.signature).hex())
    except OracleError as exc:
        print(f"ORACLE FAIL-CLOSED: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
