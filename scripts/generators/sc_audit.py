#!/usr/bin/env python3
"""Smart-contract audit generators (track smart_contract_native, families 1 and 2).

Families:
  defect-id : a small synthetic Solidity contract is shown; answer is the seeded defect class or `none`
              (near-miss safe variants are labelled `none`).
  repair    : a defective contract is shown; answer is the corrected function/modifier source.

Every row is admitted only if the offline py-evm (via scripts/verifiers/evm_oracle.py, pinned solc) actually
reproduces BOTH outcomes of a regression test written as calls on the EVM:
  - vulnerable variant: the defect is observable, the normal-behaviour tests pass;
  - fixed variant: the same defect test shows no defect, the normal-behaviour tests pass.
For repair rows the fixed side is the shown answer applied to the shown source and recompiled.
Toy in-corpus contracts only: no real-chain addresses, no RPC, no network, no mainnet fork.

Run with the sc-oracle venv (needs py-evm):
  PYTHONPATH=/home/user/sc-oracle/evm-venv/lib/python3.12/site-packages:/usr/lib/python3/dist-packages \
  /home/user/sc-oracle/evm-venv/bin/python scripts/generators/sc_audit.py --seed 20261010 --outdir ~/cmqwen-families-new
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "verifiers"))
import evm_oracle as eo  # noqa: E402

FAMILIES = ("defect-id", "repair")
VERSIONS = ("0.6.12", "0.7.6", "0.8.24")
CORPUS = "sc-audit-v1"
CLASSES = ("missing-access-check", "unchecked-call-result", "reentrancy-ordering", "integer-wrap",
           "tx-origin-auth", "unprotected-initialiser", "delegatecall-arbitrary-target", "unbounded-loop")
PHRASE = {
    "missing-access-check": "a state-changing function has no caller authorisation check",
    "unchecked-call-result": "the success flag of a low-level call is ignored",
    "reentrancy-ordering": "state is updated after an external call (reentrancy ordering)",
    "integer-wrap": "unchecked arithmetic wraps around silently",
    "tx-origin-auth": "authorisation is based on tx.origin",
    "unprotected-initialiser": "the initialiser can be called again by anyone",
    "delegatecall-arbitrary-target": "delegatecall goes to a caller-chosen address",
    "unbounded-loop": "a loop runs over a user-growable array with no bound",
}
BUDGET = 3500          # prompt + think + answer characters (about <=1,500 Qwen tokens for source-heavy text)
ETH = 10 ** 18
D0, A1, B2 = (eo.EVM.addr(x) for x in (0xD0, 0xA1, 0xB2))
WHO = {D0: "d0", A1: "a1", B2: "b2"}
GAS_CAP = 300_000
LOOP_N = 40


class Fail(RuntimeError):
    pass


# ------------------------------------------------------------------ simulation helpers
def word(x: int) -> bytes:
    return (int(x) % (1 << 256)).to_bytes(32, "big")


def enc(sig: str, *args) -> bytes:
    inner = sig[sig.index("(") + 1:-1]
    types = [t for t in inner.split(",") if t]
    heads, tail = [], b""
    for t, a in zip(types, args):
        if t == "bytes":
            heads.append(None)
            heads[-1] = ("dyn", len(tail))
            a = bytes(a)
            tail += word(len(a)) + a.ljust((len(a) + 31) // 32 * 32, b"\0")
        elif isinstance(a, (bytes, bytearray)):
            heads.append(b"\0" * (32 - len(a)) + bytes(a))
        else:
            heads.append(word(int(a)))
    hsz = 32 * len(types)
    out = b"".join(word(hsz + h[1]) if isinstance(h, tuple) else h for h in heads)
    return eo.selector(sig) + out + tail


_ccache: dict = {}


def compile_all(src: str, ver: str) -> dict:
    k = (src, ver)
    if k not in _ccache:
        _ccache[k] = eo.compile(src, ver)
    return _ccache[k]


def one(src: str, ver: str):
    comps = compile_all(src, ver)
    if len(comps) != 1:
        raise eo.OracleError("expected a single contract")
    return list(comps.values())[0]


class Sim:
    def __init__(self, ver: str):
        self.evm = eo.EVM(eo.default_evm_version(ver))
        for a in (D0, A1, B2):
            self.evm.fund(a, 100 * ETH)

    def deploy(self, comp, args: bytes = b"", sender=D0) -> bytes:
        addr, res = self.evm.deploy(comp.creation, deployer=sender, args=args)
        if addr is None:
            raise Fail("deploy failed: " + res.error)
        return addr

    def call(self, to, sig, *a, sender=D0, value=0, gas=None):
        old = self.evm.gas_limit
        if gas:
            self.evm.gas_limit = gas
        try:
            return self.evm.call(to, enc(sig, *a), value=value, caller=sender)
        finally:
            self.evm.gas_limit = old

    def word(self, to, sig, *a) -> int:
        r = self.call(to, sig, *a)
        return int.from_bytes(r.returndata[:32], "big")

    def bal(self, a) -> int:
        return self.evm.state.get_balance(a)


def ok(r) -> str:
    return "succeeds" if r.success else "reverts"


def eth(x: int) -> str:
    return f"{x // ETH} ETH" if x % ETH == 0 else f"{x} wei"


def fname(sig: str) -> str:
    return sig.split("(")[0]


def atk_src(ver: str) -> str:
    return (f"pragma solidity {ver};\ncontract Atk {{\n    address t; bytes d; uint256 public hits; uint256 public max; bool public rej;\n"
            "    function arm(address t_, bytes memory d_, uint256 m, bool r) public { t = t_; d = d_; max = m; rej = r; }\n"
            "    function go(address to, bytes memory data) public payable returns (bool ok) { (ok, ) = to.call{value: msg.value}(data); }\n"
            "    receive() external payable { require(!rej); if (hits < max) { hits++; t.call(d); } }\n}\n")


def libs_src(ver: str, k: int) -> str:
    pads = "".join(f"uint256 p{i}; " for i in range(k))
    return (f"pragma solidity {ver};\ncontract Good {{ {pads}address o; uint256 v; function bump() public {{ v += 1; }} }}\n"
            f"contract Evil {{ {pads}address o; function take() public {{ o = msg.sender; }} }}\n")


def _atk(s: Sim, ver: str):
    return s.deploy(compile_all(atk_src(ver), ver)["Atk"])


# ------------------------------------------------------------------ scenarios (the regression tests)
# each returns {"func": bool, "defect": bool, "steps": [(kind, text)], "runtime_sha256": str}; kind in norm|def
def run_access(ver, src, P):
    comp = one(src, ver)
    kind, us, gs, sib, sibg = P["kind"], P["unit_sig"], P["get_sig"], P["sib_sig"], P["sib_get"]
    fn, st, func = fname(us), [], True

    def fresh():
        s = Sim(ver)
        return s, s.deploy(comp)

    s, v = fresh()
    if kind == "sweep":
        s.evm.call(v, b"", value=3 * ETH, caller=D0)
        before = s.bal(D0)
        r = s.call(v, us, D0, sender=D0)
        got = s.bal(D0) - before
        good = r.success and got == 3 * ETH
        st.append(("norm", f"d0 sends 3 ETH to the contract, then d0 calls {fn}(d0): {ok(r)}, d0 balance +{eth(got)}"))
    elif kind == "fee":
        r = s.call(v, us, 40, sender=D0)
        val = s.word(v, gs)
        good = r.success and val == 40
        st.append(("norm", f"owner d0 calls {fn}(40): {ok(r)}, {fname(gs)}() = {val}"))
    else:
        r = s.call(v, us, B2, sender=D0)
        val = s.word(v, gs)
        good = r.success and val == int.from_bytes(B2, "big")
        st.append(("norm", f"owner d0 calls {fn}(b2): {ok(r)}, {fname(gs)}() = {WHO.get(val.to_bytes(20, 'big'), hex(val))}"))
    func &= good
    s, v = fresh()
    r1 = s.call(v, sib, 5, sender=B2)
    r2 = s.call(v, sib, 5, sender=D0)
    lim = s.word(v, sibg)
    func &= (not r1.success) and r2.success and lim == 5
    st.append(("norm", f"{fname(sib)}(5): b2 {ok(r1)}, owner d0 {ok(r2)}, {fname(sibg)}() = {lim}"))
    s, v = fresh()
    if kind == "sweep":
        s.evm.call(v, b"", value=3 * ETH, caller=D0)
        before = s.bal(A1)
        r = s.call(v, us, A1, sender=A1)
        gained = s.bal(A1) - before
        defect = r.success and gained == 3 * ETH
        st.append(("def", f"funded with 3 ETH; non-owner a1 calls {fn}(a1): {ok(r)}, a1 balance +{eth(gained)}"))
    elif kind == "fee":
        r = s.call(v, us, 77, sender=A1)
        val = s.word(v, gs)
        defect = r.success and val == 77
        st.append(("def", f"non-owner a1 calls {fn}(77): {ok(r)}, {fname(gs)}() = {val}"))
    else:
        r = s.call(v, us, A1, sender=A1)
        val = s.word(v, gs)
        defect = r.success and val == int.from_bytes(A1, "big")
        st.append(("def", f"non-owner a1 calls {fn}(a1): {ok(r)}, {fname(gs)}() = {'a1' if defect else 'still d0'}"))
    return {"func": func, "defect": defect, "steps": st, "runtime_sha256": comp.receipt["runtime_sha256"]}


def run_ucall(ver, src, P):
    comp, atk = one(src, ver), compile_all(atk_src(ver), ver)["Atk"]
    dep, wd, get, targ = P["dep_sig"], P["wd_sig"], P["get_sig"], P["wd_arg"]
    args = lambda amt: (amt,) if targ else ()  # noqa: E731
    wn = fname(wd)
    s = Sim(ver)
    v = s.deploy(comp)
    s.call(v, dep, sender=B2, value=3 * ETH)
    before = s.bal(B2)
    r = s.call(v, wd, *args(3 * ETH), sender=B2)
    got, cred = s.bal(B2) - before, s.word(v, get, B2)
    func = r.success and got == 3 * ETH and cred == 0
    st = [("norm", f"b2 calls {fname(dep)}() with 3 ETH, then {wn}({'3 ETH' if targ else ''}): {ok(r)}, b2 balance +{eth(got)}, {fname(get)}(b2) = {cred}")]
    s = Sim(ver)
    v, a = s.deploy(comp), _atk(s, ver)
    s.call(a, "arm(address,bytes,uint256,bool)", v, b"", 0, 1)
    s.call(a, "go(address,bytes)", v, enc(dep), sender=B2, value=2 * ETH)
    rg = s.call(a, "go(address,bytes)", v, enc(wd, *args(2 * ETH)), sender=B2)
    inner = int.from_bytes(rg.returndata[:32], "big")
    cred, abal, vbal = s.word(v, get, a), s.bal(a), s.bal(v)
    defect = rg.success and inner == 1 and cred == 0 and abal == 0 and vbal == 2 * ETH
    st.append(("def", f"a contract user atk (its receive() reverts) deposits 2 ETH, then atk calls {wn}({'2 ETH' if targ else ''}): "
               f"the call into {wn} {'succeeds' if inner else 'reverts'}; afterwards {fname(get)}(atk) = {eth(cred) if cred else 0}, atk balance = {eth(abal)}, contract holds {eth(vbal)}"))
    return {"func": func, "defect": defect, "steps": st, "runtime_sha256": comp.receipt["runtime_sha256"]}


def run_reent(ver, src, P):
    comp = one(src, ver)
    dep, wd, get = P["dep_sig"], "withdraw()", P["get_sig"]
    wn = fname(P["wd_sig"])
    wd = P["wd_sig"]
    s = Sim(ver)
    v = s.deploy(comp)
    s.call(v, dep, sender=B2, value=5 * ETH)
    before = s.bal(B2)
    r = s.call(v, wd, sender=B2)
    got, cred = s.bal(B2) - before, s.word(v, get, B2)
    func = r.success and got == 5 * ETH and cred == 0
    st = [("norm", f"b2 deposits 5 ETH then calls {wn}(): {ok(r)}, b2 balance +{eth(got)}, {fname(get)}(b2) = {cred}")]
    s = Sim(ver)
    v, a = s.deploy(comp), _atk(s, ver)
    s.call(v, dep, sender=B2, value=5 * ETH)
    s.call(a, "go(address,bytes)", v, enc(dep), sender=A1, value=1 * ETH)
    s.call(a, "arm(address,bytes,uint256,bool)", v, enc(wd), 1, 0)
    rg = s.call(a, "go(address,bytes)", v, enc(wd), sender=A1)
    abal, vbal, hits = s.bal(a), s.bal(v), s.word(a, "hits()")
    defect = rg.success and abal > 1 * ETH
    st.append(("def", f"b2 deposits 5 ETH; contract user atk deposits 1 ETH and arms its receive() hook to call {wn}() once more; "
               f"atk calls {wn}(): atk ends with {eth(abal)}, the contract keeps {eth(vbal)} (hook ran {hits}x)"))
    return {"func": func, "defect": defect, "steps": st, "runtime_sha256": comp.receipt["runtime_sha256"]}


def run_wrap(ver, src, P):
    comp = one(src, ver)
    s = Sim(ver)
    v = s.deploy(comp)
    bal, ts, big = P["bal_sig"], P["ts_sig"], (1 << 256) - 1
    if P["kind"] == "xfer":
        S = P["supply"]
        r = s.call(v, P["unit_sig"], B2, 100, sender=D0)
        b2, d0 = s.word(v, bal, B2), s.word(v, bal, D0)
        func = r.success and b2 == 100 and d0 == S - 100
        st = [("norm", f"d0 holds {S}; d0 calls {fname(P['unit_sig'])}(b2, 100): {ok(r)}, {fname(bal)}(b2) = {b2}, {fname(bal)}(d0) = {d0}")]
        s = Sim(ver)
        v = s.deploy(comp)
        r = s.call(v, P["unit_sig"], B2, 1, sender=A1)
        a1 = s.word(v, bal, A1)
        defect = r.success and a1 == big
        st.append(("def", f"a1 holds 0 and calls {fname(P['unit_sig'])}(b2, 1): {ok(r)}, {fname(bal)}(a1) = " + ("2^256-1 (wrapped)" if defect else str(a1))))
    else:
        cap = P["cap"]
        r = s.call(v, P["unit_sig"], B2, 10, sender=D0)
        r2 = s.call(v, P["unit_sig"], B2, cap, sender=D0)
        b2, t = s.word(v, bal, B2), s.word(v, ts, )
        func = r.success and not r2.success and b2 == 10 and t == 10
        st = [("norm", f"cap = {cap}; owner d0 calls {fname(P['unit_sig'])}(b2, 10): {ok(r)}, supply {t}; then {fname(P['unit_sig'])}(b2, {cap}) {ok(r2)} (over cap)")]
        s = Sim(ver)
        v = s.deploy(comp)
        s.call(v, P["unit_sig"], B2, 10, sender=D0)
        amt = (1 << 256) - 10 + 1
        r = s.call(v, P["unit_sig"], A1, amt, sender=D0)
        a1 = s.word(v, bal, A1)
        defect = r.success and a1 > cap
        st.append(("def", f"after minting 10, owner d0 calls {fname(P['unit_sig'])}(a1, 2^256-9) so supply + amount wraps to 1: {ok(r)}, "
                   f"{fname(bal)}(a1) " + ("= 2^256-9 (cap bypassed)" if defect else f"= {a1}")))
    return {"func": func, "defect": defect, "steps": st, "runtime_sha256": comp.receipt["runtime_sha256"]}


def run_txorigin(ver, src, P):
    comp, atk = one(src, ver), compile_all(atk_src(ver), ver)["Atk"]
    us, gs, fn = P["unit_sig"], P["get_sig"], fname(P["unit_sig"])
    arg = (lambda who: int.from_bytes(who, "big")) if P["kind"] == "owner" else (lambda who: 77)
    s = Sim(ver)
    v = s.deploy(comp)
    r1 = s.call(v, us, 40 if P["kind"] == "fee" else B2, sender=D0)
    val = s.word(v, gs)
    r2 = s.call(v, us, 41 if P["kind"] == "fee" else A1, sender=A1)
    func = r1.success and val == (40 if P["kind"] == "fee" else int.from_bytes(B2, "big")) and not r2.success
    st = [("norm", f"owner d0 calls {fn} directly: {ok(r1)}, {fname(gs)}() updated; non-owner a1 calling {fn} directly {ok(r2)}")]
    s = Sim(ver)
    v, a = s.deploy(comp), _atk(s, ver)
    want = 77 if P["kind"] == "fee" else int.from_bytes(a, "big")
    data = enc(us, 77 if P["kind"] == "fee" else a)
    r = s.call(a, "go(address,bytes)", v, data, sender=D0)
    val = s.word(v, gs)
    defect = r.success and val == want
    what = f"{fname(gs)}() = 77" if P["kind"] == "fee" else f"{fname(gs)}() = atk"
    st.append(("def", f"owner d0 calls a forwarding contract atk, which calls {fn}: inside, tx.origin = d0 but msg.sender = atk; "
               + (f"the call took effect, {what}" if defect else f"state unchanged ({fname(gs)}() is still " + ("0" if P["kind"] == "fee" else "d0") + ")")))
    return {"func": func, "defect": defect, "steps": st, "runtime_sha256": comp.receipt["runtime_sha256"]}


def run_init(ver, src, P):
    comp = one(src, ver)
    isig, two = P["unit_sig"], P["two"]
    ia = lambda who, n: (who, n) if two else (who,)  # noqa: E731
    s = Sim(ver)
    v = s.deploy(comp)
    r0 = s.call(v, isig, *ia(D0, 5), sender=D0)
    own = s.word(v, P["own_sig"])
    r1 = s.call(v, P["sib_sig"], 7, sender=D0)
    r2 = s.call(v, P["sib_sig"], 8, sender=B2)
    lim = s.word(v, P["sib_get"])
    func = r0.success and own == int.from_bytes(D0, "big") and r1.success and not r2.success and lim == 7
    st = [("norm", f"d0 calls {fname(isig)}(d0): {ok(r0)}, owner() = d0; {fname(P['sib_sig'])}(7): d0 {ok(r1)}, b2 {ok(r2)}")]
    s = Sim(ver)
    v = s.deploy(comp)
    s.call(v, isig, *ia(D0, 5), sender=D0)
    r = s.call(v, isig, *ia(A1, 9), sender=A1)
    own = s.word(v, P["own_sig"])
    defect = r.success and own == int.from_bytes(A1, "big")
    st.append(("def", f"d0 has already called {fname(isig)}(d0); then a1 calls {fname(isig)}(a1) a second time: {ok(r)}, owner() = " + ("a1" if defect else "d0")))
    return {"func": func, "defect": defect, "steps": st, "runtime_sha256": comp.receipt["runtime_sha256"]}


def run_deleg(ver, src, P):
    comp = one(src, ver)
    k = P["k"]
    libs = compile_all(libs_src(ver, k), ver)
    us = P["unit_sig"]

    def fresh():
        s = Sim(ver)
        good, evil = s.deploy(libs["Good"]), s.deploy(libs["Evil"])
        return s, s.deploy(comp, args=word(int.from_bytes(good, "big"))), good, evil

    s, v, good, evil = fresh()
    r = s.call(v, us, good, enc("bump()"), sender=D0)
    val = s.word(v, P["val_sig"])
    func = r.success and val == 1
    st = [("norm", f"owner d0 calls {fname(us)}(good, bump()): {ok(r)}, val() = {val} (the trusted library incremented the contract's own storage)")]
    s, v, good, evil = fresh()
    r = s.call(v, us, evil, enc("take()"), sender=A1)
    own = s.word(v, P["own_sig"])
    defect = r.success and own == int.from_bytes(A1, "big")
    st.append(("def", f"a1 calls {fname(us)}(evil, take()), where evil is another contract whose take() writes msg.sender into its storage slot {k}: {ok(r)}, "
               "delegatecall runs it on this contract's storage, " + ("owner() = a1" if defect else "owner() is still d0")))
    return {"func": func, "defect": defect, "steps": st, "runtime_sha256": comp.receipt["runtime_sha256"]}


def run_loop(ver, src, P):
    comp = one(src, ver)
    K, pay, join = P["k"], P["pay_sig"], P["join_sig"]
    users = lambda i: eo.EVM.addr(0x1000 + i)  # noqa: E731
    s = Sim(ver)
    v = s.deploy(comp)
    for i in range(3):
        s.call(v, join, sender=users(i))
    r = s.call(v, pay, gas=GAS_CAP)
    c0 = s.word(v, P["get_sig"], users(0))
    func = r.success and c0 == K
    st = [("norm", f"3 users call {fname(join)}(); {fname(pay)}() with a {GAS_CAP} gas cap: {ok(r)} using {r.gas_used} gas, {fname(P['get_sig'])}(first user) = {c0}")]
    s = Sim(ver)
    v = s.deploy(comp)
    joined = sum(1 for i in range(LOOP_N) if s.call(v, join, sender=users(i)).success)
    r = s.call(v, pay, gas=GAS_CAP)
    defect = (not r.success) and r.error == "OutOfGas"
    st.append(("def", f"{LOOP_N} distinct users call {fname(join)}() ({joined} accepted); {fname(pay)}() with the same {GAS_CAP} gas cap: "
               + (f"fails with out-of-gas (the loop needs ~{joined} x 24k gas)" if defect else f"{ok(r)} using {r.gas_used} gas")))
    return {"func": func, "defect": defect, "steps": st, "runtime_sha256": comp.receipt["runtime_sha256"]}


RUNNERS = {"missing-access-check": run_access, "unchecked-call-result": run_ucall, "reentrancy-ordering": run_reent,
           "integer-wrap": run_wrap, "tx-origin-auth": run_txorigin, "unprotected-initialiser": run_init,
           "delegatecall-arbitrary-target": run_deleg, "unbounded-loop": run_loop}


# ------------------------------------------------------------------ source building
CNAMES = ["Vault", "Treasury", "Ledger", "Registry", "Escrow", "Pool", "Bank", "Wallet", "Crowdfund", "Coffer", "Safebox",
          "Locker", "Depot", "Fund", "Chest", "Stash", "Hoard", "Reserve", "Custody", "Bursar", "Kiosk", "Market", "Guild"]
OWNERS = ["owner", "admin", "governor", "manager", "operator", "steward", "chief", "keeper", "boss"]
FEES = ["fee", "rate", "levy", "margin", "quota", "bonus", "tariff", "premium"]
LIMS = ["limit", "ceiling", "threshold", "bound", "maxim", "budget"]
CREDITS = ["credit", "balances", "deposits", "funds", "shares", "stakes", "holdings", "accounts"]
DEPS = ["deposit", "fund", "stake", "topUp", "addFunds", "contribute", "lodge"]
WDS = ["withdraw", "redeem", "cashOut", "claim", "release", "pull", "collect"]
SETFEE = ["setFee", "updateFee", "changeRate", "configure", "adjust", "tune", "reprice"]
XFEROWN = ["transferOwnership", "handOver", "changeOwner", "assignOwner", "appoint", "setOwner"]
SWEEP = ["sweep", "drain", "rescue", "recover", "skim", "rake"]
SIB = ["setLimit", "setCeiling", "raiseBound", "setBudget", "capAt", "limitTo"]
MOVE = ["move", "pay", "shift", "relay", "give", "convey", "dispatch"]
TSN = ["supply", "issued", "minted", "outstanding", "circulating"]
MINT = ["mint", "issue", "grant", "produce", "create"]
INIT = ["initialize", "init", "setup", "bootstrap", "configureOnce", "start"]
RUN = ["run", "execute", "forward", "perform", "invoke", "exec"]
JOIN = ["join", "register", "enroll", "subscribe", "signUp", "enlist"]
PAYOUT = ["payout", "distribute", "reward", "settle", "airdrop", "sprinkle"]
USERS = ["users", "members", "holders", "participants", "entrants", "roster"]
PING = ["ping", "tag", "ident", "kind", "marker", "magic"]
REASONS = ["not owner", "denied", "forbidden", "unauthorised", "no access", "only admin", "bad caller", "locked out"]
ERRS = ["transfer failed", "send failed", "payment failed", "call failed", "no funds out"]

KW = set("""pragma solidity contract function modifier public external internal private view pure payable returns return if else
for while do require revert assert address uint uint8 uint32 uint64 uint128 uint256 int256 bool bytes bytes32 string memory storage
calldata mapping struct constructor emit event msg sender value data this delegatecall call staticcall transfer send balance tx origin
block timestamp number push pop length true false delete new is using constant immutable receive fallback let _
gas now selfdestruct keccak256 abi encode virtual override indexed""".split())
LOCALS = set("a b d g i k m n o r t v ok to amt end next busy cursor seen Acct bal since Moved Seen NAME".split())


class Names:
    def __init__(self, rng):
        self.r, self.used = rng, set(KW) | LOCALS

    def pick(self, pool):
        c = [x for x in pool if x not in self.used]
        x = self.r.choice(c)
        self.used.add(x)
        return x


def blk(head: str, *lines: str) -> str:
    return head + " {\n" + "".join("    " + l + "\n" for l in lines) + "}"


def indent(t: str) -> str:
    return "".join(("    " + l if l.strip() else l) + "\n" for l in t.split("\n")).rstrip("\n")


def make_pads(rng, N, owner=None):
    """Harmless structure-varying members: (state_lines, ctor_lines, fn_texts, desc)."""
    pool = ["ping", "stamp", "event", "iszero", "holds", "const"] + (["isown"] if owner else [])
    state, ctor, fns, desc = [], [], [], []
    for p in rng.sample(pool, rng.choice([0, 1, 1, 2, 2, 3])):
        if p == "ping":
            n = N.pick(PING)
            fns.append(blk(f"function {n}() public pure returns (uint256)", f"return {rng.randrange(2, 99)};"))
            desc.append(f"{n}() is a pure constant getter")
        elif p == "stamp":
            n = N.pick(["created", "born", "since", "openedAt"])
            state.append(f"uint256 public {n};")
            ctor.append(f"{n} = block.timestamp;")
            desc.append(f"{n} records the deployment time")
        elif p == "event":
            state.append("event Seen(address who);")
            ctor.append("emit Seen(msg.sender);")
        elif p == "iszero":
            n = N.pick(["empty", "isZero", "blank", "nothing"])
            fns.append(blk(f"function {n}(uint256 x) public pure returns (bool)", "return x == 0;"))
            desc.append(f"{n}(x) is a pure comparison")
        elif p == "holds":
            n = N.pick(["holding", "pot", "treasure", "stored"])
            fns.append(blk(f"function {n}() public view returns (uint256)", "return address(this).balance;"))
            desc.append(f"{n}() only reads the contract balance")
        elif p == "const":
            state.append(f'string public constant NAME = "{rng.choice(["toy", "demo", "sample", "mock"])}";')
        elif p == "isown":
            n = N.pick(["isAdmin", "ownedBy", "mine", "checkOwner"])
            fns.append(blk(f"function {n}(address a) public view returns (bool)", f"return a == {owner};"))
            desc.append(f"{n}(a) is a view comparison with {owner}")
    return state, ctor, fns, desc


def make_guard(rng, N, owner, with_mod=True):
    style = rng.choice(["modifier", "require", "revert"] if with_mod else ["require", "revert"])
    reason = rng.choice(REASONS)
    if style == "modifier":
        m = N.pick(["onlyOwner", "auth", "restricted", "onlyAdmin", "gated", "ownerOnly"])
        stmt = f"require(msg.sender == {owner}" + (f', "{reason}"' if rng.random() < .5 else "") + ");"
        return {"style": style, "mod": m, "stmt": stmt, "moddef": blk(f"modifier {m}()", stmt, "_;"),
                "text": f"modifier {m} requires msg.sender == {owner}"}
    if style == "require":
        stmt = f"require(msg.sender == {owner}" + (f', "{reason}"' if rng.random() < .5 else "") + ");"
        return {"style": style, "mod": None, "stmt": stmt, "moddef": None, "text": f"an inline require(msg.sender == {owner})"}
    return {"style": style, "mod": None, "stmt": f'if (msg.sender != {owner}) revert("{reason}");', "moddef": None,
            "text": f"an inline if (msg.sender != {owner}) revert"}


def gfn(head: str, body: list[str], g: dict | None) -> str:
    """function with an optional guard; head like 'function f(uint256 v) public'."""
    if g is None:
        return blk(head, *body)
    if g["mod"]:
        return blk(f"{head} {g['mod']}", *body)
    return blk(head, g["stmt"], *body)


def ctor_text(args: str, lines: list[str]) -> str:
    return blk(f"constructor({args})@P@", *lines)


def new_case(cls, ver, scenario, P, head, body, desc, vdesc, fixes, extra=None):
    """body: [(name|None, text)]; fixes: [{"style","target","text","desc"}]; vdesc: description of the vulnerable unit."""
    c = {"cls": cls, "ver": ver, "scenario": scenario, "P": P, "head": head, "body": body, "desc": desc, "vdesc": vdesc, "fixes": fixes}
    if extra:
        c.update(extra)
    return c


def assemble(case: dict, fix: dict | None = None, ver: str | None = None) -> str:
    ver = ver or case["ver"]
    parts = [indent(fix["text"] if fix and name == fix["target"] else text) for name, text in case["body"] if text]
    src = case["head"] + "\n" + "\n\n".join(parts) + "\n}\n"
    return src.replace("@V@", ver).replace("@P@", " public" if ver == "0.6.12" else "")


def head_of(cn: str) -> str:
    return f"pragma solidity @V@;\n\ncontract {cn} {{"


def assemble_body(rng, state, ctor, others, units, pads, ctor_args=""):
    """Order: state block, ctor, then shuffled members (units are (name,text))."""
    st = list(state) + pads[0]
    ct = list(ctor) + pads[1]
    members = list(units) + [(None, t) for t in others] + [(None, t) for t in pads[2]]
    rng.shuffle(members)
    body = [(None, "\n".join(st))]
    if ct:
        body.append((None, ctor_text(ctor_args, ct)))
    return body + members


def vis(rng):
    return rng.choice(["public", "external"])


# ---- missing access check
def mk_access(rng, ver):
    N = Names(rng)
    cn, ow = N.pick(CNAMES), N.pick(OWNERS)
    kind = rng.choice(["fee", "owner", "sweep"])
    g = make_guard(rng, N, ow)
    lim, sib = N.pick(LIMS), N.pick(SIB)
    state = [f"address public {ow};", f"uint256 public {lim};"]
    ctor = [f"{ow} = msg.sender;"]
    others = []
    if kind == "sweep":
        others.append("receive() external payable {}")
    sibt = gfn(f"function {sib}(uint256 v) {vis(rng)}", [f"{lim} = v;"], g)
    others.append(sibt)
    if kind == "fee":
        fee, fn = N.pick(FEES), N.pick(SETFEE)
        state.append(f"uint256 public {fee};")
        body = [f"{fee} = v;"]
        head = f"function {fn}(uint256 v) {vis(rng)}"
        P = {"kind": kind, "unit_sig": f"{fn}(uint256)", "get_sig": f"{fee}()"}
        vd = f"{fn}(v) writes {fee} and has no msg.sender check"
    elif kind == "owner":
        fn = N.pick(XFEROWN)
        body = [f"{ow} = n;"]
        head = f"function {fn}(address n) {vis(rng)}"
        P = {"kind": kind, "unit_sig": f"{fn}(address)", "get_sig": f"{ow}()"}
        vd = f"{fn}(n) assigns {ow} = n and has no msg.sender check"
    else:
        fn = N.pick(SWEEP)
        body = ["to.transfer(address(this).balance);"]
        head = f"function {fn}(address payable to) {vis(rng)}"
        P = {"kind": kind, "unit_sig": f"{fn}(address)", "get_sig": f"{ow}()"}
        vd = f"{fn}(to) sends the whole contract balance to `to` and has no msg.sender check"
    P.update(sib_sig=f"{sib}(uint256)", sib_get=f"{lim}()")
    unit_v = gfn(head, body, None)
    unit_f = gfn(head, body, g)
    ps = make_pads(rng, N, ow)
    units = [("U", unit_v)] + ([("M", g["moddef"])] if g["moddef"] else [])
    desc = [f"constructor sets {ow} = deployer", f"{sib}(v) writes {lim} and is guarded by {g['text']}"] + ps[3]
    fixes = [{"style": g["style"], "target": "U", "text": unit_f, "desc": f"{fn} now enforces {g['text']}"}]
    body_ = assemble_body(rng, state, ctor, others, units, ps)
    return new_case("missing-access-check", ver, "access", P, head_of(cn), body_, desc, vd, fixes)


# ---- unchecked low-level call result
def mk_ucall(rng, ver):
    N = Names(rng)
    cn, cr, dep, wd = N.pick(CNAMES), N.pick(CREDITS), N.pick(DEPS), N.pick(WDS)
    shape, targ, via = rng.choice(["map", "struct"]), rng.random() < .35, rng.choice(["call", "send"])
    if shape == "map":
        state = [f"mapping(address => uint256) public {cr};"]
        slot, depb = f"{cr}[msg.sender]", [f"{cr}[msg.sender] += msg.value;"]
    else:
        state = ["struct Acct { uint256 bal; uint256 since; }", f"mapping(address => Acct) public {cr};"]
        slot, depb = f"{cr}[msg.sender].bal", [f"{cr}[msg.sender].bal += msg.value;", f"{cr}[msg.sender].since = block.timestamp;"]
    pre = [f"require({slot} >= a);", f"{slot} -= a;"] if targ else ["uint256 a = " + slot + ";", "require(a > 0);", f"{slot} = 0;"]
    head = f"function {wd}(uint256 a) public" if targ else f"function {wd}() public"
    sendv = 'msg.sender.call{value: a}("");' if via == "call" else "payable(msg.sender).send(a);"
    sendf = '(bool ok, ) = msg.sender.call{value: a}("");' if via == "call" else "bool ok = payable(msg.sender).send(a);"
    err = rng.choice(ERRS)
    unit_v = blk(head, *pre, sendv)
    f1 = blk(head, *pre, sendf, f'require(ok, "{err}");' if rng.random() < .6 else "require(ok);")
    f2 = blk(head, *pre, sendf, f"if (!ok) {{ {slot} += a; }}")
    P = {"dep_sig": f"{dep}()", "wd_sig": f"{wd}(uint256)" if targ else f"{wd}()", "wd_arg": targ, "get_sig": f"{cr}(address)"}
    ps = make_pads(rng, N)
    units = [("U", unit_v), (None, blk(f"function {dep}() public payable", *depb))]
    desc = [f"{dep}() credits msg.value to the caller's {cr} entry"] + ps[3]
    how = "call{value}" if via == "call" else "send"
    vd = f"{wd} zeroes/debits the caller's credit first, then pays with {how} and never looks at the returned bool"
    fixes = [{"style": "require-ok", "target": "U", "text": f1, "desc": f"{wd} now stores the success flag and requires it"},
             {"style": "restore-on-fail", "target": "U", "text": f2, "desc": f"{wd} now restores the credit when the payment fails"}]
    return new_case("unchecked-call-result", ver, "ucall", P, head_of(cn), assemble_body(rng, state, [], [], units, ps), desc, vd, fixes)


# ---- reentrancy ordering
def mk_reent(rng, ver):
    N = Names(rng)
    cn, cr, dep, wd = N.pick(CNAMES), N.pick(CREDITS), N.pick(DEPS), N.pick(WDS)
    shape, track, lock = rng.choice(["map", "struct"]), rng.random() < .4, rng.random() < .5
    if shape == "map":
        state = [f"mapping(address => uint256) public {cr};"]
        slot, depb = f"{cr}[msg.sender]", [f"{cr}[msg.sender] += msg.value;"]
    else:
        state = ["struct Acct { uint256 bal; uint256 since; }", f"mapping(address => Acct) public {cr};"]
        slot, depb = f"{cr}[msg.sender].bal", [f"{cr}[msg.sender].bal += msg.value;", f"{cr}[msg.sender].since = block.timestamp;"]
    tot = N.pick(["total", "pooled", "sum"])
    if track:
        state.append(f"uint256 public {tot};")
        depb.append(f"{tot} += msg.value;")
    if lock:
        state.append("bool private busy;")
    head = f"function {wd}() public"
    upd = [f"{slot} = 0;"] + ([f"{tot} -= a;"] if track else [])
    pay = ['(bool ok, ) = msg.sender.call{value: a}("");', "require(ok);"]
    read = [f"uint256 a = {slot};", "require(a > 0);"]
    unit_v = blk(head, *read, *pay, *upd)
    f1 = blk(head, *read, *upd, *pay)
    fixes = [{"style": "checks-effects-interactions", "target": "U", "text": f1,
              "desc": f"{wd} now zeroes the credit" + (f" and {tot}" if track else "") + " before the external call"}]
    if lock:
        f2 = blk(head, "require(!busy);", "busy = true;", *read, *pay, *upd, "busy = false;")
        fixes.append({"style": "lock", "target": "U", "text": f2, "desc": f"{wd} now takes the busy lock around the external call"})
    P = {"dep_sig": f"{dep}()", "wd_sig": f"{wd}()", "get_sig": f"{cr}(address)"}
    ps = make_pads(rng, N)
    units = [("U", unit_v), (None, blk(f"function {dep}() public payable", *depb))]
    desc = [f"{dep}() credits msg.value to the caller"] + ps[3]
    vd = f"{wd} reads the caller's credit, sends it with call{{value}}, requires success, and only afterwards zeroes the credit"
    return new_case("reentrancy-ordering", ver, "reent", P, head_of(cn), assemble_body(rng, state, [], [], units, ps), desc, vd, fixes)


# ---- integer wrap (solc 0.7.6 unchecked arithmetic)
def mk_wrap(rng, ver):
    N = Names(rng)
    cn, bal, ts = N.pick(CNAMES), N.pick(["balanceOf", "bal", "holdings", "owned", "tokens"]), N.pick(TSN)
    kind = rng.choice(["xfer", "mint"])
    state = [f"mapping(address => uint256) public {bal};", f"uint256 public {ts};"]
    ps = make_pads(rng, N)
    if kind == "xfer":
        S = rng.choice([1000, 5000, 100000, 1000000])
        fn = N.pick(MOVE)
        ev = rng.random() < .4
        if ev:
            state.append("event Moved(address from, address to, uint256 amt);")
        ret = rng.random() < .5
        head = f"function {fn}(address to, uint256 amt) public" + (" returns (bool)" if ret else "")
        tail = ([f"emit Moved(msg.sender, to, amt);"] if ev else []) + (["return true;"] if ret else [])
        unit_v = blk(head, f"{bal}[msg.sender] -= amt;", f"{bal}[to] += amt;", *tail)
        rs = rng.choice(REASONS)
        f1 = blk(head, f'require({bal}[msg.sender] >= amt, "low balance");' if rng.random() < .5 else f"require({bal}[msg.sender] >= amt);",
                 f"{bal}[msg.sender] -= amt;", f"{bal}[to] += amt;", *tail)
        f2 = blk(head, f"uint256 b = {bal}[msg.sender];", "require(b >= amt);", f"{bal}[msg.sender] = b - amt;", f"{bal}[to] += amt;", *tail)
        ctor = [f"{bal}[msg.sender] = {S};", f"{ts} = {S};"]
        P = {"kind": kind, "unit_sig": f"{fn}(address,uint256)", "bal_sig": f"{bal}(address)", "ts_sig": f"{ts}()", "supply": S}
        vd = f"{fn}(to, amt) subtracts amt from the sender's balance and adds it to `to` with no balance check (plain -= and +=)"
        fixes = [{"style": "require-balance", "target": "U", "text": f1, "desc": f"{fn} now requires the sender's balance to cover amt before subtracting"},
                 {"style": "local-checked", "target": "U", "text": f2, "desc": f"{fn} now loads the balance and requires it covers amt"}]
        units = [("U", unit_v)]
        desc = [f"constructor gives the deployer {S} units ({ts} = {S})"] + ps[3]
        body = assemble_body(rng, state, ctor, [], units, ps)
    else:
        ow, cap, C = N.pick(OWNERS), N.pick(["cap", "maxSupply", "ceiling"]), rng.choice([1000, 5000, 100000])
        state = [f"address public {ow};", f"uint256 public {cap} = {C};"] + state
        fn = N.pick(MINT)
        head = f"function {fn}(address to, uint256 amt) public"
        gd = f"require(msg.sender == {ow});"
        unit_v = blk(head, gd, f"require({ts} + amt <= {cap});", f"{ts} += amt;", f"{bal}[to] += amt;")
        f1 = blk(head, gd, f"require(amt <= {cap} - {ts});", f"{ts} += amt;", f"{bal}[to] += amt;")
        f2 = blk(head, gd, f"uint256 next = {ts} + amt;", f"require(next >= {ts} && next <= {cap});", f"{ts} = next;", f"{bal}[to] += amt;")
        P = {"kind": kind, "unit_sig": f"{fn}(address,uint256)", "bal_sig": f"{bal}(address)", "ts_sig": f"{ts}()", "cap": C}
        vd = f"{fn}(to, amt) checks the cap with `{ts} + amt <= {cap}`, which is plain unchecked addition"
        fixes = [{"style": "subtract-form", "target": "U", "text": f1, "desc": f"{fn} now compares amt with {cap} - {ts} (no addition that can wrap)"},
                 {"style": "overflow-check", "target": "U", "text": f2, "desc": f"{fn} now computes the sum once and requires it did not wrap and stays within {cap}"}]
        units = [("U", unit_v)]
        desc = [f"constructor sets {ow} = deployer; {cap} = {C}; {fn} is restricted to {ow}"] + ps[3]
        body = assemble_body(rng, state, [f"{ow} = msg.sender;"], [], units, ps)
    return new_case("integer-wrap", ver, "wrap", P, head_of(cn), body, desc, vd, fixes)


# ---- tx.origin authorisation
def mk_txorigin(rng, ver):
    N = Names(rng)
    cn, ow = N.pick(CNAMES), N.pick(OWNERS)
    kind, inline = rng.choice(["fee", "owner"]), rng.random() < .5
    reason = rng.choice(REASONS)
    msg = f', "{reason}"' if rng.random() < .5 else ""
    state = [f"address public {ow};"]
    ctor = [f"{ow} = msg.sender;"]
    if kind == "fee":
        fee, fn = N.pick(FEES), N.pick(SETFEE)
        state.append(f"uint256 public {fee};")
        body, hd, P = [f"{fee} = v;"], f"function {fn}(uint256 v) public", {"kind": kind, "unit_sig": f"{fn}(uint256)", "get_sig": f"{fee}()"}
    else:
        fn = N.pick(XFEROWN)
        body, hd, P = [f"{ow} = n;"], f"function {fn}(address n) public", {"kind": kind, "unit_sig": f"{fn}(address)", "get_sig": f"{ow}()"}
    chk_v, chk_f1 = f"require(tx.origin == {ow}{msg});", f"require(msg.sender == {ow}{msg});"
    chk_f2 = f"require(msg.sender == {ow} && tx.origin == msg.sender{msg});"
    ps = make_pads(rng, N, ow)
    if inline:
        units = [("U", blk(hd, chk_v, *body))]
        mk = lambda chk: blk(hd, chk, *body)  # noqa: E731
        vd = f"{fn} requires tx.origin == {ow} inline"
        desc = [f"constructor sets {ow} = deployer"] + ps[3]
    else:
        m = N.pick(["auth", "onlyOwner", "restricted", "gated", "ownerOnly"])
        units = [("U", blk(f"modifier {m}()", chk_v, "_;")), (None, blk(hd + f" {m}", *body))]
        mk = lambda chk: blk(f"modifier {m}()", chk, "_;")  # noqa: E731
        vd = f"modifier {m} (used by {fn}) requires tx.origin == {ow}"
        desc = [f"constructor sets {ow} = deployer"] + ps[3]
    fixes = [{"style": "msg-sender", "target": "U", "text": mk(chk_f1), "desc": "the check now compares msg.sender with the owner"},
             {"style": "msg-sender-and-eoa", "target": "U", "text": mk(chk_f2), "desc": "the check now needs msg.sender == owner (tx.origin only restricts callers to EOAs)"}]
    return new_case("tx-origin-auth", ver, "txorigin", P, head_of(cn), assemble_body(rng, state, ctor, [], units, ps), desc, vd, fixes)


# ---- unprotected initialiser
def mk_init(rng, ver):
    N = Names(rng)
    cn, ow, lim, sib, fn = N.pick(CNAMES), N.pick(OWNERS), N.pick(LIMS), N.pick(SIB), N.pick(INIT)
    style, vform, two = rng.choice(["flag", "zero"]), rng.choice(["noguard", "unset"]), rng.random() < .5
    if style == "zero":
        vform = "noguard"
    ready = N.pick(["ready", "inited", "done", "configured"])
    state = [f"address public {ow};", f"uint256 public {lim};"] + ([f"bool private {ready};"] if style == "flag" else [])
    head = f"function {fn}(address o" + (", uint256 n" if two else "") + ") public"
    assign = [f"{ow} = o;"] + ([f"{lim} = n;"] if two else [])
    if style == "flag":
        unit_v = blk(head, *assign, f"{ready} = true;") if vform == "noguard" else blk(head, f"require(!{ready});", *assign)
        f1 = blk(head, f"require(!{ready});", f"{ready} = true;", *assign)
        vd = (f"{fn} sets {ow} and {ready} = true but never checks {ready}" if vform == "noguard"
              else f"{fn} requires !{ready} but never sets {ready} to true, so the guard never trips")
        fdesc = f"{fn} now requires !{ready} and sets {ready} = true"
    else:
        unit_v = blk(head, *assign)
        f1 = blk(head, f"require({ow} == address(0));", *assign)
        vd = f"{fn} assigns {ow} = o with no condition, so it can be called again"
        fdesc = f"{fn} now requires {ow} == address(0)"
    sibt = blk(f"function {sib}(uint256 v) {vis(rng)}", f"require(msg.sender == {ow});", f"{lim} = v;")
    ps = make_pads(rng, N, ow)
    P = {"unit_sig": f"{fn}(address,uint256)" if two else f"{fn}(address)", "two": two, "own_sig": f"{ow}()", "sib_sig": f"{sib}(uint256)", "sib_get": f"{lim}()"}
    units = [("U", unit_v)]
    desc = [f"{sib}(v) is restricted to {ow}", "there is no constructor: the owner is set only by the initialiser"] + ps[3]
    fixes = [{"style": style, "target": "U", "text": f1, "desc": fdesc}]
    return new_case("unprotected-initialiser", ver, "init", P, head_of(cn), assemble_body(rng, state, [], [sibt], units, ps), desc, vd, fixes)


# ---- delegatecall to a caller-chosen address
def mk_deleg(rng, ver):
    N = Names(rng)
    cn, ow, fn, impl = N.pick(CNAMES), N.pick(OWNERS), N.pick(RUN), N.pick(["impl", "logic", "target", "helperLib"])
    k = rng.choice([0, 0, 1, 2])
    pads = [f"uint256 p{i};" for i in range(k)]
    val = N.pick(["val", "counter", "state", "count"])
    state = pads + [f"address public {ow};", f"uint256 public {val};", f"address public {impl};"]
    ctor = [f"{ow} = msg.sender;", f"{impl} = g;"]
    head = f"function {fn}(address t, bytes memory d) public"
    tailv = ["(bool ok, ) = t.delegatecall(d);", "require(ok);"]
    unit_v = blk(head, *tailv)
    f1 = blk(head, f"require(msg.sender == {ow});", *tailv)
    f2 = blk(head, f"require(t == {impl});", *tailv)
    others = []
    q = N.pick(["quick", "viaImpl", "std", "fixedTarget"])
    if rng.random() < .5:
        others.append(blk(f"function {q}(bytes memory d) public", f"(bool ok, ) = {impl}.delegatecall(d);", "require(ok);"))
    ps = make_pads(rng, N, ow)
    P = {"unit_sig": f"{fn}(address,bytes)", "k": k, "own_sig": f"{ow}()", "val_sig": f"{val}()"}
    units = [("U", unit_v)]
    desc = [f"state: {ow} (slot {k}), {val}, {impl}; constructor stores deployer and the trusted library {impl}"] + \
        ([f"{q}(d) delegatecalls only the stored {impl}"] if others else []) + ps[3]
    vd = f"{fn}(t, d) delegatecalls whatever address `t` the caller supplies, with no restriction on the caller or on t"
    fixes = [{"style": "only-owner", "target": "U", "text": f1, "desc": f"{fn} now requires msg.sender == {ow}"},
             {"style": "trusted-target", "target": "U", "text": f2, "desc": f"{fn} now requires t == {impl}"}]
    return new_case("delegatecall-arbitrary-target", ver, "deleg", P, head_of(cn),
                    assemble_body(rng, state, ctor, others, units, ps, "address g"), desc, vd, fixes)


# ---- unbounded loop over a user array
def mk_loop(rng, ver):
    N = Names(rng)
    cn, us, jn, pay, cr = N.pick(CNAMES), N.pick(USERS), N.pick(JOIN), N.pick(PAYOUT), N.pick(CREDITS)
    K, cursor, dedup, loop = rng.randrange(2, 90), rng.random() < .5, rng.random() < .4, rng.choice(["for", "while"])
    state = [f"address[] public {us};", f"mapping(address => uint256) public {cr};"]
    if cursor:
        state.append("uint256 private cursor;")
    if dedup:
        state.append("mapping(address => bool) private seen;")
    jb = ([f"require(!seen[msg.sender]);", "seen[msg.sender] = true;"] if dedup else []) + [f"{us}.push(msg.sender);"]
    jh = f"function {jn}() public"
    max_ = rng.choice([4, 5, 6, 8])
    unit_j = blk(jh, *jb)
    fj = blk(jh, f"require({us}.length < {max_});", *jb)
    ph = f"function {pay}() public"
    if loop == "for":
        lb = [f"for (uint256 i = 0; i < {us}.length; i++) {{", f"    {cr}[{us}[i]] += {K};", "}"]
    else:
        lb = ["uint256 i = 0;", f"while (i < {us}.length) {{", f"    {cr}[{us}[i]] += {K};", "    i++;", "}"]
    unit_p = blk(ph, *lb)
    fixes = [{"style": "cap-array", "target": "J", "text": fj, "desc": f"{jn} now rejects new entries once {us}.length reaches {max_}"}]
    if cursor:
        fb = blk(ph, "uint256 end = cursor + 4;", f"if (end > {us}.length) {{ end = {us}.length; }}",
                 "for (uint256 i = cursor; i < end; i++) {", f"    {cr}[{us}[i]] += {K};", "}", "cursor = end;")
        fixes.append({"style": "batch-cursor", "target": "P", "text": fb, "desc": f"{pay} now handles at most 4 entries per call, advancing a cursor"})
    P = {"k": K, "join_sig": f"{jn}()", "pay_sig": f"{pay}()", "get_sig": f"{cr}(address)"}
    ps = make_pads(rng, N)
    units = [("J", unit_j), ("P", unit_p)]
    vd = f"{jn}() pushes msg.sender onto {us} with no size limit and {pay}() loops over every entry, writing {cr}[entry]"
    desc = ps[3]
    return new_case("unbounded-loop", ver, "loop", P, head_of(cn), assemble_body(rng, state, [], [], units, ps), desc, vd, fixes)


BUILDERS = {"missing-access-check": mk_access, "unchecked-call-result": mk_ucall, "reentrancy-ordering": mk_reent,
            "integer-wrap": mk_wrap, "tx-origin-auth": mk_txorigin, "unprotected-initialiser": mk_init,
            "delegatecall-arbitrary-target": mk_deleg, "unbounded-loop": mk_loop}


# ------------------------------------------------------------------ canonical form, unit replacement
_TOK = re.compile(r'//[^\n]*|"[^"\n]*"|0x[0-9a-fA-F]+|\d+|[A-Za-z_]\w*|\S')


def canonical_tokens(src: str) -> str:
    out = []
    for m in _TOK.finditer(src):
        t = m.group(0)
        if t.startswith("//"):
            continue
        if t.startswith('"'):
            out.append("S")
        elif t[0].isdigit():
            out.append("N")
        elif re.match(r"[A-Za-z_]", t):
            out.append(t if t in KW else "I")
        else:
            out.append(t)
    s = " ".join(out)
    return re.sub(r"pragma solidity [^;]*;", "", s)


def canonical_sha(src: str, ver: str) -> str:
    return hashlib.sha256((ver + "|" + canonical_tokens(src)).encode()).hexdigest()[:16]


def _unit_span(src: str, kind: str, name: str):
    m = re.search(rf"^( *){kind} {re.escape(name)}\(", src, re.M)
    if not m:
        return None
    i = src.index("{", m.start())
    depth, j = 0, i
    while j < len(src):
        depth += (src[j] == "{") - (src[j] == "}")
        if depth == 0:
            return m.start(), j + 1, len(m.group(1))
        j += 1
    return None


def apply_answer(src: str, answer: str) -> str | None:
    """Replace the function/modifier whose header matches the answer's first line."""
    m = re.match(r"\s*(function|modifier) (\w+)\(", answer)
    if not m:
        return None
    sp = _unit_span(src, m.group(1), m.group(2))
    if sp is None:
        return None
    a, b, ind = sp
    return src[:a] + indent(answer.strip("\n")) + src[b:]


# ------------------------------------------------------------------ admission
def run_side(case, src, ver):
    return RUNNERS[case["cls"]](ver, src, case["P"])


def side_record(case, src, ver):
    r = run_side(case, src, ver)
    return {"version": ver, "source": src, "functional": r["func"], "defect": r["defect"], "steps": r["steps"],
            "runtime_sha256": r["runtime_sha256"]}


def think_lines(case, rec, desc_unit):
    return ["Reading the contract:"] + [f"- {d}" for d in case["desc"] + [desc_unit]]


def steps_text(rec, only_def=False):
    return [f"- {t}." for k, t in rec["steps"] if (k == "def" or not only_def)]


Q_DEFECT = ("Audit this toy Solidity contract (offline EVM sandbox; no real chain). It contains at most one seeded defect from: "
            + ", ".join(CLASSES) + ". Near-miss safe versions exist. Answer with exactly one class name, or `none` if the contract is safe.\n\nSOURCE\n")
Q_REPAIR = ("This toy Solidity contract has a known defect: {phrase} ({cls}). Rewrite the single function or modifier that must change so the defect is "
            "gone and normal behaviour is unchanged. Answer with the complete corrected function/modifier source only (no other code).\n\nSOURCE\n")


def extract_source(prompt: str) -> str:
    return prompt.split("SOURCE\n", 1)[1]


def build_row(family, split, case, mode, fix, rng_unused=None):
    """Returns (row, reason). mode: 'vuln' | 'safe' (defect-id) or 'repair'."""
    cls, ver = case["cls"], case["ver"]
    v_ver = "0.7.6" if cls == "integer-wrap" else ver
    src_v = assemble(case, None, v_ver)
    if fix == "v8":      # same vulnerable unit, but checked arithmetic by the compiler
        s_ver, src_s = "0.8.24", assemble(case, None, "0.8.24")
    else:
        s_ver, src_s = ver, assemble(case, fix, ver)
    rv, rs = side_record(case, src_v, v_ver), side_record(case, src_s, s_ver)
    if not (rv["functional"] and rv["defect"]):
        return None, "vuln_not_demonstrated"
    if not (rs["functional"] and not rs["defect"]):
        return None, "fixed_not_clean"
    pair = {"vulnerable": rv, "fixed": rs}
    if family == "repair":
        rep_src = apply_answer(src_v, fix["text"])
        if rep_src != src_s:
            return None, "apply_answer_mismatch"
        shown, shown_rec = src_v, rv
        prompt = Q_REPAIR.format(phrase=PHRASE[cls], cls=cls) + shown
        lines = think_lines(case, rv, case["vdesc"]) + ["Regression on the given code (offline EVM):"] + steps_text(rv, True)
        lines.append("- the normal-behaviour checks pass.")
        lines.append("Fix: " + fix["desc"] + ".")
        lines.append("Re-run the same regression on the repaired code:")
        lines += steps_text(rs, True)
        lines.append("- normal-behaviour checks still pass; the defect is gone.")
        final = fix["text"]
        label = cls
    else:
        vulnerable = mode == "vuln"
        shown, shown_rec = (src_v, rv) if vulnerable else (src_s, rs)
        prompt = Q_DEFECT + shown
        if vulnerable:
            unit_desc = case["vdesc"]
        elif isinstance(fix, dict):
            unit_desc = fix["desc"].replace(" now ", " ")
        else:
            unit_desc = case["vdesc"] + "; under solc 0.8.24 arithmetic is checked, so a wrap reverts"
        lines = think_lines(case, shown_rec, unit_desc)
        lines.append("Regression (offline EVM):")
        lines += steps_text(shown_rec)
        if vulnerable:
            lines.append(f"The regression reproduces the problem and the normal checks pass, so the class is {cls}: {PHRASE[cls]}.")
        else:
            lines.append(f"The probe for `{cls}` ({PHRASE[cls]}) is not reproduced, and normal behaviour is intact, so the contract is safe.")
        final = cls if vulnerable else "none"
        label = final
    think = "\n".join(lines)
    total = len(prompt) + len(think) + len(final)
    if total > BUDGET:
        return None, "over_budget"
    target = f"<think>\n{think}\n</think>\nAnswer: {final}"
    train = split == "train"
    pid = hashlib.sha256((family + "\0" + prompt).encode()).hexdigest()[:32]
    row = {"id": pid, "prompt": prompt, "answer": final, "family": family, "domain": "smart_contract",
           "trainer_domain": "smart_contract", "corpus_version": CORPUS if train else CORPUS + "-eval",
           "split_group": split, "partition": "train" if train else "dev", "quality": "verified",
           "review_status": "approved", "permitted_use": "training" if train else "evaluation",
           "label_basis": "evm-oracle", "label": label, "think": think, "target": target,
           "defect_class": cls, "shown_variant": "vulnerable" if shown == src_v else "safe",
           "contract_id": hashlib.sha256(shown.encode()).hexdigest()[:16],
           "canonical_sha256": canonical_sha(shown, v_ver if shown == src_v else s_ver),
           "runtime_sha256": shown_rec["runtime_sha256"], "solc_version": shown_rec["version"],
           "oracle": {"scenario": case["scenario"], "params": case["P"], "pair": pair, "fix_style": fix["style"] if isinstance(fix, dict) else "v8-checked-arithmetic",
                      "solc_sha256": eo.solc_sha(shown_rec["version"]), "limits": {"gas_cap": GAS_CAP, "loop_n": LOOP_N}},
           "chars": {"prompt": len(prompt), "think": len(think), "answer": len(final), "total": total}}
    return row, ""


def recheck_row(row: dict) -> list[str]:
    """Re-run both sides through the oracle from the stored sources; returns a list of problems."""
    o, probs = row["oracle"], []
    cls = row["defect_class"]
    case = {"cls": cls, "P": o["params"]}
    for side, want_defect in (("vulnerable", True), ("fixed", False)):
        rec = o["pair"][side]
        r = RUNNERS[cls](rec["version"], rec["source"], o["params"])
        if not r["func"]:
            probs.append(f"{side}: functional tests fail")
        if r["defect"] != want_defect:
            probs.append(f"{side}: defect={r['defect']} want {want_defect}")
        if [list(x) for x in r["steps"]] != [list(x) for x in rec["steps"]]:
            probs.append(f"{side}: steps differ")
    shown = extract_source(row["prompt"])
    vs, fs = o["pair"]["vulnerable"]["source"], o["pair"]["fixed"]["source"]
    if row["family"] == "defect-id":
        if shown != (vs if row["shown_variant"] == "vulnerable" else fs):
            probs.append("shown source is not the recorded variant")
        if row["answer"] != (cls if row["shown_variant"] == "vulnerable" else "none"):
            probs.append("answer/label mismatch")
    else:
        if shown != vs:
            probs.append("repair prompt is not the vulnerable source")
        if apply_answer(vs, row["answer"]) != fs:
            probs.append("answer does not reproduce the fixed source")
    return probs


# ------------------------------------------------------------------ driver
def label_plan(family, n, offset=0):
    out, k = [], offset
    for i in range(n):
        if family == "defect-id" and (i % 5) in (1, 3):
            out.append("none")
        else:
            out.append(CLASSES[k % len(CLASSES)])
            k += 1
    return out


def generate_family(family, seed, n_train, n_eval, stats):
    rng = random.Random(f"{seed}|{family}")
    seen, out, drops = set(), {"train": [], "eval": []}, {}
    for split, n in (("eval", n_eval), ("train", n_train)):
        for label in label_plan(family, n):
            for attempt in range(600):
                cls = rng.choice(CLASSES) if label == "none" else label
                ver = "0.7.6" if (cls == "integer-wrap" and label != "none") else rng.choice(VERSIONS)
                case = BUILDERS[cls](rng, ver)
                if family == "repair":
                    mode, fix = "repair", case["fixes"][0]
                elif label == "none":
                    mode = "safe"
                    if cls == "integer-wrap" and rng.random() < .4:
                        fix = "v8"
                    else:
                        fix = rng.choice(case["fixes"])
                else:
                    mode, fix = "vuln", rng.choice(case["fixes"])
                try:
                    row, why = build_row(family, split, case, mode, fix)
                except eo.OracleError as exc:
                    drops["compile_error"] = drops.get("compile_error", 0) + 1
                    drops.setdefault("compile_error_sample", str(exc)[:120])
                    continue
                if row is None:
                    drops[why] = drops.get(why, 0) + 1
                    continue
                pv, ps_ = row["oracle"]["pair"]["vulnerable"], row["oracle"]["pair"]["fixed"]
                keys = {canonical_sha(pv["source"], pv["version"]), canonical_sha(ps_["source"], ps_["version"])}
                if keys & seen or row["id"] in {r["id"] for r in out["train"] + out["eval"]}:
                    drops["dup_canonical"] = drops.get("dup_canonical", 0) + 1
                    continue
                seen |= keys
                out[split].append(row)
                break
            else:
                raise RuntimeError(f"{family}: could not fill {split} label {label}")
    stats[family] = drops
    return out


def audit(family, rows, seed, drops):
    def L(xs):
        xs = sorted(xs)
        return {"min": xs[0], "median": xs[len(xs) // 2], "p95": xs[int(len(xs) * .95)], "max": xs[-1]} if xs else {}
    a = {"family": family, "generator": "scripts/generators/sc_audit.py", "seed": seed, "corpus_version": CORPUS,
         "rows": {s: len(r) for s, r in rows.items()}, "dropped_candidates": drops, "budget_chars": BUDGET,
         "limitations_note": "see report"}
    for s, rs in rows.items():
        a[f"{s}_prompt_chars"] = L([r["chars"]["prompt"] for r in rs])
        a[f"{s}_think_chars"] = L([r["chars"]["think"] for r in rs])
        a[f"{s}_total_chars"] = L([r["chars"]["total"] for r in rs])
        labs, forms = {}, {}
        for r in rs:
            labs[r["label"]] = labs.get(r["label"], 0) + 1
            forms.setdefault(r["label"], set()).add(r["canonical_sha256"])
        a[f"{s}_labels"] = dict(sorted(labs.items()))
        a[f"{s}_canonical_forms_per_label"] = {k: len(v) for k, v in sorted(forms.items())}
        a[f"{s}_solc"] = {v: sum(1 for r in rs if r["solc_version"] == v) for v in VERSIONS}
        a[f"{s}_shown_variant"] = {k: sum(1 for r in rs if r["shown_variant"] == k) for k in ("vulnerable", "safe")}
        a[f"{s}_fix_styles"] = dict(sorted({k: sum(1 for r in rs if r["oracle"]["fix_style"] == k) for k in {r["oracle"]["fix_style"] for r in rs}}.items()))
    tr, ev = rows["train"], rows["eval"]
    a["disjoint"] = {k: not ({r[k] for r in tr} & {r[k] for r in ev}) for k in ("contract_id", "canonical_sha256", "runtime_sha256")}
    a["all_rows_both_outcomes_reproduced"] = all(
        r["oracle"]["pair"]["vulnerable"]["defect"] and not r["oracle"]["pair"]["fixed"]["defect"]
        and r["oracle"]["pair"]["vulnerable"]["functional"] and r["oracle"]["pair"]["fixed"]["functional"] for r in tr + ev)
    return a


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=20261010)
    ap.add_argument("--outdir", default=str(Path.home() / "cmqwen-families-new"))
    ap.add_argument("--families", nargs="*", default=list(FAMILIES))
    ap.add_argument("--train", type=int, default=200)
    ap.add_argument("--eval", type=int, default=60)
    args = ap.parse_args(argv)
    for fam in args.families:
        stats: dict = {}
        rows = generate_family(fam, args.seed, args.train, args.eval, stats)
        d = Path(args.outdir).expanduser() / f"sc-audit-v1-{fam}"
        d.mkdir(parents=True, exist_ok=True)
        for s in ("train", "eval"):
            with open(d / f"{s}.jsonl", "w") as fh:
                for r in rows[s]:
                    fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
        (d / "audit.json").write_text(json.dumps(audit(fam, rows, args.seed, stats[fam]), indent=1, sort_keys=True) + "\n")
        sums = "".join(f"{hashlib.sha256((d / n).read_bytes()).hexdigest()}  {n}\n" for n in ("train.jsonl", "eval.jsonl", "audit.json"))
        (d / "SHA256SUMS").write_text(sums)
        print(f"{fam}: train={len(rows['train'])} eval={len(rows['eval'])} -> {d} drops={stats[fam]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
