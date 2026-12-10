"""Tests for scripts/verifiers/evm_oracle.py (skip cleanly if sc-oracle assets are absent)."""
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "verifiers"))
pytest.importorskip("eth", reason="py-evm not importable (use sc-oracle evm-venv)")
import evm_oracle as eo  # noqa: E402

pytestmark = pytest.mark.skipif(
    not (eo.SOLC_DIR / "SHA256SUMS").is_file() or not (eo.SOLC_DIR / "solc-0.8.24").is_file(),
    reason="sc-oracle solc assets missing")

VERSIONS = ["0.6.12", "0.7.6", "0.8.24"]
OPTS = [None, 200]

ERC20 = """
pragma solidity >=0.6.0;
contract Tok {
    mapping(address => uint256) public balanceOf;
    uint256 public totalSupply;
    event Transfer(address indexed from, address indexed to, uint256 value);
    constructor() public { balanceOf[msg.sender] = 1000; totalSupply = 1000; }
    function transfer(address to, uint256 v) external returns (bool) {
        require(balanceOf[msg.sender] >= v, "bal");
        balanceOf[msg.sender] -= v; balanceOf[to] += v;
        emit Transfer(msg.sender, to, v);
        return true;
    }
    function deposit() external payable { balanceOf[msg.sender] += msg.value; }
    function twice(uint256 x) external pure returns (uint256) { return x * 2; }
}
"""

MANY = """
pragma solidity >=0.6.0;
contract Many {
    uint256 public a; uint256 public b;
    function f1(uint256 x) external { a = x; }
    function f2(uint256 x) external { b = x; }
    function f3(address x) external view returns (uint256) { return x == address(0) ? a : b; }
    function f4(bool x) external pure returns (bool) { return !x; }
    function f5(uint8 x, uint256 y) external { a = x + y; }
    function f6() external payable { a += msg.value; }
    function f7(bytes32 z) external pure returns (bytes32) { return z; }
    function f8(uint256 x) external returns (uint256) { b += x; return b; }
}
"""

WRAP = """
pragma solidity >=0.6.0;
contract W { function sub(uint256 a, uint256 b) external pure returns (uint256) { return a - b; } }
"""


def _word(n):
    return eo.abi_word(n)


@pytest.mark.parametrize("opt", OPTS)
@pytest.mark.parametrize("ver", VERSIONS)
def test_erc20_execution(ver, opt):
    c = eo.compile(ERC20, ver, opt)["Tok"]
    assert c.receipt["solc_version"] == ver and len(c.receipt["solc_sha256"]) == 64
    evm = eo.EVM(c.receipt["evm_version"])
    me = eo.EVM.addr(0xD0)
    other = eo.EVM.addr(0xBEEF)
    evm.fund(me, 10**18)
    addr, res = evm.deploy(c.creation, deployer=me)
    assert res.success and addr
    sel = eo.selector("transfer(address,uint256)")
    assert sel.hex() == "a9059cbb"
    r = evm.call(addr, sel + _word(int.from_bytes(other, "big")) + _word(300), caller=me)
    assert r.success and int.from_bytes(r.returndata, "big") == 1
    assert len(r.logs) == 1 and r.gas_used > 0 and r.storage_diff
    r = evm.call(addr, sel + _word(1) + _word(5000), caller=me)
    assert not r.success and r.error == "Revert" and b"bal" in r.revert_data and not r.storage_diff
    r = evm.call(addr, eo.selector("twice(uint256)") + _word(21))
    assert int.from_bytes(r.returndata, "big") == 42
    # non-payable function rejects value
    assert not evm.call(addr, sel + _word(1) + _word(0), value=1, caller=me).success


@pytest.mark.parametrize("opt", OPTS)
@pytest.mark.parametrize("ver", VERSIONS)
@pytest.mark.parametrize("src,name", [(ERC20, "Tok"), (MANY, "Many")])
def test_analyser_matches_abi(ver, opt, src, name):
    c = eo.compile(src, ver, opt)[name]
    a = eo.analyse(c.runtime)
    ref = eo.abi_signatures(c.abi)
    assert set(a["functions"]) == set(ref)
    chk = eo.cross_check(c.runtime, c.abi)
    assert not chk["missing_selectors"] and not chk["extra_selectors"], chk
    # state-changing/payable classification must agree (view vs pure is best-effort and reported)
    for s, m in chk["mutability_mismatch"].items():
        assert m["abi"] in ("view", "pure") and m["analysed"] in ("view", "pure"), chk
    for s, f in a["functions"].items():
        assert f["payable"] == (ref[s]["mutability"] == "payable"), (s, ref[s])
    assert not a["has_delegatecall"] and not a["has_selfdestruct"]
    assert a["sstore_pcs"]


@pytest.mark.parametrize("ver", VERSIONS)
def test_binary_search_dispatch_and_literal_slots(ver):
    c = eo.compile(MANY, ver, None)["Many"]
    a = eo.analyse(c.runtime)
    assert len(a["functions"]) == 10  # a, b getters + f1..f8
    assert {0, 1} <= set(a["sstore_literal_slots"])
    # execution agrees with the table: f1 writes slot 0
    evm = eo.EVM(c.receipt["evm_version"])
    addr, _ = evm.deploy(c.creation)
    r = evm.call(addr, eo.selector("f1(uint256)") + _word(7))
    assert r.success and list(r.storage_diff.values())[0][0] == (0, 7)


def test_unchecked_wrap_by_version():
    calldata = eo.selector("sub(uint256,uint256)") + _word(1) + _word(2)
    out = {}
    for ver in ("0.7.6", "0.8.24"):
        c = eo.compile(WRAP, ver, None)["W"]
        evm = eo.EVM(c.receipt["evm_version"])
        addr, _ = evm.deploy(c.creation)
        out[ver] = evm.call(addr, calldata)
    assert out["0.7.6"].success and int.from_bytes(out["0.7.6"].returndata, "big") == 2**256 - 1
    assert not out["0.8.24"].success


def test_delegatecall_selfdestruct_sites():
    src = """pragma solidity >=0.6.0;
    contract P { address t; function go(bytes calldata d) external { (bool ok,) = t.delegatecall(d); require(ok); }
                 function kill() external { selfdestruct(payable(msg.sender)); } }"""
    a = eo.analyse(eo.compile(src, "0.8.24", None)["P"].runtime)
    assert a["has_delegatecall"] and a["has_selfdestruct"]


def test_timeout_and_gas_limit():
    src = "pragma solidity >=0.6.0; contract L { function spin() external { while (true) {} } }"
    c = eo.compile(src, "0.8.24", None)["L"]
    evm = eo.EVM("london", gas_limit=50_000_000, timeout=0.5)
    addr, _ = evm.deploy(c.creation)
    r = evm.call(addr, eo.selector("spin()"))
    assert not r.success and r.error in ("timeout", "OutOfGas")
    evm2 = eo.EVM("london", gas_limit=100_000)
    addr, _ = evm2.deploy(c.creation)
    assert evm2.call(addr, eo.selector("spin()")).error == "OutOfGas"


def test_tampered_solc_fails_closed(tmp_path, monkeypatch):
    for f in eo.SOLC_DIR.iterdir():
        if f.name in ("SHA256SUMS", "solc-0.8.24"):
            shutil.copy(f, tmp_path / f.name)
    monkeypatch.setattr(eo, "SOLC_DIR", tmp_path)
    assert eo.compile(WRAP, "0.8.24", None)  # untampered copy passes
    (tmp_path / "solc-0.8.24").chmod(0o755)
    with open(tmp_path / "solc-0.8.24", "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(eo.OracleError, match="sha256 mismatch"):
        eo.compile(WRAP, "0.8.24", None)
    with pytest.raises(eo.OracleError):
        eo.compile(WRAP, "0.6.12", None)  # binary absent -> fail closed


def test_bounded_execution_trace_receipt():
    src = """pragma solidity >=0.6.0; contract T { uint256 public x;
        function set(uint256 n) external { x = n; }
    }"""
    c = eo.compile(src, "0.8.24", None)["T"]
    evm = eo.EVM(c.receipt["evm_version"])
    addr, deployed = evm.deploy(c.creation)
    assert deployed.success and addr
    trace = eo.execute_trace(evm, [{"to": "0x" + addr.hex(),
                                    "caller": "0xca11",
                                    "calldata": "0x" + (eo.selector("set(uint256)") + _word(9)).hex()}])
    assert trace["step_count"] == 1
    result = trace["steps"][0]["result"]
    assert result["success"] and result["storage_diff"]
    assert result["storage_diff"]["0x" + addr.hex()]["0"] == [0, 9]
    step = trace["steps"][0]
    assert len(step["runtime_sha256"]) == 64
    assert step["code_analysis"]["sstore_pcs"]
    assert step["result"]["opcode_trace"] and step["result"]["opcode_trace"][0]["mnemonic"]
    assert step["result"]["opcode_trace"][0]["call_depth"] == 0
    assert step["result"]["opcode_trace"][0]["gas_remaining"] > 0
    assert step["result"]["opcode_trace_truncated"] is False
    assert step["balance_before"]["caller"] >= step["balance_after"]["caller"]
    assert step["balance_delta"]["caller"] == (step["balance_after"]["caller"] - step["balance_before"]["caller"])
    assert step["block_context"] == {"timestamp": 1, "chain_id": 1, "gas_limit": 30_000_000}


def test_evm_rejects_invalid_block_context():
    with pytest.raises(eo.OracleError, match="block context"):
        eo.EVM(timestamp=-1)


def test_execution_trace_rejects_unbounded_sequence():
    with pytest.raises(eo.OracleError, match="limit"):
        eo.execute_trace(object(), [{"to": "0x" + "00" * 20}] * 33)
    with pytest.raises(eo.OracleError, match="trace limit"):
        eo.execute_trace(object(), [], max_opcode_trace=0)


@pytest.mark.parametrize("step, message", [
    ({"to": "0x00"}, "20 bytes"),
    ({"to": "0x" + "00" * 20, "calldata": "0xzz"}, "invalid calldata"),
    ({"to": "0x" + "00" * 20, "value": -1}, "value exceeds"),
    ({"to": "0x" + "00" * 20, "caller": -1}, "caller is outside"),
    ({"to": "0x" + "00" * 20, "caller": "bad"}, "caller must be an integer"),
])
def test_execution_trace_rejects_unsafe_fixture_inputs(step, message):
    with pytest.raises(eo.OracleError, match=message):
        eo.execute_trace(object(), [step])


def test_execution_trace_rejects_oversized_runtime():
    class State:
        def get_code(self, _):
            return b"\x00" * 3
    class FakeEvm:
        state = State()
        def call(self, *_args, **_kwargs):
            raise AssertionError("oversized code must be rejected before execution")
    with pytest.raises(eo.OracleError, match="runtime exceeds"):
        eo.execute_trace(FakeEvm(), [{"to": "0x" + "00" * 20}], max_code_size=2)


def test_exploit_trace_requires_fixed_version_to_block_effect():
    def row(success, diff):
        return {"result": {"success": success, "storage_diff": diff}}
    vulnerable = {"steps": [row(True, {"0x01": {"0": [0, 1]}})]}
    fixed = {"steps": [row(False, {})]}
    verdict = eo.compare_exploit_traces(vulnerable, fixed)
    assert verdict == {"vulnerable_success": True, "vulnerable_state_change": True,
                       "fixed_blocks_effect": True, "steps": 1}
    with pytest.raises(eo.OracleError, match="reproduces"):
        eo.compare_exploit_traces(vulnerable, vulnerable)
    altered = {"steps": [dict(vulnerable["steps"][0], calldata="0x02") ]}
    with pytest.raises(eo.OracleError, match="differ"):
        eo.compare_exploit_traces(altered, fixed)


@pytest.mark.parametrize("version,pragma", [("0.4.26", "^0.4.24"), ("0.5.17", "^0.5.0")])
def test_old_solc_compiles_and_runs(version, pragma):
    src = ("pragma solidity %s;\ncontract Old { uint256 public v; function set(uint256 x) public { v = x; } "
           "function get() public view returns (uint256) { return v; } }" % pragma)
    comp = list(eo.compile(src, version).values())[0]
    evm = eo.EVM(eo.default_evm_version(version))
    addr, _ = evm.deploy(comp.creation)
    assert addr is not None
    assert evm.call(addr, eo.selector("set(uint256)") + eo.abi_word(7)).success
    assert int.from_bytes(evm.call(addr, eo.selector("get()")).returndata[-32:], "big") == 7
