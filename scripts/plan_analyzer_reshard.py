"""Re-shard the unanalyzed strict-C candidates (D-20261002-45): every c-shard row whose analyzer sample_key has no final
decision in any earlier audit/admitted file goes into one of N balanced shard files."""
import glob, json, os, sys, collections
W = "/home/user/c-models-workspaces/historic-hr-971d1589"
sys.path.insert(0, W + "/scripts"); sys.path.insert(0, W)
from admit_output_candidates import sample_key_from_quad, item_quad
H = "/home/user/c-models/.logs/historic-rerun-20261001"
N = int(sys.argv[1]); GEN = sys.argv[2] if len(sys.argv) > 2 else "reshard"; OUT = H + "/" + GEN
ONYX = int(os.environ.get("ONYX_SHARDS", "0"))  # the LAST ONYX files of N belong to onyx; a row's file is a hash of its key, so no row is in two files
if not 0 <= ONYX < N:
    sys.exit("ONYX_SHARDS must be in [0, N)")
import hashlib
ONYX_PERMILLE = int(os.environ.get("ONYX_PERMILLE", str(1000 * ONYX // N)))  # onyx's share of rows, in thousandths (measured rows/hour ratio)
os.makedirs(OUT, exist_ok=True)
admitted_keys = set()
for f in glob.glob(H + "/**/admitted-*.json", recursive=True):
    doc = json.load(open(f)); samples = doc["samples"] if isinstance(doc, dict) and "samples" in doc else doc
    for s in samples:
        admitted_keys.add(sample_key_from_quad(item_quad(s["quadruplet"])))
audited = {}
NOT_A_DECISION = ("infrastructure", "timeout")  # the sandbox failed, the candidate was not judged
skipped_rejects = 0
for f in glob.glob(H + "/**/audit-*.jsonl", recursive=True):
    contended = ("/reshard/" in f) or ("/reshard-g2/" in f)  # these generations ran oversubscribed: their rejections are not trustworthy (g3 and later ran capped on a dedicated docker)
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if not r.get("admitted") and (contended or any(x in (r.get("failure_kind") or "") for x in NOT_A_DECISION)):
            skipped_rejects += 1
            continue
        audited[r["sample_key"]] = audited.get(r["sample_key"], False) or bool(r.get("admitted"))
# a decision is final if it was a rejection, or an admission that reached an admitted file
done = {k for k, a in audited.items() if (not a) or k in admitted_keys} | admitted_keys
print("rejections not counted as decisions (infrastructure/timeout or oversubscribed runs):", skipped_rejects)
print("audited keys", len(audited), "admitted keys", len(admitted_keys), "final decisions", len(done), flush=True)
# self-check: the analyzer's key for a shard row equals the key in its audit log
first = json.loads(open(H + "/audit-00.jsonl").readline())
row = json.loads(open(H + "/c-shard-00.jsonl").readlines()[first["line"] - 1])
assert sample_key_from_quad(item_quad(row)) == first["sample_key"], "key derivation differs from the analyzer"
shards = [open(f"{OUT}/d-{i:03d}.jsonl", "w") for i in range(N)]
seen, total, kept, dup, bad = set(), 0, 0, 0, 0
per = [0] * N
for f in sorted(glob.glob(H + "/c-shard-*.jsonl")):
    for line in open(f):
        total += 1
        try: key = sample_key_from_quad(item_quad(json.loads(line)))
        except Exception: bad += 1; key = None
        if key is not None:
            if key in done: continue
            if key in seen: dup += 1; continue
            seen.add(key)
        h = int(hashlib.sha256((key or line).encode()).hexdigest(), 16)
        if ONYX and h % 1000 < ONYX_PERMILLE:      # host by hash range, then a shard of that host by the next hash digits
            slot = (N - ONYX) + (h // 1000) % ONYX
        else:
            slot = (h // 1000) % (N - ONYX)
        shards[slot].write(line if line.endswith("\n") else line + "\n"); kept += 1; per[slot] += 1
for s in shards: s.close()
json.dump({"generation": GEN, "shards": N, "onyx_shards": ONYX, "rows_per_shard": per, "maple_rows": sum(per[:N - ONYX]),
           "onyx_rows": sum(per[N - ONYX:]), "onyx_permille": ONYX_PERMILLE,
           "assignment": "h=sha256(sample_key): host = onyx if h mod 1000 < onyx_permille; shard = (h div 1000) mod host shard count; onyx owns the last ONYX files"},
          open(OUT + "/split.json", "w"), indent=1)
print(json.dumps({"c_shard_rows": total, "remaining_written": kept, "duplicate_keys_dropped": dup, "unkeyable_kept": bad,
                  "per_shard": kept // N, "shards": N}))
