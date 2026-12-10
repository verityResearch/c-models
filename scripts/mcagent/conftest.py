"""mcAgent's imported training tests need torch; skip collecting them where it is absent (D-20261002-12)."""
import importlib.util

collect_ignore_glob = [] if importlib.util.find_spec("torch") else ["**/test_*.py", "test_*.py"]
