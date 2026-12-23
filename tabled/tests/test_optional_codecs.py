"""Optional codecs register on import, whichever of their dependencies are installed."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


def test_import_with_pyreadstat_installed():
    # 'sav' has a pandas decoder already; the pyreadstat block must not make
    # ``import tabled`` fail (a stand-in module plays pyreadstat)
    code = textwrap.dedent(
        """
        import sys, types
        fake = types.ModuleType("pyreadstat")
        fake.read_sav = lambda buffer: None
        sys.modules["pyreadstat"] = fake
        import tabled
        from tabled.wrappers import extension_to_decoder
        assert "sav" in extension_to_decoder
        """
    )
    repo_root = Path(__file__).resolve().parents[2]  # the code under test
    env = {**os.environ, "PYTHONPATH": str(repo_root)}
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=repo_root,
        env=env,
    )
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("extension", ["arrow", "mat"])
def test_optional_codec_round_trip(extension):
    pd = pytest.importorskip("pandas")
    pytest.importorskip({"arrow": "pyarrow", "mat": "scipy"}[extension])
    import tabled  # noqa: F401  (registers the optional codecs)
    from tabled.wrappers import extension_to_decoder, extension_to_encoder

    df = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
    encoded = extension_to_encoder[extension](df)
    assert isinstance(encoded, bytes)
    decoded = extension_to_decoder[extension](encoded)
    assert decoded.shape == (2, 2)
    if extension == "arrow":  # (mat keeps the values, not the column names)
        assert list(decoded.columns) == ["a", "b"]
