"""Optional codecs register on import, whichever of their dependencies are installed."""

import subprocess
import sys
import textwrap

import pytest


def test_import_with_pyreadstat_installed():
    # 'sav' has a pandas decoder already; registering the pyreadstat one must not
    # make ``import tabled`` fail (a stand-in module plays pyreadstat)
    code = textwrap.dedent(
        """
        import sys, types
        fake = types.ModuleType("pyreadstat")
        import pandas as pd
        fake.read_sav = lambda buffer: (pd.DataFrame({"a": [1]}), "the metadata")
        sys.modules["pyreadstat"] = fake
        import tabled
        from tabled.wrappers import extension_to_decoder
        df = extension_to_decoder["sav"](b"x")
        assert df.pyreadstat_metadata == "the metadata", "not the pyreadstat decoder"
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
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
