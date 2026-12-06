"""Out-of-the-box extension-decoding stores are dol's bytes stores under ``extension_based_wrap`` (#1)."""

import pandas as pd
import pytest
from dol import Files
from dol.zipfiledol import FilesOfZip, ZipFiles

from tabled.wrappers import add_extension_codec, extension_based_wrap, extension_to_decoder, extension_to_encoder

DF = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})


def test_a_local_folder_decodes_and_encodes_by_extension(tmp_path):
    store = extension_based_wrap(Files(str(tmp_path)))
    store["t.csv"] = DF
    store["u.json"] = DF
    assert b"a,b" in (tmp_path / "t.csv").read_bytes()  # csv text on disk, not a pickle
    assert store["t.csv"].equals(DF)
    assert store["u.json"].shape == DF.shape
    assert sorted(store) == ["t.csv", "u.json"]


def test_a_zip_archive_is_written_and_read_by_extension(tmp_path):
    path = str(tmp_path / "t.zip")
    store = extension_based_wrap(ZipFiles(path))
    store["t.csv"] = DF
    store["sub/u.json"] = DF
    reread = extension_based_wrap(FilesOfZip(path))  # a read-only view of the same archive
    assert reread["t.csv"].equals(DF)
    assert reread["sub/u.json"].shape == DF.shape


def test_a_key_without_a_known_extension_is_refused(tmp_path):
    store = extension_based_wrap(Files(str(tmp_path)))
    with pytest.raises(ValueError, match="extension"):
        store["noextension"] = DF


def test_a_registered_codec_is_used_by_the_stores_built_after_it(tmp_path):
    decoders, encoders = dict(extension_to_decoder), dict(extension_to_encoder)
    add_extension_codec("up", encoder=lambda text: text.upper().encode(), decoder=lambda b: b.decode().lower())
    try:
        store = extension_based_wrap(Files(str(tmp_path)))
        store["note.up"] = "Hello"
        assert (tmp_path / "note.up").read_bytes() == b"HELLO"
        assert store["note.up"] == "hello"
    finally:
        for registry, saved in ((extension_to_decoder, decoders), (extension_to_encoder, encoders)):
            registry.clear()
            registry.update(saved)
