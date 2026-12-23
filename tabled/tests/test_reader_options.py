"""Reader options (sep=..., ...) reach the pandas reader, and only the ones it takes."""

import io

import pandas as pd

from tabled import DfFiles, get_table
from tabled.wrappers import resolve_to_dataframe

SEMICOLON_CSV = b"a;b\n1;2\n"


def test_resolve_to_dataframe_hands_reader_options_to_the_reader():
    df = resolve_to_dataframe(SEMICOLON_CSV, "csv", sep=";")
    assert list(df.columns) == ["a", "b"]


def test_options_of_other_readers_are_left_out():
    # sheet_name is for excel: the csv reader must not get it
    df = resolve_to_dataframe(SEMICOLON_CSV, "csv", sep=";", sheet_name="x")
    assert list(df.columns) == ["a", "b"]


def test_get_table_with_reader_options():
    df = get_table(io.BytesIO(SEMICOLON_CSV), ext="csv", sep=";")
    assert list(df.columns) == ["a", "b"]


def test_df_files_with_extra_decoder_kwargs(tmp_path):
    (tmp_path / "t.csv").write_bytes(SEMICOLON_CSV)
    files = DfFiles(str(tmp_path), extra_decoder_kwargs={"sep": ";"})
    assert list(files["t.csv"].columns) == ["a", "b"]
