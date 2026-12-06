"""A few tests of the public entry points, as they behave today.

Deliberately few: the command language (``execute_commands`` and friends) is due a
refactor, so it is not pinned here. These pin the behaviour users rely on.
"""

import json

import pandas as pd
import pytest

from tabled import (
    DfFiles,
    auto_decode_bytes,
    collapse_columns,
    collapse_rows,
    coerce_json_columns,
    duplicate_groups,
    ensure_columns,
    ensure_first_columns,
    ensure_last_columns,
    expand_columns,
    expand_rows,
    pandas_json_dumps,
    upsert_data,
)


def test_dffiles_picks_the_format_from_the_extension(tmp_path):
    tables = DfFiles(str(tmp_path))
    df = pd.DataFrame({"item": ["a", "b"], "qty": [1, 2]})
    tables["sales.csv"] = df
    tables["sales.parquet"] = tables["sales.csv"]
    assert sorted(tables) == ["sales.csv", "sales.parquet"]
    assert tables["sales.parquet"].shape == (2, 2)
    assert (tmp_path / "sales.csv").read_text().splitlines()[0].endswith("item,qty")


def test_dffiles_reads_the_tables_of_a_sqlite_database(tmp_path):
    import sqlite3

    pytest.importorskip("duckdb")  # the `sqlite` extra (also in `test`)
    path = tmp_path / "db.sqlite"
    with sqlite3.connect(path) as conn:
        pd.DataFrame({"name": ["ann", "bob"], "age": [30, 40]}).to_sql("people", conn, index=False)
    tables = DfFiles(str(path))
    assert "people.parquet" in set(tables)  # tables are exposed as parquet keys
    assert tables["people.parquet"]["name"].tolist() == ["ann", "bob"]


def test_collapse_then_expand_rows_round_trips():
    df = pd.DataFrame({"k": [1, 1, 2], "v": [10, 11, 20]})
    collapsed = collapse_rows(df, by=["k"])
    assert collapsed.loc[collapsed["k"] == 1, "v"].iloc[0] == [10, 11]
    back = expand_rows(collapsed, ["v"]).sort_values(["k", "v"]).reset_index(drop=True)
    assert back.to_dict("list") == {"k": [1, 1, 2], "v": [10, 11, 20]}


def test_collapse_then_expand_columns_round_trips():
    df = pd.DataFrame({"id": [1, 2], "x": [3, 4], "y": [5, 6]})
    collapsed = collapse_columns(df, {"xy": ["x", "y"]})
    assert collapsed["xy"].tolist() == [{"x": 3, "y": 5}, {"x": 4, "y": 6}]
    expanded = expand_columns(collapsed, ["xy"])
    assert expanded.shape == (2, 3)
    assert sorted(expanded.columns)[0] == "id"


def test_upsert_adds_and_updates_columns():
    target = pd.DataFrame({"a": [1, 2]})
    out = upsert_data(target, pd.DataFrame({"a": [9, 8], "b": [3, 4]}))
    assert out["a"].tolist() == [9, 8] and out["b"].tolist() == [3, 4]
    assert upsert_data(None, pd.DataFrame({"z": [1]}))["z"].tolist() == [1]


def test_duplicate_groups_keeps_only_repeated_keys():
    df = pd.DataFrame({"k": ["a", "b", "a", "c"], "v": [1, 2, 3, 4]})
    out = duplicate_groups(df, "k")
    assert out["v"].tolist() == [1, 3]  # only the rows of the repeated key "a"
    assert set(out.index) == {"a"}


def test_column_ordering_helpers():
    df = pd.DataFrame({"a": [1], "b": [2], "c": [3]})
    assert list(ensure_first_columns(df, ["c", "zzz"]).columns) == ["c", "a", "b"]
    assert list(ensure_last_columns(df, ["a"]).columns) == ["b", "c", "a"]
    assert "new" in ensure_columns(df.copy(), ["new"], fill=0).columns


def test_auto_decode_bytes_falls_back_to_detection():
    assert auto_decode_bytes("héllo".encode("utf-8")) == "héllo"
    decoded = auto_decode_bytes("Привет, мир! Это длинный русский текст.".encode("cp1251"))
    assert "Привет" in decoded


def test_pandas_json_dumps_handles_pandas_and_numpy_values():
    df = pd.DataFrame({"a": [1, 2], "t": pd.to_datetime(["2020-01-01", "2020-01-02"])})
    assert json.loads(pandas_json_dumps({"df": df, "n": df["a"].sum()}))["n"] == 3


def test_coerce_json_columns_parses_json_strings():
    df = pd.DataFrame({"j": ['{"a": 1}', '{"a": 2}'], "s": ["x", "y"]})
    out = coerce_json_columns(df)
    assert out["j"].tolist() == [{"a": 1}, {"a": 2}]
    assert out["s"].tolist() == ["x", "y"]


def test_a_sqlite_read_without_duckdb_says_how_to_install_it(tmp_path, monkeypatch):
    import sqlite3
    import sys

    path = tmp_path / "db.sqlite"
    with sqlite3.connect(path) as conn:
        pd.DataFrame({"a": [1]}).to_sql("t", conn, index=False)
    monkeypatch.setitem(sys.modules, "duckdb", None)  # `import duckdb` now fails
    with pytest.raises(ModuleNotFoundError, match=r"\[sqlite\]"):
        list(DfFiles(str(path)))
