"""Tests of writing, unparsing, and Python-to-R conversion."""

from __future__ import annotations

import tempfile
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

import rdata
from rdata.conversion import ConverterFromPythonToR, convert_python_to_r_object
from rdata.conversion.to_r import convert_pd_array_to_np_array
from rdata.missing import R_FLOAT_NA, is_na, mask_na_values
from rdata.parser._parser import (
    FileTypes,
    RdataFormats,
    file_type,
    magic_dict,
    rdata_format,
)
from rdata.unparser import unparse_data

if TYPE_CHECKING:
    from rdata.conversion.to_r import Encoding
    from rdata.unparser import Compression, FileFormat, FileType


TESTDATA_PATH = rdata.TESTDATA_PATH

valid_compressions = [None, "bzip2", "gzip", "xz"]
valid_formats = ["xdr", "ascii", "binary"]


def decompress_data(data: bytes) -> bytes:
    """Decompress bytes."""
    filetype = file_type(memoryview(data))

    if filetype is FileTypes.bzip2:
        from bz2 import decompress  # noqa: PLC0415
    elif filetype is FileTypes.gzip:
        from gzip import decompress  # noqa: PLC0415
    elif filetype is FileTypes.xz:
        from lzma import decompress  # noqa: PLC0415
    else:
        return data

    return decompress(data)


fnames = sorted(
    [fpath.name for fpath in Path(str(TESTDATA_PATH)).glob("*.rd?")],
)


def parse_file_type_and_format(data: bytes) -> tuple[FileType, FileFormat]:
    """Parse file type and format from data."""
    view = memoryview(data)

    file_type_str: FileType
    file_format_str: FileFormat

    filetype = file_type(view)
    if filetype in {
            FileTypes.rdata_binary_v2,
            FileTypes.rdata_binary_v3,
            FileTypes.rdata_native_binary_v2,
            FileTypes.rdata_native_binary_v3,
            FileTypes.rdata_ascii_v2,
            FileTypes.rdata_ascii_v3,
            }:
        file_type_str = "rda"
        magic = magic_dict[filetype]
        view = view[len(magic):]
    else:
        file_type_str = "rds"

    rdataformat = rdata_format(view)
    if rdataformat is RdataFormats.XDR:
        file_format_str = "xdr"
    elif rdataformat in (RdataFormats.ASCII, RdataFormats.ASCII_CRLF):
        file_format_str = "ascii"
    elif rdataformat is RdataFormats.binary:
        file_format_str = "binary"
    else:
        msg = "Unknown file format"
        raise ValueError(msg)

    return file_type_str, file_format_str


@pytest.mark.parametrize("fname", fnames, ids=fnames)
def test_unparse(fname: str) -> None:
    """Test unparsing RData object to a file."""
    with (TESTDATA_PATH / fname).open("rb") as f:
        data = decompress_data(f.read())
        file_type, file_format = parse_file_type_and_format(data)
        r_data = rdata.parser.parse_data(
            data, expand_altrep=False, extension=f".{file_type}")

        try:
            out_data = unparse_data(
                r_data, file_format=file_format, file_type=file_type)
        except NotImplementedError as e:
            pytest.xfail(str(e))

        if file_format == "ascii":
            data = data.replace(b"\r\n", b"\n")

        assert data == out_data


@pytest.mark.filterwarnings("ignore:Missing constructor")
@pytest.mark.parametrize("fname", fnames, ids=fnames)
@pytest.mark.parametrize("expand_altrep", [True, False])
def test_convert_to_r(fname: str, expand_altrep: bool) -> None:  # noqa: FBT001
    """Test converting Python data to RData object."""
    with (TESTDATA_PATH / fname).open("rb") as f:
        # Skip test files without unique transformation
        if fname in [
            # encoding not kept in Python
            "test_encodings.rda",
            "test_encodings_v3.rda",
            # attributes not kept in Python
            "test_list_attrs.rda",
            "test_file.rda",
            "test_altrep_wrap_real_attributes.rds",
            "test_altrep_wrap_real_class_attribute.rds",
            # conversion issues
            "test_empty_dataframe.rda",
            "test_empty_dataframe_without_names.rda",
        ]:
            pytest.skip("ambiguous R-to-Python-to-R transformation")

        data = decompress_data(f.read())
        file_type, file_format = parse_file_type_and_format(data)

        r_data = rdata.parser.parse_data(
            data, expand_altrep=expand_altrep, extension=f".{file_type}")

        try:
            py_data = rdata.conversion.convert(r_data)
        except NotImplementedError as e:
            pytest.skip(str(e))

        encoding: Encoding
        encoding = r_data.extra.encoding  # type: ignore [assignment]
        if encoding is None:
            encoding = "cp1252" if "win" in fname else "utf-8"
        else:
            encoding = encoding.lower()  # type: ignore [assignment]

        converter = ConverterFromPythonToR(
            encoding=encoding,
            format_version=r_data.versions.format,
            r_version_serialized=r_data.versions.serialized,
        )

        try:
            new_r_data = converter.convert_to_r_data(
                py_data,
                file_type=file_type,
            )
        except NotImplementedError as e:
            pytest.xfail(str(e))

        assert str(r_data) == str(new_r_data)
        assert r_data == new_r_data

        # Check further that the resulting unparsed data is correct to ensure
        # that Python-to-R conversion hasn't created any odd objects that can't
        # be unparsed
        if not expand_altrep:
            file_type, file_format = parse_file_type_and_format(data)
            out_data = unparse_data(
                new_r_data, file_format=file_format, file_type=file_type)

            if file_format == "ascii":
                data = data.replace(b"\r\n", b"\n")

            assert data == out_data


def test_convert_to_r_rda_missing_names() -> None:
    """Test checking that data for RDA has variable names."""
    converter = ConverterFromPythonToR()
    with pytest.raises(TypeError, match=r"(?i)data must be a dictionary"):
        converter.convert_to_r_data("hello", file_type="rda")


def test_convert_to_r_rda_nonstr_names() -> None:
    """Test checking that RDA variable names are strings."""
    converter = ConverterFromPythonToR()
    with pytest.raises(ValueError, match=r"(?i)keys must be strings"):
        converter.convert_to_r_data({1: "hello"}, file_type="rda")


def test_convert_to_r_empty_rda() -> None:
    """Test checking that data for RDA has variable names."""
    py_data: dict[str, Any] = {}
    converter = ConverterFromPythonToR()
    with pytest.raises(ValueError, match=r"(?i)data must not be empty"):
        converter.convert_to_r_data(py_data, file_type="rda")


def test_unparse_bad_rda() -> None:
    """Test checking that data for RDA has variable names."""
    py_data = "hello"
    converter = ConverterFromPythonToR()
    r_data = converter.convert_to_r_data(py_data)
    with pytest.raises(ValueError, match=r"(?i)must be dictionary-like"):
        unparse_data(r_data, file_type="rda")


def test_convert_to_r_bad_encoding() -> None:
    """Test checking encoding."""
    converter = ConverterFromPythonToR(
        encoding="non-existent",  # type: ignore [arg-type]
    )
    with pytest.raises(LookupError, match=r"(?i)unknown encoding"):
        converter.convert_to_r_object("ä")


def test_convert_to_r_unsupported_encoding() -> None:
    """Test checking encoding."""
    converter = ConverterFromPythonToR(
        encoding="cp1250",  # type: ignore [arg-type]
    )
    with pytest.raises(ValueError, match=r"(?i)unsupported encoding"):
        converter.convert_to_r_object("ä")


def test_convert_to_r_nonstr_dict_keys() -> None:
    """Test checking non-string dict keys."""
    converter = ConverterFromPythonToR()
    with pytest.raises(ValueError, match=r"(?i)keys must be strings"):
        converter.convert_to_r_object({"a": 1, 2: 2})


@pytest.mark.parametrize("file_format", valid_formats)
@pytest.mark.parametrize("value", [-2**31 - 1, 2**31])
def test_unparse_big_int(file_format: FileFormat, value: int) -> None:
    """Test checking too large integers."""
    converter = ConverterFromPythonToR()
    r_data = converter.convert_to_r_data(value)
    with pytest.raises(ValueError, match=r"(?i)not castable"):
        unparse_data(r_data, file_format=file_format)


def test_unparse_binary_magic_rds() -> None:
    """Test writing native binary RDS magic."""
    converter = ConverterFromPythonToR()
    r_data = converter.convert_to_r_data([1, 2, 3])

    out_data = unparse_data(r_data, file_format="binary", file_type="rds")

    assert out_data[:2] == b"B\n"


def test_unparse_binary_magic_rda() -> None:
    """Test writing native binary RDA magic."""
    converter = ConverterFromPythonToR()
    r_data = converter.convert_to_r_data({"x": [1]}, file_type="rda")

    out_data = unparse_data(r_data, file_format="binary", file_type="rda")

    assert out_data.startswith(b"RDB")
    assert out_data[5:7] == b"B\n"


def test_convert_dataframe_pandas_dtypes() -> None:
    """Test converting dataframe with pandas dtypes."""
    df1 = pd.DataFrame(
        {
            "int": np.array([10, 20, 30], dtype=np.int32),
            "float": [1.1, 2.2, 3.3],
            "string": ["x", "y", "z"],
            "bool": [True, False, True],
            "complex": [4+5j, 6+7j, 8+9j],
        },
        index=range(3),
    )

    index = pd.RangeIndex(3)
    df2 = pd.DataFrame(
        {
            "int": pd.Series(
                [10, 20, 30],
                dtype=pd.Int32Dtype(),
                index=index,
            ),
            "float": pd.Series(
                [1.1, 2.2, 3.3],
                dtype=pd.Float64Dtype(),
                index=index,
            ),
            "string": pd.Series(
                ["x", "y", "z"],
                dtype=pd.StringDtype(),
                index=index,
            ),
            "bool": pd.Series(
                [1, 0, 1],
                dtype=pd.BooleanDtype(),
                index=index,
            ),
            "complex": pd.Series(
                [4+5j, 6+7j, 8+9j],
                dtype=complex,
                index=index,
            ),
        },
        index=index,
    )

    r_obj1 = convert_python_to_r_object(df1)
    r_obj2 = convert_python_to_r_object(df2)

    assert str(r_obj1) == str(r_obj2)
    assert r_obj1 == r_obj2


def test_convert_dataframe_rangeindex() -> None:
    """Test converting dataframe with rangeindex."""
    data = {"data": np.array([10, 20, 30], dtype=np.int32)}

    df1 = pd.DataFrame(data, index=pd.RangeIndex(3))
    df2 = pd.DataFrame(data, index=pd.Index([0, 1, 2]))

    r_obj1 = convert_python_to_r_object(df1)
    r_obj2 = convert_python_to_r_object(df2)

    assert str(r_obj1) != str(r_obj2)
    assert r_obj1 != r_obj2


def test_convert_dataframe_rangeindex_flattened() -> None:
    """Test converting dataframe with rangeindex."""
    data = {"data": np.array([10, 20, 30], dtype=np.int32)}

    df1 = pd.DataFrame(data, index=pd.RangeIndex(3, 8, 2))
    df2 = pd.DataFrame(data, index=pd.Index([3, 5, 7]))

    r_obj1 = convert_python_to_r_object(df1)
    r_obj2 = convert_python_to_r_object(df2)

    assert str(r_obj1) == str(r_obj2)
    assert r_obj1 == r_obj2


@pytest.mark.parametrize("compression", [*valid_compressions, "fail"])
@pytest.mark.parametrize("file_format", [*valid_formats, None, "fail"])
@pytest.mark.parametrize("file_type", ["rds", "rda"])
def test_write_file(
    compression: Compression,
    file_format: FileFormat,
    file_type: FileType,
) -> None:
    """Test writing RData object to a real file with compression."""
    expectation: AbstractContextManager[Any] = nullcontext()
    if file_format not in valid_formats:
        expectation = pytest.raises(
            ValueError,
            match=r"(?i)unknown file format",
        )
    if compression not in valid_compressions:
        expectation = pytest.raises(
            ValueError,
            match=r"(?i)unknown compression",
        )

    py_data = {"key": "Hello", "none": None}
    suffix = ".rds" if file_type == "rds" else ".rda"
    read = rdata.read_rds if file_type == "rds" else rdata.read_rda
    write = rdata.write_rds if file_type == "rds" else rdata.write_rda
    with tempfile.TemporaryDirectory() as tmpdir:
        fpath = Path(tmpdir) / f"file{suffix}"

        with expectation:
            write(
                fpath,
                py_data,
                file_format=file_format,
                compression=compression,
            )
            assert py_data == read(fpath)


@pytest.mark.parametrize("pd_dtype", [pd.Float64Dtype(), pd.Float32Dtype()])
def test_convert_pd_floating_array_masking(
    pd_dtype: pd.Float64Dtype | pd.Float32Dtype,
) -> None:
    """Test masking behavior for pandas FloatingArray conversion."""
    series_no_na = pd.Series([1.5, 2.5, 3.5], dtype=pd_dtype)
    converted_no_na = convert_pd_array_to_np_array(series_no_na.array)
    assert not isinstance(converted_no_na, np.ma.MaskedArray)
    assert converted_no_na.dtype == np.float64
    np.testing.assert_array_equal(converted_no_na, [1.5, 2.5, 3.5])

    series_with_na = pd.Series([1.5, pd.NA, 3.5], dtype=pd_dtype)
    converted_na = convert_pd_array_to_np_array(series_with_na.array)
    assert isinstance(converted_na, np.ma.MaskedArray)
    assert converted_na.dtype == np.float64
    np.testing.assert_array_equal(converted_na.mask, [False, True, False])
    assert bool(is_na(converted_na.data[1]))
    assert bool(is_na(converted_na.fill_value))


@pytest.mark.parametrize("file_format", valid_formats)
def test_floating_array_na_vs_nan_roundtrip(file_format: FileFormat) -> None:
    """Test distinguishing R NA from NaN in pandas FloatingArray roundtrip."""
    expected = np.array([1.5, R_FLOAT_NA, np.nan, -2.5], dtype=np.float64)
    floating = pd.arrays.FloatingArray(
        np.array([1.5, 0.0, np.nan, -2.5], dtype=np.float64),
        mask=np.array([False, True, False, False]),
    )
    converted = convert_pd_array_to_np_array(floating)
    assert isinstance(converted, np.ma.MaskedArray)
    np.testing.assert_array_equal(
        converted.mask,
        [False, True, False, False],
    )
    assert bool(is_na(converted.data[1]))
    assert np.isnan(converted.data[2])
    assert not bool(is_na(converted.data[2]))

    df = pd.DataFrame({"val": pd.Series(floating, index=range(1, 5))})
    with tempfile.TemporaryDirectory() as tmpdir:
        fpath = Path(tmpdir) / "na_nan.rds"
        rdata.write_rds(fpath, df, file_format=file_format, compression=None)
        if file_format == "ascii":
            ascii_lines = fpath.read_text(encoding="ascii").splitlines()
            assert "NA" in ascii_lines
            assert "NaN" in ascii_lines

        loaded = rdata.read_rds(fpath)
        assert isinstance(loaded, pd.DataFrame)
        col = loaded["val"].to_numpy()
        np.testing.assert_array_equal(col[[0, 3]], expected[[0, 3]])
        np.testing.assert_array_equal(
            is_na(col),
            [False, True, False, False],
        )
        np.testing.assert_array_equal(
            np.isnan(col),
            [False, True, True, False],
        )


@pytest.mark.parametrize("file_format", valid_formats)
def test_unparse_masked_and_float32_arrays(file_format: FileFormat) -> None:
    """Test unparsing masked float arrays, unmasked MaskedArrays, float32."""
    # Masked float64 with non-NA underlying data and an explicit NaN
    masked_f64 = np.ma.array(
        data=[1.25, 99.0, np.nan],
        mask=[False, True, False],
    )
    # Masked float32 must promote to float64 before inserting R_FLOAT_NA
    masked_f32 = np.ma.array(
        data=np.array([2.5, -99.0], dtype=np.float32),
        mask=[False, True],
    )
    # Output of mask_na_values with custom fill_value
    masked_custom = mask_na_values(
        np.array([1.0, R_FLOAT_NA, np.nan], dtype=np.float64),
        fill_value=42.0,
    )
    # Unmasked MaskedArrays (mask=False) and plain float32
    unmasked_f64 = np.ma.array(
        data=[3.0, 4.0],
        mask=False,
    )
    unmasked_i32 = np.ma.array(
        data=np.array([5, 6], dtype=np.int32),
        mask=False,
    )
    masked_i8 = np.ma.array(
        data=np.array([7, 8], dtype=np.int8),
        mask=[False, True],
    )
    plain_f32 = np.array([0.5, 1.5], dtype=np.float32)
    # 2D masked float array
    masked_2d = np.ma.array(
        data=[[1.0, 2.0], [3.0, 4.0]],
        mask=[[False, True], [False, False]],
    )

    payload = {
        "masked_f64": masked_f64,
        "masked_f32": masked_f32,
        "masked_custom": masked_custom,
        "unmasked_f64": unmasked_f64,
        "unmasked_i32": unmasked_i32,
        "masked_i8": masked_i8,
        "plain_f32": plain_f32,
        "masked_2d": masked_2d,
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        fpath = Path(tmpdir) / "masked.rds"
        rdata.write_rds(
            fpath,
            payload,
            file_format=file_format,
            compression=None,
        )
        loaded = rdata.read_rds(fpath)
        assert isinstance(loaded, dict)

        np.testing.assert_array_equal(
            is_na(loaded["masked_f64"]),
            [False, True, False],
        )
        np.testing.assert_array_equal(
            loaded["masked_f64"][:1],
            masked_f64.data[:1],
        )
        assert np.isnan(loaded["masked_f64"][2])

        np.testing.assert_array_equal(
            is_na(loaded["masked_f32"]),
            [False, True],
        )
        np.testing.assert_array_equal(
            loaded["masked_f32"][:1],
            masked_f32.data[:1].astype(np.float64),
        )

        np.testing.assert_array_equal(
            is_na(loaded["masked_custom"]),
            [False, True, False],
        )
        assert np.isnan(loaded["masked_custom"][2])

        np.testing.assert_array_equal(loaded["unmasked_f64"], [3.0, 4.0])
        np.testing.assert_array_equal(loaded["unmasked_i32"], [5, 6])
        np.testing.assert_array_equal(
            is_na(loaded["masked_i8"]),
            [False, True],
        )
        np.testing.assert_array_equal(
            loaded["masked_i8"][:1],
            masked_i8.data[:1].astype(np.int32),
        )
        np.testing.assert_array_equal(loaded["plain_f32"], [0.5, 1.5])

        assert loaded["masked_2d"].shape == (2, 2)
        np.testing.assert_array_equal(
            is_na(loaded["masked_2d"]),
            [[False, True], [False, False]],
        )


def test_convert_unsupported_pd_array_raises() -> None:
    """Test unsupported pandas ExtensionArray raises NotImplementedError."""
    arr = pd.date_range("2025-01-01", periods=2).array
    with pytest.raises(NotImplementedError, match="pandas array"):
        convert_pd_array_to_np_array(arr)
