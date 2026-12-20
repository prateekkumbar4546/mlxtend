import os

from mlxtend.file_io import find_filegroups, find_files


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return str(path)


def test_unrestricted_secondary_extension(tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    first = _touch(left / "pair.txt")
    second = _touch(right / "pair.bin")

    groups = find_filegroups(
        [str(left), str(right)], extensions=[".txt", None]
    )

    assert groups == {"pair": [first, second]}


def test_literal_dollar_in_basename(tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    first = _touch(left / "cash$.txt")
    second = _touch(right / "cash$.txt")

    groups = find_filegroups(
        [str(left), str(right)], extensions=[".txt", ".txt"]
    )

    assert groups == {"cash$": [first, second]}


def test_multi_character_rstrip(tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    first = _touch(left / "value.txt")
    second = _touch(right / "val.txt")

    groups = find_filegroups(
        [str(left), str(right)],
        extensions=[".txt", ".txt"],
        rstrip="ue",
    )

    assert groups == {"val": [first, second]}


def test_recursive_ignore_invisible(tmp_path):
    visible = _touch(tmp_path / "visible.txt")
    _touch(tmp_path / ".hidden.txt")
    _touch(tmp_path / ".hidden_dir" / "secret.txt")
    nested = _touch(tmp_path / "sub" / "nested.txt")

    results = find_files(
        "", str(tmp_path), recursive=True, ignore_invisible=True
    )

    assert sorted(results) == sorted([visible, nested])
    assert all(
        not part.startswith(".")
        for result in results
        for part in os.path.relpath(result, tmp_path).split(os.sep)
    )


def test_unrestricted_base_extension(tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    first = _touch(left / "pair.bin")
    second = _touch(right / "pair.txt")

    groups = find_filegroups(
        [str(left), str(right)], extensions=[None, ".txt"]
    )

    assert groups == {"pair": [first, second]}


def test_recursive_include_invisible(tmp_path):
    visible = _touch(tmp_path / "visible.txt")
    hidden = _touch(tmp_path / ".hidden.txt")
    secret = _touch(tmp_path / ".hidden_dir" / "secret.txt")

    results = find_files(
        "", str(tmp_path), recursive=True, ignore_invisible=False
    )

    assert sorted(results) == sorted([visible, hidden, secret])
