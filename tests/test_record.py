from xai_epf.run import pass_fingerprints


def test_the_code_fingerprint_ignores_line_endings_and_sees_any_other_edit(tmp_path):
    package = tmp_path / "xai_epf"
    (package / "contract").mkdir(parents=True)
    (package / "cli.py").write_bytes(b"import os\n\nprint(os.sep)\n")
    (package / "contract" / "record.py").write_bytes(b"# a comment\nx = 1\n")
    linux = pass_fingerprints._code(package)
    (package / "cli.py").write_bytes(b"import os\r\n\r\nprint(os.sep)\r\n")
    assert pass_fingerprints._code(package) == linux
    (package / "contract" / "record.py").write_bytes(b"# another comment\nx = 1\n")
    assert pass_fingerprints._code(package) != linux


def test_the_environment_fingerprint_ignores_line_endings_and_sees_a_version_change(
    tmp_path,
):
    # The entry of LightGBM in the project's `uv.lock`.

    entry = '[[package]]\nname = "lightgbm"\nversion = "{}"\n'
    lock = tmp_path / "uv.lock"
    lock.write_bytes(entry.format("4.7.0").encode())
    linux = pass_fingerprints._environment(lock)
    lock.write_bytes(entry.format("4.7.0").replace("\n", "\r\n").encode())
    assert pass_fingerprints._environment(lock) == linux
    lock.write_bytes(entry.format("4.6.0").encode())
    assert pass_fingerprints._environment(lock) != linux
