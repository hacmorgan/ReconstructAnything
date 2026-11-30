from pathlib import Path

import pytest

from reconstruct_anything import config as config_module
from reconstruct_anything.config import load_tuning_ssh_host


def test_ssh_host_from_config(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[tuning]\nssh_host = "enzo.lan"\n', encoding="utf-8")

    assert load_tuning_ssh_host(config) == "enzo.lan"


def test_ssh_host_defaults_to_the_hostname(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config.toml"
    config.write_text("[storage]\nfree_space_floor = 1\n", encoding="utf-8")
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", tmp_path / "absent.toml")
    monkeypatch.setattr(config_module.socket, "gethostname", lambda: "enzo")

    assert load_tuning_ssh_host(config) == "enzo"
    assert load_tuning_ssh_host() == "enzo"


def test_an_explicit_config_must_exist(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_tuning_ssh_host(tmp_path / "absent.toml")


@pytest.mark.parametrize("value", ['""', "3", "true"])
def test_a_bad_ssh_host_names_the_key(tmp_path: Path, value: str) -> None:
    config = tmp_path / "config.toml"
    config.write_text(f"[tuning]\nssh_host = {value}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"tuning.*ssh_host"):
        load_tuning_ssh_host(config)


@pytest.mark.parametrize("value", ['"enzo lan"', '"-oProxyCommand=x"', '"enzo\\t"', '" enzo"'])
def test_an_ssh_host_with_spaces_or_a_leading_dash_is_refused(tmp_path: Path, value: str) -> None:
    config = tmp_path / "config.toml"
    config.write_text(f"[tuning]\nssh_host = {value}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"\[tuning\] ssh_host"):
        load_tuning_ssh_host(config)


def test_a_tuning_setting_that_is_not_a_table_names_it(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text('tuning = "enzo"\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"\[tuning\]"):
        load_tuning_ssh_host(config)
