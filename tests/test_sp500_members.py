"""Tests for sp500_members.py. Independent personal project, public data only."""
import pytest
import requests

import sp500_members as sm


class Reply:
    def __init__(self, text, code=200):
        self.text, self.code = text, code

    def raise_for_status(self):
        if self.code >= 400:
            raise requests.HTTPError(f"{self.code}")


def table(n):
    return "Symbol,Security\n" + "\n".join(["BRK.B,Berkshire"] + [f"T{i},x" for i in range(n - 1)])


def test_good_download_is_saved_and_dots_become_dashes(tmp_path):
    c = str(tmp_path / "m.csv")
    names = sm.load_members(c, get=lambda *a, **k: Reply(table(503)))
    assert len(names) == 503 and "BRK-B" in names and "BRK.B" not in names
    assert sm.parse(open(c).read()) == names


@pytest.mark.parametrize("reply", [Reply("404: Not Found", 404), Reply("404: Not Found"), Reply(table(40))])
def test_bad_download_uses_saved_list_and_keeps_it(tmp_path, reply):
    c = str(tmp_path / "m.csv")
    good = sm.load_members(c, get=lambda *a, **k: Reply(table(503)))
    assert sm.load_members(c, get=lambda *a, **k: reply) == good
    assert sm.parse(open(c).read()) == good


def test_no_download_and_no_saved_list_fails_clearly(tmp_path):
    with pytest.raises(RuntimeError, match="no saved copy"):
        sm.load_members(str(tmp_path / "m.csv"), get=lambda *a, **k: Reply("", 404))
