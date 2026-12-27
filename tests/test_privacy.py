import subprocess
import zipfile

import check_privacy as cp
import pytest


def test_the_repository_is_clean():
    if subprocess.run(["git", "-C", str(cp.ROOT), "rev-parse"], capture_output=True).returncode:
        pytest.skip("not a git checkout")
    assert cp.main([]) == 0


@pytest.mark.parametrize(
    "name, text, expected",
    [
        ("notes.md", "see /Users/" + "someone/photos", "home directory"),
        ("notes.md", "see C:\\Users\\" + "someone", "home directory"),
        ("page.txt", "src=data:image/jpeg;base64," + "A1b2" * 20, "embedded picture"),
        ("config.py", "token = 'hf_" + "a1B2" * 9 + "'", "access token"),
        ("config.py", "pass" + "word = 'correct-horse'", "possible secret"),
        ("key.txt", "-----BEGIN " + "RSA PRIVATE KEY-----", "private key"),
        ("setup.cfg", "author_email = jane@" + "company.org", "email address"),
        ("results/run_001/summary.md", "", "generated folder"),
        ("photo.jpg", "", "image file"),
        ("cache.npz", "", "embeddings"),
        ("docs/annotations_train.csv", "", "generated result"),
        ("docs/review.html", "", "generated report"),
        ("a.txt", "bought at ACME today", "private term, line 2"),
        ("acme/list.txt", "", "in the file name"),
    ],
)
def test_private_content_is_found(tmp_path, name, text, expected):
    terms = tmp_path / "terms.txt"
    terms.write_text("# names\nacme\n", encoding="utf-8")
    found = cp.check(name, text.encode(), cp.load_terms(terms))
    assert any(expected in f for f in found), found
    assert not any("ACME" in f or "someone" in f for f in found)  # findings do not repeat private values


def test_ordinary_code_is_not_reported(tmp_path):
    terms = tmp_path / "terms.txt"
    terms.write_text("acme\n", encoding="utf-8")
    text = "path = '/home/user/data'\nmail = 'someone@example.com'\nacmeism = 1\nx = '/Users/" + "real/x'  # privacy-check: ok\n"
    assert cp.check("src/visionrigor/templates/review.html", text.encode(), cp.load_terms(terms)) == []


def test_only_the_approved_picture_passes():
    name = "docs/assets/review-demo.png"
    assert set(cp.APPROVED_PICTURES.values()) == {name}
    assert "image file" in cp.check(name, b"\x89PNG other content\0", [])[0]
    if (cp.ROOT / name).exists():  # not in the packages
        data = (cp.ROOT / name).read_bytes()
        assert cp.check(name, data, []) == [] and cp.check("docs/assets/other.png", data, []) != []


def test_staged_versions_and_history_are_checked(tmp_path, monkeypatch, capsys):
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=T", "-c", "user.email=t@example.com", *a], check=True, capture_output=True)
    git("init", "-q")
    file = tmp_path / "a.txt"
    file.write_text("/Users/" + "someone/x", encoding="utf-8")
    git("add", "a.txt")
    file.write_text("clean", encoding="utf-8")  # only the staged version is private
    monkeypatch.setattr(cp, "ROOT", tmp_path)
    assert cp.main([]) == 1 and "a.txt:1: path in a home directory" in capsys.readouterr().out
    git("commit", "-qm", "one")
    git("commit", "-qam", "two")
    assert cp.main([]) == 0 and cp.main(["--history"]) == 1
    assert "T <t@example.com>" in capsys.readouterr().out


def test_packages_are_checked(tmp_path):
    with zipfile.ZipFile(tmp_path / "p.whl", "w") as archive:
        archive.writestr("visionrigor/results/run/review.html", "x")
    assert cp.main(["--dist", str(tmp_path / "p.whl")]) == 1
