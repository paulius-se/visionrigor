import csv
import json

import pytest

from visionrigor import annotations as an
from visionrigor import review
from visionrigor.dataset import DatasetError
from visionrigor.runs import Run


def data_of(path):
    page = path.read_text(encoding="utf-8")
    assert page.count("</script>") == 2 and "http://" not in page and "https://" not in page
    return json.loads(page.split('type="application/json">')[1].split("</script>")[0])


def test_page_holds_only_the_most_unusual_images_and_their_references(audited):
    directory = audited("--top-k", "3")
    data, run = data_of(directory / "review.html"), Run(directory)
    assert [item["path"] for item in data["items"]] == [r["image_path"] for r in run.order()[:3]]
    used = {index for item in data["items"] for index, _ in item["same"] + item["different"]}
    assert {int(i) for i in data["pictures"]} == used
    for item in data["items"]:
        assert all(data["pictures"][str(i)]["class"] == item["class"] for i, _ in item["same"])
        assert all(data["pictures"][str(i)]["class"] != item["class"] for i, _ in item["different"])


def test_copies_within_a_class_get_one_card(shapes, audited):
    (shapes / "apple" / "copy.png").write_bytes((shapes / "apple" / "000.png").read_bytes())
    (shapes / "banana" / "copy.png").write_bytes((shapes / "apple" / "000.png").read_bytes())
    items = data_of(audited() / "review.html")["items"]
    keys = [item["key"] for item in items]
    assert len(keys) == len(set(keys)) == 15  # the copy in the other class is another question
    ranks = [item["scores"]["combined"][1] for item in items]
    assert ranks == sorted(ranks)


def test_names_cannot_break_out_of_the_page(shapes, audited, tmp_path):
    names = tmp_path / "names.csv"
    names.write_text('class_id,description\napple,"</script><img src=x onerror=alert(1)>"\n', encoding="utf-8")
    page = audited("--class-map", str(names)) / "review.html"
    assert "<img src=x" not in page.read_text(encoding="utf-8") and "</script><img src=x onerror=alert(1)>" in data_of(page)["classes"]


def test_selected_classes_and_images(audited):
    run = Run(audited())
    chosen = review.select(run, ["Banana", "pear/001.png", run.rows[0]["image_sha256"][:12]])
    assert sorted(r["image_path"] for r in chosen) == ["apple/000.png"] + [f"banana/{i:03d}.png" for i in range(6)] + ["pear/001.png"]
    with pytest.raises(DatasetError, match="'plum'"):
        review.select(run, ["plum"])


def test_earlier_annotations_are_shown(audited, tmp_path):
    directory = audited()
    row = Run(directory).order()[0]
    an.write(tmp_path / "a.csv", [an.Annotation(row["image_sha256"], "data", row["class_id"], row["assigned_class"], "", an.CORRECT, comment="fine")])
    assert review.main([str(directory), "--annotations", str(tmp_path / "a.csv")]) == 0
    items = data_of(directory / "review_selection.html")["items"]
    assert items[0]["before"] == {"annotation": an.CORRECT, "comment": "fine", "source": "a.csv"} and items[1]["before"] is None


def selection_of(directory):
    with open(directory / review.SELECTION, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_blind_page_does_not_contain_what_it_hides(audited):
    directory = audited()
    run = Run(directory)
    assert review.write_blind_review(run, directory, top=4, control=6, seed=3) == (10, 0)
    data, selection = data_of(directory / review.BLIND_PAGE), selection_of(directory)
    assert all(set(item) == {"key", "sha", "class_id", "class", "image"} for item in data["items"])
    page = (directory / review.BLIND_PAGE).read_text(encoding="utf-8")
    assert not any(r["image_path"] in page for r in run.rows)
    template = review.TEMPLATE.read_text(encoding="utf-8")
    assert "selection" not in str(sorted(data)) and data["pictures"] == {} and "control" not in page.replace(template.split("__DATA__")[1], "").replace(template.split("__DATA__")[0], "")
    # Order on the page equals the positions in the private file, and tells nothing about the group.
    assert [i["sha"] for i in data["items"]] == [r["image_sha256"] for r in sorted(selection, key=lambda r: int(r["position"]))]
    groups = [r["group"] for r in selection]
    assert groups.count("top") == 4 and groups != sorted(groups) and groups != sorted(groups, reverse=True)
    assert {int(r["combined_rank"]) for r in selection if r["group"] == "top"} == {1, 2, 3, 4}


def test_blind_selection_shows_every_picture_once(shapes, audited):
    for name in ("apple/copy.png", "banana/copy.png"):
        (shapes / name).write_bytes((shapes / "apple" / "000.png").read_bytes())
    run = Run(audited())
    chosen = review.blind_selection(run, 5, 9, 1, {})
    assert len({r["image_sha256"] for r in chosen}) == 14
    assert chosen == review.blind_selection(run, 5, 9, 1, {}) != review.blind_selection(run, 5, 9, 2, {})
    with pytest.raises(DatasetError, match="only 14 different images"):
        review.blind_selection(run, 5, 10, 1, {})


def test_images_annotated_earlier_are_not_asked_again(audited, tmp_path):
    directory = audited()
    run = Run(directory)
    row = run.order()[0]
    an.write(tmp_path / "a.csv", [an.Annotation(row["image_sha256"], "data", row["class_id"], row["assigned_class"], "", an.INCORRECT)])
    assert review.write_blind_review(run, directory, top=4, control=6, seed=3, annotations=[tmp_path / "a.csv"]) == (9, 1)
    assert row["image_sha256"] not in (directory / review.BLIND_PAGE).read_text(encoding="utf-8")
    kept = next(r for r in selection_of(directory) if r["previous_annotation"])
    assert kept["image_sha256"] == row["image_sha256"] and kept["group"] == "top" and kept["position"] == ""


def test_a_started_blind_review_is_not_replaced(audited):
    directory = audited()
    review.write_blind_review(Run(directory), directory, top=4, control=6, seed=3)
    review.write_blind_review(Run(directory), directory, top=4, control=6, seed=3)  # the same again is fine
    with pytest.raises(DatasetError, match="different selection"):
        review.write_blind_review(Run(directory), directory, top=4, control=6, seed=4)
