import pytest

from visionrigor import annotations as an
from visionrigor.dataset import DatasetError
from visionrigor.runs import Run

OLD_HEADER = "pair_id,image_path,assigned_class,annotation,comment,ranking_method,ranking,rank,closest_other_class\n"


def make(sha="a" * 64, annotation=an.CORRECT, class_id="1", **values):
    fields = {"dataset": "data", "assigned_class": "apple", "image_path": "1/x.png"} | values
    return an.Annotation(sha, class_id=class_id, annotation=annotation, **fields)


def test_written_annotations_are_read_back_unchanged(tmp_path):
    original = [make(comment='=1+1, "quoted"\nnew line', corrected_class="pear", annotation=an.INCORRECT, issue="Other")]
    an.write(tmp_path / "a.csv", original)
    assert "'=1+1" in (tmp_path / "a.csv").read_text(encoding="utf-8")
    found, problems = an.read(tmp_path / "a.csv")
    assert not problems and [a.__dict__ | {"source": ""} for a in found] == [original[0].__dict__]


def test_reader_accepts_spreadsheet_files_and_reports_bad_rows(tmp_path):
    path = tmp_path / "a.csv"
    path.write_text("\ufeffimage_sha256;class_id;assigned_class;annotation;comment\nh1;1;apple;correct LABEL;\nh2;1;apple;maybe;\nh3;1;apple;;only a comment\n", encoding="utf-8")
    found, problems = an.read(path)
    assert [a.annotation for a in found] == [an.CORRECT]
    assert "line 3: unknown annotation 'maybe'" in problems[0] and "line 4: a comment without" in problems[1]
    path.write_text("name,value\na,b\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="not an annotation export"):
        an.read(path)


def test_contradictions_are_set_aside_and_never_resolved_silently():
    files = [[make(annotation=an.CORRECT, source="one")], [make(annotation=an.INCORRECT, source="two")]]
    merged = an.merge(files)
    assert not merged.annotations and [a.source for a in merged.conflicts[files[0][0].key]] == ["one", "two"]
    chosen = an.merge(files, prefer_last=True)
    assert [a.annotation for a in chosen.annotations.values()] == [an.INCORRECT] and "used the last one" in chosen.notes[0]
    # The same verdict with two different corrections is a contradiction as well.
    wrong = lambda name: [make(annotation=an.INCORRECT, corrected_class=name)]
    assert an.merge([wrong("pear"), wrong("plum")]).conflicts and not an.merge([wrong("pear"), wrong(""), wrong("Pear")]).conflicts


def test_repeated_annotations_keep_all_information():
    files = [[make(comment="bruised", source="one")], [make(source="two")], [make(comment="dark", source="three")]]
    merged = an.merge(files)
    (result,) = merged.annotations.values()
    assert merged.repeated == 2 and result.comment == "bruised / dark" and result.source == "one / two / three"
    skipped = an.merge([[make()], [make(annotation=an.SKIP)]])
    assert [a.annotation for a in skipped.annotations.values()] == [an.CORRECT]


def test_annotations_follow_the_content_not_the_name_or_number(shapes, audited):
    first = Run(audited())
    row = next(r for r in first.rows if r["image_path"] == "banana/002.png")
    note = make(row["image_sha256"], an.INCORRECT, class_id="banana", image_path="banana/002.png")
    # A new file shifts all pair ids, and the annotated image gets another name.
    (shapes / "banana" / "002.png").rename(shapes / "banana" / "renamed.png")
    (shapes / "apple" / "0000.png").write_bytes((shapes / "pear" / "001.png").read_bytes())
    second = Run(audited(name="later"))
    merged = an.merge([[note]], second)
    (key,) = merged.annotations
    assert next(r["image_path"] for r in second.rows if (r["image_sha256"], r["class_id"]) == key) == "banana/renamed.png"
    # The same picture in another class is another question.
    copy = make(next(r for r in second.rows if r["image_path"] == "pear/001.png")["image_sha256"], class_id="pear")
    assert list(an.merge([[copy]], second).annotations) == [copy.key]
    assert an.merge([[make(copy.image_sha256, class_id="banana")]], second).unmatched


def test_old_exports_are_matched_by_path_and_class_not_by_pair_id(tmp_path, audited):
    run = Run(audited())
    path = tmp_path / "old.csv"
    path.write_text(OLD_HEADER + "p00001,banana/002.png,banana,Incorrect label,,E,global,1,pear\np00002,banana/003.png,apple,Correct label,,E,global,2,pear\n", encoding="utf-8")
    merged = an.merge([an.read(path)[0]], run)
    (result,) = merged.annotations.values()
    assert result.image_path == "banana/002.png" and len(result.image_sha256) == 64 and merged.by_path == 1
    assert [a.image_path for a in merged.unmatched] == ["banana/003.png"]


@pytest.mark.parametrize(
    "values, suspicious",
    [
        (dict(annotation=an.INCORRECT, assigned_class="Blueberry box", comment="blue berry carton"), True),
        (dict(annotation=an.INCORRECT, assigned_class="red banana", comment="this is a regular banana"), False),
        (dict(annotation=an.INCORRECT, assigned_class="apple", comment="banana"), False),
        (dict(annotation=an.INCORRECT, assigned_class="apple", corrected_class="Apple"), True),
        (dict(annotation=an.CORRECT, assigned_class="apple", corrected_class="pear"), True),
        (dict(annotation=an.UNASSESSABLE, assigned_class="apple", comment="label is correct"), True),
        (dict(annotation=an.CORRECT, assigned_class="apple", comment="hard to see"), False),
    ],
)
def test_possible_slips_are_reported(values, suspicious):
    assert bool(an.inconsistencies([make(**values)], ["apple", "banana", "pear"])) == suspicious
