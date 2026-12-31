import json

from falsepass import fields


def test_every_field_is_changed_in_every_record():
    text = json.dumps({"total": 3, "ok": True, "lines": [{"kg": 1.5, "code": "A7"}, {"kg": 2.0, "code": "B8"}], "note": "a remark of quite a few more words than six"})
    found = dict(fields.changes("/app/out.json", text))
    assert list(found) == ["every_field", "numbers_nan", "total", "ok", "lines[].kg", "lines[].code"]
    assert [r["kg"] for r in json.loads(found["lines[].kg"])["lines"]] == [4.0, 5.0] and json.loads(found["lines[].kg"])["total"] == 3
    assert [r["code"] for r in json.loads(found["lines[].code"])["lines"]] == ["B8", "A7"]  # another value of the same field
    assert found["numbers_nan"].count("NaN") == 3 and json.loads(fields.rewritten("x.json", text)) == json.loads(text)


def test_a_dictionary_used_as_a_table_is_one_record_type():
    text = json.dumps({"cases": {f"C{i}": {"action": "pay", "sum": None} for i in range(4)}})
    assert [label for label, _ in fields.changes("a.json", text)] == ["every_field", "cases{}.action"]  # null everywhere: nothing to change


def test_csv_and_json_lines():
    assert dict(fields.changes("a.csv", "id,price\n1,2.50\n2,3.00\n")) == {"every_field": "id,price\n2,3.50\n3,4.00\n", "numbers_nan": "id,price\nnan,nan\nnan,nan\n", "id": "id,price\n2,2.50\n1,3.00\n", "price": "id,price\n1,3.00\n2,2.50\n"}
    assert fields.rewritten("a.csv", "id,price\r\n1,2\r\n") == "id,price\r\n1,2\r\n"
    assert dict(fields.changes("a.jsonl", '{"a": "x"}\n{"a": "y"}\n')) == {"every_field": '{"a": "changed"}\n{"a": "changed"}\n', "a": '{"a": "y"}\n{"a": "x"}\n'}


def test_what_is_no_data_file_gives_nothing():
    for name, text in (("a.txt", "5"), ("a.json", "{"), ("a.json", ""), ("a.csv", "one line\n"), ("a.csv", "a,b\n1\n"), ("a.json", "[]")):
        assert fields.changes(name, text) == []
