import json

import pytest

from ds3_build_advisor.data.js_literal import (
    extract_literal,
    js_literal_to_json,
    parse_literal,
    parse_table,
)


def convert(text: str):
    return json.loads(js_literal_to_json(text))


@pytest.mark.parametrize(
    ("js", "expected"),
    [
        ("[!0,!1]", [True, False]),
        ("[.8,-.5,1.5,2,1e3]", [0.8, -0.5, 1.5, 2, 1000.0]),
        ('{alters:"",alter_value:0}', {"alters": "", "alter_value": 0}),
        ("[true,false,null]", [True, False, None]),
    ],
)
def test_rewrites_non_json_patterns(js, expected):
    assert convert(js) == expected


def test_strings_are_copied_untouched():
    # Each string contains something that would be rewritten outside a string.
    js = r"""["Havel's Ring",".5 bonus","!0","key:value","say \"hi\" [x]"]"""
    assert convert(js) == ["Havel's Ring", ".5 bonus", "!0", "key:value", 'say "hi" [x]']


def test_unknown_identifier_fails_loudly():
    with pytest.raises(ValueError, match="undefined"):
        js_literal_to_json("[1,undefined]")


def test_extract_array_stops_at_matching_bracket():
    source = 'var a=1;X.T=[[1,"a]"],[2,[3]]],X.U=[9];'
    assert extract_literal(source, "X.T") == '[[1,"a]"],[2,[3]]]'
    assert parse_literal(source, "X.U") == [9]


def test_extract_object_literal():
    source = 'w.C={schema:["level","vigor"],Knight:[9,12]},w.D=1;'
    assert parse_literal(source, "w.C") == {"schema": ["level", "vigor"], "Knight": [9, 12]}


def test_extract_missing_name():
    with pytest.raises(KeyError):
        extract_literal("X.T=[1]", "X.Nope")


def test_parse_table_zips_header():
    source = 'T=[["id","name"],[1,"Dagger"],[2,"Club"]]'
    assert parse_table(source, "T") == [{"id": 1, "name": "Dagger"}, {"id": 2, "name": "Club"}]


def test_parse_table_fills_optional_trailing_column():
    source = 'T=[["id","name","effects"],[1,"Dagger"],[2,"Club",["x"]]]'
    rows = parse_table(source, "T", optional_trailing={"effects": []})
    assert rows == [
        {"id": 1, "name": "Dagger", "effects": []},
        {"id": 2, "name": "Club", "effects": ["x"]},
    ]


def test_parse_table_rejects_missing_required_column():
    source = 'T=[["id","name","effects"],[1]]'
    with pytest.raises(ValueError, match="expected 3"):
        parse_table(source, "T", optional_trailing={"effects": []})
