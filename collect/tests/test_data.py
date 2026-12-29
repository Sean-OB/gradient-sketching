"""The training data built by the release: DeepMath-103K in the DAPO-Math format, and the teacher
positives as a pretokenized SFT store."""
import hashlib

import pytest

from collect import deepmath


def test_deepmath_format():
    qs = [" What is 1+1? ", "Name a prime.", "What is 1+1?", "Pick (A) or (B).", "Solve x^2=4."]
    ans = ["2", " 7 ", "3", "", "\n\\pm 2\n"]
    d = deepmath.dapo_format(qs, ans)
    assert [p[0]["content"] for p in d.prompt] == [deepmath.PRE + q + deepmath.POST for q in
                                                   ("What is 1+1?", "Name a prime.", "Solve x^2=4.")]
    assert [r["ground_truth"] for r in d.reward_model] == ["2", "7", "\\pm 2"]  # first occurrence kept
    assert [e["index"] for e in d.extra_info] == [hashlib.md5(q.encode()).hexdigest() for q in
                                                  ("What is 1+1?", "Name a prime.", "Solve x^2=4.")]
    assert set(d.data_source) == {"math_dapo"} and all(p[0]["role"] == "user" for p in d.prompt)
    assert deepmath.PRE.endswith("the answer to the problem.\n\n") and "Answer:" in deepmath.POST


def test_teacher_positives_keep_raw_ids_and_mask_the_prompt():
    pytest.importorskip("skyrl")
    from collect.teacher_positives import positives

    out = {"prompt_token_ids": [[1, 2, 3], [1, 2, 3], [4, 5]], "response_ids": [[7, 8], [9], [6, 6, 6]],
           "rewards": [1.0, -1.0, 1.0]}
    d = positives(out, ["0", "0", "1"])
    assert d.input_ids.tolist() == [[1, 2, 3, 7, 8], [4, 5, 6, 6, 6]]
    assert d.loss_mask.tolist() == [[0, 0, 0, 1, 1], [0, 0, 1, 1, 1]]
    assert d.prompt.tolist() == [0, 1] and d.response_tokens.tolist() == [2, 3]
    assert positives({**out, "rewards": [-1.0] * 3}, ["0", "0", "1"]).empty
