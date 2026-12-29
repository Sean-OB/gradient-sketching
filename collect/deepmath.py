"""DeepMath-103K as a training set in the DAPO-Math format, the data of the runs the probe cells were
taken from (collect/README.md, Training runs).

The questions and final answers of zwhe99/DeepMath-103K, whitespace-stripped, deduplicated by
question (the first occurrence kept) and without the two questions whose answer is empty: 101,877
prompts, in the dataset's order, in DAPO-Math-17k's prompt template with the "Answer:" line.

    python -m collect.deepmath ~/data/deepmath/deepmath-103k-cleaned.parquet
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

SOURCE = "datasets/zwhe99/DeepMath-103K/data"
PRE = ("Solve the following math problem step by step. The last line of your response should be of the "
       "form Answer: $Answer (without quotes) where $Answer is the answer to the problem.\n\n")
POST = '\n\nRemember to put your answer on its own line after "Answer:".'


def dapo_format(questions, answers) -> pd.DataFrame:
    d = pd.DataFrame({"question": [q.strip() for q in questions], "answer": [a.strip() for a in answers]})
    d = d.drop_duplicates("question")
    d = d[d.answer != ""]
    return pd.DataFrame({
        "data_source": "math_dapo",
        "prompt": [[{"content": PRE + q + POST, "role": "user"}] for q in d.question],
        "ability": "MATH",
        "reward_model": [{"ground_truth": a, "style": "rule-lighteval/MATH_v2"} for a in d.answer],
        "extra_info": [{"index": hashlib.md5(q.encode()).hexdigest()} for q in d.question]})


def load_source() -> pd.DataFrame:
    """The two columns needed, read without downloading the solutions."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    parts = []
    for f in sorted(fs.glob(f"{SOURCE}/*.parquet")):
        with fs.open(f) as fh:
            parts.append(pq.read_table(fh, columns=["question", "final_answer"]).to_pandas())
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    src = load_source()
    out = dapo_format(src.question, src.final_answer)
    Path(sys.argv[1]).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(sys.argv[1])
    print(f"{len(src)} rows -> {len(out)} prompts in {sys.argv[1]}")
