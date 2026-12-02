"""Capture teacher-forced and decode scores for matched public test sentences."""

import argparse
import json
import math
from pathlib import Path
from statistics import correlation, mean
from uuid import uuid4

from transformers import AutoTokenizer

from memt_sglang.client import NativeClient
from memt_sglang.protocol import MemoryRequest


def score(client, session, epoch, query, target):
    with client.lease(session) as lease:
        response = client.transport(
            dict(
                rid=MemoryRequest(session, "query", uuid4().hex).rid,
                memt_epoch=epoch,
                memt_lease=lease,
                input_ids=query + target,
                sampling_params=dict(temperature=0, max_new_tokens=1),
                return_logprob=True,
                logprob_start_len=len(query) - 1,
            )
        )
    values = response["meta_info"]["input_token_logprobs"][-len(target) :]
    assert [v[1] for v in values] == target
    return [v[0] for v in values]


def capture(url, model):
    tk = AutoTokenizer.from_pretrained(
        model, local_files_only=True, trust_remote_code=True
    )

    def encode(text):
        return tk.encode(text, add_special_tokens=False)

    client = NativeClient(url, timeout=600)
    epoch = client.capabilities()["epoch"]
    examples = [
        ("Alder", "seven", "Friday"),
        ("Willow", "three", "Monday"),
        ("Cedar", "nine", "Sunday"),
        ("Maple", "five", "Tuesday"),
    ]
    result = []
    for name, n, day in examples:
        session = client.create_session(epoch=epoch)
        try:
            for stage in range(3):
                if stage == 1:
                    client.commit(
                        session,
                        encode(f"The archive label is {name}. There are {n} items."),
                    )
                if stage == 2:
                    client.commit(
                        session,
                        encode(
                            f"The team moved the visit to {day}. Keep the same archive label."
                        ),
                    )
                question = encode(
                    "Use the archive notes to describe the label, item count and visit. Answer:"
                )
                target = encode(
                    f"The archive is labeled {name} and contains {n} items. The team plans to visit on {day}."
                )
                values = score(client, session, epoch, question, target)
                generation = client.query(
                    session,
                    question,
                    max_new_tokens=8,
                    sampling={"temperature": 0, "sampling_seed": 17},
                )
                result.append(
                    dict(
                        name=name,
                        stage=stage,
                        ids=target,
                        logprobs=values,
                        greedy=generation["output_ids"],
                    )
                )
        finally:
            client.close(session)
    return result


def compare(a, b):
    reference = []
    candidate = []
    same = 0
    if len(a) != len(b):
        raise ValueError("Different number of queries")
    for x, y in zip(a, b):
        if (x["name"], x["stage"], x["ids"]) != (y["name"], y["stage"], y["ids"]):
            raise ValueError("Teacher-forced tokens are not aligned")
        if len(x["logprobs"]) != len(x["ids"]) or len(y["logprobs"]) != len(y["ids"]):
            raise ValueError("Missing teacher-forced scores")
        reference.extend(x["logprobs"])
        candidate.extend(y["logprobs"])
        same += x["greedy"] == y["greedy"]
    diffs = sorted(abs(x - y) for x, y in zip(reference, candidate))
    return dict(
        queries=len(a),
        tokens=len(reference),
        pearson=correlation(reference, candidate),
        mean_abs=mean(diffs),
        p99_abs=diffs[math.ceil(len(diffs) * 0.99) - 1],
        max_abs=max(diffs),
        same_greedy=same,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser(
        "capture", help="Score fixed target tokens before and after two writes"
    )
    record.add_argument("url")
    record.add_argument("tokenizer")
    record.add_argument("output", type=Path)
    diff = commands.add_parser(
        "compare", help="Compare two captures from the same tokenizer"
    )
    diff.add_argument("reference", type=Path)
    diff.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.command == "capture":
        args.output.write_text(json.dumps(capture(args.url, args.tokenizer)) + "\n")
    else:
        result = compare(
            json.loads(args.reference.read_text()),
            json.loads(args.candidate.read_text()),
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
