import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from llm_compare.aggregate import markdown, summarize
from llm_compare.make_prompt import ISA_FILE, PASS_DESCRIPTIONS, config_passes, make_prompt, parse_isa
from llm_compare.pack_traces import TRACE_HEADER, estimated_tokens, pack_traces
from llm_compare.score import parse_answer, score_answer
from llm_compare.stage import corpus_names, run_savant, sha256_file, stage_inputs


def write_run(dataset, index, events, program="toy"):
    run = dataset / "data" / program / "full" / "seed=1" / f"input={index}"
    run.mkdir(parents=True)
    (run / "trace.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    return run


def step(ip=0, op=19, **extra):
    return {"type": "step", "fid": 0, "depth": 0, "ip": ip, "op": op,
            "raw": "", "stack": [], "locals": [], **extra}


def pack(dataset, out, budget=3_000_000):
    return pack_traces(dataset, "toy", "full", 1, budget, out)


def test_pack_only_visible_fields(tmp_path):
    run = write_run(tmp_path, 0, [
        {"type": "call", "fid": 0, "depth": 0, "args": [42], "fn": "hidden_call"},
        step(raw="000001", stack=[True, 9223372036854775807], locals=[-2],
             fn="hidden_step", sem_op="VM_SECRET", imm=7777777, args=[8888888]),
        {"type": "return", "fid": 0, "depth": 0, "result": 1, "fn": "hidden_return"},
        {"type": "error", "message": "hidden_error"},
    ])
    (run / "labels.json").mkdir()  # Opening this as a file would fail.
    out = tmp_path / "pack"
    metadata = pack(tmp_path, out)
    data = (out / "traces.txt").read_bytes()
    assert data.decode() == TRACE_HEADER + (
        "# run 0\nC 0 0 [42]\nS 0 0 0 19 000001 2 [true,9223372036854775807] [-2]\nR 0 0 [1]\n"
    )
    assert metadata["sha256"] == hashlib.sha256(data).hexdigest()
    assert metadata["opcode_bytes"] == [19]


def test_pack_orders_whole_runs_by_size_and_then_index(tmp_path):
    write_run(tmp_path, 7, [step()])
    write_run(tmp_path, 2, [step()])
    write_run(tmp_path, 0, [step()] * 3)
    out = tmp_path / "pack"
    two_runs = len((TRACE_HEADER + "# run 2\nS 0 0 0 19 - 0 [] []\n# run 7\nS 0 0 0 19 - 0 [] []\n").encode())
    metadata = pack(tmp_path, out, estimated_tokens(two_runs) + 7)
    assert metadata["inputs_used"] == [2, 7]
    assert metadata["bytes"] == two_runs
    assert (out / "traces.txt").read_text().index("# run 2\n") < (out / "traces.txt").read_text().index("# run 7\n")
    assert not metadata["truncated"]
    assert metadata["steps_total_all"] == 5
    assert metadata["coverage_selected"] == 1
    assert metadata["coverage_all"] == 2 / 5


def test_pack_truncates_smallest_run_at_event_boundary(tmp_path):
    write_run(tmp_path, 2, [step(op=33), step(ip=4, op=31)])
    write_run(tmp_path, 0, [step(op=31)] * 3)
    out = tmp_path / "pack"
    expected = TRACE_HEADER + "# run 2\nS 0 0 0 33 - 0 [] []\n"
    budget = estimated_tokens(len(expected.encode()))
    metadata = pack(tmp_path, out, budget)
    assert (out / "traces.txt").read_text() == expected
    assert metadata["estimated_tokens"] <= budget
    assert metadata["truncated"]
    assert metadata["opcode_bytes"] == [33]
    assert metadata["runs"] == [{"input": 2, "events_used": 1, "events_total": 2,
                                  "steps_used": 1, "steps_total": 2, "truncated": True}]
    assert metadata["coverage_selected"] == 1 / 2
    assert metadata["coverage_all"] == 1 / 5


def test_score_last_block_and_inserted_addresses(tmp_path):
    run = write_run(tmp_path, 0, [step(ip, ip + 19) for ip in range(4)] + [step(0, 19)])
    labels = {"opcode_permutation": {"19": "VM_IMM", "20": "VM_SUMI", "21": "VM_IMM", "22": "VM_BACK",
                                     "23": "VM_STOP"},
              "functions": [{"func_id": 0, "instructions": [
                  {"byte_offset": 0, "origin": "orig", "is_dummy": False},
                  {"byte_offset": 1, "origin": "encode", "is_dummy": False},
                  {"byte_offset": 2, "origin": "junk", "is_dummy": True},
                  {"byte_offset": 3, "origin": "orig", "is_dummy": False},
                  {"byte_offset": 4, "origin": "junk", "is_dummy": True},
              ]}]}
    (run / "labels.json").write_text(json.dumps(labels))
    out = tmp_path / "pack"
    pack(tmp_path, out)
    answer = out / "answer.md"
    response = {"opcodes": {"19": {"op": "VM_IMM", "confidence": "high"},
                            "20": {"op": "VM_IMM", "confidence": "medium"},
                            "21": {"op": "UNKNOWN", "confidence": "low"},
                            "23": {"op": "VM_STOP", "confidence": "high"}},
                "inserted_ips": {"0": ["1", 1, 3, "04"], "1": [0]}, "function_summary": "Synthetic."}
    answer.write_text(f"Draft\n```json\n{{}}\n```\nFinal\n```json\n{json.dumps(response)}\n```\nAfter\n")
    score = score_answer(out, answer, tmp_path)
    assert score["accuracy"] == 1 / 4
    assert score["macro_f1"] == pytest.approx(1 / 6)
    assert (score["correct"], score["total"], score["unknown"]) == (1, 4, 2)
    assert score["wrong_bytes"] == [
        {"byte": 20, "true_op": "VM_SUMI", "predicted_op": "VM_IMM", "confidence": "medium"},
        {"byte": 21, "true_op": "VM_IMM", "predicted_op": "UNKNOWN", "confidence": "low"},
        {"byte": 22, "true_op": "VM_BACK", "predicted_op": "UNKNOWN", "confidence": None},
    ]
    assert [score["confidence"][level]["accuracy"] for level in ("high", "medium", "low")] == [1, 0, 0]
    sites = score["inserted_ips"]
    assert (sites["executed"], sites["predicted"], sites["ignored_unexecuted"]) == (4, 2, 2)
    assert sites["predicted_by_origin"] == {"encode": 1, "orig": 1}
    assert sites["dummy"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "prevalence": 0.25,
                              "actual": 1, "true_positive": 0,
                              "all_sites_baseline": {"precision": 0.25, "recall": 1.0, "f1": 0.4}}
    assert sites["non_orig"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "prevalence": 0.5,
                                 "actual": 2, "true_positive": 1,
                                 "all_sites_baseline": {"precision": 0.5, "recall": 1.0, "f1": 2 / 3}}
    (out / "score.json").write_text(json.dumps(score))
    summary = summarize(tmp_path)
    assert summary["means_by_config"][0]["accuracy"] == 1 / 4
    assert summary["pooled_by_config"][0]["accuracy"] is None
    assert "| 1/4 | 2 | scored |" in markdown(summary)


def test_invalid_last_json_block_writes_parse_error(tmp_path):
    write_run(tmp_path, 0, [step()])
    out = tmp_path / "pack"
    pack(tmp_path, out)
    answer = out / "answer.md"
    answer.write_text('```json\n{"opcodes": {}}\n```\n```json\n{invalid}\n```\n')
    score_file = out / "score.json"
    script = Path(__file__).resolve().parents[1] / "score.py"
    result = subprocess.run([sys.executable, str(script), "--pack", str(out), "--answer", str(answer),
                             "--dataset", str(tmp_path), "--out", str(score_file)],
                            capture_output=True, text=True)
    assert result.returncode == 1
    assert "parse error" in result.stdout
    assert json.loads(score_file.read_text())["parse_error"]
    with pytest.raises(ValueError, match="unclosed"):
        parse_answer(answer.read_text() + '```json\n{"opcodes": {}}\n')


def test_parse_isa_and_make_prompt(tmp_path):
    operations = parse_isa()
    assert len(operations) == 27
    assert ("VM_INVK", "call", "U16, U8", -1, -1) in operations
    assert ("VM_GOTO", "cf", "Rel16", 0, 0) in operations
    incomplete = tmp_path / "isa.go"
    incomplete.write_text("\n".join(line for line in ISA_FILE.read_text().splitlines()
                                    if '{VM_STOP, "VM_STOP"' not in line))
    with pytest.raises(ValueError, match="expected 27 distinct operations"):
        parse_isa(incomplete)
    write_run(tmp_path, 0, [step()])
    out = tmp_path / "pack"
    pack(tmp_path, out)
    make_prompt(out)
    prompt = (out / "prompt.md").read_text()
    assert TRACE_HEADER in prompt
    assert prompt.count("| `VM_") == 27
    assert "0x" not in prompt
    assert "{{" not in prompt


def test_stage_paths_and_prompts_hide_build_identity(tmp_path):
    names = corpus_names()
    assert len(names) == 24
    expected = {"full": ["junk", "opaque", "flatten", "encode", "permute"],
                "full_extended": ["shuffle", "junk", "bogus", "noise", "opaque", "subst", "transpose",
                                  "flatten", "encode", "permute"]}
    for index, (config, passes) in enumerate(expected.items()):
        assert config_passes(config) == passes
        name = "fib_rec"
        directory = tmp_path / f"{name}__{config}"
        directory.mkdir()
        trace = TRACE_HEADER + f"# run {index}\nS 0 0 0 19 - 0 [] []\n"
        (directory / "traces.txt").write_text(trace)
        metadata = {"program": name, "config": config, "sha256": sha256_file(directory / "traces.txt")}
        (directory / "pack.json").write_text(json.dumps(metadata))
        make_prompt(directory, config)
        staged = stage_inputs(directory, tmp_path / "stage", metadata)
        assert staged.name == f"b{metadata['sha256'][:12]}"
        assert (staged / "traces.txt").read_text() == trace
        prompt = (staged / "prompt.md").read_text()
        assert prompt == (directory / "prompt.md").read_text()
        assert [line for line in prompt.splitlines() if line.startswith("- ")] == [
            f"- {PASS_DESCRIPTIONS[item]}" for item in passes
        ]
        for value in (*staged.iterdir(), staged / "answer.md", prompt):
            assert all(word not in str(value).lower() for word in names | {"fib", "full", config, name})
    with pytest.raises(ValueError, match="configuration .* not found"):
        config_passes("invalid")


def test_runner_records_exit_and_hashes_without_invoking_savant(tmp_path, monkeypatch):
    write_run(tmp_path, 0, [step()], program="fib_rec")
    directory = tmp_path / "result"
    pack_traces(tmp_path, "fib_rec", "full", 1, 3_000_000, directory)
    make_prompt(directory)

    def run(command, stdout, stderr):
        assert stderr == subprocess.STDOUT
        stdout.write("synthetic subprocess output\n")
        out = Path(command[command.index("--out") + 1])
        out.write_text("synthetic answer")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run)
    assert run_savant(directory, tmp_path / "stage", tmp_path / "script.py") == 0
    meta = json.loads((directory / "answer.meta.json").read_text())
    assert meta["exit_code"] == 0
    assert meta["finished_at"] >= meta["started_at"]
    assert meta["sha256"] == {name: sha256_file(directory / name) for name in ("traces.txt", "prompt.md")}
    assert (directory / "answer.md").read_text() == "synthetic answer"
    assert (directory / "savant.log").read_text() == "synthetic subprocess output\n"

    def fail(command, stdout, stderr):
        return subprocess.CompletedProcess(command, 17)

    monkeypatch.setattr(subprocess, "run", fail)
    assert run_savant(directory, tmp_path / "stage", tmp_path / "script.py") == 1
    assert json.loads((directory / "answer.meta.json").read_text())["exit_code"] == 17
    assert "parse_error" in score_answer(directory, directory / "answer.md", tmp_path)


def test_fencing_hex_decimal_and_trailing_commas():
    answer = parse_answer('```json\n{"opcodes": {"255": {}}}\n```\n'
                          '```JSON model answer\n{"opcodes": {"0X13": {}, "020": {},}, '
                          '"function_summary": "keep ,} and ,] and \\"quoted\\"",}\n```\n')
    assert answer["opcodes"] == {19: {}, 20: {}}
    assert answer["function_summary"] == 'keep ,} and ,] and "quoted"'
    with pytest.raises(ValueError, match="invalid opcode byte"):
        parse_answer('```json\n{"opcodes":{"<byte>":{}}}\n```\n')


def test_scoring_normalizes_confidence_and_tolerates_invalid_entries(tmp_path):
    run = write_run(tmp_path, 0, [step(index, index) for index in range(7)])
    (run / "labels.json").write_text(json.dumps({"opcode_permutation": {str(i): "VM_IMM" for i in range(7)}}))
    directory = tmp_path / "pack"
    pack(tmp_path, directory)
    answer = directory / "answer.md"
    answer.write_text('''```json notes
{"opcodes": {"0": {"op": "vm_imm", "confidence": "HIGH"},
             "1": {"op": "VM_IMM", "confidence": null},
             "2": {"op": "VM_IMM"},
             "3": {"op": "vm_fake", "confidence": "certain"},
             "4": {"op": "unknown", "confidence": "MeDiUm"},
             "5": ["VM_IMM"],
             "6": {"op": 5, "confidence": "LOW"}},
 "inserted_ips": {"0": [true]},}
```
''')
    score = score_answer(directory, answer, tmp_path)
    assert score["correct"] == 3
    assert score["unknown"] == 2
    assert (score["invalid_confidence"], score["invalid_ops"], score["invalid_entries"]) == (3, 2, 1)
    assert [row["predicted_op"] for row in score["wrong_bytes"]] == ["VM_FAKE", "UNKNOWN", "UNKNOWN", "INVALID_OP"]
    assert score["confidence"]["high"]["total"] == 1
    assert score["confidence"]["medium"]["total"] == 1
    assert score["confidence"]["low"]["total"] == 4
    assert "inserted_ips_error" in score
    assert "inserted_ips" not in score


def test_opcode_coverage_includes_runs_outside_the_pack(tmp_path):
    run = write_run(tmp_path, 0, [step()])
    write_run(tmp_path, 1, [step(op=20)] * 2)
    (run / "labels.json").write_text('{"opcode_permutation": {"19": "VM_IMM", "20": "VM_DROP"}}')
    out = tmp_path / "pack"
    size = len((TRACE_HEADER + "# run 0\nS 0 0 0 19 - 0 [] []\n").encode())
    metadata = pack(tmp_path, out, estimated_tokens(size))
    answer = out / "answer.md"
    answer.write_text('```json\n{"opcodes": {}}\n```\n')
    expected = {"packed": 1, "full": 2, "missing_bytes": [20]}
    assert score_answer(out, answer, tmp_path)["opcode_coverage"] == expected
    del metadata["opcode_bytes_all"]
    (out / "pack.json").write_text(json.dumps(metadata))
    assert score_answer(out, answer, tmp_path)["opcode_coverage"] == expected


def test_configuration_pool_is_distinct_from_unweighted_program_mean(tmp_path):
    for index, program in enumerate(("fib_rec", "mulmod_peasant", "bit_reverse8", "crc8_arith")):
        out = tmp_path / program
        out.mkdir()
        total = 4 if index == 0 else 1
        correct = int(index != 0)
        nominal = ["VM_SUMI", "VM_IMM"][correct]
        metadata = {"program": program, "config": "full", "seed": 1, "inputs_used": [0], "runs_total": 12,
                    "coverage_selected": 1, "coverage_all": 0.1, "estimated_tokens": 5, "bytes": 12,
                    "opcode_bytes": list(range(total)), "truncated": False, "sha256": "digest"}
        (out / "pack.json").write_text(json.dumps(metadata))
        score = {"trace_sha256": "digest", "accuracy": correct / total, "macro_f1": correct / total,
                 "correct": correct, "total": total, "unknown": 0,
                 "opcode_rows": [{"true_op": "VM_IMM", "predicted_op": nominal}] * total}
        (out / "score.json").write_text(json.dumps(score))
    summary = summarize(tmp_path)
    assert summary["means_by_config"][0]["accuracy"] == 0.75
    assert summary["means_by_config"][0]["macro_f1"] == 0.75
    pooled, = summary["pooled_by_config"]
    assert pooled["rows"] == 7
    assert pooled["accuracy"] == 3 / 7
    assert pooled["macro_f1"] == pytest.approx(0.6)
    assert "T2’s headline" in markdown(summary)


@pytest.mark.parametrize("filename", ["traces.txt", "prompt.md"])
def test_answer_metadata_refuses_stale_pack(tmp_path, filename):
    run = write_run(tmp_path, 0, [step()])
    (run / "labels.json").write_text('{"opcode_permutation": {"19": "VM_IMM"}}')
    out = tmp_path / "pack"
    pack(tmp_path, out)
    make_prompt(out)
    answer = out / "answer.md"
    answer.write_text('```json\n{"opcodes": {}}\n```\n')
    hashes = {name: sha256_file(out / name) for name in ("traces.txt", "prompt.md")}
    (out / "answer.meta.json").write_text(json.dumps({"sha256": hashes, "exit_code": 0}))
    assert score_answer(out, answer, tmp_path)["total"] == 1
    changed = out / filename
    changed.write_text(changed.read_text() + "\n")
    if filename == "traces.txt":
        pack_metadata = json.loads((out / "pack.json").read_text())
        pack_metadata["sha256"] = sha256_file(changed)
        (out / "pack.json").write_text(json.dumps(pack_metadata))
    score = score_answer(out, answer, tmp_path)
    assert "stale_answer" in score
    assert "accuracy" not in score
