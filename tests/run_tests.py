#!/usr/bin/env python3
import os
import re
import subprocess
import sys


def run_u3p(binary, commands, timeout=60):
    payload = "\n".join(commands) + "\n"
    proc = subprocess.run(
        [binary],
        input=payload,
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Engine exited with code {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc.stdout


def test_handshake_and_options(binary):
    out = run_u3p(
        binary,
        [
            "hi",
            "getopt GridSupport",
            "getopt Threads",
            "getopt Hash",
            "conf Threads val 2",
            "getopt Threads",
            "conf Hash val 32",
            "getopt Hash",
            "conf MultiPV val 2",
            "getopt MultiPV",
            "conf UnknownOpt val 1",
            "conf GridSupport sel 9x9",
            "quit",
        ],
    )
    assert "hello myname QuantumOX" in out, f"Missing handshake:\n{out}"
    assert 'GridSupport val "3x3"' in out, f"Unexpected default GridSupport:\n{out}"
    assert "Threads val 2" in out, f"Threads option did not update:\n{out}"
    assert "Hash val 32" in out, f"Hash option did not update:\n{out}"
    assert "MultiPV val 2" in out, f"MultiPV option did not update:\n{out}"
    assert "conf bad unknown_option" in out, f"Missing unknown_option error:\n{out}"
    assert "conf bad out_of_range" in out, f"Missing out_of_range error:\n{out}"


def test_perft(binary):
    out = run_u3p(
        binary,
        [
            "startplay",
            "srch perft 1",
            "srch perft 2",
            "srch perft 3",
            "conf GridSupport sel 4x4",
            "startplay",
            "srch perft 1",
            "conf GridSupport sel 5x5",
            "startplay",
            "srch perft 1",
            "quit",
        ],
    )
    counts = [int(m) for m in re.findall(r"Nodes searched:\s+(\d+)", out)]
    expected = [81, 720, 6336, 256, 625]
    assert counts == expected, f"Perft mismatch: got {counts}, expected {expected}\n{out}"


def test_startplay_validation(binary):
    out = run_u3p(
        binary,
        [
            "startplay startpos place 41 31",
            "show",
            "startplay startpos place 41 41",
            "startplay utttn invalid_board x - 0",
            "quit",
        ],
    )
    assert "startplay bad illegal_move" in out, f"Illegal move not rejected:\n{out}"
    assert "startplay bad illegal_utttn" in out, f"Illegal UTTTN not rejected:\n{out}"


def test_search_and_tactics(binary):
    out = run_u3p(
        binary,
        [
            "startplay",
            "srch depth 4",
            "startplay utttn X2X1OOOX/OX2OO1O1/OXOXX2OX/XXXOX2X1/2O4XO/3OXX1XO/1O1OOX2X/XOXO1XO2/2OXO1XO1 x 9 25",
            "srch depth 4",
            "quit",
        ],
    )
    assert "depth 4" in out, f"Missing depth 4 info:\n{out}"
    assert "best " in out, f"Missing best move:\n{out}"
    assert "score win" in out, f"Engine failed to detect forced win:\n{out}"


def test_multithread_and_multigrid_search(binary):
    out = run_u3p(
        binary,
        [
            "conf Threads val 2",
            "startplay",
            "srch depth 4",
            "conf GridSupport sel 4x4",
            "startplay",
            "srch depth 2",
            "conf GridSupport sel 5x5",
            "startplay",
            "srch depth 2",
            "quit",
        ],
    )
    best_lines = [line for line in out.splitlines() if line.startswith("best ")]
    assert len(best_lines) == 3, f"Expected 3 best lines, got {len(best_lines)}:\n{out}"


def test_display_and_eval(binary):
    out = run_u3p(
        binary,
        [
            "startplay startpos place 41 31 11",
            "show",
            "eval",
            "quit",
        ],
    )
    assert len(out.strip()) > 0, "Empty output from show/eval"


def test_bench_determinism(binary):
    runs = []
    for _ in range(2):
        proc = subprocess.run(
            [binary, "bench", "4"],
            text=True,
            capture_output=True,
            timeout=120,
        )
        if proc.returncode != 0:
            raise AssertionError(f"bench failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
        m = re.search(r"Nodes searched\s*:\s*(\d+)", proc.stdout)
        assert m, f"Missing Nodes searched in bench output:\n{proc.stdout}"
        nodes = int(m.group(1))
        assert nodes > 0, f"Zero nodes searched in bench:\n{proc.stdout}"
        runs.append(nodes)
    assert runs[0] == runs[1], f"Non-deterministic bench nodes: {runs[0]} vs {runs[1]}"


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <path-to-quantumox-binary>", file=sys.stderr)
        sys.exit(2)

    binary = os.path.abspath(sys.argv[1])
    if not os.path.isfile(binary):
        print(f"Binary not found: {binary}", file=sys.stderr)
        sys.exit(2)

    tests = [
        ("handshake_and_options", test_handshake_and_options),
        ("perft", test_perft),
        ("startplay_validation", test_startplay_validation),
        ("search_and_tactics", test_search_and_tactics),
        ("multithread_and_multigrid_search", test_multithread_and_multigrid_search),
        ("display_and_eval", test_display_and_eval),
        ("bench_determinism", test_bench_determinism),
    ]

    failed = 0
    for name, fn in tests:
        try:
            fn(binary)
            print(f"[PASS] {name}")
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {name}: {exc}", file=sys.stderr)

    if failed:
        print(f"\n{failed}/{len(tests)} tests failed.", file=sys.stderr)
        sys.exit(1)

    print(f"\nAll {len(tests)} tests passed.")


if __name__ == "__main__":
    main()
