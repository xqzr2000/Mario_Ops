# Round `deepseek-low-v1`

Bundled 2026-12-18 04:59 from harness commit `51ca548`. One game per run; in-game notes, where on, start empty every game. Costs are the harness's estimates.

## By condition

| Provider | Model | Effort | Harness | Runs | Flags | Mean final x | Best final x | s / call | Reasoning tok / call | Est. cost |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| deepseek | `deepseek-flash` | low | V3 + in-game notes | 3 | 0 | 705.3 | 1,127 | 20.4 | 3,472.0 | $0.51 |
| deepseek | `deepseek-flash` | low | V3, notes off | 3 | 0 | 806.7 | 1,431 | 11.7 | 2,164.0 | $0.26 |

## Runs

| Run | Model | Harness | Result | Final x | Game time | Note changes | Calls | Est. cost |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [run_0010](run_0010/) | `deepseek-flash` | V3 + in-game notes | died | 312 | 1.767 s | 3 | 5 | $0.0102 |
| [run_0011](run_0011/) | `deepseek-flash` | V3 + in-game notes | died | 1,127 | 12.633 s | 54 | 80 | $0.4203 |
| [run_0012](run_0012/) | `deepseek-flash` | V3 + in-game notes | died | 677 | 3.900 s | 15 | 20 | $0.0829 |
| [run_0013](run_0013/) | `deepseek-flash` | V3, notes off | died | 683 | 4.767 s | 0 | 22 | $0.0597 |
| [run_0014](run_0014/) | `deepseek-flash` | V3, notes off | died | 1,431 | 9.300 s | 0 | 55 | $0.1948 |
| [run_0015](run_0015/) | `deepseek-flash` | V3, notes off | died | 306 | 2.400 s | 0 | 3 | $0.0023 |
