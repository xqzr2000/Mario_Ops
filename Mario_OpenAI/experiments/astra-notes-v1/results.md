# Round `astra-notes-v1`

Bundled 2026-12-18 02:36 from harness commit `082d4c5`. One game per run; in-game notes, where on, start empty every game. Costs are the harness's estimates.

## By condition

| Provider | Model | Harness | Runs | Flags | Mean final x | Best final x | Est. cost |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| openai | `gpt-6.3-astra` | V3 + in-game notes | 3 | 2 | 2,702.7 | 3,161 | $9.52 |
| openai | `gpt-6.3-astra` | V3, notes off | 3 | 1 | 1,931.3 | 3,161 | $5.98 |

## Runs

| Run | Model | Harness | Result | Final x | Game time | Note changes | Calls | Est. cost |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| [run_0001](run_0001/) | `gpt-6.3-astra` | V3 + in-game notes | died | 1,786 | 10.467 s | 10 | 45 | $1.6845 |
| [run_0002](run_0002/) | `gpt-6.3-astra` | V3 + in-game notes | FLAG | 3,161 | 19.567 s | 12 | 102 | $3.7170 |
| [run_0003](run_0003/) | `gpt-6.3-astra` | V3 + in-game notes | FLAG | 3,161 | 21.117 s | 9 | 115 | $4.1172 |
| [run_0004](run_0004/) | `gpt-6.3-astra` | V3, notes off | FLAG | 3,161 | 20.683 s | 0 | 112 | $3.7251 |
| [run_0005](run_0005/) | `gpt-6.3-astra` | V3, notes off | died | 678 | 3.800 s | 0 | 13 | $0.3978 |
| [run_0006](run_0006/) | `gpt-6.3-astra` | V3, notes off | died | 1,955 | 11.833 s | 0 | 57 | $1.8593 |
