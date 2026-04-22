| # | Agent | Method | N | LLM-J | MQ | Prompt tok | Tool calls | Latency/sample (s) | Total time (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `gpt-5.4-mini` | agemem | 100 | 0.923 | 0.894 | 9041 | 5.73 | 9.48 | 948.0 |
| 2 | `gpt-5.4-mini` | no_memory | 100 | 0.921 | 0.000 | 1270 | 0.00 | 2.22 | 221.9 |
| 3 | `solar-pro3` | agemem | 100 | 0.887 | 0.888 | 18947 | 8.50 | 987.35 | 98734.7 |
| 4 | `solar-pro3` | no_memory | 100 | 0.800 | 0.000 | 1386 | 0.00 | 4.49 | 448.8 |
