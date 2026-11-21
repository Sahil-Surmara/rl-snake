# Held-Out Test Results (12×12 Snake, Seeds 1000–1199, 200 Games)

| Model / Policy | Mean ± Std | Median | Min | Max | Win % | End Reasons |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| random | 0.20 ± 0.45 | 0.0 | 0 | 2 | 0.0% | `{'collision': 200}` |
| greedy_safe | 19.57 ± 6.74 | 18.0 | 6 | 40 | 0.0% | `{'collision': 200}` |
| dqn_10feat_v1 | 26.82 ± 7.31 | 27.0 | 10 | 44 | 0.0% | `{'collision': 200}` |
| bfs | 38.88 ± 10.93 | 40.0 | 8 | 62 | 0.0% | `{'collision': 200}` |
| dqn_spatial_v1 | 97.36 ± 21.28 | 104.5 | 35 | 124 | 0.0% | `{'starvation': 173, 'collision': 27}` |
| hamiltonian | 141.00 ± 0.00 | 141.0 | 141 | 141 | 100.0% | `{'win': 200}` |
