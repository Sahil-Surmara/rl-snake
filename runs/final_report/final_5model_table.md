# Complete 5-Model Held-Out Test Results (12×12 Snake, Seeds 1000–1199, 200 Games)
_Unified evaluation rules: starvation = max(160, 6 × free_cells)._

| Model / Policy | Mean ± Std | Median | Min | Max | Win % (141/141) | End Reasons |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| random | 0.20 ± 0.45 | 0.0 | 0 | 2 | **0.0%** | `{'collision': 200}` |
| greedy_safe | 19.57 ± 6.74 | 18.0 | 6 | 40 | **0.0%** | `{'collision': 200}` |
| M1_dqn_10feat | 26.92 ± 7.19 | 27.0 | 10 | 46 | **0.0%** | `{'collision': 200}` |
| bfs | 38.88 ± 10.93 | 40.0 | 8 | 62 | **0.0%** | `{'collision': 200}` |
| M4_v1_cnn_scratch | 59.88 ± 32.43 | 57.0 | 10 | 141 | **1.0%** | `{'collision': 198, 'win': 2}` |
| M4_v2_cnn_overfit | 65.63 ± 25.40 | 66.0 | 14 | 118 | **0.0%** | `{'collision': 200}` |
| M4_v2_2_cnn_fixed | 70.86 ± 28.30 | 72.0 | 12 | 128 | **0.0%** | `{'collision': 200}` |
| M2_dqn_spatial | 103.43 ± 22.57 | 110.0 | 31 | 133 | **0.0%** | `{'starvation': 175, 'collision': 25}` |
| M3_dueling_maze | 97.69 ± 23.69 | 107.0 | 29 | 132 | **0.0%** | `{'starvation': 171, 'collision': 29}` |
| M5_hybrid_ppo | 120.69 ± 33.41 | 141.0 | 32 | 141 | **56.5%** | `{'collision': 54, 'win': 113, 'starvation': 33}` |
| hamiltonian | 141.00 ± 0.00 | 141.0 | 141 | 141 | **100.0%** | `{'win': 200}` |
