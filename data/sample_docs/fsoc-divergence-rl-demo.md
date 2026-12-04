# Weather-adaptive beam divergence for mobile FSOC: a toy RL study under distribution shift

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ashhar-Hussain/fsoc-divergence-rl-demo/blob/main/fsoc_divergence_rl_demo.ipynb)

A small, reproducible simulation of the trade-off studied in S. Park, C. I. Yeo, Y. S. Heo and H.-J. Park, "Optimizing Beam Divergence to Mitigate Rain-Induced Optical Attenuation in Mobile Free-Space Optical Communication Systems," *IEEE Trans. Veh. Technol.*, vol. 75, no. 5, pp. 8188–8201, 2026, [doi:10.1109/TVT.2025.3631845](https://doi.org/10.1109/TVT.2025.3631845): a narrow beam closes the link budget in heavy rain, while a wide beam survives pointing disturbances.

**Question.** A divergence controller is learned in 0–30 mm/h rain. Does it stay reliable in heavier rain it never saw (45–90 mm/h), and what simple mechanism keeps it safe?

> **Scope.** A toy model built from textbook channel models with assumed parameters. It is not the system model, data or algorithm of the paper above, and its numbers are not predictions for a real terminal.

## Result (10 seeds, availability %, mean ± 95% CI)

| Controller | In-distribution (0–30 mm/h) | Held-out heavy rain (45–90 mm/h) |
|---|---|---|
| Fixed divergence (best on training rain) | 97.1 ± 0.2 | 63.2 ± 1.1 |
| Physics rule (acts on the noisy reading) | 98.2 ± 0.1 | 91.2 ± 0.3 |
| Q-learning | 99.1 ± 0.1 | 63.9 ± 1.1 |
| Q-learning + envelope guard | 99.1 ± 0.1 | 92.2 ± 0.3 |
| Oracle (true rain, exact model) | 99.5 ± 0.08 | 96.4 ± 0.2 |


* **In-distribution**, Q-learning beats the physics rule by +0.9 ± 0.1 points: it learns how to act on noisy rain readings.
* **Under shift**, it loses 35.2 ± 1.1 points. Its top rain bin (≥ 25 mm/h) cannot tell 30 from 80 mm/h, so 10/10 seeds keep 1.5 mrad, which no longer closes the link budget.
* **An envelope guard** (hand control to the physics rule when the reading exceeds 30 mm/h, 45% of held-out time) recovers +28.3 ± 1.0 points, with no in-distribution cost (-0.0 ± 0.00).

## Model

| Component | Choice |
|---|---|
| Link | 0.5 km, 1550 nm, 5 cm receiver aperture, 1 cm transmit beam radius; link budget 27 dB |
| Rain | ITU-R P.1814: 1.076 R^0.67 dB/km |
| Fog | Kim and Kruse visibility models (sanity check only) |
| Capture and jitter | Gaussian beam on a circular aperture with Rayleigh jitter (Farid & Hranilovic, 2007); outage fraction (h_th/A0)^ξ² |
| PAT | platform disturbances in 6% of seconds (σ_b = 0.4 mrad) break tracking when the offset exceeds the beam radius; 3 s re-acquisition |
| Control | 8 full-angle divergence settings, 0.6–3.0 mrad; 1 s interval; rain sensor with 15% log-normal error |
| Learning | tabular Q-learning in semi-MDP form, optimistic start, 1/n^0.7 step size, 300 training events per seed |
| Protocol | 10 seeds; every controller runs on the same 50 in-distribution and 50 held-out events per seed; 95% t-intervals |

## Run it

* **Colab:** click the badge above, then *Runtime → Run all*. Under a minute on a free CPU; no GPU or TPU needed.
* **Locally:** `pip install -r requirements.txt`, then open `fsoc_divergence_rl_demo.ipynb` in Jupyter.

Outputs: `figures/` (summary and channel-model figures), `results/` (per-seed results, summary JSON, learned policies).

## Limitations

The guard's fallback uses the exact toy model, so the recovery is optimistic; a mis-specified attenuation model would weaken it. Rain only; no turbulence, scintillation or rain-induced beam wander; PAT is a two-parameter abstraction rather than a QPD tracking loop; one link distance with assumed parameters; tabular agent on a discretised state.

## Next steps

Calibrate against measured weather and PAT traces; test the guard with a deliberately mis-specified fallback; add fast rain transitions and sensor latency; replace the tabular agent with DQN/PPO and trigger the guard on ensemble disagreement; evaluate an RF back-up link as the fallback action (hybrid RF–FSO).

## References

1. S. Park, C. I. Yeo, Y. S. Heo, H.-J. Park, *IEEE Trans. Veh. Technol.*, vol. 75, no. 5, pp. 8188–8201, 2026, doi:10.1109/TVT.2025.3631845.
2. S. Park, C. I. Yeo, Y. S. Heo, H.-J. Park, "Measurement-Based Evaluation of a Mobile Free-Space Optical Communication System Under Controlled Severe Weather Conditions," *IEEE Trans. Instrum. Meas.*, vol. 74, 2025, doi:10.1109/TIM.2025.3606065.
3. A. A. Farid, S. Hranilovic, "Outage capacity optimization for free-space optical links with pointing errors," *J. Lightw. Technol.*, vol. 25, no. 7, pp. 1702–1710, 2007.
4. ITU-R Recommendation P.1814, "Prediction methods required for the design of terrestrial free-space optical links," 2007.
5. I. I. Kim, B. McArthur, E. Korevaar, *Proc. SPIE* 4214, 2001; P. W. Kruse et al., *Elements of Infrared Technology*, Wiley, 1962.
6. R. S. Sutton, A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., MIT Press, 2018.


## Author

Ashhar Hussain · [ORCID 0009-0009-1568-9852](https://orcid.org/0009-0009-1568-9852) · MIT licence
