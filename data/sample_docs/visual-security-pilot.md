# Does looking secure mean being secure?

**A pilot reliability test of visual-security scores for perceptually encrypted images.**
Pilot study by Ashhar Hussain for a Master's research proposal (Chongqing University, 2027 intake).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ashhar-Hussain/visual-security-pilot/blob/main/visual_security_pilot.ipynb)

## Question

An encrypted image is usually called *visually secure* when it looks unlike the original (low PSNR/SSIM, high LPIPS).
Learned networks can nevertheless reconstruct perceptually encrypted images (Yang et al., *The Illusion of Visual
Security*, IEEE TCSVT 2024). This notebook asks:

1. **Validity:** do visual-security scores of the encrypted image predict how much content a learned attacker recovers?
2. **Shift:** does the attacker still recover content when the encryption family was never seen in training
   (leave-one-family-out), and on a naturally shifted test set (CIFAR-10.1)?

## What it does

* 5 keyed encryption families (block scrambling, EtC-style block transform, intra-block pixel shuffling, DCT sign
  scrambling, bit-plane XOR) × 3 strengths = 15 conditions on CIFAR-10. Every scheme is checked to be exactly
  invertible with its key.
* Attacker: small U-Net with one non-local block, trained on (encrypted, plain) pairs with a fresh key per image.
* Leakage probe: pretrained CIFAR-10 ResNet-20 (published weights from
  [chenyaofo/pytorch-cifar-models](https://github.com/chenyaofo/pytorch-cifar-models), loaded with `weights_only=True`).
* Statistics: multi-seed training, hierarchical bootstrap 95% CIs, exact McNemar tests with Holm correction.

## Run it

Open in Colab → *Runtime → Change runtime type → T4 GPU* → *Runtime → Run all* (about one hour on a free T4: 3 seeds × 10 attackers).
A CPU-only runtime switches to a reduced FAST configuration automatically. On TPU runtimes this PyTorch notebook runs on
the TPU host's CPU, so the T4 GPU is faster.

Outputs in `results/`: `condition_table.csv`, `fig1_examples.png`, `fig2_validity_and_shift.png`,
`pilot_summary.json`, and `pilot_results.tex` (LaTeX macros used by the proposal).

## Results (Colab T4, 3 seeds, 50,000 training and 2,000 test images)

1. **Validity:** SSIM of the ciphertext vs leakage of the best attack, Spearman ρ = +0.91 [95% CI +0.67, +0.97] across 15 conditions.
2. **No illusion at this scale:** 0 of 10 secure-looking conditions (SSIM ≤ 0.2) leaked ≥ 50% of clean recognition.
3. **Protocol dependence:** an attacker that never saw the encryption family recovered 13.4 points less recognition on average (range −0.1 to 66.7); significant in 9/15 conditions (exact McNemar, Holm).
4. **Natural shift (CIFAR-10.1):** mean change in relative leakage +0.028; 95% CI excludes zero in 6/15 conditions.

At small scale, visual similarity predicted leakage well, but measured leakage depends strongly on the attacker's training distribution. Testing whether validity survives stronger attackers and realistic images is the next step.

## Data and credits

* CIFAR-10: A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, Tech. Rep., Univ. of Toronto, 2009.
* CIFAR-10.1: B. Recht, R. Roelofs, L. Schmidt, V. Shankar, *Do CIFAR-10 Classifiers Generalize to CIFAR-10?*, arXiv:1806.00451, 2018.
* SSIM: Z. Wang et al., IEEE TIP 13(4):600–612, 2004. LPIPS: R. Zhang et al., CVPR 2018.

## Limitations

32×32 images, simplified schemes and a small attacker, so the leakage values are lower bounds. No human ratings are used.
The Master's project would test learned visual-security indices against subjective scores (e.g. PEID), extend the
shift tests and study adaptive attackers that optimise against a security or stealthiness metric.

## Licence

MIT.
