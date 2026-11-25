# Hot-dog generation coursework

The [official coursework specification](GenAI_Coursework.pdf) defines the requirements and marking criteria.

The coursework is worth 100 marks in three parts:

| | | marks |
|---|---|---:|
| **Part 1** | Build your own VAE from scratch, train it, submit it to the leaderboard | 15 |
| **Part 2** | Use a pretrained encoder and a modern generative model | 60 |
| **Part 3** | Automatic challenge score for your final submission | 25 |

---

## What you have to produce

One GitLab repository on `gitlab.doc.ic.ac.uk` containing, at its root:

| file | what it is |
|---|---|
| `generate.py` | **the contract**: `python generate.py --out DIR --n N` writes N RGB PNGs at 112×112 |
| `requirements.txt` | your dependencies (CUDA and PyTorch are already provided) |
| your weights | committed, or produced by code in the repository |
| `MODEL_CARD_VAE.md` | Part 1: your VAE, its samples, and your leaderboard submission |
| `figures/leaderboard.png` | Part 1: a screenshot of your leaderboard row. This exact path; it is printed on its own page of the marker's report |
| `MODEL_CARD.md` | Part 2: your final model, what you tried, and what it measured |

You submit by **marking a commit on LabTS** and running the automated test. The
commit hash *is* the submission, there is no upload.

Scores appear at **<https://gpudojo.doc.ic.ac.uk/leaderboard/>**, keyed by commit
hash only. Nobody's name or repository is shown, so find your row by the hash you
submitted.

---

## Reproduce the coursework

Sampling loads the committed weights and runs offline. Use a fresh output directory. Install the extras alongside CUDA PyTorch and torchvision.

```bash
python -m pip install -r requirements.txt
python generate.py --out samples --n 1024
```

Part 1 submission `0a95ee8` defaults to the trained hot-dog VAE. Later commits expose this model with `--model vae`.

```bash
python train_vae.py --stage mnist --epochs 12
python train_vae.py --stage hotdog --epochs 40
python generate.py --model vae --out samples_vae --n 17
```

Run training from the repository root. The first flow run downloads the public TAESD encoder and course dataset and caches both latent splits. Training writes EMA sampling weights every 250 updates and a resumable checkpoint in `_runs/` for each architecture.

```bash
python train.py --steps 20000
python train.py --steps 20000 --multiscale
python evaluate_flow.py --checkpoints _runs/flow_20000.pt _runs/multiscale_20000.pt --steps 24
python train.py --steps 60000 --resume _runs/flow_resume.pt
```

To reproduce a guided sample set and its separate CLIP distribution check, use the late and early weights from the same run. The packaged guided sampler includes both velocity networks and the frozen decoder.

```bash
python generate.py --ckpt _runs/flow_60000.pt --weak _runs/flow_1500.pt --guidance 0.5 --churn 3 --out guided_samples --n 1024
python evaluate_distribution.py guided_samples
```

Train the full-resolution attention variant with `python train.py --context-init _runs/flow_60000.pt --steps 20000`. It starts from the existing EMA and adds a zero-initialised attention output.

To reproduce the pose-conditioned generator and its RGB refinement on GPU Dojo, run the following from the repository root with CUDA PyTorch, torchvision and the extras in `requirements.txt`. The first command trains the single-scale model directly to 60,000 steps and saves the required early checkpoint along the way. If you already completed the baseline and attention runs above, start with `train_layout.py`. The 4,096 generated training inputs use a separate seed from the evaluation images.

```bash
python train.py --steps 60000
python train.py --context-init _runs/flow_60000.pt --steps 20000
python train_layout.py --init _runs/context_20000.pt --steps 15000 --pose
python train_detail.py --steps 5000
python generate.py --ckpt _runs/context_20000.pt --weak _runs/flow_1500.pt --guidance 0.5 --steps 20 --churn 3 --seed 14285 --n 4096 --out _runs/transfer_train14285
python train_detail.py --init _runs/detail_5000.pt --generated _runs/transfer_train14285 --steps 10000
python package_flow.py _runs/pose_layout_15000.pt _runs/reproduced.pt --weak _runs/flow_1500.pt --detail _runs/transfer_10000.pt --steps 32 --churn 4 --guidance 0.5 --early-strength 0.5
python generate.py --ckpt _runs/reproduced.pt --out reproduced_samples --n 1024
python selfeval.py reproduced_samples
```

The separate higher-resolution experiment uses `python train_pyramid.py --steps 48000`. It caches 224-pixel encodings and writes an EMA every 1,000 updates. Use `--resume` to recover from the last saved optimiser checkpoint.

For the width comparison, run `python train.py --base 48 --steps 60000`, then `python train.py --base 48 --context-init _runs/flow_w48_60000.pt --steps 20000`, then `python train_layout.py --pose --init _runs/context_w48_20000.pt --steps 15000`. The corresponding sampling EMA is `_runs/pose_layout_w48_15000.pt`. Both widths used the same 32-channel early guidance model.

The targeted RGB refiner uses 4,096 outputs from the 32-channel pose generator before RGB refinement. Reproduce the training data and weights with:

```bash
python generate.py --ckpt _runs/pose_layout_15000.pt --weak _runs/flow_1500.pt --guidance 0.5 --early-strength 0.5 --steps 32 --churn 4 --seed 14285 --n 4096 --out _runs/pose_refiner_train14285
python train_detail.py --generated _runs/pose_refiner_train14285 --init _runs/detail_5000.pt --steps 10000 --run-name pose_refiner
python package_flow.py _runs/pose_layout_w48_15000.pt _runs/reproduced_wide.pt --weak _runs/flow_1500.pt --detail _runs/pose_refiner_10000.pt --detail-strength 0.9 --steps 32 --churn 4 --guidance 0.5 --early-strength 0.5 --early-window 0.2 0.8
```

Continue the width-48 pose EMA and package the current sampling settings with:

```bash
python train_layout.py --pose --finetune --init _runs/pose_layout_w48_15000.pt --steps 8000 --time-sampling logit-normal
python package_flow.py _runs/pose_layout_w48_ft_logit_8000.pt _runs/reproduced_final.pt --weak _runs/flow_1500.pt --detail _runs/pose_refiner_10000.pt --detail-strength 0.9 --steps 32 --churn 4 --guidance 0.25 --early-strength 0.5 --early-window 0.2 0.8 --int8
```

The default decoder is already packed as INT8. To reconstruct its packed weights from the earlier FP16 decoder, use `python package_flow.py PATH_TO_FP16_DECODER _runs/decoder_int8.pt --int8`. The FP16 decoder used for training and the uncompressed baseline is available at commit `b330b11b2f5a`. To reproduce the conditional two-stage experiment, run `python train_detail.py --residual-flow --steps 7000` with the FP16 decoder, then sample with `--residual-detail _runs/residual_detail_7000.pt --residual-steps 8`.

For the spatial-layout experiment and the matched continuation control, use the same pose EMA before packaging:

```bash
python train_layout.py --init _runs/pose_layout_w48_ft_logit_8000.pt --pose --finetune --time-sampling logit-normal --steps 20000 --spatial
python train_layout.py --init _runs/pose_layout_w48_ft_logit_8000.pt --pose --finetune --time-sampling logit-normal --steps 20000 --run-name spatial_control
```

Package either `_runs/pose_layout_w48_ft_logit_spatial_20000.pt` or `_runs/spatial_control_20000.pt` as the source in the previous command. The spatial checkpoint includes both stages. The scored staged baseline uses the class-only checkpoint `_runs/spatial_control_20000.pt`.

To train the selected width-64 model from random initialisation with pose and class conditioning from the first update:

```bash
python train_layout.py --from-scratch --pose --time-sampling logit-normal --base 64 --bf16 --steps 90000 --run-name scratch_w64
```

This uses seed 112, batch size 64 and constant AdamW learning rates of 0.0002 for the velocity network and 0.003 for the layout embedding. Omit `--bf16` on GPUs without native bfloat16 support. Add `--resume _runs/scratch_w64_resume.pt` with the same training settings after an interruption. The resume file includes the optimiser, EMA and RNG state. The committed default uses the 75,000-step EMA:

```bash
python package_flow.py _runs/scratch_w64_75000.pt _runs/reproduced_scratch.pt --weak _runs/flow_1500.pt --detail _runs/pose_refiner_10000.pt --detail-strength 0.9 --detail-chroma-smooth 1 --steps 32 --churn 4 --guidance 0.25 --early-strength 0.5 --early-window 0.2 0.8 --int8
```

For the resolution comparison, run `python train_layout.py --init _runs/scratch_w64_75000.pt --pose --finetune --time-sampling logit-normal --bf16 --resolution 160 --steps 12000 --run-name paired_res160`. For the matched control, use `--resolution 112 --run-name paired_res112`. Package the 6k and 12k snapshots with the same weak model, refiner and sampling settings as above.

For the paired latent upsampler, run `python train_latent_upsampler.py --steps 8000`. To test the half blend, add `--latent-upsampler _runs/latent_up_8000.pt --latent-up-mix 0.5` to the 75k packaging command.

For the encoder comparison, download `config.json` and `diffusion_pytorch_model.safetensors` from the [pinned SD VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493) into `_deps/sd-vae-ft-mse-31f26fd/`. Run `python train_layout.py --init _runs/scratch_w64_75000.pt --pose --finetune --encoder sd-mse --time-sampling logit-normal --bf16 --steps 12000 --run-name sdenc112`. Substitute `_runs/sdenc112_12000.pt` as the source in the 75k packaging command. The sampler uses the committed TAESD decoder. Set `--detail-strength 1` when packaging the full-strength RGB variant.

Use `generate.py --ckpt PATH` to sample a specific checkpoint. Run `python selfeval.py samples` to evaluate saved PNGs with the supplied classifier. Training and evaluation scripts write their logs to the local `experiments/` directory. LabTS provides the official scores.

## Where to run it

See the appendix of the spec for a proper how-to. You have four options, and all
of them work for both development and training:

- **GPU Dojo** (`gpudojo.doc.ic.ac.uk`), your own Azure VM with an NVIDIA T4.
  Set an SSH key, click start, and **click stop when you finish**: you have a
  GPU-hour budget and a running VM spends it whether you are using it or not.
- **Run:AI** (HX3 cluster), submit a job and walk away. The teaching project
  already caps you at 14 GB by default and 28 GB maximum, so you do not need to
  ask for memory.
- **Department lab workstations**, `ssh` in and check `nvidia-smi` first.
- **DoC GPU cluster**, `salloc --gres=gpu:1` on `gpucluster2`/`gpucluster3`.

The GPU Dojo dashboard shows live availability for the lab workstations and the
cluster too, so it is a useful page even if you do not use its VMs.

None of this should be a bottleneck. The Part 1 reference trains in about 20
minutes at **1.35 GB**; the Part 2 reference in about half an hour at **5 GB**.
