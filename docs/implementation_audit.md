# CoMedPO implementation guide

The [CoMedPO training script](../MMedPO/scripts/train_comedpo.sh) launches [`train.py`](../MMedPO/comedpo/train.py). Each training example pairs one clinical question with a preferred and a rejected response. CoMedPO uses four visual conditions to score six image–response combinations.

## From images to preference scores

[`data.py`](../MMedPO/comedpo/data.py) loads the original image and a lesion-masked background. It builds or loads two composites that share the same background panel and clinical prompt. The right panel contains the original image in the factual composite and a noise-perturbed image in the counterfactual composite.

[`model.py`](../MMedPO/comedpo/model.py) scores the following combinations in the order defined by `BRANCHES` in [`loss.py`](../MMedPO/comedpo/loss.py).

| Columns | Response | Visual input | Role |
| --- | --- | --- | --- |
| 0 | Preferred | Original image | Base preference margin |
| 1 | Rejected | Lesion-masked background | Base preference margin |
| 2, 3 | Preferred | Factual and counterfactual composites | Change in the preferred response score |
| 4, 5 | Rejected | Factual and counterfactual composites | Change in the rejected response score |

The model scores each combination twice, once with the trainable LoRA adapter enabled and once with it disabled to obtain the frozen base or merged SFT reference. After visual tokens are inserted, `sequence_logps` sums log probabilities over answer tokens only.

For each column, `comedpo_loss` subtracts the reference log probability from the policy log probability. The base margin compares columns 0 and 1. The causal margin compares the change in score for the preferred response (2 minus 3) with the change for the rejected response (4 minus 5). The [training objective](../README.md#method) combines both losses with `--causal-weight`. Clinical-relevance, TIE, and causal-ratio weighting are separate from this objective.

## Training and tests

The trainer supports LLaVA-Med Mistral with a fresh LoRA adapter, single-device or distributed data parallel training, and resuming from the last completed epoch. See the [training instructions](../README.md#training) for defaults and launch commands.

The [regression tests](../README.md#tests) cover data preparation, preference margins, gradients, and checkpoint handling. The integration test uses a small, randomly initialized LLaVA-Mistral model and a local CLIP vision tower.

## Related tools

This repository builds on [FAyyn/Med](https://github.com/FAyyn/Med) at commit `e9debbce807d7e009ec1d872f4d7d0aac30b79f1`. The CoMedPO training entry point does not support MedGemma, mDPO, SPPO, FSDP, or DeepSpeed. The repository retains the original baseline and evaluation code, data, and license notices.

Two legacy launchers require additional modules. `MMedPO/train/dpo/train_dpo_dual_gpu.py` imports `tool.dual_gpu_dpo_trainer`, and `MMedPO/scripts/run_sppo.py` imports `alignment` and `trainer`. CoMedPO training does not depend on these launchers.
