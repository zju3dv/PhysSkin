# Third-party notices

This repository contains code adapted from the following projects:

- NVIDIA Kaolin Simplicits: network normalization, finite-difference physics losses, material energies, and rest-relative LBS. Kaolin is licensed under the Apache License 2.0. <https://github.com/NVIDIAGameWorks/kaolin>
- Michelangelo / 3DShape2VecSet: transformer and point-embedding design used by the neural skinning field. <https://github.com/NeuralCarver/Michelangelo>
- ConFIG: conflict-free multi-objective gradient updates. This repository depends on the `conflictfree==0.1.8` package rather than vendoring it. ConFIG is licensed under the MIT License. <https://github.com/tum-pbs/ConFIG>

The adapted source files retain their upstream copyright and license headers.

## Michelangelo shape encoder weights

`checkpoints/shape_encoder.pt` contains the encoder tensors from the Michelangelo authors' [ShapeVAE-256 checkpoint](https://huggingface.co/Maikou/Michelangelo/blob/main/checkpoints/aligned_shape_latents/shapevae-256.ckpt). The [model card](https://huggingface.co/Maikou/Michelangelo) lists LGPL-3.0. The license texts are included in [LGPL-3.0](licenses/LGPL-3.0.txt) and [GPL-3.0](licenses/GPL-3.0.txt).

The PhysSkin export retains the `encoder.*` tensors under `state_dict`. It omits the VAE projection, decoder and training state. The encoder weights are unchanged. The inference implementation in [physskin/shape_encoder.py](physskin/shape_encoder.py) reads these tensors directly. Use `--encoder-checkpoint` to supply a compatible replacement.
