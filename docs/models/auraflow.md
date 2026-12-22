# AuraFlow

You can run AuraFlow and models trained from it, such as Pony V7, with
stable-diffusion.cpp.

AuraFlow is a flow-matching DiT with joint (MMDiT) blocks followed by single
blocks. It reads prompts with Pile-T5 XL, a UMT5-style encoder with its own BPE
tokenizer, and decodes with the 4-channel SDXL VAE.

## Model files

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| diffusion model | AuraFlow v0.3: [Safetensors](https://huggingface.co/fal/AuraFlow-v0.3/tree/main)<br>Pony V7: [GGUF](https://huggingface.co/purplesmartai/pony-v7-base/tree/main/gguf) or [Safetensors](https://huggingface.co/purplesmartai/pony-v7-base/tree/main/safetensor) | `--diffusion-model` | Required |
| Pile-T5 XL text encoder | [Safetensors](https://huggingface.co/purplesmartai/pony-v7-base/tree/main/text_encoder) | `--t5xxl` | Required |
| tokenizer | [`tokenizer.json`](https://huggingface.co/purplesmartai/pony-v7-base/tree/main/tokenizer) | `--tokenizer` | Required |
| VAE | SDXL VAE: [Safetensors](https://huggingface.co/purplesmartai/pony-v7-base/tree/main/vae) or [`sdxl_vae-fp16-fix`](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) | `--vae` | Use matching VAE |

- The diffusion model must use the original AuraFlow tensor layout
  (`double_layers`, `single_layers`), as in the files above. Diffusers
  `transformer/` folders are not converted.
- Use TAESDXL for TAE decoding or preview.

## Usage

### Web UI

Follow the [Web UI guide](../../examples/server/README.md#web-ui) to start the
server, then select the recipe matching your weights. Fill the component slots
below and click **Load models**.
Use the files and compatibility requirements in [Model files](#model-files).

| Recipe | Component slots |
| --- | --- |
| AuraFlow (`auraflow`) | `diffusion_model`, `t5xxl`, `tokenizer`, `vae`, `tae` |

Slot IDs correspond to CLI component options: `diffusion_model` uses
`--diffusion-model`, `llm` uses `--llm`, and `model` uses `-m` / `--model`.
Select optional components when required by your checkpoint or task.

### Legacy CLI

CLI examples use the [shared path and shell conventions](README.md#example-conventions).

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --diffusion-model ..\models\diffusion_models\base-v7-Q8_0.gguf `
  --t5xxl ..\models\text_encoders\pile-t5-xl.fp16.safetensors `
  --tokenizer ..\models\tokenizers\pile-t5-tokenizer.json `
  --vae ..\models\vae\sdxl_vae.safetensors `
  -p "a lovely cat" `
  --cfg-scale 3.5 `
  --steps 20 `
  -W 1024 `
  -H 1024 `
  -v
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --diffusion-model ../models/diffusion_models/base-v7-Q8_0.gguf \
  --t5xxl ../models/text_encoders/pile-t5-xl.fp16.safetensors \
  --tokenizer ../models/tokenizers/pile-t5-tokenizer.json \
  --vae ../models/vae/sdxl_vae.safetensors \
  -p "a lovely cat" \
  --cfg-scale 3.5 \
  --steps 20 \
  -W 1024 \
  -H 1024 \
  -v
```

## Notes and limitations

- Sampling uses flow matching with a shift of 1.73, as in the reference.
- The learned positional table covers a square grid of patches (96 × 96 for
  Pony V7, 1536 pixels per side). Larger outputs are not supported.
- Prompts are padded to at least 256 tokens and padded positions are zeroed,
  as in the reference. Longer prompts are encoded in one pass.
