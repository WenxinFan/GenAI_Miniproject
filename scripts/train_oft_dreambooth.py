import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

import yaml

import torch


def _dependency_versions() -> Dict[str, str]:
    try:
        from importlib.metadata import version
    except ImportError:
        from importlib_metadata import version

    versions = {}
    for name in ["torch", "torchvision", "diffusers", "accelerate", "peft", "transformers"]:
        try:
            versions[name] = version(name)
        except Exception:
            versions[name] = "not-installed"
    return versions


def require_dependencies():
    try:
        import torch
        from PIL import Image
        from torch.utils.data import DataLoader, Dataset
        from torchvision import transforms
        from diffusers.schedulers.scheduling_ddpm import DDPMScheduler 
        from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion import StableDiffusionPipeline
        from peft import OFTConfig, OFTModel
    except Exception as exc:
        versions = _dependency_versions()
        raise SystemExit(
            "Dependency import failed while starting training.\n"
            f"Installed versions: {json.dumps(versions, ensure_ascii=False)}\n"
            "This project needs mutually compatible versions of torch / diffusers / peft / transformers.\n"
            "Your current environment is inconsistent.\n"
            "Please reinstall with the pinned versions from requirements.txt, then run again.\n"
            f"Original error: {exc!r}"
        )

    return {
        "torch": torch,
        "Image": Image,
        "DataLoader": DataLoader,
        "Dataset": Dataset,
        "transforms": transforms,
        "DDPMScheduler": DDPMScheduler,
        "StableDiffusionPipeline": StableDiffusionPipeline,
        "OFTConfig": OFTConfig,
        "OFTModel": OFTModel,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train OFT DreamBooth-style personalized generation.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/oft_plush_dog.yaml",
        help="Path to YAML config.",
    )
    return parser.parse_args()


def load_config(config_path: Path) -> Dict:
    return yaml.safe_load(config_path.read_text(encoding="utf-8"))


def validate_oft_config(config: Dict) -> None:
    oft_cfg = config["oft"]
    r = oft_cfg.get("r", 0)
    oft_block_size = oft_cfg.get("oft_block_size", 0)

    if (r != 0) == (oft_block_size != 0):
        raise SystemExit(
            "Invalid OFT config: exactly one of `oft.r` or `oft.oft_block_size` must be non-zero.\n"
            f"Current values: r={r}, oft_block_size={oft_block_size}\n"
            "For the current PEFT version, the recommended Stable Diffusion setup is usually `r: 8` and `oft_block_size: 0`."
        )


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(torch):
    if hasattr(torch, "mps") and torch.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def read_prompts(prompt_file: Path) -> List[str]:
    return [line.strip() for line in prompt_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def resolve_base_model(model):
    current = model
    while hasattr(current, "model"):
        current = current.model
    return current


def dtype_from_name(torch, name: str):
    mapping = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    return mapping.get(name, torch.float32)


def runtime_dtype(torch, requested_dtype, device):
    # MPS and CPU are more stable with float32 in this script.
    if device.type in {"cpu", "mps"}:
        return torch.float32
    return requested_dtype


def print_runtime_info(torch, device) -> None:
    cuda_available = torch.cuda.is_available()
    mps_available = hasattr(torch, "mps") and torch.mps.is_available()
    print("Runtime info:")
    print(f"  python: {sys.executable}")
    print(f"  torch: {torch.__version__}")
    print(f"  mps_available: {mps_available}")
    print(f"  cuda_available: {cuda_available}")
    print(f"  selected_device: {device}")
    print(flush=True)


def save_loss_curve(output_dir: Path, losses: List[float]) -> None:
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "loss_history.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss"])
        for step, loss in enumerate(losses, start=1):
            writer.writerow([step, loss])

    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(losses) + 1), losses)
    plt.xlabel("Step")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png", dpi=200)
    plt.close()


def load_metadata(metadata_path: Path) -> List[Dict[str, str]]:
    rows = []
    with metadata_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found in {metadata_path}")
    return rows


def add_instance_token(tokenizer, text_encoder, instance_token: str, initializer_token: str) -> int:
    tokens_added = tokenizer.add_tokens([instance_token])
    if tokens_added == 0:
        token_ids = tokenizer.encode(instance_token, add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(
                f"`{instance_token}` already exists but is not a single token. "
                "Choose a rarer identifier."
            )
        return token_ids[0]

    text_encoder.resize_token_embeddings(len(tokenizer))
    token_id = tokenizer.convert_tokens_to_ids(instance_token)

    initializer_ids = tokenizer.encode(initializer_token, add_special_tokens=False)
    if not initializer_ids:
        raise ValueError(f"Could not tokenize initializer token: {initializer_token}")
    initializer_id = initializer_ids[0]

    embedding_layer = resolve_base_model(text_encoder).get_input_embeddings()
    embedding_layer.weight.data[token_id] = embedding_layer.weight.data[initializer_id].clone()
    embedding_layer.weight.requires_grad_(True)

    def keep_only_new_token_rows(grad):
        mask = grad.new_zeros(grad.shape)
        mask[token_id] = 1
        return grad * mask

    embedding_layer.weight.register_hook(keep_only_new_token_rows)
    return token_id


def freeze_model(model) -> None:
    for param in model.parameters():
        param.requires_grad = False


def build_transforms(transforms, resolution: int, center_crop: bool):
    crop = transforms.CenterCrop(resolution) if center_crop else transforms.RandomCrop(resolution)
    return transforms.Compose(
        [
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            crop,
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ]
    )


def collate_batch(examples):
    import torch

    pixel_values = torch.stack([item["pixel_values"] for item in examples])
    input_ids = torch.stack([item["input_ids"] for item in examples])
    return {
        "pixel_values": pixel_values,
        "input_ids": input_ids,
    }


def run_validation(
    output_dir: Path,
    step: int,
    pipe,
    prompts: List[str],
    num_validation_images: int,
    num_inference_steps: int,
    guidance_scale: float,
    device,
    generator,
) -> None:
    validation_dir = output_dir / "validation" / f"step_{step:05d}"
    validation_dir.mkdir(parents=True, exist_ok=True)

    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    for index, prompt in enumerate(prompts[:num_validation_images], start=1):
        image = pipe(
            prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        ).images[0]
        image.save(validation_dir / f"sample_{index:02d}.png")


def prepare_validation_pipeline(pipe, vae, tokenizer, text_encoder, unet):
    # Reuse the already-loaded pipeline and swap in the adapted underlying model objects.
    # The OFT wrappers are not the types expected by diffusers pipeline registration checks.
    pipe.vae = vae
    pipe.tokenizer = tokenizer
    pipe.text_encoder = resolve_base_model(text_encoder)
    pipe.unet = resolve_base_model(unet)
    pipe.safety_checker = None
    pipe.requires_safety_checker = False
    return pipe


def save_artifacts(output_dir: Path, unet, text_encoder, tokenizer, config: Dict, instance_token_id: int):
    output_dir.mkdir(parents=True, exist_ok=True)

    resolve_base_model(unet).save_pretrained(output_dir / "unet_oft")
    resolve_base_model(text_encoder).save_pretrained(output_dir / "text_encoder_oft")
    tokenizer.save_pretrained(output_dir / "tokenizer")

    token_info = {
        "instance_token": config["instance_token"],
        "instance_token_id": instance_token_id,
        "class_name": config["class_name"],
    }
    (output_dir / "token_info.json").write_text(json.dumps(token_info, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    deps = require_dependencies()
    torch = deps["torch"]
    Image = deps["Image"]
    Dataset = deps["Dataset"]
    DataLoader = deps["DataLoader"]
    transforms = deps["transforms"]
    DDPMScheduler = deps["DDPMScheduler"]
    StableDiffusionPipeline = deps["StableDiffusionPipeline"]
    OFTConfig = deps["OFTConfig"]
    OFTModel = deps["OFTModel"]

    class DreamBoothDataset(Dataset):
        def __init__(self, image_dir: Path, metadata_path: Path, tokenizer, resolution: int, center_crop: bool):
            self.image_dir = image_dir
            self.rows = load_metadata(metadata_path)
            self.tokenizer = tokenizer
            self.image_transform = build_transforms(transforms, resolution, center_crop)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index: int):
            row = self.rows[index]
            image_path = self.image_dir / row["file_name"]
            image = Image.open(image_path).convert("RGB")
            pixel_values = self.image_transform(image)
            input_ids = self.tokenizer(
                row["text"],
                padding="max_length",
                truncation=True,
                max_length=self.tokenizer.model_max_length,
                return_tensors="pt",
            ).input_ids[0]
            return {
                "pixel_values": pixel_values,
                "input_ids": input_ids,
            }

    config = load_config(Path(args.config))
    validate_oft_config(config)
    set_seed(config["training"]["seed"])

    device = get_device(torch)
    print_runtime_info(torch, device)
    model_dtype = dtype_from_name(torch, config["model"].get("dtype", "fp32"))
    load_dtype = runtime_dtype(torch, model_dtype, device)

    output_dir = Path(config["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    pipe = StableDiffusionPipeline.from_pretrained(
        config["model"]["pretrained_model_name_or_path"],
        revision=config["model"].get("revision"),
        torch_dtype=load_dtype,
        safety_checker=None,
    )

    tokenizer = pipe.tokenizer
    text_encoder = pipe.text_encoder
    vae = pipe.vae
    unet = pipe.unet
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

    freeze_model(vae)
    freeze_model(unet)
    freeze_model(text_encoder)

    instance_token_id = add_instance_token(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        instance_token=config["instance_token"],
        initializer_token=config.get("initializer_token", "dog"),
    )

    text_encoder_oft_config = OFTConfig(
        r=config["oft"]["r"],
        oft_block_size=config["oft"]["oft_block_size"],
        module_dropout=config["oft"]["module_dropout"],
        init_weights=True,
        target_modules=config["oft"]["text_encoder_target_modules"],
        coft=config["oft"].get("coft", False),
    )
    unet_oft_config = OFTConfig(
        r=config["oft"]["r"],
        oft_block_size=config["oft"]["oft_block_size"],
        module_dropout=config["oft"]["module_dropout"],
        init_weights=True,
        target_modules=config["oft"]["unet_target_modules"],
        coft=config["oft"].get("coft", False),
    )

    text_encoder = OFTModel(text_encoder, text_encoder_oft_config, "default")
    unet = OFTModel(unet, unet_oft_config, "default")

    vae.to(device, dtype=load_dtype)
    text_encoder.to(device)
    unet.to(device)

    dataset = DreamBoothDataset(
        image_dir=Path(config["data"]["image_dir"]),
        metadata_path=Path(config["data"]["metadata_path"]),
        tokenizer=tokenizer,
        resolution=config["data"]["resolution"],
        center_crop=config["data"].get("center_crop", True),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=config["training"]["train_batch_size"],
        shuffle=True,
        num_workers=config["training"].get("num_workers", 0),
        collate_fn=collate_batch,
    )

    params_to_optimize = [p for p in list(unet.parameters()) + list(text_encoder.parameters()) if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params_to_optimize,
        lr=config["training"]["learning_rate"],
        betas=(config["training"]["adam_beta1"], config["training"]["adam_beta2"]),
        weight_decay=config["training"]["adam_weight_decay"],
        eps=config["training"]["adam_epsilon"],
    )

    generator = torch.Generator(device=device)
    generator.manual_seed(config["training"]["seed"])

    prompt_file = Path(config["evaluation"]["prompt_file"])
    prompts = read_prompts(prompt_file)

    train_batch_size = config["training"]["train_batch_size"]
    grad_accum = config["training"]["gradient_accumulation_steps"]
    max_train_steps = config["training"]["max_train_steps"]
    checkpointing_steps = config["training"]["checkpointing_steps"]
    validation_steps = config["training"]["validation_steps"]
    max_grad_norm = config["training"]["max_grad_norm"]

    global_step = 0
    losses: List[float] = []

    unet.train()
    text_encoder.train()

    data_iter = iter(dataloader)
    progress_template = "step {step}/{total} loss={loss:.6f}"

    while global_step < max_train_steps:
        optimizer.zero_grad(set_to_none=True)

        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            pixel_values = batch["pixel_values"].to(device=device, dtype=load_dtype)
            input_ids = batch["input_ids"].to(device)

            latents = vae.encode(pixel_values).latent_dist.sample()
            latents = latents * vae.config.scaling_factor

            noise = torch.randn_like(latents)
            bsz = latents.shape[0]
            timesteps = torch.randint(
                0,
                noise_scheduler.config.num_train_timesteps,
                (bsz,),
                device=latents.device,
            ).long()

            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            encoder_hidden_states = text_encoder(input_ids)[0]
            model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

            if noise_scheduler.config.prediction_type == "epsilon":
                target = noise
            elif noise_scheduler.config.prediction_type == "v_prediction":
                target = noise_scheduler.get_velocity(latents, noise, timesteps)
            else:
                raise ValueError(f"Unsupported prediction type: {noise_scheduler.config.prediction_type}")

            loss = torch.nn.functional.mse_loss(model_pred.float(), target.float(), reduction="mean")
            (loss / grad_accum).backward()

        torch.nn.utils.clip_grad_norm_(params_to_optimize, max_grad_norm)
        optimizer.step()

        global_step += 1
        losses.append(loss.item())
        print(progress_template.format(step=global_step, total=max_train_steps, loss=loss.item()), flush=True)

        if global_step % checkpointing_steps == 0:
            save_artifacts(output_dir / f"checkpoint-{global_step:05d}", unet, text_encoder, tokenizer, config, instance_token_id)

        if global_step % validation_steps == 0:
            text_encoder.eval()
            unet.eval()
            validation_pipe = prepare_validation_pipeline(pipe, vae, tokenizer, text_encoder, unet)
            run_validation(
                output_dir=output_dir,
                step=global_step,
                pipe=validation_pipe,
                prompts=prompts,
                num_validation_images=config["evaluation"]["num_validation_images"],
                num_inference_steps=config["evaluation"]["num_inference_steps"],
                guidance_scale=config["evaluation"]["guidance_scale"],
                device=device,
                generator=generator,
            )
            text_encoder.train()
            unet.train()

    save_artifacts(output_dir / "final", unet, text_encoder, tokenizer, config, instance_token_id)
    save_loss_curve(output_dir, losses)

    summary = {
        "num_images": len(dataset),
        "train_batch_size": train_batch_size,
        "gradient_accumulation_steps": grad_accum,
        "effective_batch_size": train_batch_size * grad_accum,
        "max_train_steps": max_train_steps,
        "device": str(device),
    }
    (output_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Training finished.")


if __name__ == "__main__":
    main()
