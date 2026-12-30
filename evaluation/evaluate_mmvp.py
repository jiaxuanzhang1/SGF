"""Evaluate CLIP, MetaCLIP, or SigLIP checkpoints on the MMVP-VLM benchmark."""
import argparse
import csv
import os

from PIL import Image
import torch
from tqdm import tqdm


OPENAI_DATASET_MEAN = [0.48145466, 0.4578275, 0.40821073]
OPENAI_DATASET_STD = [0.26862954, 0.26130258, 0.27577711]

MMVP_CATEGORIES = [
    "Orientation and Direction",
    "Presence of Specific Features",
    "State and Condition",
    "Quantity and Count",
    "Positional and Relational Context",
    "Color and Appearance",
    "Structural Characteristics",
    "Texts",
    "Viewpoint and Perspective",
]


def load_model_and_processors(model_family, vision_tower_name, image_size):
    family = model_family.strip().lower()
    if family in {"siglip", "siglip2"}:
        from transformers import SiglipImageProcessor, SiglipModel, SiglipTokenizer

        model = SiglipModel.from_pretrained(vision_tower_name)
        processor = SiglipImageProcessor.from_pretrained(vision_tower_name)
        tokenizer = SiglipTokenizer.from_pretrained(vision_tower_name)
        max_length = None
        return model, processor, tokenizer, max_length

    from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizer

    model = CLIPModel.from_pretrained(vision_tower_name)
    try:
        processor = CLIPImageProcessor.from_pretrained(vision_tower_name)
    except OSError:
        processor = CLIPImageProcessor(
            do_resize=True,
            size={"shortest_edge": int(image_size)},
            resample=3,
            do_center_crop=True,
            crop_size={"height": int(image_size), "width": int(image_size)},
            do_rescale=True,
            rescale_factor=1.0 / 255.0,
            do_normalize=True,
            image_mean=OPENAI_DATASET_MEAN,
            image_std=OPENAI_DATASET_STD,
        )
    tokenizer = CLIPTokenizer.from_pretrained(vision_tower_name, max_length=77)
    return model, processor, tokenizer, 77


def apply_weights(model, checkpoint="", lora_checkpoint="", lora_r=16, lora_alpha=32, lora_target_modules="q_proj,k_proj,v_proj,out_proj"):
    if checkpoint and lora_checkpoint:
        raise ValueError("Specify either --checkpoint (merged weights) or --lora_checkpoint, not both.")

    if checkpoint:
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        return model

    if lora_checkpoint:
        from peft import LoraConfig, get_peft_model, set_peft_model_state_dict

        payload = torch.load(lora_checkpoint, map_location="cpu", weights_only=False)
        lora_state = payload.get("lora", {}) if isinstance(payload, dict) else {}
        if not lora_state:
            raise RuntimeError(f"No LoRA weights found in checkpoint: {lora_checkpoint}")
        lora_cfg_dict = payload.get("config", {}).get("lora", {}) if isinstance(payload, dict) else {}
        r = int(lora_cfg_dict.get("r", lora_r))
        alpha = int(lora_cfg_dict.get("alpha", lora_alpha))
        bias = str(lora_cfg_dict.get("bias", "none"))
        targets = lora_cfg_dict.get("target_modules", [m.strip() for m in lora_target_modules.split(",") if m.strip()])

        model.vision_model = get_peft_model(
            model.vision_model,
            LoraConfig(r=r, lora_alpha=alpha, target_modules=list(targets), lora_dropout=0.0, bias=bias),
        )
        set_peft_model_state_dict(model.vision_model, lora_state)
        model.vision_model = model.vision_model.merge_and_unload()

    return model


def evaluate_mmvp(processor, tokenizer, model, benchmark_dir, output_csv="", device="cuda", max_length=None):
    image_dir = os.path.join(benchmark_dir, "MLLM_VLM Images")
    csv_file = os.path.join(benchmark_dir, "Questions.csv")

    csv_outfile = None
    csv_writer = None
    if output_csv:
        os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
        csv_outfile = open(output_csv, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_outfile)
        csv_writer.writerow(["qid1", "qid2", "pred1", "pred2", "gt1", "gt2", "q1score", "q2score"])

    pair_correct = {category: 0 for category in MMVP_CATEGORIES}
    num_pairs = 0
    model = model.eval().float().to(device)

    try:
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader)
            for row in tqdm(reader, desc="Evaluating MMVP-VLM"):
                qid1, qtype1, statement1 = row
                row2 = next(reader, None)
                if not row2:
                    break
                qid2, _, statement2 = row2
                qid1, qid2 = int(qid1), int(qid2)

                img1 = Image.open(os.path.join(image_dir, qtype1, f"{qid1}.jpg"))
                img2 = Image.open(os.path.join(image_dir, qtype1, f"{qid2}.jpg"))

                text_kwargs = {
                    "truncation": True,
                    "return_length": False,
                    "return_overflowing_tokens": False,
                    "padding": "max_length",
                    "return_tensors": "pt",
                }
                if max_length is not None:
                    text_kwargs["max_length"] = int(max_length)

                text1 = tokenizer("a photo of " + statement1, **text_kwargs)["input_ids"].to(device)
                text2 = tokenizer("a photo of " + statement2, **text_kwargs)["input_ids"].to(device)

                pv1 = processor.preprocess(img1, return_tensors="pt")["pixel_values"].to(device)
                pv2 = processor.preprocess(img2, return_tensors="pt")["pixel_values"].to(device)
                imgs = torch.cat((pv1, pv2), dim=0)

                with torch.no_grad():
                    probs1 = model(input_ids=text1, pixel_values=imgs).logits_per_text.softmax(dim=-1).cpu().numpy()
                    probs2 = model(input_ids=text2, pixel_values=imgs).logits_per_text.softmax(dim=-1).cpu().numpy()

                img1_score1 = float(probs1[0][0])
                img1_score2 = float(probs2[0][0])

                pred1 = "img1" if img1_score1 > 0.5 else "img2"
                pred2 = "img1" if img1_score2 > 0.5 else "img2"
                gt1 = "img1" if qid1 % 2 == 1 else "img2"
                gt2 = "img1" if qid2 % 2 == 1 else "img2"

                if csv_writer is not None:
                    csv_writer.writerow([qid1, qid2, pred1, pred2, gt1, gt2, img1_score1, img1_score2])

                category = MMVP_CATEGORIES[num_pairs // 15]
                if pred1 == gt1 and pred2 == gt2:
                    pair_correct[category] += 1
                num_pairs += 1
    finally:
        if csv_outfile is not None:
            csv_outfile.close()

    denom = num_pairs // len(MMVP_CATEGORIES)
    results = {}
    for category in MMVP_CATEGORIES:
        results[category] = (pair_correct[category] / denom) * 100.0
    results["average_score"] = sum(results.values()) / len(MMVP_CATEGORIES)
    return results


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate SGF checkpoints on MMVP-VLM.")
    parser.add_argument("--benchmark_dir", type=str, required=True, help="Path to the MMVP_VLM directory.")
    parser.add_argument("--vision_tower_name", type=str, required=True, help="Hugging Face model ID or local path.")
    parser.add_argument("--model_family", type=str, default="clip", choices=["clip", "openai", "metaclip", "siglip", "siglip2"])
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--checkpoint", type=str, default="", help="Path to a merged SGF .pt state_dict file.")
    parser.add_argument("--lora_checkpoint", type=str, default="", help="Optional Stage-2 visual LoRA .pt checkpoint.")
    parser.add_argument("--output_csv", type=str, default="", help="Optional path to save per-pair predictions.")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, processor, tokenizer, max_length = load_model_and_processors(
        args.model_family, args.vision_tower_name, args.image_size,
    )
    model = apply_weights(model, checkpoint=args.checkpoint, lora_checkpoint=args.lora_checkpoint)
    results = evaluate_mmvp(
        processor, tokenizer, model, args.benchmark_dir,
        output_csv=args.output_csv, device=device, max_length=max_length,
    )
    for category in MMVP_CATEGORIES:
        print(f"{category:34s}: {results[category]:.1f}")
    print(f"{'Average':34s}: {results['average_score']:.2f}")


if __name__ == "__main__":
    main()
