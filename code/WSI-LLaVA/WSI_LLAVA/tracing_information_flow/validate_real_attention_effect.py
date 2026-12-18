"""Measure real-model target-probability changes under attention blocking."""
import argparse
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from generation_with_attention_blocking import Predictor, load_wsi_features
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token


BLOCK_TYPES = (
    "last_to_last",
    "image_to_last",
    "question_to_last",
    "image_to_question",
    "full_attention",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare real-model target probabilities with and without masking"
    )
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--sample_id", default=None)
    parser.add_argument("--num_tokens", type=int, default=3)
    parser.add_argument("--k", type=int, default=9)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-3)
    parser.add_argument("--effect_epsilon", type=float, default=1e-8)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_tokens < 1:
        raise ValueError("--num_tokens must be positive")
    if args.k < 1 or args.k % 2 == 0:
        raise ValueError("--k must be a positive odd integer")
    if args.effect_epsilon < 0:
        raise ValueError("--effect_epsilon must be non-negative")

    with open(args.data_path, encoding="utf-8") as file:
        samples = json.load(file)
    sample = next(
        (row for row in samples if args.sample_id is None or row["id"] == args.sample_id),
        None,
    )
    if sample is None:
        raise ValueError(f"Sample not found: {args.sample_id}")
    targets = sample["answer_tokens"]
    if sample["n_tokens"] != len(targets):
        raise ValueError("n_tokens does not match answer_tokens")
    if len(targets) < args.num_tokens:
        raise ValueError(
            f"Requested {args.num_tokens} tokens, but sample has only {len(targets)}"
        )

    feature_path = Path(args.image_dir) / sample["image"]
    features = load_wsi_features(str(feature_path))
    if tuple(features.shape) != (576, 1024):
        raise ValueError(f"Unexpected WSI feature shape: {tuple(features.shape)}")
    if not torch.is_floating_point(features) or not torch.isfinite(features).all():
        raise ValueError("WSI features must be finite floating-point values")

    predictor = Predictor(
        model_path=args.checkpoint_dir,
        model_base=None,
        model_name="wsi-llava-v1.5-7b-e1",
    )
    model = predictor.model
    if model.config._attn_implementation != "eager":
        raise RuntimeError(
            "Expected eager attention, got "
            f"{model.config._attn_implementation!r}"
        )
    if any(token in (predictor.tokenizer.bos_token_id, predictor.tokenizer.eos_token_id)
           for token in targets[:args.num_tokens]):
        raise ValueError("Checked target tokens must not contain BOS or EOS")

    results = predictor.generate_multimodal_with_attention_blocking(
        prompt=sample["question"],
        answer_tokens=[targets[:args.num_tokens]],
        wsi_features=features,
        max_gen_len=512,
        block_types=list(BLOCK_TYPES),
        k=args.k,
    )
    if any(len(results[block]) != args.num_tokens for block in BLOCK_TYPES):
        raise AssertionError("A block type returned an unexpected number of tokens")

    conv = conv_templates[predictor.conv_mode].copy()
    conv.append_message(
        conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + sample["question"]
    )
    conv.append_message(conv.roles[1], None)
    prompt_ids = tokenizer_image_token(
        conv.get_prompt(),
        predictor.tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to(predictor.device)
    images = features.unsqueeze(0).half().to(predictor.device)
    target_tensor = torch.tensor(
        targets[:args.num_tokens], dtype=torch.long, device=predictor.device
    )
    n_layers = model.config.num_hidden_layers
    total_changed = {block: 0 for block in BLOCK_TYPES[:-1]}
    failures = 0

    with torch.inference_mode():
        for token_idx in range(args.num_tokens):
            reference = results["full_attention"][token_idx][1].detach().float().reshape(-1)
            if reference.numel() != 1:
                raise AssertionError(
                    f"full_attention returned {reference.numel()} probabilities "
                    f"for target {token_idx}, expected one"
                )
            reference_probability = reference.item()
            if not math.isfinite(reference_probability) or not 0 <= reference_probability <= 1:
                raise AssertionError(
                    f"Invalid full_attention probability: {reference_probability}"
                )

            prefix = torch.cat(
                (prompt_ids, target_tensor[:token_idx].unsqueeze(0)), dim=1
            )
            standard_output = model(
                input_ids=prefix,
                images=images,
                image_sizes=[None],
                use_cache=False,
                return_dict=True,
            )
            standard_probability = torch.softmax(
                standard_output.logits[:, -1, :].float(), dim=-1
            )[0, targets[token_idx]].item()
            parity = math.isclose(
                reference_probability,
                standard_probability,
                rel_tol=args.rtol,
                abs_tol=args.atol,
            )
            failures += not parity
            print(
                f"token[{token_idx}]={predictor.tokenizer.decode([targets[token_idx]])!r} "
                f"full={reference_probability:.10g} "
                f"standard={standard_probability:.10g} "
                f"{'PASS' if parity else 'FAIL'} parity",
                flush=True,
            )

            for block_type in BLOCK_TYPES[:-1]:
                values = results[block_type][token_idx][1].detach().float().reshape(-1)
                if values.numel() != n_layers:
                    raise AssertionError(
                        f"{block_type} returned {values.numel()} layer probabilities; "
                        f"expected {n_layers}"
                    )
                if not torch.isfinite(values).all() or torch.any(values < 0) or torch.any(values > 1):
                    raise AssertionError(f"{block_type} produced invalid probabilities")
                deltas = (values - reference_probability).abs()
                changed = int((deltas > args.effect_epsilon).sum().item())
                total_changed[block_type] += changed
                print(
                    f"  {block_type}: changed_centers={changed}/{n_layers} "
                    f"max_abs_delta={deltas.max().item():.6g} "
                    f"finite_and_in_range=PASS",
                    flush=True,
                )

    if failures:
        raise SystemExit(
            f"full_attention parity failed for {failures}/{args.num_tokens} target tokens"
        )
    for block_type, changed in total_changed.items():
        if changed == 0:
            print(
                f"WARNING: {block_type} showed no target-probability change above "
                f"effect_epsilon={args.effect_epsilon:g}; this alone does not prove "
                "the mask was ignored."
            )
    print(
        f"PASS: baseline parity and finite masked probabilities for sample {sample['id']} "
        f"({args.num_tokens} tokens, {n_layers} layer centers, k={args.k})."
    )


if __name__ == "__main__":
    main()
