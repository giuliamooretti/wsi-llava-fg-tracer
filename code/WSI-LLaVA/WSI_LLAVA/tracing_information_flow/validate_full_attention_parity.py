"""Compare saved full-attention probabilities with a standard forward pass.

Run this on a GPU node from WSI_LLAVA/. The check uses the same prompt,
checkpoint, WSI features, and teacher-forced target prefix as the BRCA runner.
"""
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


def parse_args():
    parser = argparse.ArgumentParser(
        description="Check saved full_attention probabilities against model.forward"
    )
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--result_path", required=True)
    parser.add_argument("--sample_id", default=None)
    parser.add_argument("--num_tokens", type=int, default=3)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-3)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_tokens < 1:
        raise ValueError("--num_tokens must be positive")

    with open(args.data_path, encoding="utf-8") as file:
        samples = json.load(file)
    sample = next(
        (row for row in samples if args.sample_id is None or row["id"] == args.sample_id),
        None,
    )
    if sample is None:
        raise ValueError(f"Sample not found: {args.sample_id}")

    result_path = Path(args.result_path)
    if result_path.is_dir():
        result_path = result_path / f"{sample['id']}.json"
    with result_path.open(encoding="utf-8") as file:
        saved = json.load(file)

    targets = sample["answer_tokens"]
    baseline = saved.get("full_attention")
    if baseline is None or len(baseline) != len(targets):
        raise ValueError(
            "Saved full_attention length does not match answer_tokens: "
            f"{None if baseline is None else len(baseline)} vs {len(targets)}"
        )
    if sample["n_tokens"] != len(targets):
        raise ValueError("n_tokens does not match answer_tokens")
    if len(targets) < args.num_tokens:
        raise ValueError(
            f"Requested {args.num_tokens} tokens, but sample has only {len(targets)}"
        )

    predictor = Predictor(
        model_path=args.checkpoint_dir,
        model_base=None,
        model_name="wsi-llava-v1.5-7b-e1",
    )
    if predictor.model.config._attn_implementation != "eager":
        raise RuntimeError(
            "Expected eager attention for the custom attention-mask implementation, "
            f"got {predictor.model.config._attn_implementation!r}"
        )

    conversation = conv_templates[predictor.conv_mode].copy()
    conversation.append_message(
        conversation.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + sample["question"]
    )
    conversation.append_message(conversation.roles[1], None)
    prompt = tokenizer_image_token(
        conversation.get_prompt(),
        predictor.tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to(predictor.device)

    if any(token in (predictor.tokenizer.bos_token_id, predictor.tokenizer.eos_token_id)
           for token in targets):
        raise ValueError(
            "This check expects answer_tokens without BOS/EOS, matching the BRCA dataset protocol"
        )

    feature_path = Path(args.image_dir) / sample["image"]
    features = load_wsi_features(str(feature_path))
    images = features.unsqueeze(0).half().to(predictor.device)
    target_tensor = torch.tensor(targets, dtype=torch.long, device=predictor.device)

    failures = 0
    with torch.inference_mode():
        for token_idx in range(args.num_tokens):
            expected_token = predictor.tokenizer.decode([targets[token_idx]])
            saved_token, saved_probability = baseline[token_idx]
            if saved_token != expected_token:
                raise ValueError(
                    f"Token label mismatch at index {token_idx}: "
                    f"{saved_token!r} vs {expected_token!r}"
                )
            if not isinstance(saved_probability, (int, float)) or not math.isfinite(saved_probability):
                raise ValueError(
                    f"Saved probability at index {token_idx} is not finite: {saved_probability!r}"
                )

            prefix = torch.cat(
                (prompt, target_tensor[:token_idx].unsqueeze(0)), dim=1
            )
            output = predictor.model(
                input_ids=prefix,
                images=images,
                image_sizes=[None],
                use_cache=False,
                return_dict=True,
            )
            probabilities = torch.softmax(output.logits[:, -1, :].float(), dim=-1)
            reference_probability = probabilities[0, targets[token_idx]].item()
            absolute_error = abs(reference_probability - saved_probability)
            passed = math.isclose(
                reference_probability,
                saved_probability,
                rel_tol=args.rtol,
                abs_tol=args.atol,
            )
            failures += not passed
            print(
                f"token[{token_idx}]={expected_token!r} "
                f"saved={saved_probability:.10g} "
                f"forward={reference_probability:.10g} "
                f"abs_error={absolute_error:.3g} "
                f"{'PASS' if passed else 'FAIL'}",
                flush=True,
            )

    if failures:
        raise SystemExit(
            f"Baseline parity failed for {failures}/{args.num_tokens} checked tokens."
        )
    print(
        f"PASS: standard forward matches saved full_attention for "
        f"{args.num_tokens} target tokens (atol={args.atol}, rtol={args.rtol})."
    )


if __name__ == "__main__":
    main()
