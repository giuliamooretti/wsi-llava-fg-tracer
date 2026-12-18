"""Verify how a real WSI feature tensor is inserted into the prompt embeddings."""
import argparse
import json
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
        description="Check WSI feature placement in the real multimodal prompt"
    )
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--sample_id", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.data_path, encoding="utf-8") as file:
        samples = json.load(file)
    sample = next(
        (row for row in samples if args.sample_id is None or row["id"] == args.sample_id),
        None,
    )
    if sample is None:
        raise ValueError(f"Sample not found: {args.sample_id}")

    image_path = Path(args.image_dir) / sample["image"]
    if not image_path.is_file():
        raise FileNotFoundError(f"WSI feature file not found: {image_path}")
    features = load_wsi_features(str(image_path))
    if tuple(features.shape) != (576, 1024):
        raise ValueError(
            f"Expected WSI features with shape (576, 1024), got {tuple(features.shape)}"
        )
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

    conversation = conv_templates[predictor.conv_mode].copy()
    conversation.append_message(
        conversation.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + sample["question"]
    )
    conversation.append_message(conversation.roles[1], None)
    input_ids = tokenizer_image_token(
        conversation.get_prompt(),
        predictor.tokenizer,
        IMAGE_TOKEN_INDEX,
        return_tensors="pt",
    ).unsqueeze(0).to(predictor.device)

    image_positions = torch.where(input_ids[0] == IMAGE_TOKEN_INDEX)[0].tolist()
    if len(image_positions) != 1:
        raise ValueError(
            f"Expected exactly one image placeholder, found {len(image_positions)}"
        )
    placeholder_position = image_positions[0]
    images = features.unsqueeze(0).half().to(predictor.device)

    with torch.inference_mode():
        (
            merged_input_ids,
            position_ids,
            attention_mask,
            merged_embeddings,
            image_indices,
        ) = model.prepare_inputs_for_generation_with_attention_blocking(
            input_ids=input_ids,
            position_ids=None,
            attention_mask=None,
            images=images,
            image_sizes=[None],
        )
        projected_features = model.encode_images(images)

        if merged_input_ids is not None or merged_embeddings is None:
            raise AssertionError("Multimodal preparation did not return embeddings")
        if projected_features.ndim != 3 or projected_features.shape[0] != 1:
            raise AssertionError(
                f"Unexpected projected WSI shape: {tuple(projected_features.shape)}"
            )
        if len(image_indices) != 1:
            raise AssertionError(f"Expected one WSI span, got {image_indices!r}")

        start, length = image_indices[0]
        expected_length = projected_features.shape[1]
        if start != placeholder_position:
            raise AssertionError(
                f"WSI span starts at {start}, placeholder is at {placeholder_position}"
            )
        if length != expected_length:
            raise AssertionError(
                f"Recorded WSI span has length {length}, projected features have "
                f"{expected_length} tokens"
            )

        end = start + length
        expected_sequence_length = input_ids.shape[1] - 1 + length
        if merged_embeddings.shape[:2] != (1, expected_sequence_length):
            raise AssertionError(
                f"Merged embedding shape is {tuple(merged_embeddings.shape)}, "
                f"expected sequence length {expected_sequence_length}"
            )
        if end > merged_embeddings.shape[1]:
            raise AssertionError("WSI span extends beyond the merged embedding sequence")

        embedding_layer = model.get_model().embed_tokens
        before_ids = input_ids[0, :placeholder_position]
        after_ids = input_ids[0, placeholder_position + 1 :]
        expected_before = embedding_layer(before_ids)
        expected_after = embedding_layer(after_ids)

        torch.testing.assert_close(
            merged_embeddings[0, :start], expected_before, rtol=0, atol=0
        )
        torch.testing.assert_close(
            merged_embeddings[0, start:end],
            projected_features[0],
            rtol=1e-3,
            atol=1e-3,
        )
        torch.testing.assert_close(
            merged_embeddings[0, end:], expected_after, rtol=0, atol=0
        )

        if attention_mask.shape != merged_embeddings.shape[:2]:
            raise AssertionError(
                f"Attention mask shape {tuple(attention_mask.shape)} does not match "
                f"merged sequence {tuple(merged_embeddings.shape[:2])}"
            )
        if not attention_mask.all():
            raise AssertionError("Unexpected masked/padded positions in single-sample prompt")
        if not torch.equal(
            position_ids[0],
            torch.arange(merged_embeddings.shape[1], device=position_ids.device),
        ):
            raise AssertionError("Position IDs are not aligned with merged embeddings")

    print(f"sample_id: {sample['id']}")
    print(f"feature_file: {image_path}")
    print(f"feature_shape: {tuple(features.shape)}")
    print(f"projected_feature_shape: {tuple(projected_features.shape)}")
    print(f"placeholder_position: {placeholder_position}")
    print(f"recorded_wsi_span: [{start}, {end})")
    print(f"merged_sequence_length: {merged_embeddings.shape[1]}")
    print("PASS: WSI span and surrounding text embeddings align with the prompt.")


if __name__ == "__main__":
    main()
