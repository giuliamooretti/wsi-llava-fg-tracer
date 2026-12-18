"""Check production attention masks using one real WSI-LLaVA sample.
"""
import argparse
import json
from pathlib import Path
import sys
from types import MethodType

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
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate production attention masks with a real WSI sample"
    )
    parser.add_argument("--checkpoint_dir", required=True)
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--sample_id", default=None)
    parser.add_argument("--k", type=int, default=9)
    return parser.parse_args()


def assert_causal_mask(mask):
    if mask.ndim != 4 or mask.shape[0:2] != (1, 1):
        raise AssertionError(f"Unexpected causal mask shape: {tuple(mask.shape)}")
    if mask.shape[-2] != mask.shape[-1]:
        raise AssertionError(f"Expected square causal mask, got {tuple(mask.shape)}")
    if not torch.isfinite(mask[mask == 0]).all():
        raise AssertionError("Unexpected non-finite value among unmasked positions")
    if torch.isnan(mask).any():
        raise AssertionError("Causal mask contains NaN")

    sequence_length = mask.shape[-1]
    for query_idx in range(sequence_length):
        if not torch.equal(
            mask[0, 0, query_idx, : query_idx + 1],
            torch.zeros_like(mask[0, 0, query_idx, : query_idx + 1]),
        ):
            raise AssertionError(
                f"Past/self positions are not visible at query {query_idx}"
            )
        if query_idx + 1 < sequence_length and not torch.all(
            mask[0, 0, query_idx, query_idx + 1 :] < 0
        ):
            raise AssertionError(
                f"Future positions are not blocked at query {query_idx}"
            )


def main():
    args = parse_args()
    if args.k < 1 or args.k % 2 == 0:
        raise ValueError("--k must be a positive odd integer for a centered window")

    with open(args.data_path, encoding="utf-8") as file:
        samples = json.load(file)
    sample = next(
        (row for row in samples if args.sample_id is None or row["id"] == args.sample_id),
        None,
    )
    if sample is None:
        raise ValueError(f"Sample not found: {args.sample_id}")

    feature_path = Path(args.image_dir) / sample["image"]
    if not feature_path.is_file():
        raise FileNotFoundError(f"WSI feature file not found: {feature_path}")
    features = load_wsi_features(str(feature_path))
    if tuple(features.shape) != (576, 1024):
        raise ValueError(f"Unexpected feature shape: {tuple(features.shape)}")
    if not torch.is_floating_point(features) or not torch.isfinite(features).all():
        raise ValueError("WSI features must be finite floating-point values")

    predictor = Predictor(
        model_path=args.checkpoint_dir,
        model_base=None,
        model_name="wsi-llava-v1.5-7b-e1",
    )
    causal_lm = predictor.model
    if causal_lm.config._attn_implementation != "eager":
        raise RuntimeError(
            "Expected eager attention, got "
            f"{causal_lm.config._attn_implementation!r}"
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
    images = features.unsqueeze(0).half().to(predictor.device)

    with torch.inference_mode():
        (
            merged_input_ids,
            position_ids,
            attention_mask,
            inputs_embeds,
            image_indices,
        ) = causal_lm.prepare_inputs_for_generation_with_attention_blocking(
            input_ids=input_ids,
            position_ids=None,
            attention_mask=None,
            images=images,
            image_sizes=[None],
        )
    if merged_input_ids is not None or inputs_embeds is None:
        raise AssertionError("Expected multimodal embeddings from prompt preparation")
    if len(image_indices) != 1:
        raise AssertionError(f"Expected one WSI span, got {image_indices!r}")

    start, image_length = image_indices[0]
    end = start + image_length
    if image_length != 576 or not (0 <= start < end <= inputs_embeds.shape[1]):
        raise AssertionError(f"Invalid WSI interval [{start}, {end})")
    if attention_mask.shape != inputs_embeds.shape[:2] or not attention_mask.all():
        raise AssertionError("Unexpected padding or attention-mask shape")

    decoder = causal_lm.model
    layers = decoder.layers
    n_layers = len(layers)
    if n_layers != causal_lm.config.num_hidden_layers:
        raise AssertionError(
            f"Layer count mismatch: {n_layers} vs {causal_lm.config.num_hidden_layers}"
        )
    if args.k > n_layers:
        raise ValueError(f"--k={args.k} exceeds the model's {n_layers} layers")

    def capture_masks(block_type, causal_reference=None):
        calls_per_layer = [0] * n_layers
        pass_index = [0]
        captured_reference = [None]

        def make_spy(layer_idx):
            def spy(_layer, hidden_states, attention_mask=None, **kwargs):
                if attention_mask is None:
                    raise AssertionError("A decoder layer received no attention mask")
                if attention_mask.shape != (
                    1,
                    1,
                    inputs_embeds.shape[1],
                    inputs_embeds.shape[1],
                ):
                    raise AssertionError(
                        f"Unexpected layer mask shape: {tuple(attention_mask.shape)}"
                    )
                if torch.isnan(attention_mask).any():
                    raise AssertionError("Layer mask contains NaN")
                if torch.any(attention_mask > 0):
                    raise AssertionError("Layer mask contains positive values")

                if block_type == "full_attention":
                    expected = captured_reference[0]
                    if expected is None:
                        captured_reference[0] = attention_mask.detach().clone()
                        expected = captured_reference[0]
                    elif not torch.equal(attention_mask, expected):
                        raise AssertionError(
                            f"full_attention differs between decoder layers at {layer_idx}"
                        )
                else:
                    center = pass_index[0]
                    expected = causal_reference.clone()
                    half_k = args.k // 2
                    left = max(0, center - half_k)
                    right = min(n_layers, center + half_k + 1)
                    if left <= layer_idx < right:
                        if block_type == "last_to_last":
                            expected[0, 0, -1, -1] = float("-inf")
                        elif block_type == "image_to_last":
                            expected[0, 0, -1, start:end] = float("-inf")
                        elif block_type == "question_to_last":
                            expected[0, 0, -1, :start] = float("-inf")
                            expected[0, 0, -1, end:-1] = float("-inf")
                        elif block_type == "image_to_question":
                            expected[0, 0, end:-1, start:end] = float("-inf")

                    if not torch.equal(attention_mask, expected):
                        mismatch_count = int((attention_mask != expected).sum().item())
                        raise AssertionError(
                            f"{block_type}: unexpected mask for center={center}, "
                            f"layer={layer_idx}, differences={mismatch_count}"
                        )

                calls_per_layer[layer_idx] += 1
                if layer_idx == n_layers - 1:
                    pass_index[0] += 1
                return (hidden_states,)

            return spy

        original_forwards = [layer.forward for layer in layers]
        try:
            for layer_idx, layer in enumerate(layers):
                layer.forward = MethodType(make_spy(layer_idx), layer)
            with torch.inference_mode():
                outputs = decoder.forward_with_attention_blocking(
                    input_ids=None,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    inputs_embeds=inputs_embeds,
                    image_indices=image_indices,
                    block_type=block_type,
                    k=args.k,
                )
        finally:
            for layer, original_forward in zip(layers, original_forwards):
                layer.forward = original_forward

        expected_passes = 1 if block_type == "full_attention" else n_layers
        if pass_index[0] != expected_passes:
            raise AssertionError(
                f"{block_type}: observed {pass_index[0]} passes, "
                f"expected {expected_passes}"
            )
        if calls_per_layer != [expected_passes] * n_layers:
            raise AssertionError(
                f"{block_type}: unexpected per-layer calls {calls_per_layer}"
            )
        expected_outputs = 1 if block_type == "full_attention" else n_layers
        if len(outputs) != expected_outputs:
            raise AssertionError(
                f"{block_type}: got {len(outputs)} outputs, expected {expected_outputs}"
            )
        return captured_reference[0]

    with torch.inference_mode():
        causal_reference = capture_masks("full_attention")
        assert_causal_mask(causal_reference)
        for block_type in BLOCK_TYPES:
            capture_masks(block_type, causal_reference=causal_reference)
            print(
                f"PASS {block_type}: all {n_layers} layer windows match the "
                "expected real-prompt mask"
            )

    print(f"sample_id: {sample['id']}")
    print(f"sequence_length: {inputs_embeds.shape[1]}")
    print(f"wsi_span: [{start}, {end})")
    print(f"num_layers: {n_layers}")
    print(f"k: {args.k}")
    print("PASS: causal mask and all real-prompt intervention masks are correct.")


if __name__ == "__main__":
    main()
