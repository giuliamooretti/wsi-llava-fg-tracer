import sys
sys.path.append('./')
import os
import json
import argparse
import torch

from generation_with_attention_blocking import Predictor, load_wsi_features
from llava.model.language_model import modeling_llava
from transformers.modeling_attn_mask_utils import (
    _prepare_4d_causal_attention_mask,
    _prepare_4d_causal_attention_mask_for_sdpa,
)

NEG_INF = modeling_llava.NEG_INF
_assert_rows_visible = modeling_llava._assert_rows_visible

DEBUG_LAYER = 28
DEBUG_BLOCK = "question_to_last"


def debug_forward_with_attention_blocking(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    block_type=None,
    k=9,
    image_indices=[],
):
    if input_ids is not None and inputs_embeds is not None:
        raise ValueError("You cannot specify both input_ids and inputs_embeds at the same time")
    elif input_ids is not None:
        batch_size, seq_length = input_ids.shape[:2]
    elif inputs_embeds is not None:
        batch_size, seq_length = inputs_embeds.shape[:2]
    else:
        raise ValueError("You have to specify either input_ids or inputs_embeds")

    past_key_values_length = 0
    if position_ids is None:
        device = input_ids.device if input_ids is not None else inputs_embeds.device
        position_ids = torch.arange(
            past_key_values_length, seq_length + past_key_values_length, dtype=torch.long, device=device
        )
        position_ids = position_ids.unsqueeze(0)

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if self._use_flash_attention_2:
        attention_mask = attention_mask if (attention_mask is not None and 0 in attention_mask) else None
    elif self._use_sdpa:
        attention_mask = _prepare_4d_causal_attention_mask_for_sdpa(
            attention_mask,
            (batch_size, seq_length),
            inputs_embeds,
            past_key_values_length,
        )
    else:
        attention_mask = _prepare_4d_causal_attention_mask(
            attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
        )

    hidden_states = inputs_embeds

    if block_type in ['last_to_last', 'image_to_last', 'question_to_last', 'image_to_question']:
        hidden_states_output = []
        n_layers = len(self.layers)

        for layer_idx in range(n_layers):
            if attention_mask is not None:
                expanded_attention_mask = attention_mask.detach().clone().unsqueeze(0)
                expanded_attention_mask = expanded_attention_mask.expand(n_layers, -1, -1, -1, -1).clone().contiguous()
            else:
                raise ValueError

            half_k = k // 2
            left_border = max(0, layer_idx - half_k)
            right_border = min(n_layers, layer_idx + half_k + 1)

            if block_type == "last_to_last":
                expanded_attention_mask[left_border:right_border, :, :, -1, -1] = NEG_INF
                _assert_rows_visible(
                    expanded_attention_mask[left_border:right_border, :, :, -1:, :],
                    inputs_embeds.dtype, block_type,
                )
            elif block_type == "question_to_last":
                for idx, image_ind in enumerate(image_indices):
                    start_img_tokens, len_img_tokens = image_ind
                    end_img_tokens = start_img_tokens + len_img_tokens
                    expanded_attention_mask[left_border:right_border, idx, :, -1, end_img_tokens:-1] = NEG_INF
                    expanded_attention_mask[left_border:right_border, idx, :, -1, :start_img_tokens] = NEG_INF
                    _assert_rows_visible(
                        expanded_attention_mask[left_border:right_border, :, :, -1:, :],
                        inputs_embeds.dtype, block_type,
                    )
            elif block_type == "image_to_last":
                for idx, image_ind in enumerate(image_indices):
                    start_img_tokens, len_img_tokens = image_ind
                    end_img_tokens = start_img_tokens + len_img_tokens
                    expanded_attention_mask[left_border:right_border, idx, :, -1, start_img_tokens:end_img_tokens] = NEG_INF
                    _assert_rows_visible(
                        expanded_attention_mask[left_border:right_border, :, :, -1:, :],
                        inputs_embeds.dtype, block_type,
                    )
            elif block_type == "image_to_question":
                for idx, image_ind in enumerate(image_indices):
                    start_img_tokens, len_img_tokens = image_ind
                    end_img_tokens = start_img_tokens + len_img_tokens
                    expanded_attention_mask[left_border:right_border, idx, :, end_img_tokens:-1, start_img_tokens:end_img_tokens] = NEG_INF
                    _assert_rows_visible(
                        expanded_attention_mask[left_border:right_border, idx, :, end_img_tokens:-1, :],
                        inputs_embeds.dtype, block_type,
                    )

            debug_active = (block_type == DEBUG_BLOCK and layer_idx == DEBUG_LAYER)

            hidden_states_out = hidden_states.detach().clone()

            for idx, decoder_layer in enumerate(self.layers):
                layer_outputs = decoder_layer(
                    hidden_states_out,
                    attention_mask=expanded_attention_mask[idx],
                    position_ids=position_ids,
                    past_key_value=past_key_values,
                    output_attentions=debug_active,
                    use_cache=False,
                )
                hidden_states_out = layer_outputs[0]

            hidden_states_out = self.norm(hidden_states_out)
            hidden_states_output.append(hidden_states_out)

            if debug_active:
                finite = torch.isfinite(hidden_states_out).all().item()
                print(
                    f"[DEBUG] candidate_layer={layer_idx} block_type={block_type} "
                    f"final_hidden_state_finite={finite} "
                    f"max_abs={hidden_states_out.abs().max().item():.2f}",
                    flush=True,
                )

    elif block_type == 'full_attention':
        hidden_states_out = hidden_states.detach().clone()
        for idx, decoder_layer in enumerate(self.layers):
            layer_outputs = decoder_layer(
                hidden_states_out,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=False,
                use_cache=False,
            )
            hidden_states_out = layer_outputs[0]
        hidden_states_out = self.norm(hidden_states_out)
        hidden_states_output = [hidden_states_out]
    else:
        raise ValueError

    return hidden_states_output


def _attn_debug_hook(real_layer_idx):
    def hook(module, inputs, output):
        attn_weights = output[1]
        if attn_weights is None:
            return
        has_nan = torch.isnan(attn_weights).any().item()
        has_inf = torch.isinf(attn_weights).any().item()
        if has_nan or has_inf:
            print(
                f"  [DEBUG attn] real_layer={real_layer_idx} "
                f"nan_in_attn_weights={has_nan} inf_in_attn_weights={has_inf} "
                f"nan_count={torch.isnan(attn_weights).sum().item()}",
                flush=True,
            )
    return hook


def parse_args():
    parser = argparse.ArgumentParser(description="Targeted NaN debug for TCGA-BH-A42U")
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--model_name", type=str, default="wsi-llava-v1.5-7b-e1")
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True, help="Path to brca_reports.json")
    parser.add_argument("--k", type=int, default=9)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    modeling_llava.LlamaModel.forward_with_attention_blocking = debug_forward_with_attention_blocking

    print("Initializing WSI-LLaVA")
    model = Predictor(model_path=args.checkpoint_dir, model_base=args.model_base, model_name=args.model_name)
    print("Initialization finished")

    for real_idx, layer in enumerate(model.model.model.layers):
        layer.self_attn.register_forward_hook(_attn_debug_hook(real_idx))

    with open(args.data_path, "r", encoding="utf-8") as fp:
        all_samples = json.load(fp)
    sample = next(s for s in all_samples if "A42U" in s["id"])
    print(f"Found sample: {sample['id']}, n_tokens={sample['n_tokens']}")

    answer_tokens = sample["answer_tokens"][:133]
    feature_path = os.path.join(args.image_dir, sample["image"])
    wsi_features = load_wsi_features(feature_path)

    with torch.no_grad():
        prob_layers = model.generate_multimodal_with_attention_blocking(
            prompt=sample["question"],
            answer_tokens=[answer_tokens],
            wsi_features=wsi_features,
            max_gen_len=512,
            block_types=[DEBUG_BLOCK],
            k=args.k,
        )

    word, probs = prob_layers[DEBUG_BLOCK][132]
    probs_list = probs[0].tolist()
    print(f"\nFinal check, token_idx=132, word={word!r}:")
    print(f"  probability at candidate layer {DEBUG_LAYER}: {probs_list[DEBUG_LAYER]}")
