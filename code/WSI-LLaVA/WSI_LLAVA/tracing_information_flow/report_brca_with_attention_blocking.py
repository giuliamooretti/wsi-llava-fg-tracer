"""
Run the FG-TRACER attention-blocking analysis on all TCGA-BRCA
samples using the provided answer tokens.

The results are saved to one JSON file per sample, containing
token-level probabilities for each masking intervention.
"""
import sys
sys.path.append('./')
import os
import json
import argparse
import time
import numpy as np
import torch
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

from generation_with_attention_blocking import Predictor, load_wsi_features


class BRCAReportsDataset(Dataset):
    """Reads brca_reports.json as provided, without filtering the reports by
    correctness.
    """

    def __init__(self, data_path, feature_dir):
        with open(data_path, "r", encoding="utf-8") as fp:
            self.samples = json.load(fp)
        self.feature_dir = feature_dir
        print(f"{len(self.samples)} BRCA report samples to analyze")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        feature_path = os.path.join(self.feature_dir, sample["image"])
        return sample["id"], sample["question"], sample["answer_tokens"], feature_path


def collate_fn(batch):
    ids, questions, answer_tokens, feature_paths = zip(*batch)
    return list(ids), list(questions), list(answer_tokens), list(feature_paths)


def parse_args():
    parser = argparse.ArgumentParser(description="FG-TRACER attention blocking on WSI-LLaVA, BRCA report generation")
    parser.add_argument("--checkpoint_dir", type=str, required=True)
    parser.add_argument("--model_base", type=str, default=None)
    parser.add_argument("--model_name", type=str, default="wsi-llava-v1.5-7b-e1")
    parser.add_argument("--image_dir", type=str, required=True, help="Root directory the .pt feature paths in brca_reports.json are relative to")
    parser.add_argument(
        "--data_path", type=str, required=True,
        help="Path to brca_reports.json"
    )
    parser.add_argument("--answer_path", type=str, default="./results/report_brca_attention_blocking")
    parser.add_argument(
        "--block_types", nargs='+', type=str,
        default=['question_to_last', 'image_to_last', 'image_to_question', 'last_to_last', 'full_attention'],
        choices=['last_to_last', 'image_to_last', 'question_to_last', 'image_to_question', 'full_attention'],
        help="Kept identical to FG-TRACER's naming (image = WSI here) so the plotting scripts need no changes",
    )
    parser.add_argument("--k", type=int, default=9, help="Sliding window size over layers (FG-TRACER's default: 9)")
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--limit", type=int, default=None, help="Stop after this many samples (for timing a single sample before committing to a full run)")
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.answer_path, exist_ok=True)
    for k, v in args._get_kwargs():
        pad = ' '.join(['' for _ in range(25 - len(k))])
        print(f"{k}:{pad} {v}", flush=True)
    torch.manual_seed(1)
    np.random.seed(1)

    print("Initializing WSI-LLaVA")
    model = Predictor(model_path=args.checkpoint_dir, model_base=args.model_base, model_name=args.model_name)
    print("Initialization finished")

    dataset = BRCAReportsDataset(args.data_path, args.image_dir)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_fn)

    print("Starting...")
    index = 0
    with torch.no_grad():
        for ids, questions, answer_tokens_batch, feature_paths in tqdm(dataloader):
            sample_id, question, answer_tokens, feature_path = (
                ids[0], questions[0], answer_tokens_batch[0], feature_paths[0]
            )

            if index < args.start_idx:
                index += 1
                continue
            if args.limit is not None and (index - args.start_idx) >= args.limit:
                print(f"Reached --limit={args.limit}, stopping here (timing run).")
                break

            wsi_features = load_wsi_features(feature_path)

            t0 = time.time()
            prob_layers = model.generate_multimodal_with_attention_blocking(
                prompt=question,
                # generate_multimodal_with_attention_blocking expects the answer
                # tokens wrapped in an extra list (matches FG-TRACER's own
                # internal (1, 1, seq_length) tensor convention).
                answer_tokens=[answer_tokens],
                wsi_features=wsi_features,
                max_gen_len=512,
                block_types=args.block_types,
                k=args.k,
            )
            # dict(block_type -> list of (word, probabilities)), probabilities = (n_layers,)/() per block_type
            elapsed = time.time() - t0
            n_tokens = len(answer_tokens)
            print(
                f"Sample {sample_id}: {n_tokens} tokens, {elapsed:.1f}s total, "
                f"{elapsed / max(n_tokens, 1):.2f}s/token", flush=True,
            )

            sample_dict = {}
            answer_path = os.path.join(args.answer_path, f"{sample_id}.json")
            for block_type in args.block_types:
                sample_dict[block_type] = []
                for word, probs in prob_layers[block_type]:
                    # probs has shape (batch_size, n_layers) for the masked block types,
                    # or (batch_size,) for full_attention; batch_size is always 1 here
                    # (same indexing as FG-TRACER's own coco_with_attention_blocking.py).
                    sample_dict[block_type].append((word, probs[0].tolist()))

            with open(answer_path, "w", encoding="utf-8") as f:
                json.dump(sample_dict, f, indent=2)

            index += 1

    print(f"Done. Results written to {args.answer_path}")