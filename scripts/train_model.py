from pathlib import Path
import random
import argparse
import json
from typing import Optional, Protocol

import torch
from torch.utils.data import DataLoader

from weird_ai.dataset import LyricsDataset
from weird_ai.evaluate import evaluate_parody
from weird_ai.generator import build_generation_prompt
from weird_ai.grpo import PolicyModelLike, mini_grpo_update, summarize_mini_grpo_result
from weird_ai.model import WeirdAIModel
from weird_ai.reasoning import build_parody_reasoning_prompt
from weird_ai.tokenizer import SimpleCharacterTokenizer
from weird_ai.trainer import save_checkpoint, load_checkpoint, train_model_simple
from weird_ai.config import SAMPLE_LYRICS_FILE, WEIRD_AI_CFG, PROJECT_ROOT


class TokenizerLike(Protocol):
    def encode(self, text: str) -> list[int]:
        ...

    def decode(self, tokens: list[int]) -> str:
        ...

    def serialize(self, out_dir=""):
        ...

def create_data_loader(tokenizer, text, batch_size, max_length, stride, shuffle=True,
                       drop_last=True, num_workers=0) -> DataLoader:
    dataset = LyricsDataset(tokenizer.encode(text), batch_size, stride)
    return DataLoader(
        dataset, batch_size=batch_size,
        shuffle=shuffle, drop_last=drop_last,
        num_workers=num_workers
    )


OPTIMIZER_SETTINGS = {
    "learning_rate": 0.0001,
    "weight_decay": .01
}

PRETRAIN_SETTINGS = {
    "batch_size": 12,
    "num_epoch": 1,
    "eval_freq": 6,
    "prompt": "Love is ",
}

GRPO_SETTINGS = {
    "temperature": 1.0,
    "top_p": .9,
    "topics": [
        "An emo parody about Fortnite.",
        "A pop song about Terraria.",
        "An angry song about Post-Quantum Encryption."
    ]
}


def json_dump_dict(dictionary: dict, rel_path: str, base_path: str):
    with open(f"{base_path}/{rel_path}", "w", encoding="utf-8") as f:
        json.dump(dictionary, f, indent=4)


def pretrain_model(model: WeirdAIModel, optimizer: torch.optim.Optimizer,
                   tokenizer: TokenizerLike, device: torch.device, text: str,
                   checkpoint_path: str, checkpoint: Optional[dict],
                   base_path: str, train_ratio: float = 0.90):

    # dataset & training loop
    batch_size = PRETRAIN_SETTINGS["batch_size"]
    epoch = PRETRAIN_SETTINGS["num_epoch"]
    eval_freq = PRETRAIN_SETTINGS["eval_freq"]
    prompt = PRETRAIN_SETTINGS["prompt"]

    # loaders:
    split_idx = int(train_ratio * len(text))

    context_length = WEIRD_AI_CFG["context_length"]

    train_loader = create_data_loader(
        tokenizer,
        text[:split_idx],
        batch_size=batch_size,
        max_length=context_length,
        stride=context_length,
        drop_last=True,
        shuffle=True,
        num_workers=0
    )

    val_loader = create_data_loader(
        tokenizer,
        text[split_idx:],
        batch_size=batch_size,
        max_length=context_length,
        stride=context_length,
        drop_last=False,
        shuffle=False,
        num_workers=0
    )
    try:
        train_losses, val_losses, tokens_seen = train_model_simple(model, train_loader, val_loader, optimizer, device,
                                                               epoch, eval_freq, prompt, tokenizer, context_length)
    except KeyboardInterrupt:
        pass

    if checkpoint is not None:
        epoch += checkpoint["epoch"]
        tokens_seen = checkpoint["track_tokens_seen"] + tokens_seen
        train_losses = checkpoint["train_losses"] + train_losses
        val_losses = checkpoint["val_losses"] + val_losses

    save_checkpoint(model, optimizer, epoch, train_losses,
                    val_losses, tokens_seen, checkpoint_path)


def generation_func(prompt: str, model: WeirdAIModel, tokenizer: TokenizerLike,
                    top_p: float, temperature: float, max_new_tokens: int) -> str:
    context_length = WEIRD_AI_CFG["context_length"]

    input_ids = torch.tensor([tokenizer.encode(prompt)])
    generated = input_ids
    prompt_length = input_ids.shape[1]

    for _ in range(int(max_new_tokens)):
        model_input = generated[:, -context_length:]
        logits = model(model_input)

        next_token = sample_next_token(
            logits[:, -1, :],
            temperature=temperature,
            top_p=top_p,
        )
        generated = torch.cat((generated, next_token), dim=1)

    completion_ids = generated[0, prompt_length:].squeeze(0)
    return tokenizer.decode(completion_ids.tolist())


def sample_next_token(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
) -> torch.Tensor:
    """Sample one token from final-position logits."""

    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        sorted_probabilities = torch.softmax(sorted_logits, dim=-1)
        cumulative_probabilities = torch.cumsum(sorted_probabilities, dim=-1)

        remove = cumulative_probabilities > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))

        filtered = torch.full_like(logits, float("-inf"))
        filtered.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
        logits = filtered

    probabilities = torch.softmax(logits, dim=-1)
    return torch.multinomial(probabilities, num_samples=1)


def mini_grpo(model: WeirdAIModel, optimizer: torch.optim.Optimizer,
              tokenizer: TokenizerLike, checkpoint_path: str, checkpoint: Optional[dict],
              num_steps: int = 1, eval_freq: int = 5, normalize_advantages: bool = True):
    temperature = GRPO_SETTINGS["temperature"]
    top_p = GRPO_SETTINGS["top_p"]
    rand = random.randint(0, len(GRPO_SETTINGS["topics"]) - 1)
    prompt = build_generation_prompt(GRPO_SETTINGS["topics"][rand])

    def logprob_func(prompt: str, answer_text: str):
        prompt_len = len(tokenizer.encode(prompt))

        token_ids = torch.tensor(tokenizer.encode(answer_text))
        logits = model(token_ids.unsqueeze(0)).squeeze(0).float()
        logprobs = torch.log_softmax(logits, dim=-1)
        selected = logprobs[:-1].gather(
            1, token_ids[1:].unsqueeze(-1)
        ).squeeze(-1)
        return torch.sum(selected[prompt_len - 1:])

    try:
        for step in range(0, num_steps):
            result = mini_grpo_update(prompt=prompt, model=model, tokenizer=tokenizer, optimizer=optimizer,
                                      generation_func=generation_func, evaluation_func=evaluate_parody,
                                      logprob_func=logprob_func, temperature=temperature, top_p=top_p,
                                      normalize_advantages=normalize_advantages)

            if (step + 1) % eval_freq == 0:
                print(summarize_mini_grpo_result(result))
    except KeyboardInterrupt:
        print("Ending training.")
        pass

    pretraining_data = {}
    if checkpoint:
        pretraining_data = {
            "epoch": checkpoint["epoch"],
            "train_losses": checkpoint["train_losses"],
            "val_losses": checkpoint["val_losses"],
            "track_tokens_seen": checkpoint["track_tokens_seen"]
        }

    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "Model": "WeirdAI",
        **pretraining_data
    }, checkpoint_path)


def main():
    print("Starting training...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    text = SAMPLE_LYRICS_FILE.read_text(encoding="utf-8")
    tokenizer = SimpleCharacterTokenizer(text)

    # add vocab size to config dict
    WEIRD_AI_CFG["vocab_size"] = len(tokenizer.stoi)
    model = WeirdAIModel(WEIRD_AI_CFG["vocab_size"], WEIRD_AI_CFG["context_length"],
                         WEIRD_AI_CFG["emb_dim"], WEIRD_AI_CFG["num_layers"],
                         WEIRD_AI_CFG["qkv_bias"])

    # optimizer
    learning_rate = OPTIMIZER_SETTINGS["learning_rate"]
    weight_decay = OPTIMIZER_SETTINGS["weight_decay"]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    parser = argparse.ArgumentParser(description="Pretrain or Reinforce Weird AI.")
    parser.add_argument("base_path", help="Base path of all related checkpoint files.")
    parser.add_argument(
        "-r", "--reinforce", type=int, help="Reinforce using mini-GRPO with a specified number of steps."
    )
    args = parser.parse_args()

    args.base_path = str(Path(args.base_path).absolute())
    print(f"Base path: {args.base_path}")

    checkpoint_path = f"{args.base_path}/model_state.pt"
    checkpoint = None
    try:
        checkpoint = load_checkpoint(model, optimizer, checkpoint_path, device)
    except FileNotFoundError:
        print("No Checkpoint file found")

    if args.reinforce:
        if not checkpoint:
            print("Model State was not found in base path. Add your pretrained model to the base dir.")
            exit(1)
        mini_grpo(model, optimizer, tokenizer, checkpoint_path, checkpoint, num_steps=args.reinforce)
    else:
        pretrain_model(model, optimizer, tokenizer,
                       device, text, checkpoint_path,
                       checkpoint, args.base_path, train_ratio=0.90)

    # save related model files
    json_dump_dict(WEIRD_AI_CFG, "model_config.json", args.base_path)
    tokenizer.serialize(out_dir=f"{args.base_path}/tokenizer.json")

    print("Training complete.")


if __name__ == "__main__":
    main()
