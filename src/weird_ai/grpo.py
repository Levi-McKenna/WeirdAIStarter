"""
Mini-GRPO utilities for Weird AI.

This advanced lesson adds the missing reinforcement learning step to the course.
It is educational, not production GRPO. It omits KL penalties, clipped ratios,
reference models, checkpointing, and distributed rollout collection.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from statistics import pstdev, mean
from typing import Any, Callable, Iterable, Iterator, Optional, Protocol
import pprint
import torch
from torch.nn import Parameter

GenerationFunction = Callable[..., str]
EvaluationFunction = Callable[[str], dict]

class PolicyModelLike(Protocol):
    def parameters(self, recurse: bool = True) -> Iterator[Parameter]: ...
    def forward(self, x) -> Iterator[Parameter]: ...

@dataclass
class Rollout:
    prompt: str
    text: str
    evaluation: dict
    reward: float
    advantage: float
    logprob: float
    index: int

@dataclass
class MiniGRPOResult:
    prompt: str
    rollouts: list[Rollout]
    loss: float
    reward_average: float
    advantage_average: float
    optimizer_step_completed: bool
    metadata: dict[str, Any] = field(default_factory=dict)

def extract_reward(evaluation: dict, score_key: str = "overall_score") -> float:
    """Extract a reward from an evaluation dictionary. Missing/invalid rewards become 0.0."""
    # TODO: read score_key, convert to float, return 0.0 on failure.
    if (score_key not in evaluation
            or not evaluation[score_key]):
        return 0.0
    try:
        return float(evaluation[score_key])
    except ValueError, TypeError:
        return 0.0

def compute_group_advantages(rewards: Iterable[float], *, normalize: bool=False, epsilon: float=1e-8) -> list[float]:
    """Compute group-relative advantages: reward - mean(rewards)."""
    # TODO: handle empty input, subtract group mean, optionally divide by population std + epsilon.
    g_advantages = [reward - mean(rewards) for reward in rewards]
    if normalize:
        g_advantages = [adv / (pstdev(rewards) + epsilon) for adv in g_advantages]
    return g_advantages

def generate_rollouts(prompt: str, generation_func: GenerationFunction, *, num_rollouts: int=4,
                      temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                      model: Optional[PolicyModelLike] = None, tokenizer: Optional[Any] = None, **kwargs: Any) -> list[str]:
    """Generate multiple rollouts from the same prompt."""
    # TODO: validate num_rollouts >= 1, call generation_func repeatedly, forward sampling args.
    if num_rollouts < 1:
        raise ValueError(f"ValueError: {type(num_rollouts).__name__} has too few rollouts: {num_rollouts} < 1.")

    rollouts = []
    for _ in range(num_rollouts):
        rollouts.append(
            generation_func(prompt, model=model, tokenizer=tokenizer, temperature=temperature,
                            top_p=top_p, max_new_tokens=max_new_tokens)
        )
    return rollouts

def evaluate_rollouts(texts: list[str], evaluation_func: EvaluationFunction, *, score_key: str="overall_score") -> tuple[list[dict], list[float]]:
    """Evaluate rollout texts and extract rewards."""
    # TODO: evaluate each text and extract rewards.
    evals = []
    for text in texts:
        evals.append(evaluation_func(text))
    scores = [eval[score_key] for eval in evals]
    return evals, scores


def sequence_logprob_from_token_logprobs(token_logprobs: torch.Tensor, *, reduction: str="mean") -> torch.Tensor:
    """Convert token log probabilities into a scalar sequence log probability."""
    # TODO: support reduction='sum' and reduction='mean'; reject others.
    reduction = reduction.lower().strip()
    if reduction != "mean" and reduction != "sum":
        raise ValueError(f"ValueError: {type(reduction).__name__} = {reduction} is not 'mean' or 'sum'")

    if reduction == "mean":
        return torch.mean(token_logprobs)
    elif reduction == "sum":
        return torch.sum(token_logprobs)


def selected_token_logprobs(logits: torch.Tensor, target_token_ids: torch.Tensor) -> torch.Tensor:
    """Compute log probabilities of selected target tokens."""
    # TODO: validate shapes, log_softmax logits, gather selected token logprobs.
    if target_token_ids.shape[-1] > logits.shape[0] or target_token_ids.shape[-1] < 1:
        raise ValueError(f"ValueError: {type(target_token_ids).__name__} shape is misconfigured, or no target tokens were selected.")

    probas = torch.log_softmax(logits, dim=-1)
    if (probas.shape[-1] - 1 < torch.max(target_token_ids, dim=-1).values.item()
            or probas.ndim <= 1):
        raise ValueError(f"ValueError: {type(logits).__name__} shape is misconfigured, or logit values are incorrect.")

    return probas[torch.arange(probas.shape[0]), target_token_ids]


def compute_policy_gradient_loss(logprobs: torch.Tensor, advantages: torch.Tensor) -> torch.Tensor:
    """Compute educational policy-gradient loss: -(advantages * logprobs).mean()."""
    # TODO: validate matching shapes, move advantages to logprobs dtype/device, compute loss.
    if (logprobs.shape[0] != advantages.shape[0]):
        raise ValueError(
            f"ValueError: tensor a, {logprobs.shape[0]=}, does not match first dimenion of tensor b, {advantages.shape[0]=}"
        )
    advantages.to(logprobs.device)
    return -(advantages * logprobs).mean()

def compute_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute average entropy from logits."""
    # TODO: probs=softmax, log_probs=log_softmax, entropy=-(probs*log_probs).sum(dim=-1).mean().
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)

    return -(probs * log_probs).sum(dim=-1).mean()

def build_rollout_records(prompt: str, texts: list[str], evaluations: list[dict], rewards: list[float], advantages: list[float], logprobs: list[float]) -> list[Rollout]:
    """Package rollout information into Rollout dataclasses."""
    # TODO: validate list lengths, build Rollout objects indexed from 1.
    return [
        Rollout(
            prompt=prompt,
            text=text,
            evaluation=eval,
            reward=reward,
            advantage=adv,
            logprob=logprob,
            index=i
        )
        for i, (text, eval, reward, adv, logprob) in enumerate(zip(texts, evaluations, rewards, advantages, logprobs, strict=True), start=1)
    ]

def mini_grpo_update(*, prompt: str, model: PolicyModelLike, optimizer: torch.optim.Optimizer,
                     generation_func: GenerationFunction, evaluation_func: EvaluationFunction,
                     logprob_func: Callable[[str, str], torch.Tensor], tokenizer: Optional[Any] = None,
                     num_rollouts: int=4, score_key: str="overall_score", normalize_advantages: bool=False,
                     temperature: float=1.0, top_p: Optional[float]=None, max_new_tokens: int=120,
                     gradient_clip_norm: Optional[float]=None, **kwargs: Any) -> MiniGRPOResult:
    """Run one educational mini-GRPO update."""
    # TODO: generate, evaluate, compute advantages, compute differentiable logprobs, compute loss,
    # zero_grad/backward/optional clip/optimizer.step, return MiniGRPOResult.
    optimizer.zero_grad()

    texts = generate_rollouts(prompt, generation_func=generation_func, temperature=temperature, top_p=top_p,
                              max_new_tokens=max_new_tokens, num_rollouts=num_rollouts, model=model,
                              tokenizer=tokenizer)
    evals, rewards = evaluate_rollouts(texts, evaluation_func, score_key=score_key)
    advantages = compute_group_advantages(rewards, normalize=normalize_advantages)
    log_probs = torch.stack([logprob_func(prompt, text) for text in texts])
    loss = compute_policy_gradient_loss(log_probs, torch.tensor(advantages))

    loss.backward()
    optimizer.step()
    return MiniGRPOResult(
        prompt=prompt,
        rollouts=build_rollout_records(prompt, texts, evals, rewards, advantages, log_probs),
        loss=loss.item(),
        reward_average=mean(rewards),
        advantage_average=mean(advantages),
        optimizer_step_completed=True
    )


def summarize_mini_grpo_result(result: MiniGRPOResult) -> str:
    """Create a readable summary of one mini-GRPO update."""
    # TODO: include prompt, loss, avg reward/advantage, rollout details, optimizer status.
    return f"""
        {'='*10} GRPO Result {'='*10}
        
        Prompt: {result.prompt}
        Loss: {result.loss}
        Average Reward: {result.reward_average},
        Average Advantage: {result.advantage_average},

        Rollout Details:
            {pprint.pformat([
                f"""
                Text: {rollout.text},
                Evaluation: {rollout.evaluation}
                Reward: {rollout.reward}
                Advantage: {rollout.advantage}
                Sequence Level Log Prob: {rollout.logprob}
                Index: {rollout.index}

                """
                for rollout in result.rollouts
            ])}

        Optimizer Step Complete: {result.optimizer_step_completed}
    """
