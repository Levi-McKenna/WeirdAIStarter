"""
Reward diagnostics utilities for Weird AI.

Chapter 7 focuses on improving GRPO by tracking training metrics, detecting
instability, preventing reward exploitation, and adding format rewards.

This module does not train a model. It gives students tools to inspect whether
the reward signal from Weird AI is healthy enough to use in future training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean, pstdev
from typing import Iterable, Optional
import string
import pprint


@dataclass
class DiagnosticWarning:
    """A warning produced by reward diagnostics."""

    code: str
    message: str
    severity: str = "warning"
    details: dict = field(default_factory=dict)


@dataclass
class DiagnosticReport:
    """Summary of reward and output diagnostics."""

    reward_count: int
    reward_average: float
    reward_min: float
    reward_max: float
    reward_std: float
    advantage_average: float
    advantage_std: float
    warnings: list[DiagnosticWarning] = field(default_factory=list)


def moving_average(values: Iterable[float], window_size: int = 3) -> list[float]:
    """
    Compute a simple moving average.

    Example:
        [1, 2, 3, 4] with window_size=2 -> [1.0, 1.5, 2.5, 3.5]
    """

    # TODO:
    # 1. Convert values to a list.
    # 2. Validate that window_size is at least 1.
    # 3. For each position, average up to window_size recent values.
    # 4. Return the list of averages.
    values = list(values)
    if window_size < 1:
        raise ValueError(f"ValueError: {type(window_size).__name__} is less than the minimum value of 1.")
    averages = []
    for i in range(1, len(values) + 1):
        start = max(0, i - window_size)
        averages.append(float(mean(values[start:i])))
    return averages


def summarize_values(values: Iterable[float]) -> dict:
    """
    Compute count, average, min, max, and population standard deviation.

    Empty input should return count=0 and zeros for the numeric fields.
    """

    # TODO:
    # 1. Convert values to a list.
    # 2. Handle empty input.
    # 3. Compute count, average, min, max, and std.
    # 4. Return these values in a dictionary.
    values = list(values)
    if len(values) < 1:
        return {
            "count": 0,
            "average": 0,
            "min": 0,
            "max": 0,
            "std": 0
        }

    return {
        "count": len(values),
        "average": mean(values),
        "min": min(values),
        "max": max(values),
        "std": pstdev(values)
    }


def advantage_statistics(advantages: Iterable[float]) -> dict:
    """Summarize advantage average and standard deviation."""

    # TODO:
    # 1. Reuse summarize_values.
    # 2. Return at least average and std.

    return summarize_values(advantages)


def detect_reward_collapse(
    rewards: Iterable[float],
    *,
    min_std: float = 0.01,
) -> Optional[DiagnosticWarning]:
    """
    Detect whether rewards have collapsed to nearly identical values.

    Reward collapse matters because GRPO-style learning depends on differences
    within a group. If all rewards are identical, the advantage signal disappears.
    """

    # TODO:
    # 1. Return None if there are fewer than 2 rewards.
    # 2. Compute reward standard deviation.
    # 3. Return a DiagnosticWarning when std is below min_std.
    # 4. Otherwise return None.

    rewards = list(rewards)
    if len(rewards) < 2:
        return None

    std_dev = pstdev(rewards)
    if std_dev > min_std:
        return None

    return DiagnosticWarning(
        code="Possible reward collapse.",
        message=f"Current reward deviation is {std_dev} which is below the minimum of {min_std}",
        details={
            "std_dev": std_dev,
            "min_std_dev": min_std
        }
    )


def get_nonempty_lines(text: str) -> list[str]:
    """Return stripped non-empty lines."""

    # TODO:
    # 1. Split text into lines.
    # 2. Strip whitespace.
    # 3. Keep only non-empty lines.

    return [line.strip() for line in text.splitlines() if line.strip()]


def repeated_line_ratio(text: str) -> float:
    """
    Compute the fraction of non-empty lines that are repeated beyond first use.
    """

    # TODO:
    # 1. Get non-empty lines.
    # 2. Normalize lines for comparison.
    # 3. Count repeats beyond their first occurrence.
    # 4. Return repeated_count / total_lines.
    if not text:
        return 0.0

    lines = get_nonempty_lines(text)
    lines = [line.lower().strip() for line in lines]

    return (len(lines) - len(set(lines))) / len(lines)


def repeated_word_ratio(text: str) -> float:
    """
    Compute the fraction of words that are repeated beyond first use.

    This is a simple heuristic. Lowercase words and strip basic punctuation.
    """

    # TODO:
    # 1. Split text into words.
    # 2. Normalize words by lowercasing and stripping punctuation.
    # 3. Ignore empty tokens.
    # 4. Count repeats beyond their first occurrence.
    # 5. Return repeated_count / total_words.

    if not text:
        return 0.0

    words = text.split()
    words = [word.lower().strip(string.punctuation) for word in words]

    return (len(words) - len(set(words))) / len(words)


def detect_short_high_reward(
    text: str,
    reward: float,
    *,
    min_lines: int = 4,
    high_reward: float = 0.85,
) -> Optional[DiagnosticWarning]:
    """Detect suspiciously short outputs with high reward."""

    # TODO:
    # 1. Count non-empty lines.
    # 2. If reward is high but line count is below min_lines, return a warning.
    # 3. Otherwise return None.
    if reward < high_reward:
        return None

    line_count = len(get_nonempty_lines(text))
    if line_count >= min_lines:
        return None

    return DiagnosticWarning(
        code="short line, high reward",
        message=f"Occurence of short line count, {line_count} < {min_lines}, with high reward, {reward} >= {high_reward}.",
        details={
            "line_count": line_count,
            "min_lines": min_lines,
            "reward": reward,
            "high_reward": high_reward
        }
    )


def detect_repetition_hacking(
    text: str,
    *,
    max_repeated_line_ratio: float = 0.25,
    max_repeated_word_ratio: float = 0.40,
) -> list[DiagnosticWarning]:
    """Detect possible repetition-based reward hacking."""

    # TODO:
    # 1. Compute repeated line ratio.
    # 2. Compute repeated word ratio.
    # 3. Add warnings when ratios exceed thresholds.
    # 4. Return the warnings.

    diag_warns = []

    rep_line_ratio = repeated_line_ratio(text)
    if rep_line_ratio > max_repeated_line_ratio:
        diag_warns.append(DiagnosticWarning(
            code="repeated_lines",
            message=f"High ratio of repeated lines, {rep_line_ratio} > {max_repeated_line_ratio}.",
            details={
                "rep_line_ratio": rep_line_ratio,
                "max_repeated_line_ratio": max_repeated_line_ratio
            }
        ))

    rep_word_ratio = repeated_word_ratio(text)
    if rep_word_ratio > max_repeated_word_ratio:
        diag_warns.append(DiagnosticWarning(
            code="repeated_words",
            message=f"High ratio of repeated words, {rep_word_ratio} > {max_repeated_word_ratio}.",
            details={
                "rep_word_ratio": rep_word_ratio,
                "max_repeated_word_ratio": max_repeated_word_ratio
            }
        ))

    return diag_warns



def format_reward(
    text: str,
    *,
    target_line_count: int = 8,
    line_tolerance: int = 2,
    min_line_length: int = 5,
    max_line_length: int = 100,
    explanation_markers: Optional[list[str]] = None,
) -> float:
    """
    Compute a simple format reward for lyric output.

    Suggested scoring:
    - 0.25 for non-empty output
    - 0.25 for line count within tolerance
    - 0.25 for most lines within length bounds
    - 0.25 for no explanation markers
    """

    # TODO:
    # 1. Get non-empty lines.
    # 2. Award partial credit using the suggested scoring above.
    # 3. Use default explanation markers such as "here are", "explanation:", and "revised lyrics:".
    # 4. Return a value clamped to [0.0, 1.0].
    reward = 0

    lines = get_nonempty_lines(text)
    if len(lines) > 1:
        reward += 0.25
    if len(lines) == target_line_count:
        reward += 0.25
    else:
        reward -= 0.25

    if not explanation_markers:
        explanation_markers = ["here are", "explanation:", "revise lyrics:"]
    if not any(marker.lower().strip() in line.lower().strip() for line in lines for marker in explanation_markers):
        reward += 0.25

    lines_in_bouds = 0
    for line in lines:
        if len(line) >= min_line_length and len(line) <= max_line_length:
            lines_in_bouds += 1
    min_line_bounded_ratio = 0.75
    if lines_in_bouds / len(lines) >= min_line_bounded_ratio:
        reward += 0.25

    return max(0.0, min(1.0, reward))





def combine_rewards(
    creative_reward: float,
    format_reward_value: float,
    *,
    creative_weight: float = 0.75,
    format_weight: float = 0.25,
) -> float:
    """Combine creative reward and format reward as a weighted average."""

    # TODO:
    # 1. Reject negative weights.
    # 2. Return 0.0 if both weights are zero.
    # 3. Compute weighted average.
    # 4. Clamp the result to [0.0, 1.0].

    if creative_weight < 0.0:
        raise ValueError(f"ValueError: {type(creative_weight).__name__} is less than zero.")
    if format_weight < 0.0:
        raise ValueError(f"ValueError: {type(format_weight).__name__} is less than zero.")

    if creative_weight == 0.0 and format_weight == 0.0:
        return 0.0

    weighted_avg = (creative_weight * creative_reward + format_weight * format_reward_value)
    return max(0.0, min(1.0, weighted_avg))


def diagnose_rollout(
    text: str,
    reward: float,
    *,
    min_lines: int = 4,
    high_reward: float = 0.85,
) -> list[DiagnosticWarning]:
    """Run output-level diagnostics for one generated rollout."""

    # TODO:
    # 1. Check for short high-reward output.
    # 2. Check for repetition hacking.
    # 3. Return all warnings.

    diag_warns = []
    diag_warns.append(detect_short_high_reward(text, reward, min_lines=min_lines, high_reward=high_reward))
    diag_warns.append(detect_repetition_hacking(text))
    return diag_warns


def build_diagnostic_report(
    rewards: Iterable[float],
    advantages: Iterable[float],
    texts: Optional[list[str]] = None,
) -> DiagnosticReport:
    """Build a diagnostic report for rewards, advantages, and optional rollout texts."""

    # TODO:
    # 1. Summarize rewards.
    # 2. Summarize advantages.
    # 3. Add reward collapse warning if needed.
    # 4. If texts are provided, run rollout diagnostics for each text/reward pair.
    # 5. Return DiagnosticReport.

    rewards = list(rewards)
    advantages = list(advantages)

    diag_warns = []
    if texts:
        for text, reward, advantage in zip(texts, rewards, advantages):
            diag_warns.extend(diagnose_rollout(text, reward))
    reward_collapse = detect_reward_collapse(rewards)
    if (reward_collapse):
        diag_warns.append(reward_collapse)

    return DiagnosticReport(
        reward_count=len(rewards),
        reward_average=mean(rewards),
        reward_min=min(rewards),
        reward_max=max(rewards),
        reward_std=pstdev(rewards),
        advantage_average=mean(advantages),
        advantage_std=pstdev(advantages),
        warnings=diag_warns
    )


def summarize_diagnostic_report(report: DiagnosticReport) -> str:
    """Convert a DiagnosticReport into readable text."""

    # TODO:
    # 1. Include reward count, average, min, max, and std.
    # 2. Include advantage average and std.
    # 3. Include all warnings.
    # 4. If there are no warnings, say so.

    return (
        f"""{'='*10} Diagnostic Report {'='*10}
         Reward Count: {report.reward_count}
         Reward Average: {report.reward_average}
         Reward Min: {report.reward_min}
         Reward Max: {report.reward_max}
         Reward StD: {report.reward_std}

         Advantage Average: {report.advantage_average}
         Advantage StD: {report.advantage_std}

        {'-'*10} {"Warnings" if len(report.warnings) > 1 else "No warnings"} {'-'*10}
        {[
            f"""Code: {warning.code}
            Message: {warning.message}
            Severity: {warning.severity}
            {pprint.pformat(warning.details)}

            """
            for warning in report.warnings
        ]}
    """)
