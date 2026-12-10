"""Optional LLM-as-judge (open-weights judge, e.g. Qwen2.5-7B-Instruct).

Complements keyword scoring: the judge grades a response 1-5 against the
reference answer. Use it in notebook 03; it is not part of the ship gate.
"""
import re

JUDGE_TEMPLATE = (
    "You are grading an aerospace assistant.\nQuestion: {q}\nReference answer: {ref}\n"
    "Candidate answer: {cand}\n"
    "Score from 1 (wrong or fabricated) to 5 (fully correct and concise). Reply with only the number."
)


def parse_score(text):
    m = re.search(r"[1-5]", text or "")
    return int(m.group()) if m else None


def judge_one(model, tok, question, reference, candidate):
    from .evaluate import generate  # reuse greedy generation
    prompt = JUDGE_TEMPLATE.format(q=question, ref=reference, cand=candidate)
    return parse_score(generate(model, tok, prompt, max_new_tokens=4))


def judge_win_rate(questions, references, responses_a, responses_b,
                   judge_model, judge_tok, swap=True):
    """Pairwise win rate of A over B with order-swap.
    A wins only when score_a > score_b in both orderings; loss when
    score_a < score_b in both; tie otherwise (including None).
    Returns a_wins, b_wins, ties, a_win_rate, n. n == 0 -> zeros."""
    n = len(questions)
    if n == 0:
        return {"a_wins": 0, "b_wins": 0, "ties": 0, "a_win_rate": 0.0, "n": 0}
    a_wins = b_wins = ties = 0
    for q, ref, a, b in zip(questions, references, responses_a, responses_b):
        s_ab = judge_one(judge_model, judge_tok, q, ref, a)
        s_ba = judge_one(judge_model, judge_tok, q, ref, b)
        s_ab_swap = judge_one(judge_model, judge_tok, q, ref, b)
        s_ba_swap = judge_one(judge_model, judge_tok, q, ref, a)
        if s_ab is None or s_ba is None or s_ab_swap is None or s_ba_swap is None:
            ties += 1
        elif s_ab > s_ba and s_ba_swap > s_ab_swap:
            a_wins += 1
        elif s_ab < s_ba and s_ba_swap < s_ab_swap:
            b_wins += 1
        else:
            ties += 1
    return {"a_wins": a_wins, "b_wins": b_wins, "ties": ties,
            "a_win_rate": (a_wins + 0.5 * ties) / n, "n": n}
