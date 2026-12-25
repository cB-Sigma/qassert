# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Indexes from the right but counts the register-separating spaces as characters.
def prob_bit_one(counts: dict[str, int], bit: int) -> float:
    total = sum(counts.values())
    ones = sum(v for k, v in counts.items() if k[-1 - bit] == "1")
    return ones / total
