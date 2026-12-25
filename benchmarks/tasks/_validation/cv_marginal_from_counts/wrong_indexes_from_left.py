# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Uses key[bit], i.e. counts bits from the left.
def prob_bit_one(counts: dict[str, int], bit: int) -> float:
    total = sum(counts.values())
    ones = sum(v for k, v in counts.items() if k.replace(" ", "")[bit] == "1")
    return ones / total
