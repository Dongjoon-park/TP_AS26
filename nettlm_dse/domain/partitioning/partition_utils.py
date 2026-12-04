"""
Partition Utility Functions

Just divide and distribute remainder. No complex integer partition needed.
"""

from typing import List

from nettlm_dse.common.utils.console import console


def simple_partition(total: int, num_parts: int) -> List[int]:
    """
    Simple partition: divide evenly and distribute remainder.

    Args:
        total: Total size to partition (e.g., 8 heads)
        num_parts: Number of partitions (e.g., 6 cores)

    Returns:
        List of partition sizes (e.g., [2, 2, 1, 1, 1, 1])

    Example:
        >>> simple_partition(8, 6)
        [2, 2, 1, 1, 1, 1]  # 8 = 2+2+1+1+1+1

        >>> simple_partition(10, 3)
        [4, 3, 3]  # 10 = 4+3+3

        >>> simple_partition(512, 6)
        [86, 86, 85, 85, 85, 85]  # 512 = 86*2 + 85*4
    """
    if num_parts <= 0 or total <= 0:
        return []

    if num_parts > total:
        # Can't partition 8 into 10 parts
        return []

    quotient = total // num_parts  # 몫
    remainder = total % num_parts  # 나머지

    # 처음 remainder개는 (quotient + 1), 나머지는 quotient
    result = [quotient + 1] * remainder + [quotient] * (num_parts - remainder)

    return result


def test_simple_partition():
    """Test simple partition function"""
    console.header("Testing Simple Partition")

    test_cases = [
        (8, 6),
        (512, 6),
        (64, 6),
        (10, 3),
        (100, 7),
        (8, 8),  # 균등 분배
        (8, 1),  # 분할 안 함
    ]

    for total, num_parts in test_cases:
        result = simple_partition(total, num_parts)
        console.newline()
        console.section(f"{total} ÷ {num_parts}")
        console.result("Result", str(result), indent=2)
        console.result("Sum", f"{sum(result)} (should be {total})", indent=2)
        console.result("Count", f"{len(result)} (should be {num_parts})", indent=2)
        assert sum(result) == total
        assert len(result) == num_parts

    console.newline()
    console.success("All tests passed!")


if __name__ == "__main__":
    test_simple_partition()
