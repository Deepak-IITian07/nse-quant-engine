
from collections import deque
from bisect import bisect_left


def rolling_mean(values, window):
    """Calculate rolling mean using a running sum. O(n)."""
    if window <= 0:
        raise ValueError("Window must be positive.")

    result = []
    current_sum = 0.0
    queue = deque()

    for value in values:
        queue.append(value)
        current_sum += value

        if len(queue) > window:
            current_sum -= queue.popleft()

        if len(queue) == window:
            result.append(current_sum / window)
        else:
            result.append(None)

    return result


def rolling_max(values, window):
    """Calculate rolling maximum using a monotonic deque. O(n)."""
    if window <= 0:
        raise ValueError("Window must be positive.")

    result = []
    candidates = deque()

    for i, value in enumerate(values):

        # Remove indices outside the current window.
        while candidates and candidates[0] <= i - window:
            candidates.popleft()

        # Remove smaller values from the back.
        while candidates and values[candidates[-1]] <= value:
            candidates.pop()

        candidates.append(i)

        if i >= window - 1:
            result.append(values[candidates[0]])
        else:
            result.append(None)

    return result


def find_date_index(sorted_dates, target):
    """Find the exact date index using binary search. O(log n)."""
    index = bisect_left(sorted_dates, target)

    if index < len(sorted_dates) and sorted_dates[index] == target:
        return index

    return -1
