from concurrent.futures import ThreadPoolExecutor
from datetime import date

from paper_rag.limit import DailyLimit


def test_limit_starts_again_the_next_day():
    day = [date(2026, 1, 1)]
    limit = DailyLimit(2, lambda: day[0])
    assert [limit.take() for _ in range(4)] == [True, True, False, False]
    day[0] = date(2026, 1, 2)
    assert [limit.take() for _ in range(3)] == [True, True, False]


def test_many_visitors_cannot_go_over_the_limit():
    limit = DailyLimit(50)
    with ThreadPoolExecutor(16) as pool:
        assert sum(pool.map(lambda _: limit.take(), range(500))) == 50
