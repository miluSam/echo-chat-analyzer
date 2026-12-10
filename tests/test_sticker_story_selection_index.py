"""Differential regression against the unoptimized 0.3.8 selection rules."""
from __future__ import annotations
from dataclasses import replace
from datetime import date, timedelta
from random import Random
from types import SimpleNamespace
import pytest
from qq_chat_analyzer.analysis.sticker_stories import StickerStory, _select_independent_stories
from qq_chat_analyzer.analysis.sticker_features import PrivateStickerFeatures

def reference_select(
    candidates: tuple[StickerStory, ...], features: PrivateStickerFeatures, *,
    limit: int | None, previous: tuple[StickerStory, ...] = (),
) -> tuple[tuple[StickerStory, ...], int, int]:
    ranked = sorted((s for s in candidates if s.interest_level > 0),
                    key=lambda s: (-s.interest_level, -s.strength, -len(s.findings), s.story_id))

    def patterns(story):
        result = set()
        for name, i in story.findings:
            f = getattr(features, name)[i]
            if name == "signatures":
                if f.story_eligible:
                    result.add((name, f.habit.sender_id))
            elif name == "adoptions":
                result.add((name, f.later_sender_id, f.first_date, f.later_first_date))
            elif name == "trends":
                result.add((name, f.sender_id, f.direction, f.current.start_date, f.current.end_date))
            elif name == "reunions":
                result.add((name, f.sender_id, f.previous_date, f.return_date))
            elif name == "relays":
                result.update((name, event) for event in story.event_ids)
            else:
                result.add((name,))
        return result

    def repeated(a, b):
        if a[0] != b[0]:
            return False
        if a[0] == "trends":
            # Overlapping scans of the same directional episode remain one
            # narrative even when they concern different materials.
            return a[:-2] == b[:-2] and max(a[-2], b[-2]) < min(a[-1], b[-1])
        if a[0] in ("adoptions", "reunions"):
            # Both observations must be near: the same member's events months
            # apart, or a ten-day and a seven-month interval, are not repeats.
            return a[:-2] == b[:-2] and all(
                abs(date.fromisoformat(x).toordinal()-date.fromisoformat(y).toordinal()) <= 7
                for x, y in zip(a[-2:], b[-2:]))
        return a == b

    def novel_patterns(ps, seen):
        return {p for p in ps if not any(repeated(p, old) for old in seen)}

    # Prefer a different kind of discovery after the strongest story. A new
    # material alone does not make the same adoption/trend narrative novel.
    # Distinct relay events and the other member's habits can still fill space
    # when no new kind remains. Never manufacture a quota or raise the cap.
    selected = []
    seen = {p for story in previous for p in patterns(story)}
    rejected_repeats = 0
    remaining = [(s, patterns(s)) for s in ranked]
    lead_order = ("reunions", "relays", "shared_habits", "adoptions", "signatures", "styles", "trends")
    while remaining and (limit is None or len(selected) < limit):
        covered = {p[0] for p in seen}
        fresh = [(s, ps) for s, ps in remaining if novel_patterns(ps, seen)]
        rejected_repeats += len(remaining)-len(fresh)
        remaining = fresh
        if not remaining:
            break
        pos = next((i for i, (_, ps) in enumerate(remaining) if any(p[0] not in covered for p in ps)), 0)
        story, ps = remaining.pop(pos)
        novel = {p[0] for p in novel_patterns(ps, seen)}
        selected.append(replace(story, lead_finding=next(n for n in lead_order if n in (novel-covered or novel))))
        seen.update(ps)
    repeated_after_cap = sum(not novel_patterns(ps, seen) for _, ps in remaining)
    return (tuple(selected),
            rejected_repeats+repeated_after_cap, len(remaining)-repeated_after_cap)


def fixture(seed, size=55):
    rng = Random(seed)
    kinds = ('signatures', 'adoptions', 'trends', 'reunions', 'relays', 'shared_habits', 'styles')
    features = SimpleNamespace(**{kind: [] for kind in kinds})
    stories = []
    def day(n):
        return (date(2024, 1, 1) + timedelta(days=n)).isoformat()
    for i in range(size):
        findings = []
        for kind in rng.sample(kinds, rng.randint(1, 3)):
            items = getattr(features, kind)
            start = rng.randint(0, 60)
            items.append(SimpleNamespace(
                story_eligible=rng.choice((True, False)),
                habit=SimpleNamespace(sender_id=rng.choice(('A', 'B'))),
                later_sender_id=rng.choice(('A', 'B')), first_date=day(start),
                later_first_date=day(start+rng.randint(0, 80)),
                sender_id=rng.choice(('A', 'B')), direction=rng.choice(('up', 'down')),
                current=SimpleNamespace(start_date=day(start), end_date=day(start+rng.randint(1, 20))),
                previous_date=day(start), return_date=day(start+rng.randint(0, 80))))
            findings.append((kind, len(items)-1))
        stories.append(StickerStory(f'story:{i}', 'material', (), (), None, None,
            tuple(findings), (), tuple(f'event:{rng.randrange(15)}' for _ in range(rng.randint(0, 3))),
            rng.randint(0, 3), rng.random()))
    return tuple(stories), features

@pytest.mark.parametrize('seed', range(100))
def test_indexed_selection_preserves_full_order_leads_and_diagnostics(seed):
    stories, features = fixture(seed)
    previous = stories[:seed % 4]
    for limit in (0, 1, 3, None):
        assert _select_independent_stories(stories, features, limit=limit, previous=previous) == reference_select(stories, features, limit=limit, previous=previous)


def independent_relays(size):
    features = SimpleNamespace(relays=[None]*size)
    stories = tuple(StickerStory(f'story:{i:06}', 'interaction', (), (), None, None,
        (('relays', i),), (), (f'event:{i}',), 2, .5) for i in range(size))
    return stories, features


def test_large_independent_relay_history_keeps_every_story():
    stories, features = independent_relays(9000)
    selected, repeats, capped = _select_independent_stories(stories, features, limit=None)
    assert tuple(s.story_id for s in selected) == tuple(s.story_id for s in stories)
    assert all(s.lead_finding == 'relays' for s in selected)
    assert (repeats, capped) == (0, 0)


def test_touching_trend_intervals_are_independent_but_crossing_one_is_not():
    features = SimpleNamespace(trends=[SimpleNamespace(
        sender_id='A', direction='up', current=SimpleNamespace(start_date=start, end_date=end))
        for start, end in [('2024-01-01', '2024-01-08'),
                           ('2024-01-08', '2024-01-15'),
                           ('2024-01-07', '2024-01-09')]])
    stories = tuple(StickerStory(f'story:{i}', 'material', (), (), None, None,
        (('trends', i),), (), (), 2, 1-i/10) for i in range(3))
    result = _select_independent_stories(stories, features, limit=None)
    assert result == reference_select(stories, features, limit=None)
    assert tuple(s.story_id for s in result[0]) == ('story:0', 'story:1')
    assert result[1:] == (1, 0)


@pytest.mark.parametrize('kind', ['adoptions', 'reunions'])
def test_seven_day_tolerance_does_not_merge_distinct_later_events(kind):
    features = SimpleNamespace(**{kind: [SimpleNamespace(
        sender_id='A', later_sender_id='A', previous_date=first, first_date=first,
        return_date=last, later_first_date=last)
        for first, last in [('2024-01-01', '2024-06-01'),
                            ('2024-01-08', '2024-06-08'),
                            ('2024-01-09', '2024-06-09')]]})
    stories = tuple(StickerStory(f'story:{i}', 'material', (), (), None, None,
        ((kind, i),), (), (), 2, 1-i/10) for i in range(3))
    result = _select_independent_stories(stories, features, limit=None)
    assert result == reference_select(stories, features, limit=None)
    assert tuple(s.story_id for s in result[0]) == ('story:0', 'story:2')
    assert result[1:] == (1, 0)
