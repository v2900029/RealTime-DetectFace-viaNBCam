import struct

import pytest

from utils.video import VideoClock, find_missing_part, read_mp4_duration


def run_clock(timestamps, fps):
    clock = VideoClock(fps)
    times, problems = [], []
    for timestamp in timestamps:
        times.append(clock.tick(timestamp))
        problems.append(clock.problem)
    return clock, times, problems


@pytest.mark.parametrize('timestamps, fps, expected', [
    # 一般影片與可變幀率：直接採用時間戳記
    ([0, 0.04, 0.08], 25, [0, 0.04, 0.08]),
    ([0, 0.033, 0.5, 6], 30, [0, 0.033, 0.5, 6]),
    # AVI：起點不是 0、結尾為 0，且標示的幀率可能錯誤
    ([0.08, 0.12, 0.16, 0, 0], 50, [0, 0.04, 0.08, 0.12, 0.16]),
    # 個別幀的小誤差不影響後面的時間
    ([0, 0.04, 0.02, 0.12], 25, [0, 0.04, 0.08, 0.12]),
    # 沒有時間戳記
    ([0, 0, 0, 0], 10, [0, 0.1, 0.2, 0.3]),
    ([0, 0], 0, [0, 0]),
])
def test_clock(timestamps, fps, expected):
    _, times, problems = run_clock(timestamps, fps)
    assert times == pytest.approx(expected)
    assert not any(problems)


@pytest.mark.parametrize('timestamps, fps, expected, restarts', [
    ([0, 1, 2, 3, 0, 1, 2], 1, [0, 1, 2, 3, 4, 5, 6], []),
    ([0, 1, 2, 3, 4, 0, 1, 2], 1, [0, 1, 2, 3, 4, 5, 6, 7], [6]),
    # 只有 1 秒的片段，且接上不同幀率的片段
    ([0, 0.25, 0.5, 0.75, 0, 0.125, 0.25], 4, [0, 0.25, 0.5, 0.75, 1, 1.125, 1.25], [5]),
    # 第二段的起點不是 0
    ([0, 1, 2, 3, 4, 5, 0.5, 1.5], 1, [0, 1, 2, 3, 4, 5, 6, 7], [6]),
    # 第一段有很長的空白
    ([0, 8, 8.1, 8.2, 8.3, 0, 0.1], 10, [0, 8, 8.1, 8.2, 8.3, 8.4, 8.5], [6]),
    # OpenCV 讀取部分低幀率的 MKV 時會改變起點
    ([0, 5, 10, -15, -10, -5, 0, 5], 1, [0, 5, 10, 15, 20, 25, 30, 35], [3]),
])
def test_clock_continues_when_timestamps_restart(timestamps, fps, expected, restarts):
    _, times, problems = run_clock(timestamps, fps)
    assert times == pytest.approx(expected)
    assert [i for i, problem in enumerate(problems) if problem] == restarts


@pytest.mark.parametrize('bad', [
    {100: 8}, {100: 750}, {100: 8, 101: 8.04, 102: 8.08}, {100: 750, 101: 800}, {498: 206},
    {i: i * 0.04 + 16.384 for i in range(100, 125)},
])
def test_damaged_timestamps_do_not_affect_later_frames(bad):
    timestamps = [bad.get(i, i * 0.04) for i in range(500)]
    clock, times, problems = run_clock(timestamps, 25)
    assert [i for i, t in enumerate(times) if abs(t - i * 0.04) > 1e-6] == list(bad)
    first, last = min(bad), max(bad)
    assert 'frames {} to {} is wrong'.format(first, last) in problems[last + 1]
    assert clock.largest_gap() == (0, 0)


def test_largest_gap():
    assert run_clock([0, 0.1, 0.2], 10)[0].largest_gap() == (0, 0)
    assert run_clock([0, 0.1, 25.1, 25.2, 28.2], 10)[0].largest_gap() == pytest.approx((25, 0.1))
    # 重新起算之前的空白也要列入
    assert run_clock([0, 0.1, 25.1, 25.2, 0, 0.1, 0.2], 10)[0].largest_gap() == pytest.approx((25, 0.1))


@pytest.mark.parametrize('last_time, duration, fps', [
    (19.96, 20, 25),
    (19.96, 22, 25),     # 音訊比畫面長 2 秒
    (0.08, 0.12, 25),    # 只有 3 幀
    (0, 0.04, 25),
])
def test_complete_videos_are_accepted(last_time, duration, fps):
    assert find_missing_part(last_time, duration, fps) is None


@pytest.mark.parametrize('last_time, duration, fps, message', [
    (9.88, 20, 25, 'Only 9.9s of about 20.0s'),
    (2.0, 6, 10, 'Only 2.0s of about 6.0s'),
    (4.4, 6, 10, 'Only 4.4s of about 6.0s'),
    (3596, 3600, 25, 'Only 3596.0s of about 3600.0s'),
])
def test_incomplete_videos_are_reported(last_time, duration, fps, message):
    assert message in find_missing_part(last_time, duration, fps)


def box(name, *content):
    data = b''.join(content)
    return struct.pack('>I4s', len(data) + 8, name) + data


def track(kind, duration, edits=None):
    header = box(b'tkhd', struct.pack('>IIIIII', 0, 0, 0, 1, 0, duration), bytes(60))
    media = box(b'mdia', box(b'hdlr', bytes(8), kind, bytes(12)))
    if edits is None:
        return box(b'trak', header, media)
    items = b''.join(struct.pack('>IiI', *edit, 65536) for edit in edits)
    return box(b'trak', header, box(b'edts', box(b'elst', struct.pack('>II', 0, len(edits)), items)), media)


def movie(*tracks):
    return box(b'moov', box(b'mvhd', struct.pack('>IIIII', 0, 0, 0, 1000, 30000), bytes(80)), *tracks)


@pytest.mark.parametrize('content, expected', [
    # 音訊較長時只看畫面的長度
    (box(b'ftyp', b'isom') + movie(track(b'soun', 30000), track(b'vide', 20000)), 20),
    # 剪輯過的影片，以及畫面比聲音晚 10 秒開始的影片
    (movie(track(b'vide', 4180, [(4180, 9400)])), 4.18),
    (movie(track(b'vide', 30000, [(10000, -1), (20000, 0)])), 20),
    # 分段錄製的影片沒有標示長度
    (movie(track(b'vide', 0)), None),
    (movie(track(b'soun', 30000)), None),
    (b'', None),
    (b'RIFF1234AVI LIST', None),
    (movie(track(b'vide', 20000))[:60], None),
    (box(b'moov', box(b'mvhd')), None),
])
def test_mp4_duration(tmp_path, content, expected):
    path = tmp_path / '影片.mp4'
    path.write_bytes(content)
    assert read_mp4_duration(str(path)) == expected
