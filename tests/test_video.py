import pytest

from utils.video import VideoClock, find_missing_part


@pytest.mark.parametrize('timestamps, fps, expected', [
    # 一般影片與可變幀率：直接採用時間戳記
    ([0, 0.04, 0.08], 25, [0, 0.04, 0.08]),
    ([0, 0.033, 0.5, 6], 30, [0, 0.033, 0.5, 6]),
    # AVI：起點不是 0、結尾為 0，且標示的幀率可能錯誤
    ([0.08, 0.12, 0.16, 0, 0], 50, [0, 0.04, 0.08, 0.12, 0.16]),
    # 合併的影片：中途重新起算
    ([0, 1, 2, 3, 0, 1, 2], 1, [0, 1, 2, 3, 4, 5, 6]),
    ([0, 3, 6, 9, 0.5, 1.5, 9], 1/3, [0, 3, 6, 9, 12, 13, 20.5]),
    # 損壞的影片：時間戳記來回跳動，不能把跳動當成幀間隔
    ([0, 0.04, 0.08, 1.08, 0.12, 1.12, 0.16, 1.16], 25, [0, 0.04, 0.08, 1.08, 1.12, 1.16, 1.20, 1.24]),
    # 個別幀的小誤差不影響後面的時間
    ([0, 0.04, 0.02, 0.12], 25, [0, 0.04, 0.08, 0.12]),
    # 沒有時間戳記
    ([0, 0, 0, 0], 10, [0, 0.1, 0.2, 0.3]),
    ([0, 0], 0, [0, 0]),
])
def test_clock(timestamps, fps, expected):
    clock = VideoClock(fps)
    assert [clock.tick(t) for t in timestamps] == pytest.approx(expected)


def test_clock_counts_restarts():
    clock = VideoClock(1)
    for timestamp in [0, 4, 8, 0, 4, 8, 12, 1]:
        clock.tick(timestamp)
    assert clock.restarts == 2


@pytest.mark.parametrize('frames_read, last_time, frame_count, fps', [
    (500, 19.96, 500, 25),
    (1000, 40, 500, 25),     # 合併的影片，標示的幀數只含第一段
    (500, 19.96, 551, 25),   # 音訊比畫面長 2 秒
    (100, 29.9, 320, 10),    # 標示的幀數只是估計值
    (417, 16.64, 425, 25),   # 剪輯過的影片
    (500, 19.96, -1, 25),    # 沒有標示幀數
    (5, 1, 100, 0),
])
def test_complete_videos_are_accepted(frames_read, last_time, frame_count, fps):
    assert find_missing_part(frames_read, last_time, frame_count, fps) is None


@pytest.mark.parametrize('frames_read, last_time, frame_count, fps, message', [
    (0, 0, 500, 25, 'No frames'),
    (0, 0, 0, 0, 'No frames'),
    (248, 9.88, 500, 25, 'Only 9.9s of about 20.0s'),
    (21, 2.0, 60, 10, 'Only 2.0s of about 6.0s'),
    (89700, 3588, 90000, 25, 'Only 3588.0s of about 3600.0s'),
])
def test_incomplete_videos_are_reported(frames_read, last_time, frame_count, fps, message):
    assert message in find_missing_part(frames_read, last_time, frame_count, fps)
