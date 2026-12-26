class VideoClock:
    """將影片的時間戳記轉換為從第一幀起算、只會增加的秒數

    大多數影片的時間戳記可直接使用，但有些例外：
    - 部分 AVI 的起點不是 0，結尾的時間戳記則為 0
    - 合併而成的影片，時間戳記會在中途重新起算
    - 沒有時間戳記的格式，每一幀都是 0
    """
    # 倒退少於此秒數視為個別幀的誤差，否則視為重新起算
    RESTART_SECONDS = 5

    def __init__(self, fps):
        # 最近兩次的幀間隔；補時間時取較小者，避免採用到異常的跳動
        self.steps = [1 / fps if fps > 0 else 0] * 2
        self.offset = None
        self.time = 0.0
        self.restarts = 0

    def tick(self, timestamp):
        """每讀取一幀呼叫一次，回傳該幀的秒數"""
        if self.offset is None:
            self.offset = -timestamp
            return self.time

        time = timestamp + self.offset
        if timestamp > 0 and time > self.time:
            self.steps = [self.steps[1], time - self.time]
        else:
            time_expected = self.time + min(self.steps)
            if timestamp > 0 and self.time - time >= self.RESTART_SECONDS:
                self.offset = time_expected - timestamp
                self.restarts += 1
            time = time_expected
        self.time = time
        return time


def find_missing_part(frames_read, last_time, frame_count, fps):
    """檢查影片是否讀完，回傳問題說明；沒有問題時回傳 None"""
    if frames_read == 0:
        return 'No frames could be read; the video may be damaged'
    if frame_count <= 0 or fps <= 0 or frames_read >= frame_count:
        return None
    # 影片標示的幀數可能只是估計值，也可能包含比畫面長的音訊，因此比較時間並容許誤差
    duration = frame_count / fps
    if duration - last_time <= min(3, duration / 4):
        return None
    return 'Only {:.1f}s of about {:.1f}s could be read; the video may be damaged or incomplete'.format(last_time, duration)
