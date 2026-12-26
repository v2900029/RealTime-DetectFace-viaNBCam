import os
import struct
from collections import deque
from statistics import median_low


class VideoClock:
    """將影片的時間戳記轉換為從第一幀起算的秒數

    大多數影片的時間戳記可直接使用，但有些例外：
    - 部分 AVI 的起點不是 0，結尾的時間戳記則為 0
    - 沒有時間戳記的格式，每一幀都是 0
    - 合併而成的影片，時間戳記會在中途重新起算
    - 損壞的影片，少數幀的時間戳記會往後跳再恢復正常
    """
    # 前後兩幀相差超過此秒數 (且遠大於平常的幀間隔) 才視為跳動，較小的視為正常的變化
    JUMP_SECONDS = 0.5

    def __init__(self, fps):
        # 最近幾次的幀間隔；取中位數作為平常的間隔，避免受異常的跳動影響
        self.steps = deque([1 / fps if fps > 0 else 0], maxlen=5)
        self.offset = None
        self.time = 0.0
        self.frames = 0
        self.timestamp = 0.0
        # 每次往後跳動：(跳動前的時間戳記, 跳動後的時間戳記, 跳動前的秒數, 跳動後第一幀的編號)
        self.jumps = []
        self.finished_gaps = []
        # 最近一幀的時間異常說明；正常時為 None
        self.problem = None

    def tick(self, timestamp):
        """每讀取一幀呼叫一次，回傳該幀的秒數"""
        self.problem = None
        if self.offset is None:
            self.offset = -timestamp
        elif timestamp == 0:
            # 沒有時間戳記
            self.time += median_low(self.steps)
        else:
            self.time = self._next_time(timestamp)
        self.timestamp = timestamp
        self.frames += 1
        return self.time

    def _next_time(self, timestamp):
        time = timestamp + self.offset
        step = median_low(self.steps)
        change = time - self.time
        if change > 0:
            if change > max(self.JUMP_SECONDS, 5 * step):
                self.jumps.append((self.timestamp, timestamp, self.time, self.frames))
            self.steps.append(change)
            return time

        # 往後跳動之後又回到原本的時間：先前那幾幀的時間戳記有誤，從這一幀起恢復正常
        for index in reversed(range(len(self.jumps))):
            before, after, _, first_frame = self.jumps[index]
            expected = (self.frames - first_frame) * step
            elapsed = sorted([expected if self.timestamp == 0 else self.timestamp - after, expected])
            if elapsed[0] / 2 < timestamp - before <= elapsed[1] + 2 * step + self.JUMP_SECONDS:
                del self.jumps[index:]
                self.problem = 'time_sec of frames {} to {} is wrong because their timestamps are damaged; it is correct again from frame {}'.format(
                    first_frame, self.frames - 1, self.frames)
                return time

        if -change > max(self.JUMP_SECONDS, 3 * step):
            # 重新起算：接在前一幀之後；若前一幀的時間戳記剛好是 0，它就是新的起點
            time = self.time + step
            self.offset = self.time if self.timestamp == 0 else time - timestamp
            self.finished_gaps += self._gaps()
            self.jumps.clear()
            self.problem = 'Timestamps jump back at frame {}; time_sec from here on is estimated from the previous frame'.format(self.frames)
            return timestamp + self.offset
        return self.time + step

    def _gaps(self):
        return [(after - before, time) for before, after, time, _ in self.jumps]

    def largest_gap(self):
        """回傳相鄰兩幀之間最長的空白 (秒數, 開始時間)；沒有明顯空白時秒數為 0"""
        return max(self.finished_gaps + self._gaps(), default=(0, 0))


def _boxes(f, start, end):
    """列出 MP4/MOV 檔在指定範圍內的區塊 (名稱, 內容起點, 終點)"""
    while start + 8 <= end:
        f.seek(start)
        size, name = struct.unpack('>I4s', f.read(8))
        header = 8
        if size == 1:
            size = struct.unpack('>Q', f.read(8))[0]
            header = 16
        elif size == 0:
            size = end - start
        if size < header:
            return
        yield name, start + header, start + size
        start += size


def _find_box(f, box, *names):
    for name in names:
        box = next(((a, b) for n, a, b in _boxes(f, *box) if n == name), None) if box else None
    return box


def _read_duration(f, box, names, positions):
    """讀取區塊中的整數；positions 為版本 0 與版本 1 的 (位置, 格式)"""
    box = _find_box(f, box, *names)
    if box is None:
        return 0
    f.seek(box[0])
    data = f.read(48)
    position, form = positions[1 if data[0] else 0]
    return struct.unpack_from(form, data, position)[0]


def read_mp4_duration(path):
    """讀取 MP4/MOV 檔頭標示的畫面長度 (秒)；不是這類檔案或沒有標示時回傳 None

    OpenCV 提供的幀數包含剪輯後隱藏的幀，不能用來判斷影片是否讀完
    """
    try:
        with open(path, 'rb') as f:
            moov = _find_box(f, (0, os.path.getsize(path)), b'moov')
            if moov is None:
                return None
            timescale = _read_duration(f, moov, [b'mvhd'], [(12, '>I'), (20, '>I')])
            for name, start, end in _boxes(f, *moov):
                handler = _find_box(f, (start, end), b'mdia', b'hdlr') if name == b'trak' else None
                if handler is None:
                    continue
                f.seek(handler[0] + 8)
                if f.read(4) != b'vide':
                    continue
                duration = _read_duration(f, (start, end), [b'tkhd'], [(20, '>I'), (28, '>Q')])
                edits = _find_box(f, (start, end), b'edts', b'elst')
                if edits is not None:
                    f.seek(edits[0])
                    version, count = struct.unpack('>B3xI', f.read(8))
                    form = '>QqI' if version else '>IiI'
                    data = f.read(min(count * struct.calcsize(form), edits[1] - edits[0] - 8))
                    # media_time 為 -1 表示畫面開始前的空白
                    duration = sum(length for length, media_time, _ in struct.iter_unpack(form, data) if media_time != -1)
                return duration / timescale if duration and timescale else None
    except (OSError, struct.error, IndexError):
        pass
    return None


def find_missing_part(last_time, duration, fps):
    """比較最後一幀的時間與影片標示的長度，回傳問題說明；沒有問題時回傳 None"""
    # 標示的長度包含最後一幀的顯示時間，而且可能只是估計值，因此容許誤差
    if duration - last_time <= max(min(3, duration / 4), 1.5 / fps if fps > 0 else 0):
        return None
    return ('Only {:.1f}s of about {:.1f}s could be read; the video may be damaged or incomplete, '
            'or its sound may be longer than its picture').format(last_time, duration)
