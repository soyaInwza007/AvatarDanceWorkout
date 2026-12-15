
import time

class WorkoutTimer:

    def __init__(self, duration=180):
        self.duration = duration
        self.start_time = None

    def start(self):
        self.start_time = time.time()

    def get_remaining(self):

        if self.start_time is None:
            return self.duration

        elapsed = time.time() - self.start_time

        return max(0, int(self.duration - elapsed))

    def is_finished(self):
        return self.get_remaining() <= 0
