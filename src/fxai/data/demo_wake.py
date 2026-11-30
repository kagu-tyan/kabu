"""Wake scheduling independent of model decisions."""
from collections import deque

class WakeMonitor:
    def __init__(self):
        self.samples = deque()
        self.last_call = None
        self.ticket = None
        self.profit_tier = 0
        self.last_minute_signal = None
        self.last_minute_side = 0

    def observe(self, now, bid, ask, position=None, range_bounds=None):
        mid = (bid+ask)/2
        ticket = None if position is None else position.ticket
        events = []
        if ticket != self.ticket:
            self.ticket = ticket
            self.profit_tier = 0
            events.append({"event":"position_changed"})
        while self.samples and now-self.samples[0][0]>65:
            self.samples.popleft()
        if self.samples and now-self.samples[0][0]>=55:
            move = (mid-self.samples[0][1])/0.01
            if abs(move)+1e-8>=8:
                side = 1 if move>0 else -1
                if self.last_minute_signal is None or side!=self.last_minute_side or now-self.last_minute_signal>=60:
                    events.append({"event":"minute_price_change","move_pips":move})
                    self.last_minute_signal = now
                    self.last_minute_side = side
        if range_bounds and self.samples:
            previous = self.samples[-1][1]
            for level in range_bounds:
                if (previous<level<=mid) or (previous>level>=mid):
                    events.append({"event":"range_boundary_crossed","price":level})
        self.samples.append((now,mid))
        if position is not None:
            profit = (bid-position.price_open)/0.01 if position.type==0 else (position.price_open-ask)/0.01
            tier = max(0,int((profit+1e-8)//10))
            if tier>self.profit_tier:
                self.profit_tier = tier
                events.append({"event":"position_profit_milestone","profit_pips":profit})
        if self.last_call is None or now-self.last_call >= (900 if position is not None else 3600):
            events.append({"event":"scheduled_review"})
        return events

    def called(self, now):
        self.last_call = now
        # Preserve the rolling minute even while the model is thinking.
