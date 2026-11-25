"""Experimental causal swing structure; independent of trading decisions."""
import numpy as np
import pandas as pd

def swing_structure(candles: pd.DataFrame, radius: int) -> pd.DataFrame:
    """Confirm a pivot only after radius subsequent observed bars have closed."""
    if radius < 1:
        raise ValueError("radius must be positive")
    h = candles.high_mid.to_numpy(dtype=float)
    l = candles.low_mid.to_numpy(dtype=float)
    c = candles.close_mid.to_numpy(dtype=float)
    if not np.isfinite(np.column_stack([h,l,c])).all() or (h<l).any():
        raise ValueError("Invalid prices")
    highs, lows, rows = [], [], []
    for i in range(len(c)):
        j = i-radius
        event = "none"
        if j >= radius:
            wh, wl = h[j-radius:i+1], l[j-radius:i+1]
            ph = h[j] == wh.max() and (wh == h[j]).sum()==1
            pl = l[j] == wl.min() and (wl == l[j]).sum()==1
            if ph:
                highs.append((j,float(h[j])))
            if pl:
                lows.append((j,float(l[j])))
            event = "both" if ph and pl else "high" if ph else "low" if pl else "none"
        state = "unknown"
        if len(highs)>=2 and len(lows)>=2:
            dh = highs[-1][1]-highs[-2][1]
            dl = lows[-1][1]-lows[-2][1]
            state = "up" if dh>0 and dl>0 else "down" if dh<0 and dl<0 else "mixed"
        high = highs[-1][1] if highs else np.nan
        low = lows[-1][1] if lows else np.nan
        rows.append(dict(structure=state, pivot_event=event,
                         pivot_index=j if event!="none" else -1,
                         last_high=high,last_low=low,
                         break_high=bool(c[i]>high),break_low=bool(c[i]<low)))
    return pd.DataFrame(rows,index=candles.index)
