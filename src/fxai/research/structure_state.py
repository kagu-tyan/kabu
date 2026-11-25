"""Experimental structure integrity overlay; no trading decisions."""
import pandas as pd

def structure_integrity(swings: pd.DataFrame) -> pd.DataFrame:
    """Keep a broken structure invalidated until a fresh directional structure forms.

    A directional change or a newly confirmed pivot pair can establish a new
    structure. Reclaiming a broken level alone does not erase the break.
    """
    rows=[]
    active=None
    broken=False
    anchor=None
    for row in swings.itertuples():
        direction=row.structure
        key=(direction,row.last_high,row.last_low) if direction in ("up","down") else None
        if key is None:
            active=None
            broken=False
            anchor=None
            status=direction
        else:
            if key!=active:
                # A change of the opposing boundary, not merely a new
                # trend-side extreme, can establish a fresh structure.
                boundary=row.last_low if direction=="up" else row.last_high
                if active is None or direction!=active[0] or boundary!=anchor:
                    broken=False
                    anchor=boundary
                active=key
            violation=row.break_low if direction=="up" else row.break_high
            new_break=bool(violation and not broken)
            broken=broken or bool(violation)
            status=direction+"_broken" if broken else direction+"_intact"
        rows.append({"confirmed_direction":direction,"integrity":status,
                     "boundary":anchor,"new_break":new_break if key is not None else False})
    out = pd.DataFrame(rows,index=swings.index, columns=['confirmed_direction','integrity','boundary','new_break'])
    return out.astype({'confirmed_direction':'object','integrity':'object','boundary':'float64','new_break':'bool'})
