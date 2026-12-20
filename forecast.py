"""Le Mans opening right bend. Observation only, at roughly 5 Hz."""
def forecast(samples, horizon=.6):
    if len(samples)<4:return
    window=samples[-4:]
    if any(a is None or b is None or abs(a-b)>35 for _,a,b in window):return
    if any(b[0]<=a[0] for a,b in zip(window,window[1:])):return
    if window[-1][0]-window[0][0]>.75:return
    ts=[t-window[-1][0] for t,a,b in window]
    xs=[a for t,a,b in window]
    mt=sum(ts)/4
    mx=sum(xs)/4
    v=sum((t-mt)*(x-mx) for t,x in zip(ts,xs))/sum((t-mt)**2 for t in ts)
    return round(mx+v*(horizon-mt),1),round(v,1)

def right_warning(samples):
    """Two successive predictions. Caller must gate this to the opening right."""
    if len(samples)<5:
        return False
    window=samples[-5:]
    if any(not .12 <= b[0]-a[0] <= .28 for a,b in zip(window,window[1:])):
        return False
    predictions = [forecast(window[:-1]), forecast(window)]
    return all(p is not None and p[0]>60 and p[1]>70 for p in predictions)

