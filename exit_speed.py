def release(steer, gas, route):
    if route is None or gas < 163:
        return gas
    near, far = route
    if abs(near) < 4 and abs(far) < 10 and abs(steer) < 9000:
        return gas
    if steer * near > 0 and abs(far) <= 2.1 * abs(near) + 1:
        return max(gas, 225)
    return gas
