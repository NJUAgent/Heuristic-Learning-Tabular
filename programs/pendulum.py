"""Pivoted inverted pendulum. Synthetic simulation only. Angles in radians."""
from math import cos, sin, radians, degrees, sqrt


def policy(angle, velocity):
    """Return torque in N m from the fitted symbolic expression."""
    torque = (-10.240753 * sin(angle)
              - 0.214152 * velocity * abs(velocity)
              - 1.557944 * velocity * cos(angle))
    return max(-5.5, min(5.5, torque))


def simulate():
    # Clockwise from upright. Kicks are changes in angular velocity.
    angle, speed = radians(28), 0.12
    kicks = {264: 2.8, 558: -3.4}
    values = []
    for k in range(961):
        speed += kicks.get(k, 0)
        u = policy(angle, speed)
        values.append((k / 120, degrees(angle), 0.0, u, degrees(speed)))
        accel = (3.4335 * sin(angle) - 0.06 * speed + u) / 0.245
        speed += accel / 120
        angle += speed / 120
    return values


def metrics(rows):
    # Time after each kick until the remaining segment stays within 2 degrees.
    recovery = []
    for start, stop in [(264, 558), (558, 961)]:
        outside = [k for k in range(start, stop) if abs(rows[k][1]) > 2]
        if outside and outside[-1] == stop - 1:
            raise ValueError("No recovery within this segment")
        recovery.append((outside[-1] + 1 - start) / 120 if outside else 0)
    return dict(rmse_deg=round(sqrt(sum(r[1]**2 for r in rows)/len(rows)), 3),
                recovery_s=round(max(recovery), 3),
                peak_torque_Nm=round(max(abs(r[3]) for r in rows), 3),
                kicks=2, duration_s=8)


if __name__ == "__main__":
    print(metrics(simulate()))
