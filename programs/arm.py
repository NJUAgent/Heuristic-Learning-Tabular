"""One-link tracking. Synthetic simulation only. Angles in radians."""
from math import cos, sin, radians, degrees, sqrt


def policy(angle, velocity, target, rate, acceleration):
    """Return torque in N m from the fitted symbolic expression."""
    error = target - angle
    rate_error = rate - velocity
    torque = (1.202317 * rate_error
              + 0.119529 * acceleration
              + 2.454053 * cos(angle)
              + 4.504924 * sin(error)
              + 0.062314 * velocity * abs(velocity))
    return max(-6.0, min(6.0, torque))


def trajectory(t):
    position = 0.65*sin(1.2*t) + 0.25*sin(2.3*t)
    rate = 0.78*cos(1.2*t) + 0.575*cos(2.3*t)
    acceleration = -0.936*sin(1.2*t) - 1.3225*sin(2.3*t)
    return position, rate, acceleration


def simulate():
    # Positive counterclockwise from the horizontal.
    angle, speed = radians(-14), 0.0
    values = []
    for k in range(961):
        t = k / 120
        target, rate, accel = trajectory(t)
        u = policy(angle, speed, target, rate, accel)
        values.append((t, degrees(angle), degrees(target), u, degrees(speed)))
        drag = 0.08*speed + 0.012*speed*abs(speed)
        speed += (u - 2.4525*cos(angle) - drag) / 0.12 / 120
        angle += speed / 120
    return values


def metrics(rows):
    errors = [r[1] - r[2] for r in rows]
    return dict(rmse_deg=round(sqrt(sum(e*e for e in errors)/len(rows)), 3),
                mae_deg=round(sum(map(abs, errors))/len(rows), 3),
                peak_torque_Nm=round(max(abs(r[3]) for r in rows), 3),
                duration_s=8)


if __name__ == "__main__":
    print(metrics(simulate()))
