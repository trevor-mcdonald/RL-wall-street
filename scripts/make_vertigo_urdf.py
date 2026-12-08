"""Generate a parametric URDF for the Vertigo-style wall-climbing robot.

Layout (matches the real robot as described on 2026-11-22, front steering added 2026-12-07):
  * flat chassis with four FREE-ROLLING wheels (no drive motors); the two FRONT wheels steer together:

        base_link --(steer_fl / steer_fr, about body Z, +/-35 deg)--> steer link --(wheel_*, about Y)--> wheel
  * two identical propeller units on top (front and rear), each on ONE tilt joint (servo, 300 deg range) whose
    axis runs side-to-side (body Y):

        base_link --(front_tilt, about body Y, +/-150 deg)--> front_prop
        base_link --(rear_tilt,  about body Y, +/-150 deg)--> rear_prop

  * the propellers are flipped so they blow air AWAY from the robot: at zero tilt the airflow goes up (+Z of the
    prop link) and the thrust force pushes the robot DOWN into the surface it is on.

Thrust is NOT in the URDF; the RL environment applies it to ``front_prop`` / ``rear_prop`` along their local -Z.

Edit the PARAMETERS block to match the real robot, then regenerate (see WALKTHROUGH.md section 3):

    uv run python scripts/make_vertigo_urdf.py
    uv run --extra importers python ../IsaacLab/scripts/tools/convert_urdf.py \
        src/vertigo_rl/assets/data/vertigo/vertigo.urdf src/vertigo_rl/assets/data/vertigo/usd

(With a plain Isaac Sim venv instead of uv: `python scripts/make_vertigo_urdf.py` and
`python ~/IsaacLab/scripts/tools/convert_urdf.py <same two paths>`.)

Units: metres, kilograms, radians.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- PARAMETERS
# Measured on the real robot (2026-12-07); positions from the CAD assembly "Full_Assembly (CF chassis).step".
# Body frame: origin at the chassis centre (CAD (-66.6, 5.8, 47) mm), x forward (CAD +Y), z up.
TOTAL_MASS = 2.63  # [kg] whole robot, measured
PITCH_INERTIA = 0.0657  # [kg m^2] whole robot about the CoM, axis = body Y (the flip-onto-the-wall axis), measured

CHASSIS_SIZE = (0.568, 0.362, 0.03)  # length 22 3/8 in, width 14 1/4 in, CF frame + extrusions ~30 mm thick (CAD)

WHEEL_RADIUS = 0.1003  # 7.9 in diameter
WHEEL_MASS = 0.112  # wheel + mount, measured
WHEEL_X = 0.240  # +/- along body x (front/rear axle), CAD
WHEEL_Y = 0.216  # +/- along body y (left/right), CAD (wheels sit outboard of the frame)
WHEEL_Z = -0.055  # wheel centres are below the chassis centre, CAD

PROP_X = 0.183  # +/- along body x (front/rear tilt axis = motor centre), CAD
PROP_Z = 0.046  # height of the tilt axis above the chassis centre, CAD
PROP_RADIUS = 0.1334  # 10.5 x 5 propeller
PROP_UNIT_MASS = 0.121 + 0.026  # motor + propeller (the parts that tilt), measured

# front-wheel steering (separate subsystem, not yet in the CAD). PLACEHOLDER geometry: vertical steering axis
# through the wheel centre; the steering hardware is assumed to be inside the measured wheel+mount mass.
STEER_LIMIT = 0.6109  # [rad] +/-35 deg
STEER_EFFORT = 10.0  # [N m] "enough power" (servo not chosen yet)
STEER_VELOCITY = 6.0  # [rad/s] PLACEHOLDER
STEER_LINK_MASS = 0.01  # [kg] tiny knuckle body (needed by the physics engine), taken out of the wheel mass

# goBILDA 2000-0025-0002 (25-2, Torque) dual-mode servo at 7.4 V, datasheet
TILT_EFFORT = 2.47  # [N m] stall torque, 25.2 kg cm
TILT_VELOCITY = 6.28  # [rad/s] no-load speed, 60 RPM
TILT_LIMIT = 2.618  # [rad] +/-150 deg: the servo's 300 deg range. Servo centre = prop disc parallel to the
# chassis, air blowing away from it (thrust pushes the robot into the surface). Covers every direction that pushes
# into the wall (+/-90 deg) with 60 deg to spare each side; only "pull straight off the surface" is out of reach.

# battery (0.629 kg, at the CoM) and the two ESCs (symmetric about the middle) are part of the chassis.
# Wheel mounts in the CAD are lighter than the real ones: masses come from the real robot, positions from CAD.
CHASSIS_MASS = TOTAL_MASS - 4 * WHEEL_MASS - 2 * PROP_UNIT_MASS
# ---------------------------------------------------------------------------

OUT = Path(__file__).resolve().parents[1] / "src/vertigo_rl/assets/data/vertigo/vertigo.urdf"


def box_inertia(m, x, y, z):
    return (m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12)


def sphere_inertia(m, r):
    i = 2 * m * r * r / 5
    return (i, i, i)


def cyl_inertia(m, r, h):
    ixx = m * (3 * r * r + h * h) / 12
    return (ixx, ixx, m * r * r / 2)


def chassis_inertia():
    """Chassis inertia (about its centre) such that the WHOLE robot's pitch inertia about the CoM = PITCH_INERTIA.

    Wheels and prop units are treated as point masses (plus their own small inertia) at their mount points; the
    chassis gets whatever is left. Everything is taken about the whole robot's CoM (wheels below and props above the
    chassis shift it slightly off the chassis centre). Its roll/yaw inertia is the box value scaled by the same factor, so the chassis
    keeps a box-like shape of mass distribution (e.g. a heavy battery at the centre lowers all three equally).
    """
    lx, ly, lz = CHASSIS_SIZE
    zc = (4 * WHEEL_MASS * WHEEL_Z + 2 * PROP_UNIT_MASS * PROP_Z) / TOTAL_MASS  # CoM height vs chassis centre
    wheel_iyy = sphere_inertia(WHEEL_MASS, WHEEL_RADIUS)[1] + WHEEL_MASS * (WHEEL_X**2 + (WHEEL_Z - zc) ** 2)
    prop_iyy = cyl_inertia(PROP_UNIT_MASS, 0.03, 0.04)[1] + PROP_UNIT_MASS * (PROP_X**2 + (PROP_Z - zc) ** 2)
    rest = 4 * wheel_iyy + 2 * prop_iyy + CHASSIS_MASS * zc**2
    box = box_inertia(CHASSIS_MASS, lx, ly, lz)
    scale = (PITCH_INERTIA - rest) / box[1]
    if scale <= 0:
        raise ValueError(f"wheels + props alone give pitch inertia {rest:.4f} > PITCH_INERTIA {PITCH_INERTIA}")
    return tuple(scale * i for i in box), scale


def inertial(m, inertia):
    ixx, iyy, izz = inertia
    return (
        f'    <inertial><origin xyz="0 0 0"/><mass value="{m:.4f}"/>'
        f'<inertia ixx="{ixx:.6g}" ixy="0" ixz="0" iyy="{iyy:.6g}" iyz="0" izz="{izz:.6g}"/></inertial>\n'
    )


def material(name, rgba):
    return f'      <material name="{name}"><color rgba="{rgba}"/></material>\n'


def build() -> str:
    lx, ly, lz = CHASSIS_SIZE
    s = ['<?xml version="1.0"?>\n<robot name="vertigo">\n']

    s.append('  <link name="base_link">\n')
    s.append(inertial(CHASSIS_MASS, chassis_inertia()[0]))
    s.append(f'    <visual><geometry><box size="{lx} {ly} {lz}"/></geometry>\n')
    s.append(material("chassis", "0.15 0.35 0.75 1") + "    </visual>\n")
    s.append(f'    <collision><geometry><box size="{lx} {ly} {lz}"/></geometry></collision>\n')
    s.append("  </link>\n")

    for name, sx, sy in (("fl", 1, 1), ("fr", 1, -1), ("rl", -1, 1), ("rr", -1, -1)):
        steered = sx > 0
        wheel_mass = WHEEL_MASS - STEER_LINK_MASS if steered else WHEEL_MASS
        wheel_parent, wheel_origin = "base_link", f"{sx * WHEEL_X} {sy * WHEEL_Y} {WHEEL_Z}"
        if steered:
            s.append(f'  <link name="steer_{name}">\n')
            s.append(inertial(STEER_LINK_MASS, sphere_inertia(STEER_LINK_MASS, 0.02)))
            s.append("  </link>\n")
            s.append(f'  <joint name="steer_{name}" type="revolute">\n')
            s.append(f'    <parent link="base_link"/><child link="steer_{name}"/>\n')
            s.append(f'    <origin xyz="{wheel_origin}"/><axis xyz="0 0 1"/>\n')
            s.append(
                f'    <limit lower="{-STEER_LIMIT}" upper="{STEER_LIMIT}" effort="{STEER_EFFORT}" '
                f'velocity="{STEER_VELOCITY}"/>\n  </joint>\n'
            )
            wheel_parent, wheel_origin = f"steer_{name}", "0 0 0"
        s.append(f'  <link name="wheel_{name}">\n')
        s.append(inertial(wheel_mass, sphere_inertia(wheel_mass, WHEEL_RADIUS)))
        s.append(f'    <visual><geometry><sphere radius="{WHEEL_RADIUS}"/></geometry>\n')
        s.append(material("tire", "0.1 0.1 0.1 1") + "    </visual>\n")
        # spheres roll cleanly on both the floor and the wall and have no orientation issues
        s.append(f'    <collision><geometry><sphere radius="{WHEEL_RADIUS}"/></geometry></collision>\n')
        s.append("  </link>\n")
        s.append(f'  <joint name="wheel_{name}" type="continuous">\n')
        s.append(f'    <parent link="{wheel_parent}"/><child link="wheel_{name}"/>\n')
        s.append(f'    <origin xyz="{wheel_origin}"/><axis xyz="0 1 0"/>\n')
        s.append('    <limit effort="0.0" velocity="100.0"/>\n  </joint>\n')

    for unit, sx in (("front", 1), ("rear", -1)):
        s.append(f'  <link name="{unit}_prop">\n')
        s.append(inertial(PROP_UNIT_MASS, cyl_inertia(PROP_UNIT_MASS, 0.03, 0.04)))
        # thin disc = propeller plane
        s.append(f'    <visual><geometry><cylinder radius="{PROP_RADIUS}" length="0.005"/></geometry>\n')
        colour = "0.9 0.4 0.1 0.6" if unit == "front" else "0.2 0.8 0.3 0.6"
        s.append(material(f"{unit}_prop", colour) + "    </visual>\n")
        # solid prop disc: the robot must not be able to rest on (or drive with) its propellers against a surface
        s.append(f'    <collision><geometry><cylinder radius="{PROP_RADIUS}" length="0.02"/></geometry></collision>\n')
        # red stick = direction the AIR is blown (+Z); the force on the robot is the opposite way
        s.append('    <visual><origin xyz="0 0 0.05"/><geometry><cylinder radius="0.006" length="0.10"/></geometry>\n')
        s.append(material("airflow", "1 0 0 1") + "    </visual>\n  </link>\n")
        s.append(f'  <joint name="{unit}_tilt" type="revolute">\n')
        s.append(f'    <parent link="base_link"/><child link="{unit}_prop"/>\n')
        s.append(f'    <origin xyz="{sx * PROP_X} 0 {PROP_Z}"/><axis xyz="0 1 0"/>\n')
        s.append(
            f'    <limit lower="{-TILT_LIMIT}" upper="{TILT_LIMIT}" effort="{TILT_EFFORT}" velocity="{TILT_VELOCITY}"/>\n'
            "  </joint>\n"
        )

    s.append("</robot>\n")
    return "".join(s)


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(build())
    total = CHASSIS_MASS + 4 * WHEEL_MASS + 2 * PROP_UNIT_MASS
    (ixx, iyy, izz), scale = chassis_inertia()
    print(f"Wrote {OUT}  (total mass {total:.3f} kg, weight {total * 9.81:.2f} N)")
    print(f"  chassis {CHASSIS_MASS:.3f} kg, inertia ({ixx:.4f}, {iyy:.4f}, {izz:.4f}) kg m^2 = {scale:.2f} x solid box")
