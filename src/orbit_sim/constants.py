"""
Physical constants used everywhere in the simulator.

Units: I'm working in kilometres and seconds throughout. Orbit numbers in
km are easy to read (a 400 km orbit is r ~ 6778 km), and km/s velocities
come out around 7.7, which is easy to sanity check.
"""

# Earth's gravitational parameter, mu = G * M_earth.
# Using mu directly is much more accurate than multiplying G and M separately,
# because mu is measured very precisely from satellite tracking, while G
# and M on their own are only known to about 4-5 digits.
#   mu = G * M_earth = 398600.4418 km^3 / s^2   (WGS-84 / EGM-96 value)
MU_EARTH = 398600.4418  # km^3 / s^2

# Equatorial radius of the Earth (WGS-84). Only used to turn altitude into
# orbital radius: r = R_earth + h.
R_EARTH = 6378.137  # km

# Seconds in a day, so I'm not typing 86400 everywhere.
DAY = 86400.0  # s
